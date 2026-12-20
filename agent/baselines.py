"""Baseline systems for Track (9) ablation study: (1) Dump-All VLM, (2) Vanilla ReAct Agent."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from agent.llm_backend import LocalVLMClient
from agent.nodes import _format_clinical_text, _is_nifti_study, parse_json_lenient
from agent.state import CaseManifest, CaseState, CitedClaim, EvidenceItem, FinalReport
from eval.metrics import (
    compute_citation_grounding,
    compute_efficiency_metrics,
    compute_retrieval_metrics,
)
from tools.registry import MedicalToolRegistry


def _parse_report_no_guardrail(
    parsed: dict[str, Any],
    manifest: CaseManifest,
    raw_fallback: str,
) -> FinalReport:
    """Parse VLM report JSON WITHOUT applying a deterministic citation-repair guardrail."""

    def _to_claims(items: Any) -> list[CitedClaim]:
        claims: list[CitedClaim] = []
        if not isinstance(items, list):
            return claims
        for it in items:
            if isinstance(it, dict) and it.get("statement"):
                # Keep raw citation tags as emitted by the VLM (unrepaired for honest ablation!)
                raw_ids = [str(x).strip("[] ") for x in (it.get("evidence_ids") or []) if x]
                claims.append(
                    CitedClaim(
                        statement=str(it["statement"]).strip(),
                        evidence_ids=raw_ids if raw_ids else ["UNCITED"],
                    )
                )
            elif isinstance(it, str) and it.strip():
                claims.append(CitedClaim(statement=it.strip(), evidence_ids=["UNCITED"]))
        return claims

    findings = _to_claims(parsed.get("findings"))
    impression = _to_claims(parsed.get("impression"))
    if not findings and raw_fallback.strip():
        findings = [CitedClaim(statement=raw_fallback.strip()[:300], evidence_ids=["UNCITED"])]
    if not impression:
        dx = str(parsed.get("primary_diagnosis") or "Undetermined")
        impression = [CitedClaim(statement=dx, evidence_ids=["UNCITED"])]

    try:
        conf_f = max(0.0, min(1.0, float(parsed.get("confidence", 0.7))))
    except Exception:
        conf_f = 0.7

    return FinalReport(
        primary_diagnosis=str(parsed.get("primary_diagnosis") or "Undetermined"),
        differential_diagnoses=[str(x) for x in parsed.get("differential_diagnoses", []) if x],
        clinical_indication=str(parsed.get("clinical_indication") or manifest.clinical_context.chief_complaint),
        comparison=str(parsed.get("comparison") or "None."),
        findings=findings,
        impression=impression,
        cross_modal_consistency_notes=str(parsed.get("cross_modal_consistency_notes") or ""),
        confidence=conf_f,
    )


def _finalize_baseline_result(
    method_name: str,
    manifest: CaseManifest,
    case_state: CaseState,
    elapsed_s: float,
) -> dict[str, Any]:
    grounding = compute_citation_grounding(case_state)
    retrieval = compute_retrieval_metrics(manifest, case_state)
    eff = compute_efficiency_metrics(case_state)
    metrics = {
        **eff,
        **retrieval,
        "pre_guardrail_grounding_rate": grounding["citation_grounding_rate"],
        "citation_grounding_rate": grounding["citation_grounding_rate"],
        "total_claims": grounding["total_claims"],
        "citations_repaired": 0,
        "studies_retrieved": len(case_state.retrieved_study_ids),
        "studies_available": len(manifest.studies),
        "elapsed_s": round(elapsed_s, 2),
    }
    return {
        "method": method_name,
        "manifest": manifest.model_dump(),
        "case_state": case_state.model_dump(),
        "specialist_outputs": [],
        "metrics": metrics,
    }


# ----------------------------------------------------------------------
# Baseline 1: Dump-All VLM (No Selective Retrieval, No Specialists, No Verifier)
# ----------------------------------------------------------------------
def run_dump_all_baseline(
    case_dir: str | Path,
    vlm: LocalVLMClient | None = None,
) -> dict[str, Any]:
    """Load ALL available images upfront and ask the VLM in a single shot for a report."""
    t0 = time.perf_counter()
    case_path = Path(case_dir)
    manifest = CaseManifest.model_validate_json((case_path / "case.json").read_text(encoding="utf-8"))
    case_state = CaseState(case_id=manifest.case_id)
    registry = MedicalToolRegistry(case_path, manifest, case_state)
    client = vlm or LocalVLMClient()

    all_images: list[Image.Image] = []
    image_labels: list[str] = []
    case_state.tool_rounds_used = 1

    # Blindly load EVERY study in the case
    for idx, study in enumerate(manifest.studies, start=1):
        try:
            if _is_nifti_study(manifest, study.study_id):
                # Without coarse-to-fine montage or BiomedCLIP, sample 6 evenly spaced slices
                depth = study.num_slices or 200
                z_indices = np.linspace(int(depth * 0.15), int(depth * 0.85), 6, dtype=int).tolist()
                slices = registry.fetch_ct_slices(study.study_id, slice_indices=z_indices, window="lung")
                for z, img in slices:
                    all_images.append(img)
                    image_labels.append(f"{study.study_id} (CT slice {z})")
                case_state.evidence_table.append(
                    EvidenceItem(
                        evidence_id=f"E{idx}",
                        study_id=study.study_id,
                        modality="CT",
                        view_or_slice=f"slices_{z_indices}",
                        finding=f"Loaded 6 sampled slices from {study.study_id}",
                    )
                )
            else:
                img = registry.fetch_image_view(study.study_id)
                all_images.append(img)
                image_labels.append(f"{study.study_id} ({study.modality}: {study.view_or_phase})")
                case_state.evidence_table.append(
                    EvidenceItem(
                        evidence_id=f"E{idx}",
                        study_id=study.study_id,
                        modality=study.modality,
                        view_or_slice=study.view_or_phase,
                        finding=f"Loaded image {study.study_id}",
                    )
                )
        except Exception:
            continue

    sys_prompt = (
        "You are a medical imaging diagnostic assistant. Read the patient history and examine all attached images. "
        "Provide a structured JSON diagnostic report:\n"
        '{"primary_diagnosis": "...", "differential_diagnoses": ["..."], "clinical_indication": "...", '
        '"findings": [{"statement": "...", "evidence_ids": ["E1"]}], '
        '"impression": [{"statement": "...", "evidence_ids": ["E1"]}], '
        '"cross_modal_consistency_notes": "...", "confidence": 0.75}'
    )
    user_text = (
        f"Clinical Context:\n{_format_clinical_text(manifest)}\n\n"
        f"Attached Images ({len(all_images)} total):\n"
        + "\n".join(f"- {lbl}" for lbl in image_labels)
    )

    resp = client.chat(
        system_prompt=sys_prompt,
        user_text=user_text,
        images=all_images,
        temperature=0.1,
        max_tokens=800,
        json_mode=True,
    )
    case_state.total_prompt_tokens += resp.prompt_tokens
    case_state.total_completion_tokens += resp.completion_tokens
    parsed = parse_json_lenient(resp.content)
    case_state.final_report = _parse_report_no_guardrail(parsed, manifest, resp.content)

    return _finalize_baseline_result("dump_all_vlm", manifest, case_state, time.perf_counter() - t0)


# ----------------------------------------------------------------------
# Baseline 2: Vanilla ReAct Agent (Raw Image Tools Only — No Specialists, No Verifier, No Guardrail)
# ----------------------------------------------------------------------
def run_vanilla_react_baseline(
    case_dir: str | Path,
    vlm: LocalVLMClient | None = None,
    max_steps: int = 3,
) -> dict[str, Any]:
    """Simple ReAct loop using raw image tools without specialists, cross-modal critic, or guardrail."""
    t0 = time.perf_counter()
    case_path = Path(case_dir)
    manifest = CaseManifest.model_validate_json((case_path / "case.json").read_text(encoding="utf-8"))
    case_state = CaseState(case_id=manifest.case_id)
    registry = MedicalToolRegistry(case_path, manifest, case_state)
    client = vlm or LocalVLMClient()

    catalog = registry.list_patient_studies()
    valid_ids = {s["study_id"] for s in catalog}
    collected_images: list[Image.Image] = []
    collected_notes: list[str] = []

    react_sys = (
        "You are a ReAct medical imaging agent. On each step, either call ONE tool to view a study "
        "or choose action='finish' to output your final diagnosis.\n"
        "Tools: fetch_image_view(study_id), browse_ct_montage(study_id, window), fetch_ct_slices(study_id, slice_indices, window).\n"
        "Return STRICT JSON ONLY:\n"
        '{"thought": "...", "action": "fetch_image_view|browse_ct_montage|fetch_ct_slices|finish", '
        '"study_id": "...", "window": "lung", "slice_indices": [100, 200], '
        '"observation_summary": "...", '
        '"final_report": {"primary_diagnosis": "...", "differential_diagnoses": ["..."], '
        '"findings": [{"statement": "...", "evidence_ids": ["E1"]}], '
        '"impression": [{"statement": "...", "evidence_ids": ["E1"]}], "confidence": 0.75}}'
    )

    final_parsed_report: dict[str, Any] = {}
    last_raw = ""

    for step in range(1, max_steps + 1):
        case_state.tool_rounds_used = step
        user_text = (
            f"Step {step}/{max_steps}\n"
            f"Clinical Context:\n{_format_clinical_text(manifest)}\n\n"
            f"Study Catalog:\n{json.dumps(catalog, indent=2, ensure_ascii=False)}\n\n"
            f"Already Retrieved Studies: {case_state.retrieved_study_ids}\n"
            f"Observations So Far:\n" + ("\n".join(collected_notes) or "None yet.")
        )
        # On final step force finish if we already loaded at least one image
        if step == max_steps and collected_images:
            user_text += "\n\nThis is the final step: set action='finish' and provide final_report."

        resp = client.chat(
            system_prompt=react_sys,
            user_text=user_text,
            images=collected_images[-3:],  # pass recent visuals
            temperature=0.1,
            max_tokens=700,
            json_mode=True,
        )
        case_state.total_prompt_tokens += resp.prompt_tokens
        case_state.total_completion_tokens += resp.completion_tokens
        last_raw = resp.content
        parsed = parse_json_lenient(resp.content)

        action = str(parsed.get("action", "finish")).lower()
        sid = str(parsed.get("study_id", ""))
        obs = str(parsed.get("observation_summary") or parsed.get("thought") or "").strip()

        if action == "finish" and collected_images:
            final_parsed_report = parsed.get("final_report") or parsed
            break

        # If model tried to finish with 0 images or gave invalid study_id, fall back to first unretrieved study
        if sid not in valid_ids:
            unret = [s["study_id"] for s in catalog if s["study_id"] not in case_state.retrieved_study_ids]
            sid = unret[0] if unret else catalog[0]["study_id"]
            action = "browse_ct_montage" if _is_nifti_study(manifest, sid) else "fetch_image_view"

        if action == "fetch_image_view" and _is_nifti_study(manifest, sid):
            action = "browse_ct_montage"

        eid = f"E{len(case_state.evidence_table) + 1}"
        try:
            if action == "fetch_image_view":
                img = registry.fetch_image_view(sid)
                collected_images.append(img)
                collected_notes.append(f"[{eid}] Fetched {sid}. {obs}")
                case_state.evidence_table.append(
                    EvidenceItem(
                        evidence_id=eid,
                        study_id=sid,
                        modality="Imaging",
                        view_or_slice="view",
                        finding=obs or f"Viewed {sid}",
                    )
                )
            elif action == "browse_ct_montage":
                win = parsed.get("window", "lung")
                if win not in {"lung", "mediastinum", "soft_tissue", "bone", "brain"}:
                    win = "lung"
                img, indices = registry.browse_ct_montage(sid, window=win, grid_size=3)  # type: ignore[arg-type]
                collected_images.append(img)
                collected_notes.append(f"[{eid}] Browsed CT {win} montage ({indices}). {obs}")
                case_state.evidence_table.append(
                    EvidenceItem(
                        evidence_id=eid,
                        study_id=sid,
                        modality="CT",
                        view_or_slice=f"montage_{win}",
                        finding=obs or f"Viewed CT montage {indices}",
                    )
                )
            elif action == "fetch_ct_slices":
                raw_idx = parsed.get("slice_indices") or [100, 200]
                idxs = [int(x) for x in raw_idx if str(x).isdigit()][:2] or [100, 200]
                win = parsed.get("window", "lung")
                if win not in {"lung", "mediastinum", "soft_tissue", "bone", "brain"}:
                    win = "lung"
                slices = registry.fetch_ct_slices(sid, slice_indices=idxs, window=win)  # type: ignore[arg-type]
                for _, img in slices:
                    collected_images.append(img)
                collected_notes.append(f"[{eid}] Zoomed CT slices {idxs} ({win}). {obs}")
                case_state.evidence_table.append(
                    EvidenceItem(
                        evidence_id=eid,
                        study_id=sid,
                        modality="CT",
                        view_or_slice=f"slices_{idxs}",
                        finding=obs or f"Viewed slices {idxs}",
                    )
                )
        except Exception as exc:
            collected_notes.append(f"Tool error on {sid}: {exc}")

    # If loop ended without producing final_report, do one final synthesis call
    if not final_parsed_report:
        synth = client.chat(
            system_prompt=(
                "Write the final structured JSON medical report based on the observed images:\n"
                '{"primary_diagnosis": "...", "differential_diagnoses": ["..."], '
                '"findings": [{"statement": "...", "evidence_ids": ["E1"]}], '
                '"impression": [{"statement": "...", "evidence_ids": ["E1"]}], '
                '"cross_modal_consistency_notes": "...", "confidence": 0.72}'
            ),
            user_text=f"Clinical Context:\n{_format_clinical_text(manifest)}\n\nObservations:\n" + "\n".join(collected_notes),
            images=collected_images[-3:],
            temperature=0.1,
            max_tokens=700,
            json_mode=True,
        )
        case_state.total_prompt_tokens += synth.prompt_tokens
        case_state.total_completion_tokens += synth.completion_tokens
        last_raw = synth.content
        final_parsed_report = parse_json_lenient(synth.content)

    case_state.final_report = _parse_report_no_guardrail(final_parsed_report, manifest, last_raw)
    return _finalize_baseline_result("vanilla_react", manifest, case_state, time.perf_counter() - t0)
