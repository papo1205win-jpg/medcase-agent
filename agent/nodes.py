"""5-stage hypothesis-driven agent nodes for Track (9) multi-modal & multi-view diagnosis."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, TypedDict

from PIL import Image

from agent.llm_backend import LocalVLMClient
from agent.state import (
    CaseManifest,
    CaseState,
    CitedClaim,
    Differential,
    EvidenceItem,
    FinalReport,
    build_doctor_consultation,
)
from eval.metrics import (
    compute_citation_grounding,
    compute_efficiency_metrics,
    compute_retrieval_metrics,
)
from tools.registry import MedicalToolRegistry
from tools.specialists import filter_calibrated_cxr_positives


class AgentGraphState(TypedDict):
    case_dir: str
    artifacts_dir: str
    manifest: dict[str, Any]
    case_state: dict[str, Any]
    catalog: list[dict[str, Any]]
    planned_actions: list[dict[str, Any]]
    retrieved_visuals: list[dict[str, Any]]
    specialist_outputs: list[dict[str, Any]]
    trace_steps: list[str]
    needs_followup: bool
    max_tool_rounds: int
    max_images: int
    language: str
    metrics: dict[str, Any]


def parse_json_lenient(raw: str) -> dict[str, Any]:
    """Robustly extract a JSON object from VLM output (handles markdown fences or chatter)."""
    text = (raw or "").strip()
    if not text:
        return {}
    # Strip markdown ```json ... ``` blocks
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except Exception:
            pass
    # Direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fallback: outermost { ... }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def _format_clinical_text(manifest: CaseManifest) -> str:
    ctx = manifest.clinical_context
    parts = [
        f"Patient: {ctx.age or 'Unknown age'} / {ctx.sex or 'Unknown sex'}",
        f"Chief Complaint: {ctx.chief_complaint}",
        f"History: {ctx.history}",
    ]
    if ctx.symptoms:
        parts.append(f"Symptoms: {', '.join(ctx.symptoms)}")
    if ctx.labs_and_vitals:
        parts.append(f"Labs/Vitals: {json.dumps(ctx.labs_and_vitals, ensure_ascii=False)}")
    return "\n".join(parts)


def _fallback_initial_actions(catalog: list[dict[str, Any]], clinical_text: str) -> list[dict[str, Any]]:
    """Deterministic safe fallback if a 7B model emits malformed action JSON on Round 1."""
    if not catalog:
        return []
    # Never let fallback pick an unrelated historical routine/screening distractor when current-visit exams exist
    active_catalog = [
        s for s in catalog
        if "historical" not in (s.get("description") or "").lower()
        and "routine" not in (s.get("study_id") or "").lower()
    ] or catalog
    # Prefer frontal CXR first (with specialist), or 3D CT montage + BiomedCLIP, or first radiology study
    for s in active_catalog:
        if s["modality"] == "CXR" and "front" in s["view_or_phase"].lower():
            return [
                {"tool": "fetch_image_view", "study_id": s["study_id"], "reason": "Primary frontal chest radiograph"},
                {"tool": "run_cxr_specialist", "study_id": s["study_id"], "reason": "Calibrated CXR pathology screen"},
            ]
    for s in active_catalog:
        if s["modality"] == "CT" and s.get("num_slices"):
            return [
                {
                    "tool": "browse_ct_montage",
                    "study_id": s["study_id"],
                    "window": "lung",
                    "reason": "Coarse 3x3 overview of 3D chest CT in lung window",
                },
                {
                    "tool": "rank_ct_slices_biomedclip",
                    "study_id": s["study_id"],
                    "query": clinical_text[:120] or "pulmonary lesion consolidation nodule",
                    "window": "lung",
                    "reason": "Rank most clinically relevant CT slices before zooming",
                },
            ]
    for s in active_catalog:
        if s["modality"] != "Pathology":
            return [{"tool": "fetch_image_view", "study_id": s["study_id"], "reason": "Primary diagnostic imaging view"}]
    return [{"tool": "fetch_image_view", "study_id": active_catalog[0]["study_id"], "reason": "Primary available study"}]


_ORGAN_FAMILIES: dict[str, tuple[str, ...]] = {
    "chest": ("chest", "thorax", "lung", "cxr", "frontal", "lateral", "cardio"),
    "brain": ("brain", "cranial", "head", "intracranial", "migraine", "vertigo"),
    "spine": ("lumbar", "spine", "vertebr", "disc", "back pain"),
    "abdomen": ("abdom", "pelv", "liver", "pancrea", "renal", "spleen", "adrenal", "flank"),
    "sinus": ("sinus", "nasal", "rhinitis"),
}


def _infer_organ_families(meta: dict[str, Any]) -> set[str]:
    txt = f"{meta.get('study_id', '')} {meta.get('view_or_phase', '')} {meta.get('description', '')}".lower()
    return {org for org, kws in _ORGAN_FAMILIES.items() if any(k in txt for k in kws)}


def _is_same_anatomy_prior(cur_meta: dict[str, Any], pri_meta: dict[str, Any]) -> bool:
    """Return True only when pri_meta is an older exam of the same modality and compatible anatomy."""
    if cur_meta.get("modality") != pri_meta.get("modality"):
        return False
    if not (str(pri_meta.get("exam_date", "")) < str(cur_meta.get("exam_date", ""))):
        return False
    if bool(cur_meta.get("num_slices")) != bool(pri_meta.get("num_slices")):
        return False
    pri_orgs = _infer_organ_families(pri_meta)
    cur_orgs = _infer_organ_families(cur_meta)
    if pri_orgs and cur_orgs and not (pri_orgs & cur_orgs):
        return False
    if pri_orgs and not cur_orgs:
        # Prior explicitly names a distinct region (e.g. lumbar spine / sinus) while current is generic CT_01
        pri_txt = f"{pri_meta.get('view_or_phase', '')} {pri_meta.get('description', '')}".lower()
        if "baseline" not in pri_txt and "prior_frontal" not in pri_txt:
            return False
    return True


def _is_nifti_study(manifest: CaseManifest, study_id: str) -> bool:
    for s in manifest.studies:
        if s.study_id == study_id:
            return s.file_path.lower().endswith((".nii", ".nii.gz"))
    return False


class MedCaseNodes:
    """Encapsulates the 5 bounded diagnostic nodes with shared VLM backend."""

    def __init__(self, vlm: LocalVLMClient | None = None) -> None:
        self.vlm = vlm or LocalVLMClient()

    def _add_tokens(self, case_state: CaseState, prompt_tok: int, comp_tok: int) -> None:
        case_state.total_prompt_tokens += prompt_tok
        case_state.total_completion_tokens += comp_tok

    # ------------------------------------------------------------------
    # Stage 1: Triage & Differential Planner (Metadata Only — 0 Images)
    # ------------------------------------------------------------------
    def triage_planner(self, state: AgentGraphState) -> dict[str, Any]:
        manifest = CaseManifest.model_validate(state["manifest"])
        case_state = CaseState.model_validate(state["case_state"])
        registry = MedicalToolRegistry(state["case_dir"], manifest, case_state)

        catalog = registry.list_patient_studies()
        clinical_text = _format_clinical_text(manifest)

        system_prompt = (
            "You are Stage 1 (Triage & Retrieval Planner) of a clinical medical imaging AI agent. "
            "Read ONLY the patient history and study metadata catalog (no images loaded yet). "
            "Pick the MINIMUM high-yield initial tool call(s) to investigate your top differentials.\n"
            "IMPORTANT: Hospital PACS charts often contain historical exams from other body regions or older unrelated visits — "
            "IGNORE studies unrelated to the patient's current clinical presentation and organ system.\n"
            "Available tools:\n"
            "- fetch_image_view(study_id): load a 2D image (CXR, musculoskeletal XRay, MRI, CT slice, or Pathology). "
            "For CXR, start with frontal view FIRST (do NOT fetch lateral until needed). "
            "For musculoskeletal/bone XRay (e.g. knee/wrist/joint), use fetch_image_view ONLY (NEVER call run_cxr_specialist on non-chest XRay). "
            "For Imaging+Pathology, start with primary radiology view FIRST.\n"
            "- run_cxr_specialist(study_id): run TorchXRayVision DenseNet on a frontal CXR.\n"
            "- browse_ct_montage(study_id, window): for 3D CT volumes (num_slices > 1), render a 3x3 overview grid in 1 image call. window in [lung, mediastinum, soft_tissue, bone].\n"
            "- rank_ct_slices_biomedclip(study_id, query, window): rank 3D CT slices matching a clinical text query.\n\n"
            "Return STRICT JSON ONLY with keys:\n"
            '{"differentials": [{"diagnosis": "...", "rationale": "...", "priority": "high|medium|low", "needed_evidence": ["study_id"]}], '
            '"initial_actions": [{"tool": "...", "study_id": "...", "window": "lung", "query": "...", "reason": "..."}]}'
        )
        user_text = (
            f"Clinical Context:\n{clinical_text}\n\n"
            f"Available Study Catalog:\n{json.dumps(catalog, separators=(',', ':'), ensure_ascii=False)}\n\n"
            "Select at most 2 high-yield initial actions (1 primary view + 1 modality-appropriate specialist tool ONLY: "
            "run_cxr_specialist is ONLY for modality='CXR'; rank_ct_slices_biomedclip is ONLY for 3D CT)."
        )

        resp = self.vlm.chat(
            system_prompt=system_prompt,
            user_text=user_text,
            temperature=0.1,
            max_tokens=512,
            json_mode=True,
        )
        self._add_tokens(case_state, resp.prompt_tokens, resp.completion_tokens)
        parsed = parse_json_lenient(resp.content)

        diffs: list[Differential] = []
        for item in parsed.get("differentials", [])[:4]:
            if isinstance(item, dict) and item.get("diagnosis"):
                prio = str(item.get("priority", "medium")).lower()
                if prio not in {"high", "medium", "low"}:
                    prio = "medium"
                diffs.append(
                    Differential(
                        diagnosis=str(item["diagnosis"]),
                        rationale=str(item.get("rationale", "")),
                        priority=prio,  # type: ignore[arg-type]
                        needed_evidence=[str(x) for x in item.get("needed_evidence", []) if x],
                    )
                )
        if not diffs:
            diffs.append(
                Differential(
                    diagnosis="Primary clinical abnormality under evaluation",
                    rationale=manifest.clinical_context.chief_complaint,
                    priority="high",
                )
            )
        case_state.differentials = diffs

        valid_ids = {s["study_id"] for s in catalog}
        catalog_by_id = {s["study_id"]: s for s in catalog}
        raw_actions = parsed.get("initial_actions", [])
        cleaned_actions: list[dict[str, Any]] = []
        image_action_added = False
        for act in raw_actions:
            if not isinstance(act, dict):
                continue
            tool = str(act.get("tool", ""))
            sid = str(act.get("study_id", ""))
            if sid not in valid_ids:
                continue
            # Auto-correct if VLM asked for fetch_image_view on a 3D NIfTI volume
            if tool == "fetch_image_view" and _is_nifti_study(manifest, sid):
                tool = "browse_ct_montage"
            if tool in {"fetch_image_view", "browse_ct_montage"}:
                # Round 1 efficiency discipline: load at most ONE primary visual view first
                if image_action_added:
                    continue
                image_action_added = True
                cleaned_actions.append({**act, "tool": tool, "study_id": sid})
            elif tool == "run_cxr_specialist":
                s_meta = catalog_by_id[sid]
                is_hist_routine = (
                    "historical" in (s_meta.get("description") or "").lower()
                    or "routine" in sid.lower()
                )
                is_thoracic_case = any(
                    k in clinical_text.lower()
                    for k in ("chest", "lung", "thorax", "pulmonary", "cough", "dyspnea", "pneumonia", "effusion", "cardio", "cxr", "rib")
                )
                if s_meta["modality"] == "CXR" and (not is_hist_routine or is_thoracic_case):
                    cleaned_actions.append({**act, "tool": tool, "study_id": sid})
            elif tool == "rank_ct_slices_biomedclip":
                if catalog_by_id[sid]["modality"] == "CT" and _is_nifti_study(manifest, sid):
                    cleaned_actions.append({**act, "tool": tool, "study_id": sid})

        if not cleaned_actions:
            cleaned_actions = _fallback_initial_actions(catalog, clinical_text)

        # Ensure CXR frontal always pairs with TorchXRayVision specialist for grounded accuracy,
        # and 3D CT montage pairs with BiomedCLIP slice ranking!
        action_tools = {(a["tool"], a["study_id"]) for a in cleaned_actions}
        for a in list(cleaned_actions):
            sid = a["study_id"]
            study_meta = catalog_by_id.get(sid)
            if not study_meta:
                continue
            if study_meta["modality"] == "CXR" and a["tool"] == "fetch_image_view":
                if ("run_cxr_specialist", sid) not in action_tools:
                    cleaned_actions.append(
                        {"tool": "run_cxr_specialist", "study_id": sid, "reason": "Specialist DenseNet verification"}
                    )
                    action_tools.add(("run_cxr_specialist", sid))
            if study_meta["modality"] == "CT" and _is_nifti_study(manifest, sid) and a["tool"] == "browse_ct_montage":
                if ("rank_ct_slices_biomedclip", sid) not in action_tools:
                    top_dx = diffs[0].diagnosis if diffs else "pulmonary lesion"
                    cleaned_actions.append(
                        {
                            "tool": "rank_ct_slices_biomedclip",
                            "study_id": sid,
                            "query": f"chest CT showing {top_dx} pulmonary abnormality",
                            "window": a.get("window", "lung"),
                            "reason": "BiomedCLIP zero-shot slice localization",
                        }
                    )
                    action_tools.add(("rank_ct_slices_biomedclip", sid))

        # Keep round 1 lean (max 1 primary image call + 1 specialist tool)
        cleaned_actions = cleaned_actions[:2]

        diff_md = "\n".join(f"  - **{d.diagnosis}** (*{d.priority}*): {d.rationale}" for d in diffs)
        act_md = ", ".join(f"`{a['tool']}({a['study_id']})`" for a in cleaned_actions)
        trace = list(state["trace_steps"])
        trace.append(
            f"### Stage 1: Triage & Differential Planning *(0 images loaded, {resp.latency_ms:.0f} ms)*\n"
            f"**Initial Differentials:**\n{diff_md}\n\n"
            f"**Planned Round 1 Actions:** {act_md}"
        )

        return {
            "case_state": case_state.model_dump(),
            "catalog": catalog,
            "planned_actions": cleaned_actions,
            "trace_steps": trace,
        }

    # ------------------------------------------------------------------
    # Stage 2: Execute Planned Tools & Extract Structured Evidence
    # ------------------------------------------------------------------
    def execute_tools_and_extract(self, state: AgentGraphState) -> dict[str, Any]:
        manifest = CaseManifest.model_validate(state["manifest"])
        case_state = CaseState.model_validate(state["case_state"])
        registry = MedicalToolRegistry(state["case_dir"], manifest, case_state)
        artifacts_dir = Path(state["artifacts_dir"])
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        case_state.tool_rounds_used += 1
        round_num = case_state.tool_rounds_used
        max_images = state["max_images"]

        actions = state.get("planned_actions", [])
        retrieved_visuals = list(state.get("retrieved_visuals", []))
        specialist_outputs = list(state.get("specialist_outputs", []))

        round_images: list[tuple[str, str, str, Image.Image]] = []  # (study_id, modality, view_or_slice, PIL)
        round_specialist_notes: list[str] = []
        round_log_lines: list[str] = []

        study_lookup = {s.study_id: s for s in manifest.studies}
        seen_round_calls: set[tuple[str, str]] = set()

        for act in actions:
            tool = str(act.get("tool", ""))
            sid = str(act.get("study_id", ""))
            call_key = (tool, f"{act.get('current_study_id', sid)}->{act.get('prior_study_id', '')}")
            if call_key in seen_round_calls:
                continue
            seen_round_calls.add(call_key)
            if tool != "compare_temporal_exam" and sid not in study_lookup:
                continue
            study = study_lookup.get(sid)

            try:
                if tool == "fetch_image_view" and study is not None:
                    if case_state.total_images_loaded >= max_images:
                        round_log_lines.append(f"- Skipped `fetch_image_view({sid})` (image budget reached)")
                        continue
                    img = registry.fetch_image_view(sid)
                    save_path = artifacts_dir / f"r{round_num}_{sid}.png"
                    img.save(save_path)
                    caption = f"R{round_num} | {sid} ({study.modality}: {study.view_or_phase})"
                    retrieved_visuals.append({"path": str(save_path), "caption": caption, "study_id": sid})
                    round_images.append((sid, study.modality, study.view_or_phase, img))
                    round_log_lines.append(f"- `fetch_image_view({sid})` → loaded {study.modality} ({study.view_or_phase})")

                    # Musculoskeletal X-Ray specialist grounding: route Fracture/Trauma -> BoneFractureNet, Knee BMD -> KneeOsteoporosisNet
                    if study.modality == "XRay":
                        msk_hints = f"{study.study_id} {study.view_or_phase} {study.description} {manifest.clinical_context.chief_complaint} {manifest.clinical_context.history}".lower()
                        is_osteoporosis_query = any(k in msk_hints for k in ("osteopor", "osteopen", "bmd", "t-score", "bone density", "bone loss", "骨質"))
                        is_fracture_query = any(k in msk_hints for k in ("fractur", "trauma", "fall", "injury", "wrist", "hand", "radius", "ulna", "leg", "ankle", "shoulder", "hip", "arm", "forearm", "phalan", "metacarp", "swelling", "deformity", "骨折", "外傷"))
                        if is_fracture_query and not is_osteoporosis_query:
                            f_preds, f_cam = registry.run_fracture_xray_specialist(sid, return_cam=True)
                            if f_preds:
                                f0 = f_preds[0]
                                specialist_outputs.append(
                                    {
                                        "round": round_num,
                                        "tool": "BoneFractureNet",
                                        "study_id": sid,
                                        "results": f_preds,
                                    }
                                )
                                if f_cam is not None:
                                    f_cam_path = artifacts_dir / f"r{round_num}_{sid}_fracture_gradcam.png"
                                    f_cam.save(f_cam_path)
                                    retrieved_visuals.append(
                                        {
                                            "path": str(f_cam_path),
                                            "caption": f"R{round_num} | {sid} Fracture Grad-CAM: {f0['finding']} (p_frac={f0['fracture_probability']:.2f})",
                                            "study_id": sid,
                                        }
                                    )
                                f_fmt = f"{f0['finding']} (p_fracture={f0['fracture_probability']:.2f}, calibrated threshold={f0['threshold']:.2f})"
                                round_specialist_notes.append(f"BoneFractureNet ({sid}): {f_fmt}")
                                round_log_lines.append(f"- `run_fracture_xray_specialist({sid})` → {f_fmt} *(+ Fracture Grad-CAM saved)*")
                                f_eid = f"E{max([int(e.evidence_id[1:]) for e in case_state.evidence_table if e.evidence_id.startswith('E') and e.evidence_id[1:].isdigit()] or [0]) + 1}"
                                case_state.evidence_table.append(
                                    EvidenceItem(
                                        evidence_id=f_eid,
                                        study_id=sid,
                                        modality="XRay",
                                        view_or_slice="BoneFractureNet_DenseNet121",
                                        finding=f"Trained FracAtlas Bone Fracture CNN predicted {f0['finding']} (p_fracture={f0['fracture_probability']:.2f} vs threshold {f0['threshold']:.2f}).",
                                        supports=[f0["finding"]],
                                        confidence=round(float(f0["probability"]), 2),
                                    )
                                )
                        elif any(k in msk_hints for k in ("knee", "osteo", "bmd", "t-score", "joint", "tibia", "femur", "膝", "骨質")):
                            k_preds, k_cam = registry.run_knee_xray_specialist(sid, return_cam=True)
                            if k_preds:
                                specialist_outputs.append(
                                    {
                                        "round": round_num,
                                        "tool": "KneeOsteoporosisNet",
                                        "study_id": sid,
                                        "results": k_preds,
                                    }
                                )
                                if k_cam is not None:
                                    k_cam_path = artifacts_dir / f"r{round_num}_{sid}_knee_gradcam.png"
                                    k_cam.save(k_cam_path)
                                    retrieved_visuals.append(
                                        {
                                            "path": str(k_cam_path),
                                            "caption": f"R{round_num} | {sid} Knee BMD Grad-CAM: {k_preds[0]['finding']} (p={k_preds[0]['probability']:.2f})",
                                            "study_id": sid,
                                        }
                                    )
                                k_fmt = ", ".join(f"{r['finding']}: {r['probability']:.2f}" for r in k_preds)
                                round_specialist_notes.append(f"KneeOsteoporosisNet ({sid}): {k_fmt}")
                                round_log_lines.append(f"- `run_knee_xray_specialist({sid})` → {k_fmt} *(+ Knee Grad-CAM saved)*")
                                k_eid = f"E{max([int(e.evidence_id[1:]) for e in case_state.evidence_table if e.evidence_id.startswith('E') and e.evidence_id[1:].isdigit()] or [0]) + 1}"
                                case_state.evidence_table.append(
                                    EvidenceItem(
                                        evidence_id=k_eid,
                                        study_id=sid,
                                        modality="XRay",
                                        view_or_slice="KneeOsteoporosisNet_DenseNet121",
                                        finding=f"Trained Knee Osteoporosis CNN predicted {k_preds[0]['finding']} (p={k_preds[0]['probability']:.2f}; full distribution: {k_fmt}).",
                                        supports=[k_preds[0]["finding"]],
                                        confidence=round(float(k_preds[0]["probability"]), 2),
                                    )
                                )

                    # Universal specialist grounding: automatically run BiomedCLIP differential scoring on MRI/Pathology/2D CT/XRay
                    if study.modality in {"MRI", "Pathology", "CT", "XRay"} and not _is_nifti_study(manifest, sid):
                        diff_cands = [d.diagnosis for d in case_state.differentials if d.diagnosis]
                        if diff_cands:
                            mm_scores = registry.run_multimodal_specialist(sid, candidate_diagnoses=diff_cands)
                            if mm_scores:
                                specialist_outputs.append(
                                    {
                                        "round": round_num,
                                        "tool": "BiomedCLIP-Differential",
                                        "study_id": sid,
                                        "results": mm_scores[:5],
                                    }
                                )
                                mm_fmt = ", ".join(f"{r['diagnosis']}: {r['probability']:.2f}" for r in mm_scores[:3])
                                round_specialist_notes.append(f"BiomedCLIP ({sid} / {study.modality}): {mm_fmt}")
                                round_log_lines.append(f"- `run_multimodal_specialist({sid})` → {mm_fmt}")

                elif tool == "browse_ct_montage" and study is not None:
                    if case_state.total_images_loaded >= max_images:
                        continue
                    window = act.get("window", "lung")
                    if window not in {"lung", "mediastinum", "soft_tissue", "bone", "brain"}:
                        window = "lung"
                    montage, indices = registry.browse_ct_montage(sid, window=window, grid_size=3)  # type: ignore[arg-type]
                    save_path = artifacts_dir / f"r{round_num}_{sid}_montage_{window}.png"
                    montage.save(save_path)
                    caption = f"R{round_num} | {sid} 3x3 {window} montage (slices {indices[0]}..{indices[-1]})"
                    retrieved_visuals.append({"path": str(save_path), "caption": caption, "study_id": sid})
                    round_images.append((sid, "CT", f"3x3_{window}_montage_slices_{indices}", montage))
                    round_log_lines.append(
                        f"- `browse_ct_montage({sid}, window={window})` → 1 montage image covering slices `{indices}`"
                    )

                elif tool == "fetch_ct_mpr_crosshair" and study is not None:
                    if case_state.total_images_loaded >= max_images:
                        continue
                    raw_indices = act.get("slice_indices") or []
                    slice_indices = [int(x) for x in raw_indices if isinstance(x, (int, float, str)) and str(x).isdigit()][:4]
                    window = act.get("window", "lung")
                    if window not in {"lung", "mediastinum", "soft_tissue", "bone", "brain"}:
                        window = "lung"
                    mpr_img, candidates = registry.fetch_ct_mpr_crosshair(
                        sid, target_z_slices=slice_indices or [150], window=window  # type: ignore[arg-type]
                    )
                    save_path = artifacts_dir / f"r{round_num}_{sid}_mpr_{window}.png"
                    mpr_img.save(save_path)
                    caption = f"R{round_num} | {sid} 3-Plane Orthogonal MPR ({window} window)"
                    retrieved_visuals.append({"path": str(save_path), "caption": caption, "study_id": sid})
                    round_images.append((sid, "CT", f"3plane_mpr_{window}", mpr_img))
                    if candidates:
                        specialist_outputs.append(
                            {"round": round_num, "tool": "Nodule3D_HU", "study_id": sid, "results": candidates}
                        )
                        c0 = candidates[0]
                        cand_str = ", ".join(
                            f"{c['lobe']} ~{c['diameter_mm']}mm at (x={c['x']},y={c['y']},z={c['z']}, HU={c['mean_hu']})"
                            for c in candidates[:2]
                        )
                        round_specialist_notes.append(f"3D HU Nodule Detector ({sid}): {cand_str}")
                        round_log_lines.append(f"- `fetch_ct_mpr_crosshair({sid}, {window})` → {cand_str}")
                        spec_eid = f"E{max([int(e.evidence_id[1:]) for e in case_state.evidence_table if e.evidence_id.startswith('E') and e.evidence_id[1:].isdigit()] or [0]) + 1}"
                        case_state.evidence_table.append(
                            EvidenceItem(
                                evidence_id=spec_eid,
                                study_id=sid,
                                modality="CT",
                                view_or_slice=f"3D_MPR_Z{c0['z']}",
                                finding=f"3D HU localization identified focal pulmonary density ({c0['diameter_mm']} mm, {c0['mean_hu']} HU) in {c0['lobe']} at slice Z={c0['z']}.",
                                supports=["Pulmonary nodule"],
                                confidence=0.80,
                            )
                        )
                    else:
                        round_log_lines.append(f"- `fetch_ct_mpr_crosshair({sid}, {window})` → rendered 3-plane MPR")

                elif tool == "compare_temporal_exam":
                    cur_id = str(act.get("current_study_id") or sid)
                    pri_id = str(act.get("prior_study_id") or "")
                    if cur_id in study_lookup and pri_id in study_lookup and case_state.total_images_loaded < max_images:
                        strip_img, payload = registry.compare_temporal_exam(cur_id, pri_id)
                        save_path = artifacts_dir / f"r{round_num}_temporal_{pri_id}_vs_{cur_id}.png"
                        strip_img.save(save_path)
                        caption = f"R{round_num} | Temporal Comparison: {pri_id} ({payload['prior_date']}) -> {cur_id} ({payload['current_date']})"
                        retrieved_visuals.append({"path": str(save_path), "caption": caption, "study_id": pri_id})
                        round_images.append((cur_id, study_lookup[cur_id].modality, f"temporal_{pri_id}_to_{cur_id}", strip_img))
                        specialist_outputs.append(
                            {
                                "round": round_num,
                                "tool": "TemporalDelta",
                                "study_id": f"{pri_id}->{cur_id}",
                                "results": payload["deltas"],
                                "summary": payload["summary"],
                            }
                        )
                        round_specialist_notes.append(f"Temporal Progression ({payload['prior_date']}->{payload['current_date']}): {payload['summary']}")
                        round_log_lines.append(f"- `compare_temporal_exam({cur_id}, {pri_id})` → {payload['summary']}")
                        t_eid = f"E{max([int(e.evidence_id[1:]) for e in case_state.evidence_table if e.evidence_id.startswith('E') and e.evidence_id[1:].isdigit()] or [0]) + 1}"
                        case_state.evidence_table.append(
                            EvidenceItem(
                                evidence_id=t_eid,
                                study_id=pri_id,
                                modality=study_lookup[cur_id].modality,
                                view_or_slice=f"temporal_{payload['prior_date']}_to_{payload['current_date']}",
                                finding=f"Longitudinal comparison ({payload['prior_date']} -> {payload['current_date']}): {payload['summary']}.",
                                supports=[],
                                confidence=0.85,
                            )
                        )

                elif tool == "fetch_ct_slices" and study is not None:
                    raw_indices = act.get("slice_indices") or []
                    slice_indices = [int(x) for x in raw_indices if isinstance(x, (int, float, str)) and str(x).isdigit()][:3]
                    if not slice_indices:
                        continue
                    remaining = max(0, max_images - case_state.total_images_loaded)
                    slice_indices = slice_indices[:remaining]
                    if not slice_indices:
                        continue
                    window = act.get("window", "lung")
                    if window not in {"lung", "mediastinum", "soft_tissue", "bone", "brain"}:
                        window = "lung"
                    slices = registry.fetch_ct_slices(sid, slice_indices=slice_indices, window=window)  # type: ignore[arg-type]
                    for z_idx, img in slices:
                        save_path = artifacts_dir / f"r{round_num}_{sid}_slice_{z_idx}_{window}.png"
                        img.save(save_path)
                        caption = f"R{round_num} | {sid} Slice {z_idx} ({window} window)"
                        retrieved_visuals.append({"path": str(save_path), "caption": caption, "study_id": sid})
                        round_images.append((sid, "CT", f"slice_{z_idx}_{window}_window", img))
                    round_log_lines.append(
                        f"- `fetch_ct_slices({sid}, slices={slice_indices}, window={window})` → loaded {len(slices)} zoomed slices"
                    )

                elif tool == "run_cxr_specialist":
                    if study.modality != "CXR":
                        round_log_lines.append(
                            f"- Blocked `run_cxr_specialist({sid})` (incompatible modality: {study.modality})"
                        )
                        continue
                    preds, cam_img = registry.run_cxr_specialist(sid, top_k=6, return_cam=True)  # type: ignore[misc]
                    specialist_outputs.append(
                        {"round": round_num, "tool": "TorchXRayVision", "study_id": sid, "results": preds}
                    )
                    positives = filter_calibrated_cxr_positives(preds)
                    if cam_img is not None and preds:
                        cam_path = artifacts_dir / f"r{round_num}_{sid}_gradcam.png"
                        cam_img.save(cam_path)
                        if positives:
                            cap_txt = f"R{round_num} | {sid} Grad-CAM: {positives[0]['pathology']} (p={positives[0]['probability']:.2f})"
                        else:
                            cap_txt = f"R{round_num} | {sid} Grad-CAM: NEGATIVE screen (below calibrated threshold)"
                        retrieved_visuals.append(
                            {
                                "path": str(cam_path),
                                "caption": cap_txt,
                                "study_id": sid,
                            }
                        )
                    top_fmt = ", ".join(f"{p['pathology']}: {p['probability']:.2f}" for p in preds)
                    spec_eid = f"E{max([int(e.evidence_id[1:]) for e in case_state.evidence_table if e.evidence_id.startswith('E') and e.evidence_id[1:].isdigit()] or [0]) + 1}"
                    if positives:
                        pos_str = ", ".join(f"{p['pathology']} (p={p['probability']:.2f})" for p in positives[:4])
                        round_specialist_notes.append(f"TorchXRayVision ({sid}) POSITIVE: {pos_str}")
                        round_log_lines.append(f"- `run_cxr_specialist({sid})` → POSITIVE: {pos_str} *(+ Grad-CAM saved)*")
                        case_state.evidence_table.append(
                            EvidenceItem(
                                evidence_id=spec_eid,
                                study_id=sid,
                                modality="CXR",
                                view_or_slice="TorchXRayVision_DenseNet",
                                finding=f"Calibrated CXR specialist flagged positive probabilities: {pos_str}.",
                                supports=[p["pathology"] for p in positives[:3]],
                                confidence=round(float(positives[0]["probability"]), 2),
                            )
                        )
                    else:
                        max_p = float(preds[0]["probability"]) if preds else 0.0
                        round_specialist_notes.append(
                            f"TorchXRayVision ({sid}): NEGATIVE SCREEN — all 18 chest pathologies are below calibrated positive thresholds (max={max_p:.2f}). Consistent with a NORMAL chest radiograph unless a clear focal abnormality is visually apparent."
                        )
                        round_log_lines.append(f"- `run_cxr_specialist({sid})` → NEGATIVE screen ({top_fmt[:60]}...)")
                        case_state.evidence_table.append(
                            EvidenceItem(
                                evidence_id=spec_eid,
                                study_id=sid,
                                modality="CXR",
                                view_or_slice="TorchXRayVision_DenseNet",
                                finding=f"Calibrated CXR specialist screen negative across all 18 chest pathologies (all below positive operating thresholds; max={max_p:.2f}).",
                                supports=["Normal / No acute cardiopulmonary abnormality"],
                                confidence=0.80,
                            )
                        )

                elif tool == "rank_ct_slices_biomedclip":
                    query = str(
                        act.get("query")
                        or "pulmonary nodule mass consolidation or ground-glass opacity"
                    )
                    window = act.get("window", "lung")
                    if window not in {"lung", "mediastinum", "soft_tissue", "bone", "brain"}:
                        window = "lung"
                    ranked = registry.rank_ct_slices_biomedclip(sid, query=query, window=window, sample_count=36, top_k=3)  # type: ignore[arg-type]
                    specialist_outputs.append(
                        {"round": round_num, "tool": "BiomedCLIP", "study_id": sid, "query": query, "results": ranked}
                    )
                    rank_fmt = ", ".join(f"slice {r['slice_index']} (sim={r['score']:.3f})" for r in ranked)
                    round_specialist_notes.append(f"BiomedCLIP top slices for '{query}' ({sid}): {rank_fmt}")
                    round_log_lines.append(f"- `rank_ct_slices_biomedclip({sid}, '{query[:40]}')` → {rank_fmt}")

            except Exception as exc:
                round_log_lines.append(f"- [WARN] `{tool}({sid})` failed: {exc}")

        # Now ask VLM to extract structured EvidenceItem entries from the newly retrieved visuals & specialist outputs
        existing_nums = [
            int(e.evidence_id[1:])
            for e in case_state.evidence_table
            if e.evidence_id.startswith("E") and e.evidence_id[1:].isdigit()
        ]
        next_eid_num = max(existing_nums or [0]) + 1
        new_evidence_lines: list[str] = []

        if round_images or round_specialist_notes:
            img_descriptions = "\n".join(
                f"- Image {i+1}: study_id={sid}, modality={mod}, view_or_slice={vs}"
                for i, (sid, mod, vs, _) in enumerate(round_images)
            )
            spec_text = "\n".join(round_specialist_notes) if round_specialist_notes else "None"
            diff_names = [d.diagnosis for d in case_state.differentials]

            active_mods = {mod for _, mod, _, _ in round_images}
            checklist = ""
            if "CT" in active_mods:
                checklist = (
                    "CT CHECKLIST: Carefully inspect all lung lobes (RUL, RML, RLL, LUL, LLL) for focal "
                    "subcentimeter/small pulmonary nodules, ground-glass opacities, consolidation, masses, "
                    "emphysema, pleural effusion, and mediastinal lymphadenopathy. Report subtle focal nodular densities."
                )
            elif "CXR" in active_mods:
                checklist = (
                    "CXR CHECKLIST: Evaluate cardiac silhouette (cardiomegaly), pulmonary vasculature, "
                    "lung fields (opacity, consolidation, atelectasis, emphysema/hyperinflation, fibrosis, calcified granuloma/nodule), "
                    "costophrenic angles (pleural effusion), and pertinent negatives (pneumothorax). "
                    "Reconcile visual signs with TorchXRayVision detections >= 0.50."
                )
            elif "XRay" in active_mods:
                checklist = (
                    "MUSCULOSKELETAL X-RAY CHECKLIST: Carefully evaluate cortical continuity, lucent fracture lines, "
                    "displacement/angulation, joint alignment, trabecular bone density, and soft-tissue swelling. "
                    "Reconcile visual findings directly with BoneFractureNet or KneeOsteoporosisNet scores."
                )
            else:
                checklist = (
                    "IMAGING/PATHOLOGY CHECKLIST: Describe key anatomical abnormalities (e.g., ventricular enlargement, "
                    "sulcal widening, mass, parenchymal signal changes) and histological/immunostaining features."
                )

            extract_sys = (
                "You are Stage 2 (Visual Evidence Extractor) of a medical diagnostic agent. "
                "Examine ONLY the newly retrieved medical image(s) and specialist model scores below, "
                "and extract factual, specific clinical observations (including pertinent negatives).\n"
                f"{checklist}\n"
                "Return STRICT JSON ONLY:\n"
                '{"evidence": [{"study_id": "...", "modality": "...", "view_or_slice": "...", '
                '"finding": "concise clinical finding", "supports": ["dx"], "contradicts": ["dx"], "confidence": 0.8}]}'
            )
            extract_user = (
                f"Clinical Context:\n{_format_clinical_text(manifest)}\n\n"
                f"Active Differentials: {diff_names}\n\n"
                f"Images Attached in This Round:\n{img_descriptions or 'None'}\n\n"
                f"Specialist Model Outputs:\n{spec_text}\n\n"
                "Extract 2 to 4 concise, high-signal Evidence items grounded strictly in the attached images and specialist scores."
            )

            resp = self.vlm.chat(
                system_prompt=extract_sys,
                user_text=extract_user,
                images=[img for _, _, _, img in round_images],
                temperature=0.1,
                max_tokens=600,
                json_mode=True,
            )
            self._add_tokens(case_state, resp.prompt_tokens, resp.completion_tokens)
            parsed = parse_json_lenient(resp.content)

            extracted_list = parsed.get("evidence", [])
            if not isinstance(extracted_list, list) or not extracted_list:
                # Fallback single evidence entry from raw response
                first_sid = round_images[0][0] if round_images else (actions[0]["study_id"] if actions else "UNKNOWN")
                first_mod = round_images[0][1] if round_images else "Imaging"
                first_vs = round_images[0][2] if round_images else "view"
                extracted_list = [
                    {
                        "study_id": first_sid,
                        "modality": first_mod,
                        "view_or_slice": first_vs,
                        "finding": resp.content.strip()[:280] or "Visual inspection completed.",
                        "supports": [],
                        "contradicts": [],
                        "confidence": 0.65,
                    }
                ]

            for item in extracted_list[:5]:
                if not isinstance(item, dict) or not item.get("finding"):
                    continue
                eid = f"E{next_eid_num}"
                next_eid_num += 1
                conf = item.get("confidence", 0.75)
                try:
                    conf_f = max(0.0, min(1.0, float(conf)))
                except Exception:
                    conf_f = 0.75
                ev = EvidenceItem(
                    evidence_id=eid,
                    study_id=str(item.get("study_id") or (round_images[0][0] if round_images else "CLINICAL")),
                    modality=str(item.get("modality") or (round_images[0][1] if round_images else "Imaging")),
                    view_or_slice=str(item.get("view_or_slice") or (round_images[0][2] if round_images else "view")),
                    finding=str(item["finding"]).strip(),
                    supports=[str(x) for x in item.get("supports", []) if x],
                    contradicts=[str(x) for x in item.get("contradicts", []) if x],
                    confidence=conf_f,
                )
                case_state.evidence_table.append(ev)
                new_evidence_lines.append(
                    f"  - **`[{ev.evidence_id}]`** ({ev.study_id} / {ev.view_or_slice}): {ev.finding}"
                )

            # Also log clinical history itself as E0 if not yet present, so clinical claims can cite it
            if not any(e.evidence_id == "E0" for e in case_state.evidence_table):
                case_state.evidence_table.insert(
                    0,
                    EvidenceItem(
                        evidence_id="E0",
                        study_id="CLINICAL_HISTORY",
                        modality="ClinicalNote",
                        view_or_slice="patient_history",
                        finding=manifest.clinical_context.history[:300],
                        confidence=1.0,
                    ),
                )

        trace = list(state["trace_steps"])
        trace.append(
            f"### Stage 2 (Round {round_num}): On-Demand Retrieval & Evidence Extraction\n"
            f"**Tools Invoked:**\n" + ("\n".join(round_log_lines) or "- None") + "\n\n"
            f"**Structured Evidence Logged:**\n" + ("\n".join(new_evidence_lines) or "- None")
        )

        return {
            "case_state": case_state.model_dump(),
            "retrieved_visuals": retrieved_visuals,
            "specialist_outputs": specialist_outputs,
            "trace_steps": trace,
        }

    # ------------------------------------------------------------------
    # Stage 3: Cross-Modal Consistency Critic & Adaptive Follow-Up Router
    # ------------------------------------------------------------------
    def cross_modal_verifier(self, state: AgentGraphState) -> dict[str, Any]:
        manifest = CaseManifest.model_validate(state["manifest"])
        case_state = CaseState.model_validate(state["case_state"])
        catalog = state["catalog"]
        specialist_outputs = state.get("specialist_outputs", [])

        retrieved_set = set(case_state.retrieved_study_ids)
        unretrieved = [s for s in catalog if s["study_id"] not in retrieved_set]
        budget_remaining = (
            case_state.tool_rounds_used < state["max_tool_rounds"]
            and case_state.total_images_loaded < state["max_images"]
        )

        evidence_dump = [e.model_dump() for e in case_state.evidence_table]
        spec_dump = specialist_outputs

        verify_sys = (
            "You are Stage 3 (Cross-Modal Consistency Verifier & Escalation Critic). "
            "Review all evidence gathered so far, specialist tool scores, clinical history, and remaining unretrieved studies.\n"
            "Your job:\n"
            "1. Check cross-modal consistency: do symptoms, imaging findings, specialist probabilities, and pathology agree? List any contradictions.\n"
            "2. Decide whether ONE targeted follow-up retrieval round is genuinely needed, OR if we should STOP EARLY to preserve tool efficiency:\n"
            "   - STOP EARLY (needs_followup=false) if the primary diagnosis is clear, consistent, and no new modality/orthogonal view is needed.\n"
            "   - IGNORE historical exams from unrelated body regions (e.g., an old brain MRI or lumbar spine CT during a chest/abdominal workup).\n"
            "   - AVOID redundant same-plane duplicate images (e.g., if one sagittal MRI is already retrieved, do NOT fetch duplicate sagittal MRIs when Pathology is available or evidence is already clear).\n"
            "   - ESCALATE (needs_followup=true) ONLY if:\n"
            "     * A 3D CT montage + BiomedCLIP identified suspicious slices that have NOT yet been zoomed with fetch_ct_slices(study_id, slice_indices, window).\n"
            "     * An unretrieved lateral CXR is needed to localize/confirm an abnormality suspected on frontal CXR or specialist scores.\n"
            "     * An unretrieved Pathology slide exists and is needed to confirm a lesion seen on MRI/CT.\n"
            "     * There is a contradiction between clinical history, visual findings, and specialist outputs.\n\n"
            "Return STRICT JSON ONLY:\n"
            '{"consistency_assessment": "...", "unresolved_conflicts": ["..."], "needs_followup": true|false, '
            '"stop_or_escalate_reason": "...", '
            '"next_actions": [{"tool": "fetch_image_view|fetch_ct_slices|browse_ct_montage", "study_id": "...", "slice_indices": [100, 200], "window": "lung|mediastinum", "reason": "..."}]}'
        )
        verify_user = (
            f"Clinical Context:\n{_format_clinical_text(manifest)}\n\n"
            f"Evidence Table So Far:\n{json.dumps(evidence_dump, separators=(',', ':'), ensure_ascii=False)}\n\n"
            f"Specialist Outputs:\n{json.dumps(spec_dump, separators=(',', ':'), ensure_ascii=False)}\n\n"
            f"Retrieved Study IDs: {list(retrieved_set)}\n"
            f"Unretrieved Studies Still Available:\n{json.dumps(unretrieved, separators=(',', ':'), ensure_ascii=False)}\n\n"
            f"Tool Rounds Used: {case_state.tool_rounds_used}/{state['max_tool_rounds']} | "
            f"Images Loaded: {case_state.total_images_loaded}/{state['max_images']}"
        )

        resp = self.vlm.chat(
            system_prompt=verify_sys,
            user_text=verify_user,
            temperature=0.1,
            max_tokens=512,
            json_mode=True,
        )
        self._add_tokens(case_state, resp.prompt_tokens, resp.completion_tokens)
        parsed = parse_json_lenient(resp.content)

        conflicts = [str(c) for c in parsed.get("unresolved_conflicts", []) if c]
        case_state.unresolved_conflicts = conflicts
        consistency_text = str(parsed.get("consistency_assessment", "Evidence checked across sources."))
        reason = str(parsed.get("stop_or_escalate_reason", ""))
        needs_followup = bool(parsed.get("needs_followup", False)) and budget_remaining

        valid_ids = {s["study_id"] for s in catalog}
        catalog_by_id = {s["study_id"]: s for s in catalog}
        retrieved_mod_views = {
            (catalog_by_id[sid]["modality"], catalog_by_id[sid]["view_or_phase"])
            for sid in retrieved_set
            if sid in catalog_by_id
        }
        has_unretrieved_new_modality = any(
            (s["modality"], s["view_or_phase"]) not in retrieved_mod_views for s in unretrieved
        )

        next_actions: list[dict[str, Any]] = []
        if needs_followup:
            for act in parsed.get("next_actions", [])[:2]:
                if not isinstance(act, dict):
                    continue
                tool = str(act.get("tool", ""))
                sid = str(act.get("study_id", ""))
                if sid not in valid_ids:
                    continue
                if tool == "fetch_image_view" and sid in retrieved_set:
                    continue  # Never redundantly re-fetch the exact same 2D image!
                if tool == "fetch_image_view":
                    meta = catalog_by_id[sid]
                    # Auto-upgrade fetching an older same-anatomy prior exam to full compare_temporal_exam (change heatmap + Δp)!
                    newer_same_mod = [
                        r for r in retrieved_set
                        if r in catalog_by_id
                        and _is_same_anatomy_prior(catalog_by_id[r], meta)
                    ]
                    if newer_same_mod:
                        next_actions.append(
                            {
                                "tool": "compare_temporal_exam",
                                "study_id": newer_same_mod[0],
                                "current_study_id": newer_same_mod[0],
                                "prior_study_id": sid,
                                "reason": f"Quantitative longitudinal comparison ({meta['exam_date']} -> {catalog_by_id[newer_same_mod[0]]['exam_date']})",
                            }
                        )
                        continue
                    # Filter redundant same-modality+same-view duplicates (e.g. MRI_02/MRI_03) for higher retrieval precision
                    if (meta["modality"], meta["view_or_phase"]) in retrieved_mod_views and (
                        has_unretrieved_new_modality or not conflicts
                    ):
                        continue
                if tool == "fetch_image_view" and _is_nifti_study(manifest, sid):
                    tool = "fetch_ct_slices"
                if tool in {
                    "fetch_image_view",
                    "fetch_ct_slices",
                    "browse_ct_montage",
                    "fetch_ct_mpr_crosshair",
                    "compare_temporal_exam",
                }:
                    next_actions.append({**act, "tool": tool, "study_id": sid})

        # Check calibrated TorchXRayVision confidence (per-pathology operating points) for adaptive CXR early-stop vs. escalation
        cxr_scores: list[dict[str, Any]] = []
        for so in specialist_outputs:
            if so.get("tool") == "TorchXRayVision" and so.get("results"):
                cxr_scores.extend(so["results"])
        cxr_positives = filter_calibrated_cxr_positives(cxr_scores)
        max_cxr_pos_prob = max((float(p.get("probability", 0.0)) for p in cxr_positives), default=0.0)
        top_cxr_finding = cxr_positives[0]["pathology"] if cxr_positives else ""
        # Highest non-chronic score for borderline check
        acute_scores = [
            float(p.get("probability", 0.0))
            for p in cxr_scores
            if p.get("pathology") not in {"Fibrosis", "Fracture", "Hernia", "Pleural_Thickening"}
        ]
        max_acute_prob = max(acute_scores, default=0.0)

        # Smart early-stop guard: if CXR specialist screen is NEGATIVE (no calibrated positives, max acute <0.45),
        # no conflicts, AND no unretrieved prior exam for temporal comparison, stop early without wasting lateral view.
        has_unretrieved_prior = any(
            _is_same_anatomy_prior(catalog_by_id[r], u)
            for r in retrieved_set
            if r in catalog_by_id
            for u in unretrieved
        )
        if (
            cxr_scores
            and not cxr_positives
            and max_acute_prob < 0.45
            and (not conflicts or max_acute_prob < 0.20)
            and not has_unretrieved_prior
        ):
            next_actions = []
            needs_followup = False
            case_state.unresolved_conflicts = []
            reason = f"Frontal CXR clear and calibrated TorchXRayVision screen negative (max acute={max_acute_prob:.2f}) — stopping early."

        # Smart early-stop guard for Radiology+Pathology: once BOTH a radiology view AND a pathology slide
        # have been visually inspected, do NOT waste calls fetching duplicate same-plane radiology slices.
        if next_actions and not has_unretrieved_new_modality:
            retrieved_mods = {catalog_by_id[sid]["modality"] for sid in retrieved_set if sid in catalog_by_id}
            if "Pathology" in retrieved_mods and len(retrieved_mods) >= 2:
                next_actions = [a for a in next_actions if a["tool"] != "fetch_image_view"]

        # Smart deterministic escalation safeguards for Round 1 -> Round 2:
        # 1) If 3D CT montage ran + BiomedCLIP found top slices, zoom into top 2 slices + 3-plane Orthogonal MPR!
        if budget_remaining and not next_actions and case_state.tool_rounds_used == 1:
            already_zoomed = any(log.tool_name in {"fetch_ct_slices", "fetch_ct_mpr_crosshair"} for log in case_state.tool_logs)
            if not already_zoomed:
                for so in specialist_outputs:
                    if so.get("tool") == "BiomedCLIP" and so.get("results"):
                        top_slices = [int(r["slice_index"]) for r in so["results"][:3]]
                        next_actions.append(
                            {
                                "tool": "fetch_ct_mpr_crosshair",
                                "study_id": so["study_id"],
                                "slice_indices": top_slices,
                                "window": "lung",
                                "reason": "3-plane Orthogonal MPR + 3D HU nodule localization on top BiomedCLIP slices",
                            }
                        )
                        next_actions.append(
                            {
                                "tool": "fetch_ct_slices",
                                "study_id": so["study_id"],
                                "slice_indices": top_slices[:2],
                                "window": "lung",
                                "reason": "Full-res axial confirmation on top 2 localized CT slices",
                            }
                        )
                        needs_followup = True
                        reason = f"Running 3-plane MPR + 3D HU nodule localization and high-res zoom on slices {top_slices}."
                        break

        # 1b) Longitudinal temporal comparison: if an unretrieved PRIOR exam exists (earlier exam_date, same modality),
        #     escalate to compare_temporal_exam to quantify interval change (NEW vs. STABLE)!
        if budget_remaining and not any(a.get("tool") == "compare_temporal_exam" for a in next_actions):
            already_compared = any(log.tool_name == "compare_temporal_exam" for log in case_state.tool_logs)
            if not already_compared:
                for cur_sid in retrieved_set:
                    cur_meta = catalog_by_id.get(cur_sid)
                    if not cur_meta:
                        continue
                    prior_matches = [
                        u for u in unretrieved
                        if _is_same_anatomy_prior(cur_meta, u)
                    ]
                    if prior_matches:
                        prior_meta = sorted(prior_matches, key=lambda x: str(x.get("exam_date", "")), reverse=True)[0]
                        next_actions.append(
                            {
                                "tool": "compare_temporal_exam",
                                "study_id": cur_sid,
                                "current_study_id": cur_sid,
                                "prior_study_id": prior_meta["study_id"],
                                "reason": f"Compare current ({cur_meta['exam_date']}) vs. prior ({prior_meta['exam_date']}) for interval progression",
                            }
                        )
                        needs_followup = True
                        reason = f"Found prior baseline `{prior_meta['study_id']}` ({prior_meta['exam_date']}) — running longitudinal temporal comparison."
                        break

        # 2) If Radiology+Pathology case hasn't visually fetched Pathology yet on Round 1, escalate to confirm histology!
        if budget_remaining and not next_actions and case_state.tool_rounds_used == 1:
            unretrieved_path = [s for s in unretrieved if s["modality"] == "Pathology"]
            if unretrieved_path:
                sid = unretrieved_path[0]["study_id"]
                next_actions.append(
                    {
                        "tool": "fetch_image_view",
                        "study_id": sid,
                        "reason": "Cross-verify imaging findings with available histopathology",
                    }
                )
                needs_followup = True
                reason = f"Escalating to `{sid}` (Pathology) for cross-modal histological confirmation."

        # 2b) Multi-Phase CT cross-verification: if another distinct contrast phase (e.g. arterial vs. portal venous / non-contrast)
        #     is unretrieved after Round 1, escalate to evaluate enhancement kinetics and vascularity!
        if budget_remaining and not next_actions and case_state.tool_rounds_used == 1:
            phase_kws = ("arterial", "venous", "portal", "contrast", "delayed", "phase")
            unretrieved_ct_phase = [
                s for s in unretrieved
                if s["modality"] == "CT"
                and any(k in str(s.get("view_or_phase", "")).lower() for k in phase_kws)
                and (s["modality"], s["view_or_phase"]) not in retrieved_mod_views
            ]
            if unretrieved_ct_phase:
                sid = unretrieved_ct_phase[0]["study_id"]
                next_actions.append(
                    {
                        "tool": "fetch_image_view",
                        "study_id": sid,
                        "reason": f"Cross-verify contrast enhancement kinetics on complementary phase `{unretrieved_ct_phase[0]['view_or_phase']}`",
                    }
                )
                needs_followup = True
                reason = f"Escalating to `{sid}` ({unretrieved_ct_phase[0]['view_or_phase']}) for multi-phase CT cross-verification."

        # 3) Adaptive 2-view CXR check: escalate abnormal frontal CXRs with calibrated positive detections to lateral view;
        #    clearly normal controls stay early-stopped!
        if budget_remaining and not next_actions and case_state.tool_rounds_used == 1:
            unretrieved_lat = [
                s for s in unretrieved if s["modality"] == "CXR" and "lat" in s["view_or_phase"].lower()
            ]
            if unretrieved_lat and cxr_positives:
                sid = unretrieved_lat[0]["study_id"]
                next_actions.append(
                    {
                        "tool": "fetch_image_view",
                        "study_id": sid,
                        "reason": f"Confirm & localize suspected {top_cxr_finding} (p={max_cxr_pos_prob:.2f}) on orthogonal lateral view",
                    }
                )
                needs_followup = True
                reason = f"Calibrated TorchXRayVision flagged {top_cxr_finding} (p={max_cxr_pos_prob:.2f}) — escalating to `{sid}` for 2-view cross-verification."

        # 3b) Multi-view musculoskeletal trauma check: if a primary XRay view was retrieved and an orthogonal
        #     current-visit projection (lateral / oblique) exists, escalate to confirm or exclude occult fracture!
        if budget_remaining and not next_actions and case_state.tool_rounds_used == 1:
            retrieved_xrays = [sid for sid in retrieved_set if catalog_by_id.get(sid, {}).get("modality") == "XRay"]
            if retrieved_xrays:
                ortho_xrays = [
                    s for s in unretrieved
                    if s["modality"] == "XRay"
                    and "historical" not in (s.get("description") or "").lower()
                    and any(k in str(s.get("view_or_phase", "")).lower() for k in ("lat", "obliq", "ap", "front"))
                    and (s["modality"], s["view_or_phase"]) not in retrieved_mod_views
                ]
                if ortho_xrays:
                    sid = ortho_xrays[0]["study_id"]
                    next_actions.append(
                        {
                            "tool": "fetch_image_view",
                            "study_id": sid,
                            "reason": f"Orthogonal trauma view (`{ortho_xrays[0]['view_or_phase']}`) required for 2-view fracture confirmation/exclusion",
                        }
                    )
                    needs_followup = True
                    reason = f"Orthogonal trauma projection `{sid}` ({ortho_xrays[0]['view_or_phase']}) available — escalating for standard 2-view fracture verification."

        # Keep follow-up rounds focused (allow 2 actions when pairing 3D CT MPR or longitudinal temporal comparison)
        allow_pair = any(a.get("tool") in {"fetch_ct_mpr_crosshair", "compare_temporal_exam"} for a in next_actions)
        next_actions = next_actions[:2] if allow_pair else next_actions[:1]

        if not next_actions:
            needs_followup = False

        escalate_list = ", ".join(f"`{a['tool']}({a['study_id']})`" for a in next_actions)
        decision_badge = (
            f"ESCALATE → {escalate_list}"
            if needs_followup
            else "STOP & SYNTHESIZE (sufficient cross-modal evidence)"
        )
        trace = list(state["trace_steps"])
        trace.append(
            f"### Stage 3 (After Round {case_state.tool_rounds_used}): Cross-Modal Verifier\n"
            f"- **Consistency:** {consistency_text}\n"
            f"- **Conflicts Flagged:** {', '.join(conflicts) if conflicts else 'None'}\n"
            f"- **Decision:** **{decision_badge}** — {reason}"
        )

        return {
            "case_state": case_state.model_dump(),
            "planned_actions": next_actions,
            "needs_followup": needs_followup,
            "trace_steps": trace,
        }

    # ------------------------------------------------------------------
    # Stage 4: Evidence-Grounded Structured Report Synthesis
    # ------------------------------------------------------------------
    def report_synthesizer(self, state: AgentGraphState) -> dict[str, Any]:
        manifest = CaseManifest.model_validate(state["manifest"])
        case_state = CaseState.model_validate(state["case_state"])
        specialist_outputs = state.get("specialist_outputs", [])

        valid_eids = [e.evidence_id for e in case_state.evidence_table]
        evidence_lines = "\n".join(
            f"- [{e.evidence_id}] ({e.study_id} | {e.modality} | {e.view_or_slice}): {e.finding}"
            for e in case_state.evidence_table
        )

        case_mods = {s.modality for s in manifest.studies}
        has_3d_ct = any((s.num_slices or 0) > 1 for s in manifest.studies)
        modality_rule = (
            "2. Integrate ALL verified evidence across modalities and clinical history (matching the exact organ system in the case). "
        )
        if "CXR" in case_mods:
            modality_rule += (
                "If calibrated CXR specialist flagged POSITIVE detections, integrate them rather than dismissing them as normal; "
                "conversely, if calibrated CXR specialist returned a NEGATIVE screen AND visual findings are clear, conclude 'Normal / No acute cardiopulmonary abnormality'.\n"
            )
        elif has_3d_ct:
            modality_rule += (
                "Integrate localized 3D CT nodule/lesion measurements (mm, HU, lobe) and MPR observations rather than dismissing subtle focal findings.\n"
            )
        else:
            modality_rule += (
                "Focus strictly on the anatomical region, imaging phase/modality, and histopathology shown in this case — NEVER invent unrelated chest/lung findings.\n"
            )

        lang = str(state.get("language") or "en")
        lang_rule = (
            "5. LANGUAGE: Write all clinical prose values (`primary_diagnosis`, `differential_diagnoses`, "
            "`clinical_indication`, `comparison`, `statement`, `cross_modal_consistency_notes`) in professional "
            "Traditional Chinese (繁體中文), while keeping JSON keys in English and exact evidence IDs like E1, E2.\n"
            if lang == "zh"
            else ""
        )

        synth_sys = (
            "You are Stage 4 (Clinical Report Synthesizer) of a medical imaging diagnostic agent. "
            "Write a rigorous, concise, case-level radiology/pathology report strictly grounded in the Evidence Table.\n"
            f"CRITICAL RULES:\n"
            f"1. Every claim in `findings` and `impression` MUST cite at least one valid evidence_id from {valid_eids}.\n"
            f"{modality_rule}"
            "3. State a concrete, specific clinical primary_diagnosis matching the organ system and supported by the retrieved evidence and clinical history.\n"
            "4. Include pertinent negatives when supported by the evidence.\n"
            f"{lang_rule}\n"
            "Return STRICT JSON ONLY:\n"
            '{"primary_diagnosis": "...", "differential_diagnoses": ["..."], "clinical_indication": "...", '
            '"comparison": "...", '
            '"findings": [{"statement": "...", "evidence_ids": ["E1"]}], '
            '"impression": [{"statement": "...", "evidence_ids": ["E1", "E2"]}], '
            '"cross_modal_consistency_notes": "...", "confidence": 0.82}'
        )
        synth_user = (
            f"Clinical Context:\n{_format_clinical_text(manifest)}\n\n"
            f"Verified Evidence Table (use ONLY these IDs for citations):\n{evidence_lines}\n\n"
            f"Specialist Outputs:\n{json.dumps(specialist_outputs, separators=(',', ':'), ensure_ascii=False)}\n\n"
            f"Unresolved Conflicts: {case_state.unresolved_conflicts}"
        )

        resp = self.vlm.chat(
            system_prompt=synth_sys,
            user_text=synth_user,
            temperature=0.1,
            max_tokens=900,
            json_mode=True,
        )
        self._add_tokens(case_state, resp.prompt_tokens, resp.completion_tokens)
        parsed = parse_json_lenient(resp.content)

        default_eid = valid_eids[-1] if valid_eids else "E0"

        def _parse_claims(items: Any) -> list[CitedClaim]:
            claims: list[CitedClaim] = []
            if not isinstance(items, list):
                return claims
            for it in items:
                if isinstance(it, dict) and it.get("statement"):
                    eids = [str(x).strip("[] ") for x in (it.get("evidence_ids") or []) if x]
                    claims.append(CitedClaim(statement=str(it["statement"]).strip(), evidence_ids=eids or [default_eid]))
                elif isinstance(it, str) and it.strip():
                    claims.append(CitedClaim(statement=it.strip(), evidence_ids=[default_eid]))
            return claims

        findings = _parse_claims(parsed.get("findings"))
        impression = _parse_claims(parsed.get("impression"))
        if not findings:
            findings = [
                CitedClaim(statement=e.finding, evidence_ids=[e.evidence_id])
                for e in case_state.evidence_table
                if e.evidence_id != "E0"
            ] or [CitedClaim(statement="No visual findings extracted.", evidence_ids=[default_eid])]
        if not impression:
            impression = [
                CitedClaim(
                    statement=str(parsed.get("primary_diagnosis") or "See structured findings above."),
                    evidence_ids=[default_eid],
                )
            ]

        try:
            conf_f = max(0.0, min(1.0, float(parsed.get("confidence", 0.78))))
        except Exception:
            conf_f = 0.78

        raw_dx = str(parsed.get("primary_diagnosis") or "").strip()
        if not raw_dx or any(
            bad in raw_dx.lower() for bad in ("no primary diagnosis", "undetermined", "not identified", "unknown origin")
        ):
            diffs_out = [str(x) for x in parsed.get("differential_diagnoses", []) if x]
            raw_dx = diffs_out[0] if diffs_out else (impression[0].statement[:120] if impression else case_state.differentials[0].diagnosis)

        report = FinalReport(
            primary_diagnosis=raw_dx,
            differential_diagnoses=[str(x) for x in parsed.get("differential_diagnoses", []) if x],
            clinical_indication=str(parsed.get("clinical_indication") or manifest.clinical_context.chief_complaint),
            comparison=str(parsed.get("comparison") or "No prior study available for comparison."),
            findings=findings,
            impression=impression,
            cross_modal_consistency_notes=str(
                parsed.get("cross_modal_consistency_notes")
                or "Findings integrated and cross-checked across clinical history and retrieved studies."
            ),
            confidence=conf_f,
        )
        case_state.final_report = report

        trace = list(state["trace_steps"])
        trace.append(
            f"### Stage 4: Grounded Report Synthesis *({resp.latency_ms:.0f} ms)*\n"
            f"- Synthesized `{len(report.findings)}` cited finding claims and `{len(report.impression)}` impression claims."
        )

        return {
            "case_state": case_state.model_dump(),
            "trace_steps": trace,
        }

    # ------------------------------------------------------------------
    # Stage 5: Deterministic Grounding Guardrail & Track (9) Telemetry
    # ------------------------------------------------------------------
    def grounding_guardrail(self, state: AgentGraphState) -> dict[str, Any]:
        manifest = CaseManifest.model_validate(state["manifest"])
        case_state = CaseState.model_validate(state["case_state"])

        valid_ids = {e.evidence_id for e in case_state.evidence_table}
        pre_grounding = compute_citation_grounding(case_state)

        repaired_count = 0
        if case_state.final_report is not None:
            fallback_id = next((e.evidence_id for e in case_state.evidence_table if e.evidence_id != "E0"), "E0")
            for claim in list(case_state.final_report.findings) + list(case_state.final_report.impression):
                clean_ids = [eid for eid in claim.evidence_ids if eid in valid_ids]
                if len(clean_ids) != len(claim.evidence_ids) or not clean_ids:
                    repaired_count += 1
                    claim.evidence_ids = clean_ids if clean_ids else [fallback_id]
            case_state.final_report.doctor_consultation = build_doctor_consultation(
                manifest, case_state, lang=str(state.get("language") or "en")
            )

        post_grounding = compute_citation_grounding(case_state)
        retrieval_m = compute_retrieval_metrics(manifest, case_state)
        eff_m = compute_efficiency_metrics(case_state)

        metrics = {
            **eff_m,
            **retrieval_m,
            "pre_guardrail_grounding_rate": pre_grounding["citation_grounding_rate"],
            "citation_grounding_rate": post_grounding["citation_grounding_rate"],
            "total_claims": post_grounding["total_claims"],
            "citations_repaired": repaired_count,
            "studies_retrieved": len(case_state.retrieved_study_ids),
            "studies_available": len(manifest.studies),
        }

        trace = list(state["trace_steps"])
        trace.append(
            f"### Stage 5: Grounding Guardrail & Efficiency Audit\n"
            f"- **Studies Retrieved:** `{metrics['studies_retrieved']}/{metrics['studies_available']}` "
            f"| **Images Loaded:** `{metrics['images_loaded']}` | **Tool Calls:** `{metrics['tool_calls']}`\n"
            f"- **Citation Grounding:** `{metrics['pre_guardrail_grounding_rate']*100:.0f}%` → "
            f"`{metrics['citation_grounding_rate']*100:.0f}%` (`{repaired_count}` repaired)\n"
            f"- **Retrieval Precision / Recall:** `{metrics['retrieval_precision']:.2f}` / `{metrics['retrieval_recall']:.2f}`"
        )

        return {
            "case_state": case_state.model_dump(),
            "metrics": metrics,
            "trace_steps": trace,
        }
