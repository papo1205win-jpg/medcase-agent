"""Accessible Gradio Demo UI for MedCase-Agent (Track 9):
- Live 5-stage streaming agent + Instant Replay
- Interactive 3D Organ & Real CT Viewer (skin-free, continuous skeleton)
- 2D CXR Grad-CAM attention heatmaps (TorchXRayVision)
- Interactive 2D CT Slice Scrubber + HU Window Switcher + Jump-to-Localized-Slice
- 1-Click Printable Clinical Report (HTML / Print-to-PDF) & FHIR-style JSON Export
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
import plotly.graph_objects as go
from PIL import Image

from agent.graph import format_report_markdown, save_trace_json, stream_case_diagnosis
from agent.state import CaseManifest, ClinicalContext, StudyItem
from tools.ct_processor import WindowPreset, build_ct_montage, load_nifti_volume, render_ct_slice_with_hud
from tools.report_exporter import export_clinical_reports
from tools.viewer_3d import build_case_3d_figure

CASES_DIR = ROOT / "data" / "cases"
TRACES_DIR = ROOT / "demo" / "precomputed_traces"
OUTPUTS_DIR = ROOT / "outputs"
EXPORTS_DIR = ROOT / "outputs" / "exported_reports"
TRACES_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

STAGE_LABELS = {
    "triage_planner": "Stage 1/5: Triage & Differential Planning complete (0 images loaded)",
    "execute_tools": "Stage 2/5: On-Demand Retrieval, Specialist Analysis & Evidence Extraction complete",
    "cross_modal_verifier": "Stage 3/5: Cross-Modal Consistency Critic complete",
    "synthesize_report": "Stage 4/5: Evidence-Cited Report Synthesis complete",
    "grounding_guardrail": "Stage 5/5: Grounding Guardrail & Audit complete",
}


def list_available_cases() -> list[str]:
    if not CASES_DIR.exists():
        return []
    names = sorted(p.name for p in CASES_DIR.iterdir() if (p / "case.json").exists())
    real_cases = [n for n in names if not n.startswith("sample_")]
    sample_cases = [n for n in names if n.startswith("sample_")]
    return real_cases + sample_cases


def _find_nifti_in_case(case_dir: Path, manifest: CaseManifest) -> Path | None:
    for s in manifest.studies:
        p = case_dir / s.file_path
        if p.exists() and p.name.lower().endswith((".nii", ".nii.gz")):
            return p
    return None


def _extract_biomedclip_slices(state: dict[str, Any] | None) -> list[int]:
    if not state:
        return []
    slices: list[int] = []
    for so in state.get("specialist_outputs") or []:
        if so.get("tool") == "BiomedCLIP":
            for r in so.get("results") or []:
                if "slice_index" in r:
                    slices.append(int(r["slice_index"]))
    return slices


def _load_study_preview_images(case_dir: Path, manifest: CaseManifest) -> list[tuple[Image.Image, str]]:
    gallery: list[tuple[Image.Image, str]] = []
    for s in manifest.studies:
        fpath = case_dir / s.file_path
        if fpath.name.endswith((".nii", ".nii.gz")):
            preview_png = case_dir / "ct_lung_montage_preview.png"
            if preview_png.exists():
                img = Image.open(preview_png).convert("RGB")
                gallery.append((img, f"[Preview] {s.study_id} | 3D CT Lung Montage ({s.num_slices or '?'} slices)"))
            elif fpath.exists():
                img, _ = build_ct_montage(fpath, window="lung", grid_size=3)
                gallery.append((img, f"[Preview] {s.study_id} | 3D CT Lung Montage ({s.num_slices or '?'} slices)"))
        elif fpath.exists():
            try:
                img = Image.open(fpath).convert("RGB")
                gallery.append((img, f"[Preview] {s.study_id} | {s.modality} ({s.view_or_phase})"))
            except Exception:
                continue
    return gallery


def _format_retrieval_status(manifest: CaseManifest, retrieved_ids: list[str] | None = None) -> str:
    if retrieved_ids is None:
        rows = [
            f"| `{s.study_id}` | {s.modality} | {s.view_or_phase} | Pending |"
            for s in manifest.studies
        ]
    else:
        rset = set(retrieved_ids)
        rows = [
            f"| `{s.study_id}` | {s.modality} | {s.view_or_phase} | **RETRIEVED** |"
            if s.study_id in rset
            else f"| `{s.study_id}` | {s.modality} | {s.view_or_phase} | Skipped (saved call) |"
            for s in manifest.studies
        ]
    header = "| Study ID | Modality | View / Phase | Agent Retrieval Status |\n| :--- | :--- | :--- | :--- |\n"
    return header + "\n".join(rows)


def _load_benchmark_markdown() -> str:
    parts: list[str] = []
    s1 = OUTPUTS_DIR / "ablation_summary.md"
    s2 = OUTPUTS_DIR / "ablation_by_modality.md"
    if s1.exists():
        parts.append(s1.read_text(encoding="utf-8"))
    if s2.exists():
        parts.append(s2.read_text(encoding="utf-8"))
    if not parts:
        return "Run `python eval\\run_benchmark.py` to generate the 6-metric Track (9) ablation tables."
    return "\n\n---\n\n".join(parts)


def _safe_case_dir(case_name: str) -> Path | None:
    """Resolve case_name strictly inside CASES_DIR to prevent path traversal."""
    if not case_name or any(sep in case_name for sep in ("/", "\\", "..")):
        return None
    base = CASES_DIR.resolve()
    target = (base / case_name).resolve()
    return target if target.is_relative_to(base) else None


def _safe_nifti_path(nifti_path_str: str) -> Path | None:
    """Allow interactive CT slice scrubbing only on NIfTI volumes inside CASES_DIR."""
    if not nifti_path_str:
        return None
    base = CASES_DIR.resolve()
    try:
        target = Path(nifti_path_str).resolve()
    except Exception:
        return None
    if target.is_relative_to(base) and target.exists() and target.name.lower().endswith((".nii", ".nii.gz")):
        return target
    return None


def _load_visuals_from_state(state: dict[str, Any]) -> list[tuple[Image.Image, str]]:
    visuals_out: list[tuple[Image.Image, str]] = []
    case_id = (state.get("manifest") or {}).get("case_id", "")
    for item in state.get("retrieved_visuals", []):
        raw_p = str(item.get("path", ""))
        p = Path(raw_p)
        if not p.is_absolute():
            p = ROOT / raw_p
        if not p.exists() and case_id:
            fname = Path(raw_p.replace("\\", "/")).name
            p = TRACES_DIR / f"{case_id}_artifacts" / fname
        if p.exists():
            try:
                visuals_out.append((Image.open(p).convert("RGB"), item.get("caption", p.name)))
            except Exception:
                continue
    return visuals_out


# ---------------------------------------------------------------------------
# Interactive 2D CT Slice Scrubber Handlers
# ---------------------------------------------------------------------------
def update_ct_slice_view(nifti_path_str: str, slice_idx: int, window: WindowPreset):
    safe_p = _safe_nifti_path(nifti_path_str)
    if safe_p is None:
        return None
    img, _, _ = render_ct_slice_with_hud(safe_p, slice_idx=int(slice_idx), window=window)
    return img


def jump_to_agent_slice(nifti_path_str: str, agent_slices: list[int], rank_zero_based: int, window: WindowPreset):
    safe_p = _safe_nifti_path(nifti_path_str)
    if safe_p is None or not agent_slices:
        return gr.update(), None
    idx = min(rank_zero_based, len(agent_slices) - 1)
    target_z = int(agent_slices[idx])
    img, clamped, _ = render_ct_slice_with_hud(safe_p, slice_idx=target_z, window=window)
    return gr.update(value=clamped), img


# ---------------------------------------------------------------------------
# Benchmark Case Loading & Streaming Execution
# ---------------------------------------------------------------------------
def load_case_view(case_name: str):
    case_dir = _safe_case_dir(case_name)
    manifest_path = (case_dir / "case.json") if case_dir is not None else None
    if case_dir is None or manifest_path is None or not manifest_path.exists():
        return (
            "No case manifest found.",
            "",
            [],
            None,
            "",
            "",
            "[]",
            gr.update(visible=False),
            "",
            [],
            gr.update(minimum=0, maximum=100, value=50),
            None,
            gr.update(visible=False, value=None),
            gr.update(visible=False, value=None),
        )

    manifest = CaseManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    ctx = manifest.clinical_context
    has_trace = (TRACES_DIR / f"{case_name}.json").exists()
    replay_note = "Saved real trace available for Instant Replay." if has_trace else "Run Live once to save Instant Replay trace."

    summary = (
        f"### Case `{manifest.case_id}` — *{manifest.dataset_source}*\n"
        f"- **Patient:** {ctx.age or 'N/A'} / {ctx.sex or 'N/A'}\n"
        f"- **Chief Complaint:** {ctx.chief_complaint}\n"
        f"- **Clinical History:** {ctx.history}\n"
        f"- **Replay Status:** {replay_note}\n"
    )
    if ctx.labs_and_vitals:
        summary += f"- **Labs/Vitals:** `{json.dumps(ctx.labs_and_vitals, ensure_ascii=False)}`\n"

    status_md = _format_retrieval_status(manifest, retrieved_ids=None)
    gallery = _load_study_preview_images(case_dir, manifest)
    fig_3d = build_case_3d_figure(case_dir, manifest, final_state=None)

    nifti_path = _find_nifti_in_case(case_dir, manifest)
    if nifti_path is not None:
        vol = load_nifti_volume(nifti_path)
        depth = int(vol.shape[2])
        mid_z = depth // 2
        ct_img, _, _ = render_ct_slice_with_hud(nifti_path, slice_idx=mid_z, window="lung")
        ct_group_upd = gr.update(visible=True)
        nifti_str = str(nifti_path)
        slider_upd = gr.update(minimum=0, maximum=depth - 1, value=mid_z, label=f"Axial CT Slice (0 – {depth - 1})")
    else:
        ct_img = None
        ct_group_upd = gr.update(visible=False)
        nifti_str = ""
        slider_upd = gr.update(minimum=0, maximum=100, value=50)

    return (
        summary,
        status_md,
        gallery,
        fig_3d,
        "*Click **Run 5-Stage Diagnostic Agent** to stream reasoning live, generate Grad-CAM/3D highlights, and export clinical reports.*",
        "",
        "[]",
        ct_group_upd,
        nifti_str,
        [],
        slider_upd,
        ct_img,
        gr.update(visible=False, value=None),
        gr.update(visible=False, value=None),
    )


def _format_outputs_for_state(
    case_dir: Path,
    state: dict[str, Any],
    status_banner: str = "",
    rebuild_3d: bool = True,
    export_files: bool = False,
):
    manifest = CaseManifest.model_validate(state["manifest"])
    retrieved_ids = state["case_state"].get("retrieved_study_ids", [])
    status_md = _format_retrieval_status(manifest, retrieved_ids=retrieved_ids)
    visuals_out = _load_visuals_from_state(state)

    fig_3d = build_case_3d_figure(case_dir, manifest, final_state=state) if rebuild_3d else gr.update()

    steps = list(state.get("trace_steps", []))
    if status_banner:
        steps = [f"**Live Status:** {status_banner}"] + steps
    trace_md = "\n\n---\n\n".join(steps) or "Starting 5-stage diagnostic pipeline..."

    has_report = state.get("case_state", {}).get("final_report") is not None
    report_md = format_report_markdown(state) if has_report else "*Synthesizing evidence-grounded report after cross-modal verification...*"
    spec_json = json.dumps(state.get("specialist_outputs", []), indent=2, ensure_ascii=False)

    # Update CT slice scrubber if this is a 3D CT and BiomedCLIP found localized slices
    agent_slices = _extract_biomedclip_slices(state)
    nifti_path = _find_nifti_in_case(case_dir, manifest)
    if nifti_path is not None and agent_slices:
        top_z = agent_slices[0]
        ct_img, clamped, _ = render_ct_slice_with_hud(nifti_path, slice_idx=top_z, window="lung")
        slider_upd = gr.update(value=clamped)
        ct_img_upd = ct_img
    else:
        slider_upd = gr.update()
        ct_img_upd = gr.update()

    if export_files and has_report:
        html_path, json_path = export_clinical_reports(state, EXPORTS_DIR)
        dl_html_upd = gr.update(value=html_path, visible=True)
        dl_json_upd = gr.update(value=json_path, visible=True)
    else:
        dl_html_upd = gr.update(visible=False)
        dl_json_upd = gr.update(visible=False)

    return (
        status_md,
        visuals_out,
        fig_3d,
        trace_md,
        report_md,
        spec_json,
        agent_slices,
        slider_upd,
        ct_img_upd,
        dl_html_upd,
        dl_json_upd,
    )


def run_benchmark_case_stream(case_name: str, mode: str):
    """Stream each LangGraph stage live into the UI (or play back saved real trace instantaneously)."""
    case_dir = _safe_case_dir(case_name)
    if case_dir is None:
        yield ("Invalid case name.", [], gr.update(), "", "", "[]", [], gr.update(), gr.update(), gr.update(visible=False), gr.update(visible=False))
        return
    trace_path = TRACES_DIR / f"{case_dir.name}.json"

    if mode == "Instant Replay (Saved Real Trace)":
        if not trace_path.exists():
            yield (
                "",
                [],
                gr.update(),
                f"No saved trace yet for `{case_name}`. Switch to **Live 5-Stage Agent** and click Run once—it will auto-save the replay trace!",
                "",
                "[]",
                [],
                gr.update(),
                gr.update(),
                gr.update(visible=False),
                gr.update(visible=False),
            )
            return
        final_state = json.loads(trace_path.read_text(encoding="utf-8"))
        yield _format_outputs_for_state(
            case_dir,
            final_state,
            status_banner="Instant Replay loaded (verified real trace)",
            rebuild_3d=True,
            export_files=True,
        )
        return

    try:
        artifacts_dir = TRACES_DIR / f"{case_name}_artifacts"
        latest_state: dict[str, Any] | None = None
        for node_name, state in stream_case_diagnosis(case_dir=case_dir, artifacts_dir=artifacts_dir):
            latest_state = state
            is_final = node_name == "grounding_guardrail"
            banner = STAGE_LABELS.get(node_name, f"Completed `{node_name}`")
            if not is_final:
                banner += " — running next stage..."
            yield _format_outputs_for_state(
                case_dir,
                state,
                status_banner=banner,
                rebuild_3d=is_final,
                export_files=is_final,
            )
        if latest_state is not None:
            save_trace_json(latest_state, trace_path)
    except Exception as exc:
        yield (
            "",
            [],
            gr.update(),
            f"**Error running live agent:** `{type(exc).__name__}: {exc}`",
            "",
            "[]",
            [],
            gr.update(),
            gr.update(),
            gr.update(visible=False),
            gr.update(visible=False),
        )


# ---------------------------------------------------------------------------
# Custom Upload Tab (with Live Streaming, 3D Viewer & Report Export)
# ---------------------------------------------------------------------------
def _guess_modality(filename: str, hint: str) -> tuple[str, str]:
    low = filename.lower()
    if hint != "Auto-detect":
        return hint, Path(filename).stem
    if low.endswith((".nii", ".nii.gz")) or "ct" in low:
        return "CT", "axial_3d_volume" if low.endswith((".nii", ".nii.gz")) else "axial_ct"
    if "lat" in low:
        return "CXR", "lateral"
    if "cxr" in low or "xray" in low or "front" in low or "pa" in low or "ap" in low:
        return "CXR", "frontal"
    if "path" in low or "he" in low or "stain" in low or "hist" in low or "slide" in low:
        return "Pathology", "histopathology"
    if "mri" in low or "t1" in low or "t2" in low or "flair" in low:
        return "MRI", "mri_view"
    return "CXR", "frontal"


def run_custom_upload_stream(
    age: str,
    sex: str,
    chief_complaint: str,
    history: str,
    modality_hint: str,
    uploaded_files: list[str] | None,
):
    if not uploaded_files:
        yield (
            "Please upload at least one image (`.png`, `.jpg`) or 3D CT volume (`.nii.gz`).",
            [],
            None,
            "",
            "",
            "[]",
            gr.update(visible=False),
            gr.update(visible=False),
        )
        return

    tmp_case = Path(tempfile.mkdtemp(prefix="medcase_upload_"))
    studies: list[StudyItem] = []

    for idx, fpath_str in enumerate(uploaded_files[:10], start=1):
        src = Path(fpath_str)
        safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", src.name) or f"upload_{idx}.png"
        dest = tmp_case / f"{idx:02d}_{safe_name}"
        shutil.copy2(src, dest)
        mod, view = _guess_modality(src.name, modality_hint)
        num_slices: int | None = None
        if dest.name.lower().endswith((".nii", ".nii.gz")):
            try:
                num_slices = int(load_nifti_volume(dest).shape[2])
            except Exception:
                num_slices = None
        studies.append(
            StudyItem(
                study_id=f"{mod.upper()}_{idx:02d}",
                modality=mod,  # type: ignore[arg-type]
                view_or_phase=view,
                exam_date="2026-12-15",
                file_path=dest.name,
                num_slices=num_slices,
                description=f"User uploaded {mod} ({view})",
            )
        )

    age_int: int | None = int(age) if age.strip().isdigit() else None
    manifest = CaseManifest(
        case_id="custom_upload",
        dataset_source="User Uploaded Case",
        clinical_context=ClinicalContext(
            age=age_int,
            sex=sex.strip() or None,
            chief_complaint=chief_complaint.strip() or "Diagnostic evaluation of uploaded medical images",
            history=history.strip() or chief_complaint.strip() or "No additional clinical history provided.",
        ),
        studies=studies,
    )
    (tmp_case / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    try:
        for node_name, state in stream_case_diagnosis(case_dir=tmp_case, artifacts_dir=tmp_case / "artifacts"):
            is_final = node_name == "grounding_guardrail"
            banner = STAGE_LABELS.get(node_name, f"Completed `{node_name}`")
            if not is_final:
                banner += " — running next stage..."
            out = _format_outputs_for_state(
                tmp_case, state, status_banner=banner, rebuild_3d=is_final, export_files=is_final
            )
            # Map relevant outputs for custom upload tab
            yield out[0], out[1], out[2], out[3], out[4], out[5], out[9], out[10]
    except Exception as exc:
        yield (
            "",
            [],
            None,
            f"**Error running uploaded case:** `{type(exc).__name__}: {exc}`",
            "",
            "[]",
            gr.update(visible=False),
            gr.update(visible=False),
        )


def build_demo() -> gr.Blocks:
    cases = list_available_cases()
    default_case = "ct3d_002" if "ct3d_002" in cases else (cases[0] if cases else "")

    with gr.Blocks(title="MedCase-Agent — Track 9 Interactive 3D Demo") as demo:
        gr.Markdown(
            "# MedCase-Agent: Case-Level Multi-Modal & Multi-View Diagnostic Agent\n"
            "> **Disclaimer:** Research & competition prototype only — not a certified medical device and not for clinical diagnosis."
        )

        # Hidden states for CT slice scrubber
        active_nifti_state = gr.State(value="")
        agent_ct_slices_state = gr.State(value=[])

        with gr.Tabs():
            with gr.Tab("Benchmark Cases & Interactive 3D Organ Viewer"):
                with gr.Row():
                    case_dd = gr.Dropdown(choices=cases, value=default_case, label="Select Benchmark Case")
                    mode_radio = gr.Radio(
                        choices=[
                            "Live 5-Stage Agent (Local Ollama)",
                            "Instant Replay (Saved Real Trace)",
                        ],
                        value="Live 5-Stage Agent (Local Ollama)",
                        label="Execution Mode",
                    )
                    run_btn = gr.Button("Run 5-Stage Diagnostic Agent", variant="primary")

                with gr.Row():
                    with gr.Column(scale=5):
                        viewer_3d = gr.Plot(
                            label="Interactive 3D Organ & Problem Map (Drag to Rotate, Scroll to Zoom, Click Legend to Toggle Layers)"
                        )
                        # Interactive 2D CT Slice Scrubber + HU Window Switcher (auto-visible on 3D CT cases!)
                        with gr.Group(visible=False) as ct_scrubber_group:
                            gr.Markdown("### Interactive 2D CT Slice Scrubber & HU Windowing")
                            with gr.Row():
                                ct_window_radio = gr.Radio(
                                    choices=["lung", "mediastinum", "soft_tissue", "bone"],
                                    value="lung",
                                    label="Radiology HU Window",
                                    scale=2,
                                )
                                jump_s1_btn = gr.Button("Jump to Agent Slice #1", size="sm", scale=1)
                                jump_s2_btn = gr.Button("Slice #2", size="sm", scale=1)
                            ct_slice_slider = gr.Slider(
                                minimum=0, maximum=400, step=1, value=200, label="Axial CT Slice Index"
                            )
                            ct_slice_img = gr.Image(
                                label="Live 2D Axial CT Slice (HUD)", type="pil", height=360
                            )

                    with gr.Column(scale=4):
                        clinical_md = gr.Markdown(label="Clinical History")
                        retrieval_status_md = gr.Markdown(label="Retrieved vs. Skipped Studies")
                        study_gallery = gr.Gallery(
                            label="Retrieved Visual Evidence & CXR Grad-CAM Saliency Heatmaps",
                            columns=2,
                            height=340,
                            object_fit="contain",
                        )

                with gr.Row():
                    with gr.Column(scale=1):
                        trace_md = gr.Markdown(label="5-Stage Agent Reasoning & Tool Trace (Live Streaming)")
                        specialist_code = gr.Code(
                            label="Specialist Vision Outputs (TorchXRayVision / BiomedCLIP)",
                            language="json",
                        )
                    with gr.Column(scale=1):
                        report_md = gr.Markdown(label="Evidence-Grounded Report & Scorecard")
                        with gr.Row():
                            dl_html_btn = gr.DownloadButton(
                                "Download Printable Clinical Report (HTML / Save as PDF)",
                                visible=False,
                            )
                            dl_json_btn = gr.DownloadButton(
                                "Download FHIR-Style JSON Bundle",
                                visible=False,
                            )

                load_outputs = [
                    clinical_md,
                    retrieval_status_md,
                    study_gallery,
                    viewer_3d,
                    trace_md,
                    report_md,
                    specialist_code,
                    ct_scrubber_group,
                    active_nifti_state,
                    agent_ct_slices_state,
                    ct_slice_slider,
                    ct_slice_img,
                    dl_html_btn,
                    dl_json_btn,
                ]
                run_outputs = [
                    retrieval_status_md,
                    study_gallery,
                    viewer_3d,
                    trace_md,
                    report_md,
                    specialist_code,
                    agent_ct_slices_state,
                    ct_slice_slider,
                    ct_slice_img,
                    dl_html_btn,
                    dl_json_btn,
                ]

                case_dd.change(fn=load_case_view, inputs=case_dd, outputs=load_outputs)
                run_btn.click(fn=run_benchmark_case_stream, inputs=[case_dd, mode_radio], outputs=run_outputs)
                demo.load(fn=load_case_view, inputs=case_dd, outputs=load_outputs)

                # Interactive CT slice scrubbing & HU window switching
                ct_slice_slider.change(
                    fn=update_ct_slice_view,
                    inputs=[active_nifti_state, ct_slice_slider, ct_window_radio],
                    outputs=ct_slice_img,
                )
                ct_window_radio.change(
                    fn=update_ct_slice_view,
                    inputs=[active_nifti_state, ct_slice_slider, ct_window_radio],
                    outputs=ct_slice_img,
                )
                jump_s1_btn.click(
                    fn=lambda p, sl, w: jump_to_agent_slice(p, sl, 0, w),
                    inputs=[active_nifti_state, agent_ct_slices_state, ct_window_radio],
                    outputs=[ct_slice_slider, ct_slice_img],
                )
                jump_s2_btn.click(
                    fn=lambda p, sl, w: jump_to_agent_slice(p, sl, 1, w),
                    inputs=[active_nifti_state, agent_ct_slices_state, ct_window_radio],
                    outputs=[ct_slice_slider, ct_slice_img],
                )

            with gr.Tab("Upload Custom Case (Drag & Drop + 3D View)"):
                gr.Markdown("Upload your own de-identified `.png`/`.jpg` scans or `.nii.gz` 3D CT volumes to stream the 5-stage agent live, generate CXR Grad-CAM & 3D organ views, and export clinical reports.")
                with gr.Row():
                    with gr.Column(scale=1):
                        up_age = gr.Textbox(label="Age (optional)", placeholder="e.g. 64")
                        up_sex = gr.Textbox(label="Sex (optional)", placeholder="M / F")
                        up_cc = gr.Textbox(label="Chief Complaint", placeholder="e.g. Persistent cough and shortness of breath")
                        up_hist = gr.Textbox(label="Clinical History & Symptoms", lines=3, placeholder="Relevant medical history, labs, or prior findings...")
                        up_mod = gr.Dropdown(
                            choices=["Auto-detect", "CXR", "CT", "MRI", "Pathology"],
                            value="Auto-detect",
                            label="Modality Hint (or Auto-detect from filenames)",
                        )
                        up_files = gr.File(
                            label="Upload Medical Images / 3D NIfTI CT",
                            file_count="multiple",
                            file_types=[".png", ".jpg", ".jpeg", ".nii", ".gz"],
                        )
                        up_btn = gr.Button("Run Live 5-Stage Agent on Uploaded Case", variant="primary")
                    with gr.Column(scale=2):
                        up_3d = gr.Plot(label="Interactive 3D Organ / CT Problem Map")
                        up_status = gr.Markdown(label="Retrieved vs. Skipped Studies")
                        up_gallery = gr.Gallery(
                            label="Retrieved Visual Evidence & Grad-CAM Heatmaps",
                            columns=2,
                            height=280,
                            object_fit="contain",
                        )

                with gr.Row():
                    with gr.Column(scale=1):
                        up_trace = gr.Markdown(label="5-Stage Agent Trace (Live Streaming)")
                        up_spec = gr.Code(label="Specialist Outputs", language="json")
                    with gr.Column(scale=1):
                        up_report = gr.Markdown(label="Evidence-Grounded Report")
                        with gr.Row():
                            up_dl_html = gr.DownloadButton("Download Printable Report (HTML)", visible=False)
                            up_dl_json = gr.DownloadButton("Download FHIR JSON Bundle", visible=False)

                up_btn.click(
                    fn=run_custom_upload_stream,
                    inputs=[up_age, up_sex, up_cc, up_hist, up_mod, up_files],
                    outputs=[up_status, up_gallery, up_3d, up_trace, up_report, up_spec, up_dl_html, up_dl_json],
                )

            with gr.Tab("Track (9) 6-Metric Benchmark Results"):
                gr.Markdown(_load_benchmark_markdown())

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(server_name="127.0.0.1", server_port=7860)
