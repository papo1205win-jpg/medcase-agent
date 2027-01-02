"""Build and deploy a 100% FREE Interactive Static Hugging Face Space for all 27 Track (9) cases.

Exports:
  - Interactive 3D Plotly WebGL anatomy (BodyParts3D / Real CT) for all 27 cases
  - Interactive Cross-Modal Evidence Reasoning Graph
  - Retrieved Visual Evidence Gallery (Grad-CAM, 3-plane CT MPR, MRI, Pathology)
  - Longitudinal Prior vs. Current Progression Diff (for temporal/longitudinal cases)
  - Organized Clinical Report (Blind Mode toggle), 5-Stage Collapsible Trace, Specialist JSON, HK PDPO Privacy Audit
  - 1-Click Evidence-Grounded Clinical Q&A + 27-Case Track (9) 6-Metric Benchmark Table

Usage:
    python scripts/deploy_hf_static_space.py --repo-id Mipopapo/track9-medical-diagnostic-agent
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.graph import _deterministic_followup_fallback, format_report_markdown
from agent.state import CaseManifest, CaseState
from demo.app import (
    CASES_DIR,
    OUTPUTS_DIR,
    TRACES_DIR,
    _format_advisory_markdown,
    _format_clinical_summary,
    _format_retrieval_status,
    _format_trace_markdown,
    _load_benchmark_markdown,
    list_available_cases,
)
from tools.evidence_graph import build_evidence_graph_figure
from tools.longitudinal_view import build_longitudinal_comparison
from tools.security_guard import build_security_audit_payload, format_security_audit_markdown
from tools.viewer_3d import build_case_3d_figure

STATIC_README = """---
title: Track 9 Multi-Modal Medical Diagnostic Agent
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
short_description: Interactive 3D & multi-modal medical diagnostic agent
---

# Track (9) Multi-Modal & Multi-View Medical Diagnostic Agent — Interactive Demo

This is the **100% free hosted interactive demonstration** for **Healthcare & Wellness Track (9): Case-level Diagnosis of Multi-modal and Multi-view Medical Imaging**.

- **30 Real Open-Access Clinical Cases** (IU-XRay, FracAtlas Bone Fracture, LIDC-IDRI 3D CT, MultiCaRe Multi-Phase CT & Imaging+Pathology, Knee Osteoporosis X-Ray, Longitudinal/Temporal Follow-up)
- **Interactive 3D Organ & Real CT Viewer** (360° WebGL rotation, BodyParts3D MRI-segmented anatomy & LIDC-IDRI CT meshes)
- **5-Stage Hypothesis-Driven Reasoning Trace**, **Cross-Modal Evidence Graph**, **Longitudinal Diff**, **HK PDPO Privacy Audit**, and **30-Case 6-Metric Benchmark**
- Full on-premise source code (local Ollama `qwen2.5vl:7b` + live DICOM `.dcm` upload): https://github.com/papo1205win-jpg/medcase-agent/tree/pro
"""


def _save_web_img(src_path: Path | Image.Image, dest_path: Path, max_side: int = 960) -> str:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(src_path, Image.Image):
        img = src_path.convert("RGB")
    else:
        img = Image.open(src_path).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    img.save(dest_path, format="JPEG", quality=86, optimize=True)
    return dest_path.name


def _scenario_label(cid: str) -> str:
    if cid.startswith("ct3d_"):
        return "3D Chest CT (LIDC-IDRI)"
    if cid.startswith("iuxray_"):
        return "Multi-View Chest X-Ray (IU-XRay)"
    if cid.startswith("knee_"):
        return "Knee Osteoporosis X-Ray (DenseNet-121)"
    if cid.startswith("fracture_"):
        return "Bone Fracture Multi-View X-Ray (FracAtlas)"
    if cid.startswith("multiphase_"):
        return "Multi-Phase Contrast CT"
    if cid.startswith("multicare_"):
        return "Imaging + Histopathology (MultiCaRe)"
    return "Longitudinal / Temporal Progression"


def _round_floats(obj: Any, ndigits: int = 3) -> Any:
    """Compact Plotly JSON size (~50% smaller) without losing visual precision."""
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, list):
        return [_round_floats(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {k: _round_floats(v, ndigits) for k, v in obj.items()}
    return obj


def build_static_site(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "case_data"
    img_root = out_dir / "images"
    data_dir.mkdir(exist_ok=True)
    img_root.mkdir(exist_ok=True)

    cases = list_available_cases()
    index_entries: list[dict[str, str]] = []

    for i, cid in enumerate(cases, start=1):
        case_dir = CASES_DIR / cid
        trace_path = TRACES_DIR / f"{cid}.json"
        manifest = CaseManifest.model_validate_json((case_dir / "case.json").read_text(encoding="utf-8"))
        state = json.loads(trace_path.read_text(encoding="utf-8"))
        cs = CaseState.model_validate(state["case_state"])

        # 3D Plotly + Evidence Graph JSON
        fig_3d = build_case_3d_figure(case_dir, manifest, final_state=state, theme="dark")
        ev_graph = build_evidence_graph_figure(state, theme="dark")

        # Export visual evidence gallery images
        case_img_dir = img_root / cid
        visuals: list[dict[str, str]] = []
        for v_idx, item in enumerate(state.get("retrieved_visuals") or [], start=1):
            raw_p = str(item.get("path", ""))
            p = Path(raw_p)
            if not p.is_absolute():
                p = ROOT / raw_p
            if not p.exists():
                p = TRACES_DIR / f"{cid}_artifacts" / Path(raw_p.replace("\\", "/")).name
            if p.exists():
                fname = _save_web_img(p, case_img_dir / f"vis_{v_idx:02d}.jpg")
                visuals.append({"src": f"images/{cid}/{fname}", "caption": item.get("caption", p.name)})

        # Longitudinal diff image (if applicable) — export both EN and ZH captions
        longit_img, longit_md_en = build_longitudinal_comparison(case_dir, manifest, lang="en")
        _, longit_md_zh = build_longitudinal_comparison(case_dir, manifest, lang="zh")
        longit_src = ""
        if longit_img is not None:
            l_name = _save_web_img(longit_img, case_img_dir / "longitudinal_diff.jpg", max_side=1100)
            longit_src = f"images/{cid}/{l_name}"

        cite_pct = float((state.get("metrics") or {}).get("citation_grounding_rate", 1.0)) * 100.0
        sec_payload = build_security_audit_payload(cid, citation_validity_pct=cite_pct)
        sec_md_en = format_security_audit_markdown(sec_payload, lang="en")
        sec_md_zh = format_security_audit_markdown(sec_payload, lang="zh")

        # Precompute 4 grounded Q&A responses in both English and Traditional Chinese
        qa_presets_en = [
            {
                "label": "Why did the agent skip unretrieved views?",
                "answer": _deterministic_followup_fallback(manifest, cs, "Why did you skip unretrieved views?", zh=False),
            },
            {
                "label": "Summarize strongest evidence [E#]",
                "answer": _deterministic_followup_fallback(manifest, cs, "Summarize strongest evidence", zh=False),
            },
            {
                "label": "Recommended clinical follow-up?",
                "answer": _deterministic_followup_fallback(manifest, cs, "What follow-up test is recommended?", zh=False),
            },
            {
                "label": "Plain-language patient summary",
                "answer": _deterministic_followup_fallback(manifest, cs, "Explain in plain language for the patient", zh=False),
            },
        ]
        qa_presets_zh = [
            {
                "label": "為什麼 Agent 跳過了未調閱的歷史影像？",
                "answer": _deterministic_followup_fallback(manifest, cs, "為什麼跳過未調閱影像", zh=True),
            },
            {
                "label": "請附 [E#] 總結支持診斷的最強證據",
                "answer": _deterministic_followup_fallback(manifest, cs, "總結最強證據", zh=True),
            },
            {
                "label": "建議安排什麼後續追蹤檢查？",
                "answer": _deterministic_followup_fallback(manifest, cs, "建議後續追蹤檢查", zh=True),
            },
            {
                "label": "用淺白語言向病人解釋診斷結果",
                "answer": _deterministic_followup_fallback(manifest, cs, "用淺白語言向病人解釋", zh=True),
            },
        ]

        trace_steps = list(state.get("trace_steps") or [])
        payload = {
            "case_id": cid,
            "scenario": _scenario_label(cid),
            "en": {
                "clinical_md": _format_clinical_summary(manifest, has_trace=True, lang="en"),
                "retrieval_md": _format_retrieval_status(manifest, retrieved_ids=cs.retrieved_study_ids, lang="en"),
                "report_blind_md": format_report_markdown(state, blind_mode=True, lang="en"),
                "report_revealed_md": format_report_markdown(state, blind_mode=False, lang="en"),
                "advisory_md": _format_advisory_markdown(state, lang="en"),
                "trace_md": _format_trace_markdown(trace_steps, status_banner="Verified Real 5-Stage Trace", lang="en"),
                "security_md": sec_md_en,
                "longitudinal_md": longit_md_en,
                "qa_presets": qa_presets_en,
            },
            "zh": {
                "clinical_md": _format_clinical_summary(manifest, has_trace=True, lang="zh"),
                "retrieval_md": _format_retrieval_status(manifest, retrieved_ids=cs.retrieved_study_ids, lang="zh"),
                "report_blind_md": format_report_markdown(state, blind_mode=True, lang="zh"),
                "report_revealed_md": format_report_markdown(state, blind_mode=False, lang="zh"),
                "advisory_md": _format_advisory_markdown(state, lang="zh"),
                "trace_md": _format_trace_markdown(trace_steps, status_banner="已完成已驗證真實 5 階段軌跡回放", lang="zh"),
                "security_md": sec_md_zh,
                "longitudinal_md": longit_md_zh,
                "qa_presets": qa_presets_zh,
            },
            "specialist_json": json.dumps(state.get("specialist_outputs") or [], indent=2, ensure_ascii=False),
            "visuals": visuals,
            "longitudinal_src": longit_src,
            "fig_3d": _round_floats(json.loads(fig_3d.to_json())),
            "ev_graph": _round_floats(json.loads(ev_graph.to_json())),
        }
        (data_dir / f"{cid}.json").write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        dx = cs.final_report.primary_diagnosis if cs.final_report else ""
        index_entries.append({"case_id": cid, "scenario": _scenario_label(cid), "dx": dx[:65]})
        print(f"  [{i:2d}/{len(cases)}] Exported {cid:<18} ({len(visuals)} visuals)", flush=True)

    # Export 3D anatomy templates for Tab 2 (Upload Custom Case live dynamic 3D rendering)
    tmpl_dir = out_dir / "templates_3d"
    tmpl_dir.mkdir(exist_ok=True)
    tmpl_specs = [
        ("wrist_fractured", "fracture_002", True),
        ("wrist_intact", "fracture_003", True),
        ("leg_fractured", "fracture_001", True),
        ("leg_intact", "fracture_001", False),
        ("knee_abnormal", "knee_osteo_001", True),
        ("knee_normal", "knee_osteo_001", False),
        ("thorax_abnormal", "iuxray_002", True),
        ("thorax_normal", "iuxray_001", True),
    ]
    for tname, src_cid, use_trace in tmpl_specs:
        cdir = CASES_DIR / src_cid
        m = CaseManifest.model_validate_json((cdir / "case.json").read_text(encoding="utf-8"))
        st = json.loads((TRACES_DIR / f"{src_cid}.json").read_text(encoding="utf-8")) if use_trace else None
        fig_t = build_case_3d_figure(cdir, m, final_state=st, theme="dark")
        (tmpl_dir / f"{tname}.json").write_text(
            json.dumps(_round_floats(json.loads(fig_t.to_json())), separators=(",", ":"), ensure_ascii=False),
            encoding="utf-8",
        )
    print(f"Exported {len(tmpl_specs)} dynamic 3D templates to templates_3d/", flush=True)

    # Export 3 sample radiographs for 1-click judge demo buttons in Tab 2
    samp_dir = out_dir / "samples"
    samp_dir.mkdir(exist_ok=True)
    _save_web_img(CASES_DIR / "fracture_002" / "xray_01_wrist_frontal.png", samp_dir / "sample_wrist_fracture.jpg", max_side=768)
    k1_m = json.loads((CASES_DIR / "knee_osteo_001" / "case.json").read_text(encoding="utf-8"))
    _save_web_img(CASES_DIR / "knee_osteo_001" / k1_m["studies"][0]["file_path"], samp_dir / "sample_knee_osteo.jpg", max_side=768)
    cxr2_m = json.loads((CASES_DIR / "iuxray_002" / "case.json").read_text(encoding="utf-8"))
    _save_web_img(CASES_DIR / "iuxray_002" / cxr2_m["studies"][0]["file_path"], samp_dir / "sample_chest_xray.jpg", max_side=768)

    # Bundle verified browser ONNX specialist models (BoneFractureNet, KneeOsteoporosisNet, TorchXRayVision CXR-18)
    onnx_src = ROOT / "models" / "onnx"
    if not (onnx_src / "onnx_manifest.json").exists():
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts" / "export_browser_onnx.py")], check=True)
    onnx_dst = out_dir / "models_onnx"
    onnx_dst.mkdir(exist_ok=True)
    for f in onnx_src.glob("*"):
        if f.is_file() and f.suffix in (".onnx", ".json"):
            shutil.copy2(f, onnx_dst / f.name)
    print(f"Bundled {len(list(onnx_dst.glob('*.onnx')))} browser ONNX models into models_onnx/", flush=True)

    meta = {
        "cases": index_entries,
        "benchmark_md": _load_benchmark_markdown(),
        "default_case": "ct3d_002" if "ct3d_002" in cases else cases[0],
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (out_dir / "README.md").write_text(STATIC_README, encoding="utf-8")
    html_src = ROOT / "demo" / "static_space_index.html"
    (out_dir / "index.html").write_text(html_src.read_text(encoding="utf-8"), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & deploy free HF Static Space.")
    parser.add_argument("--repo-id", required=True, help="Target Space repo ID, e.g. Mipopapo/track9-medical-diagnostic-agent")
    parser.add_argument("--no-upload", action="store_true", help="Only build locally without uploading.")
    args = parser.parse_args()

    out_dir = Path(tempfile.mkdtemp(prefix="hf_static_space_"))
    try:
        print("Building 30-case interactive Static Space bundle (with In-Browser ONNX AI + Guide Modal)...", flush=True)
        build_static_site(out_dir)
        total_mb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024 * 1024)
        print(f"Built static site ({total_mb:.2f} MB) in {out_dir}", flush=True)

        if args.no_upload:
            return

        from huggingface_hub import HfApi

        api = HfApi()
        who = api.whoami()
        print(f"Authenticated as: {who.get('name')}", flush=True)
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="space",
            space_sdk="static",
            private=False,
            exist_ok=True,
        )
        print(f"Uploading to https://huggingface.co/spaces/{args.repo_id} ...", flush=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.repo_id,
            repo_type="space",
            commit_message="Add Live In-Browser ONNX Upload Tab (3 DenseNet-121s + HK PDPO Privacy Shield) & Bilingual Quick-Start Pop-Up Guide",
        )
        print(f"\nLIVE PUBLIC URL: https://huggingface.co/spaces/{args.repo_id}", flush=True)
    finally:
        if not args.no_upload:
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
