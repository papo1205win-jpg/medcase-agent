"""Export structured clinical reports as printable HTML (Save-as-PDF ready) and FHIR-style JSON bundles."""

from __future__ import annotations

import base64
import html
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from agent.state import CaseManifest, CaseState, build_doctor_consultation


def _esc(val: object) -> str:
    return html.escape(str(val or ""))


def _img_to_data_uri(img_path: Path, max_side: int = 440) -> str:
    img = Image.open(img_path).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def export_clinical_reports(
    final_state: dict[str, Any],
    out_dir: str | Path,
    doctor_signoff: dict[str, Any] | None = None,
    lang: str = "en",
) -> tuple[str, str]:
    """Write printable clinical HTML report and structured FHIR-style JSON bundle; return (html_path, json_path)."""
    export_root = Path(out_dir)
    export_root.mkdir(parents=True, exist_ok=True)

    manifest = CaseManifest.model_validate(final_state["manifest"])
    cs = CaseState.model_validate(final_state["case_state"])
    report = cs.final_report
    metrics = final_state.get("metrics") or {}
    specialists = final_state.get("specialist_outputs") or []
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    advisory = (
        report.doctor_consultation
        if (report and report.doctor_consultation)
        else build_doctor_consultation(manifest, cs, lang=lang)
    )

    # 1. Machine-readable FHIR-style JSON DiagnosticReport Bundle
    bundle = {
        "resourceType": "DiagnosticReport",
        "status": "final" if doctor_signoff else "preliminary",
        "disclaimer": "Research & competition prototype only — not a certified medical device and not for clinical use.",
        "generatedAt": ts,
        "caseId": manifest.case_id,
        "datasetSource": manifest.dataset_source,
        "clinicalContext": manifest.clinical_context.model_dump(),
        "report": report.model_dump() if report else None,
        "doctorConsultation": advisory.model_dump(),
        "physicianSignOff": doctor_signoff,
        "evidenceTable": [e.model_dump() for e in cs.evidence_table],
        "specialistOutputs": specialists,
        "retrievalAudit": {
            "retrievedStudyIds": cs.retrieved_study_ids,
            "availableStudyIds": [s.study_id for s in manifest.studies],
            "toolLogs": [log.model_dump() for log in cs.tool_logs],
        },
        "metrics": metrics,
    }
    json_path = export_root / f"medcase_report_{manifest.case_id}.json"
    json_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Printable Clinical HTML Report (clean print-ready layout for Ctrl+P -> Save as PDF)
    repo_root = Path(__file__).resolve().parent.parent
    traces_root = repo_root / "demo" / "precomputed_traces"
    visual_cards: list[str] = []
    for item in final_state.get("retrieved_visuals") or []:
        raw_p = str(item.get("path", ""))
        p = Path(raw_p)
        if not p.is_absolute():
            p = repo_root / raw_p
        if not p.exists():
            fname = Path(raw_p.replace("\\", "/")).name
            p = traces_root / f"{manifest.case_id}_artifacts" / fname
        if p.exists():
            try:
                uri = _img_to_data_uri(p)
                visual_cards.append(
                    f"<figure class='vis-card'><img src='{uri}' alt='evidence'/>"
                    f"<figcaption>{_esc(item.get('caption', p.name))}</figcaption></figure>"
                )
            except Exception:
                continue

    findings_li = "".join(
        f"<li>{_esc(c.statement)} <span class='cite'>{' '.join('[' + _esc(e) + ']' for e in c.evidence_ids)}</span></li>"
        for c in (report.findings if report else [])
    )
    impression_li = "".join(
        f"<li><b>{_esc(c.statement)}</b> <span class='cite'>{' '.join('[' + _esc(e) + ']' for e in c.evidence_ids)}</span></li>"
        for c in (report.impression if report else [])
    )
    evidence_rows = "".join(
        f"<tr><td><b>{_esc(e.evidence_id)}</b></td><td><code>{_esc(e.study_id)}</code></td>"
        f"<td>{_esc(e.modality)} ({_esc(e.view_or_slice)})</td><td>{_esc(e.finding)}</td></tr>"
        for e in cs.evidence_table
    )

    spec_html = ""
    if specialists:
        spec_lines = []
        for so in specialists:
            tname = so.get("tool", "Specialist")
            sid = so.get("study_id", "")
            res = so.get("results") or []
            if tname == "TorchXRayVision":
                summary = ", ".join(f"{r['pathology']}: {r['probability']:.2f}" for r in res[:6])
            elif tname == "BiomedCLIP":
                summary = ", ".join(f"Slice {r['slice_index']} (sim={r['score']:.3f})" for r in res[:3])
            elif tname == "KneeOsteoporosisNet":
                summary = ", ".join(f"{r['finding']}: {r['probability']:.2f}" for r in res[:3])
            elif tname == "BiomedCLIP-Differential":
                summary = ", ".join(f"{r['diagnosis']}: {r['probability']:.2f}" for r in res[:4])
            elif tname == "Nodule3D_HU":
                summary = "; ".join(
                    f"{r['lobe']} ~{r['diameter_mm']}mm ({r['mean_hu']} HU, Z={r['z']})" for r in res[:3]
                )
            elif tname == "TemporalDelta":
                summary = str(so.get("summary") or ", ".join(
                    f"{r['pathology']}: {r['prior']:.2f}->{r['current']:.2f} ({r['trend']})" for r in res[:4]
                ))
            else:
                summary = str(so.get("summary") or f"{len(res)} entries")
            spec_lines.append(f"<li><b>{_esc(tname)}</b> (<code>{_esc(sid)}</code>): {_esc(summary)}</li>")
        spec_html = f"<h2>Specialist Vision Model Verification</h2><ul>{''.join(spec_lines)}</ul>"

    dx_str = report.primary_diagnosis if report else "Pending"
    conf_str = f"{report.confidence * 100:.0f}%" if report else "N/A"
    diffs_str = ", ".join(report.differential_diagnoses) if (report and report.differential_diagnoses) else "None listed"
    consist_str = report.cross_modal_consistency_notes if report else ""

    adv_bg = {"urgent": "#fef2f2", "review_recommended": "#fffbeb", "info": "#f0fdf4"}[advisory.alert_level]
    adv_border = {"urgent": "#dc2626", "review_recommended": "#d97706", "info": "#16a34a"}[advisory.alert_level]
    adv_next_li = "".join(f"<li>{_esc(x)}</li>" for x in advisory.recommended_next_exams)
    adv_q_li = "".join(f"<li>{_esc(x)}</li>" for x in advisory.questions_for_doctor)
    signoff_html = ""
    if doctor_signoff:
        signoff_html = (
            "<div style='margin-top:10px;padding:10px 14px;background:#ecfeff;border-left:4px solid #0891b2;border-radius:4px;font-size:13px'>"
            f"<b>Attending Physician Sign-Off Archived:</b> {_esc(doctor_signoff.get('doctor_name', ''))} · "
            f"<b>Decision:</b> <code>{_esc(doctor_signoff.get('decision', ''))}</code> · "
            f"<b>Timestamp:</b> {_esc(doctor_signoff.get('submitted_at', ''))}<br/>"
            f"<b>Clinical Comment:</b> {_esc(doctor_signoff.get('comment', '') or 'No additional comment.')}"
            "</div>"
        )
    advisory_html = (
        f"<h2>Human-in-the-Loop Physician Consultation &amp; Sign-Off</h2>"
        f"<div style='background:{adv_bg};border-left:5px solid {adv_border};padding:12px 16px;border-radius:4px;font-size:13px'>"
        f"<b>Alert Level:</b> <code>{_esc(advisory.alert_level.upper())}</code><br/>"
        f"<b>Advisory Summary:</b> {_esc(advisory.conflict_summary)}"
        + (f"<br/><b>Recommended Next Exams:</b><ul>{adv_next_li}</ul>" if adv_next_li else "")
        + (f"<b>Questions for Attending Physician:</b><ul>{adv_q_li}</ul>" if adv_q_li else "")
        + "</div>"
        + signoff_html
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MedCase-Agent Pro Clinical Report — {_esc(manifest.case_id)}</title>
<style>
  body {{ font-family: "Segoe UI", Arial, sans-serif; color: #0f172a; max-width: 920px; margin: 24px auto; padding: 0 20px; line-height: 1.5; }}
  .banner {{ border-bottom: 3px solid #0284c7; padding-bottom: 12px; margin-bottom: 18px; display: flex; justify-content: space-between; align-items: flex-end; }}
  .banner h1 {{ margin: 0; font-size: 22px; color: #0c4a6e; }}
  .disclaimer {{ background: #fef3c7; border: 1px solid #f59e0b; padding: 8px 12px; border-radius: 6px; font-size: 12px; color: #78350f; margin-bottom: 16px; }}
  .dx-box {{ background: #f0f9ff; border-left: 5px solid #0284c7; padding: 12px 16px; border-radius: 4px; margin-bottom: 16px; }}
  .dx-box .title {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #0369a1; font-weight: 700; }}
  .dx-box .val {{ font-size: 19px; font-weight: 800; margin-top: 2px; }}
  h2 {{ font-size: 14px; text-transform: uppercase; letter-spacing: 0.05em; color: #0369a1; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; margin-top: 20px; }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px 20px; font-size: 13px; background: #f8fafc; padding: 10px 14px; border-radius: 6px; border: 1px solid #e2e8f0; }}
  .cite {{ font-family: monospace; font-size: 11px; background: #e0f2fe; color: #0369a1; padding: 1px 5px; border-radius: 4px; font-weight: 700; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; }}
  .vis-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; margin-top: 10px; }}
  .vis-card {{ margin: 0; border: 1px solid #cbd5e1; border-radius: 6px; padding: 6px; background: #0b1220; color: #e2e8f0; }}
  .vis-card img {{ width: 100%; height: auto; border-radius: 4px; display: block; }}
  .vis-card figcaption {{ font-size: 11px; margin-top: 5px; }}
  .kpi-row {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 12.5px; background: #f8fafc; padding: 8px 12px; border: 1px solid #e2e8f0; border-radius: 6px; }}
  @media print {{ body {{ margin: 0; }} .no-print {{ display: none; }} }}
</style>
</head>
<body>
<div class="banner">
  <div>
    <h1>MedCase-Agent · Case-Level Multi-Modal Diagnostic Report</h1>
    <div style="font-size:12px;color:#475569">Track (9) Hypothesis-Driven AI Agent · Generated {_esc(ts)}</div>
  </div>
  <div style="font-size:12px;text-align:right"><b>Case ID:</b> {_esc(manifest.case_id)}<br/><b>Source:</b> {_esc(manifest.dataset_source)}</div>
</div>
<div class="disclaimer"><b>Research Prototype Disclaimer:</b> Generated by an open-weight AI agent for competition &amp; research demonstration only. Not a certified medical device and not intended for clinical diagnosis.</div>

<div class="dx-box">
  <div class="title">Primary Diagnosis (Confidence: {_esc(conf_str)})</div>
  <div class="val">{_esc(dx_str)}</div>
  <div style="font-size:13px;color:#334155;margin-top:4px"><b>Differentials:</b> {_esc(diffs_str)}</div>
</div>

<h2>Patient Clinical Context</h2>
<div class="meta-grid">
  <div><b>Age / Sex:</b> {_esc(manifest.clinical_context.age or 'N/A')} / {_esc(manifest.clinical_context.sex or 'N/A')}</div>
  <div><b>Chief Complaint:</b> {_esc(manifest.clinical_context.chief_complaint)}</div>
  <div style="grid-column:1 / -1"><b>History:</b> {_esc(manifest.clinical_context.history)}</div>
</div>

<h2>Structured Findings (Evidence-Cited)</h2>
<ul>{findings_li}</ul>

<h2>Clinical Impression</h2>
<ul>{impression_li}</ul>

<h2>Cross-Modal Consistency Verification</h2>
<p style="font-size:13px">{_esc(consist_str)}</p>

{spec_html}

{advisory_html}

<h2>Retrieved Visual Evidence &amp; Saliency Heatmaps</h2>
<div class="vis-grid">{''.join(visual_cards) or '<p>No visual artifacts embedded.</p>'}</div>

<h2>Verified Evidence Table</h2>
<table>
  <thead><tr><th>ID</th><th>Study</th><th>Modality / View</th><th>Extracted Observation</th></tr></thead>
  <tbody>{evidence_rows}</tbody>
</table>

<h2>Track (9) Efficiency &amp; Grounding Scorecard</h2>
<div class="kpi-row">
  <div><b>Studies Retrieved:</b> {metrics.get('studies_retrieved', len(cs.retrieved_study_ids))}/{metrics.get('studies_available', len(manifest.studies))}</div>
  <div><b>Images Loaded:</b> {metrics.get('images_loaded', cs.total_images_loaded)}</div>
  <div><b>Tool Calls:</b> {metrics.get('tool_calls', len(cs.tool_logs))}</div>
  <div><b>Citation Grounding:</b> {metrics.get('citation_grounding_rate', 0)*100:.0f}%</div>
  <div><b>Retrieval P/R:</b> {metrics.get('retrieval_precision', 0):.2f} / {metrics.get('retrieval_recall', 0):.2f}</div>
  <div><b>Tokens:</b> {metrics.get('total_tokens', 0)}</div>
</div>
</body>
</html>
"""
    html_path = export_root / f"medcase_report_{manifest.case_id}.html"
    html_path.write_text(html_doc, encoding="utf-8")
    return str(html_path), str(json_path)
