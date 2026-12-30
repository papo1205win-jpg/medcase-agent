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

- **27 Real Open-Access Clinical Cases** (IU-XRay, LIDC-IDRI 3D CT, MultiCaRe Multi-Phase CT & Imaging+Pathology, Knee Osteoporosis X-Ray, Longitudinal/Temporal Follow-up)
- **Interactive 3D Organ & Real CT Viewer** (360° WebGL rotation, BodyParts3D MRI-segmented anatomy & LIDC-IDRI CT meshes)
- **5-Stage Hypothesis-Driven Reasoning Trace**, **Cross-Modal Evidence Graph**, **Longitudinal Diff**, **HK PDPO Privacy Audit**, and **27-Case 6-Metric Benchmark**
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

        # Longitudinal diff image (if applicable)
        longit_img, longit_md = build_longitudinal_comparison(case_dir, manifest, lang="en")
        longit_src = ""
        if longit_img is not None:
            l_name = _save_web_img(longit_img, case_img_dir / "longitudinal_diff.jpg", max_side=1100)
            longit_src = f"images/{cid}/{l_name}"

        cite_pct = float((state.get("metrics") or {}).get("citation_grounding_rate", 1.0)) * 100.0
        sec_md = format_security_audit_markdown(
            build_security_audit_payload(cid, citation_validity_pct=cite_pct),
            lang="en",
        )

        # Precompute 4 grounded Q&A responses
        qa_presets = [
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

        payload = {
            "case_id": cid,
            "scenario": _scenario_label(cid),
            "clinical_md": _format_clinical_summary(manifest, has_trace=True, lang="en"),
            "retrieval_md": _format_retrieval_status(manifest, retrieved_ids=cs.retrieved_study_ids, lang="en"),
            "report_blind_md": format_report_markdown(state, blind_mode=True, lang="en"),
            "report_revealed_md": format_report_markdown(state, blind_mode=False, lang="en"),
            "advisory_md": _format_advisory_markdown(state, lang="en"),
            "trace_md": _format_trace_markdown(list(state.get("trace_steps") or []), status_banner="Verified Real 5-Stage Trace", lang="en"),
            "security_md": sec_md,
            "specialist_json": json.dumps(state.get("specialist_outputs") or [], indent=2, ensure_ascii=False),
            "visuals": visuals,
            "longitudinal_src": longit_src,
            "longitudinal_md": longit_md,
            "qa_presets": qa_presets,
            "fig_3d": _round_floats(json.loads(fig_3d.to_json())),
            "ev_graph": _round_floats(json.loads(ev_graph.to_json())),
        }
        (data_dir / f"{cid}.json").write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        dx = cs.final_report.primary_diagnosis if cs.final_report else ""
        index_entries.append({"case_id": cid, "scenario": _scenario_label(cid), "dx": dx[:65]})
        print(f"  [{i:2d}/{len(cases)}] Exported {cid:<18} ({len(visuals)} visuals)", flush=True)

    meta = {
        "cases": index_entries,
        "benchmark_md": _load_benchmark_markdown(),
        "default_case": "ct3d_002" if "ct3d_002" in cases else cases[0],
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (out_dir / "README.md").write_text(STATIC_README, encoding="utf-8")
    (out_dir / "index.html").write_text(INDEX_HTML, encoding="utf-8")


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Track 9 Multi-Modal Medical Diagnostic Agent — Interactive 3D Workstation</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <style>
    :root {
      --bg: #0b1120; --surface: #111827; --surface2: #1e293b; --border: #263248;
      --text: #f1f5f9; --muted: #94a3b8; --accent: #f97316; --accent-hover: #ea580c;
      --link: #38bdf8; --code-bg: #0f172a;
    }
    [data-theme="light"] {
      --bg: #f8fafc; --surface: #ffffff; --surface2: #f1f5f9; --border: #cbd5e1;
      --text: #0f172a; --muted: #475569; --accent: #ea580c; --accent-hover: #c2410c;
      --link: #0284c7; --code-bg: #f1f5f9;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.55; }
    .container { max-width: 1440px; margin: 0 auto; padding: 18px 22px 48px; }
    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 16px; }
    h1 { margin: 0; font-size: 1.45rem; }
    .subtitle { color: var(--muted); font-size: 0.88rem; margin-top: 4px; }
    .top-tabs, .sub-tabs { display: flex; gap: 6px; border-bottom: 1px solid var(--border); margin-bottom: 14px; flex-wrap: wrap; }
    .tab-btn { background: transparent; color: var(--muted); border: none; border-bottom: 2px solid transparent; padding: 9px 15px; cursor: pointer; font-weight: 600; font-size: 0.92rem; }
    .tab-btn.active { color: var(--accent); border-bottom-color: var(--accent); }
    .controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; margin-bottom: 16px; }
    select, button.ctrl-btn { background: var(--surface2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; font-size: 0.92rem; }
    select { min-width: 340px; flex: 1; }
    button.primary { background: var(--accent); color: #fff; border: none; font-weight: 600; cursor: pointer; padding: 8px 16px; border-radius: 8px; }
    button.primary:hover { background: var(--accent-hover); }
    label.toggle { display: inline-flex; align-items: center; gap: 6px; font-size: 0.9rem; cursor: pointer; user-select: none; }
    .grid-2 { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 16px; margin-bottom: 16px; }
    @media (max-width: 980px) { .grid-2 { grid-template-columns: 1fr; } }
    .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; margin-bottom: 16px; }
    .card-title { font-size: 0.85rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin: 0 0 10px; }
    .gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 10px; }
    .gallery-item { background: var(--surface2); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; cursor: pointer; }
    .gallery-item img { width: 100%; height: 210px; object-fit: contain; background: #000; display: block; }
    .gallery-cap { padding: 6px 8px; font-size: 0.78rem; color: var(--muted); }
    .md-body table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 0.9rem; }
    .md-body th, .md-body td { border: 1px solid var(--border); padding: 7px 10px; text-align: left; vertical-align: top; }
    .md-body th { background: var(--surface2); }
    .md-body blockquote { border-left: 3px solid var(--accent); margin: 10px 0; padding: 6px 12px; background: var(--surface2); border-radius: 0 6px 6px 0; }
    .md-body code { background: var(--code-bg); padding: 2px 5px; border-radius: 4px; font-size: 0.86em; }
    .md-body details { border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; margin: 8px 0; background: var(--surface2); }
    .md-body summary { cursor: pointer; }
    pre.json-box { background: var(--code-bg); border: 1px solid var(--border); border-radius: 8px; padding: 12px; overflow: auto; max-height: 420px; font-size: 0.83rem; }
    .qa-btns { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
    .qa-btn { background: var(--surface2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; cursor: pointer; font-size: 0.86rem; }
    .qa-btn:hover { border-color: var(--accent); color: var(--accent); }
    .hidden { display: none !important; }
    .lightbox { position: fixed; inset: 0; background: rgba(0,0,0,0.88); display: flex; flex-direction: column; align-items: center; justify-content: center; z-index: 9999; padding: 20px; }
    .lightbox img { max-width: 92vw; max-height: 82vh; border-radius: 8px; }
    .lightbox p { color: #e2e8f0; margin-top: 10px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>🩺 Multi-Modal, Longitudinal &amp; 3D CT Medical Diagnostic Workstation</h1>
        <div class="subtitle">Track (9) Interactive Demo · 27 Real Open-Access Cases · 100% On-Premise Open-Weight Architecture (Research Prototype — Not for Clinical Diagnosis)</div>
      </div>
      <div style="display:flex; gap:10px; align-items:center;">
        <button id="themeBtn" class="ctrl-btn">☀️ Light Mode</button>
        <a href="https://github.com/papo1205win-jpg/medcase-agent/tree/pro" target="_blank" style="color:var(--link); font-weight:600; text-decoration:none; font-size:0.9rem;">GitHub Repo ↗</a>
      </div>
    </header>

    <div class="top-tabs">
      <button class="tab-btn active" data-top="workstation">Interactive 3D &amp; 27-Case Workstation</button>
      <button class="tab-btn" data-top="benchmark">Track (9) 6-Metric Benchmark Results (27 Cases)</button>
    </div>

    <div id="top-workstation">
      <div class="controls">
        <label for="caseSelect" style="font-weight:600; font-size:0.9rem;">Case:</label>
        <select id="caseSelect"></select>
        <label class="toggle"><input type="checkbox" id="blindToggle" checked /> Blind Mode (Hide Ground Truth)</label>
        <span id="statusBadge" style="color:var(--muted); font-size:0.86rem;">Loading...</span>
      </div>

      <div class="grid-2">
        <div>
          <div class="card">
            <div class="card-title">Interactive 3D Organ &amp; Real CT Problem Map (Drag 360° · Scroll Zoom · Click Legend)</div>
            <div id="plot3d" style="width:100%; height:520px;"></div>
          </div>
          <div id="longitCard" class="card hidden">
            <div class="card-title">Longitudinal Prior vs. Current Progression Diff</div>
            <div id="longitMd" class="md-body" style="margin-bottom:8px;"></div>
            <img id="longitImg" style="width:100%; border-radius:8px; cursor:pointer;" alt="Longitudinal comparison" />
          </div>
        </div>
        <div>
          <div class="card">
            <div class="card-title">Clinical Summary &amp; On-Demand Study Retrieval</div>
            <div id="clinicalMd" class="md-body"></div>
            <div id="retrievalMd" class="md-body"></div>
          </div>
          <div class="card">
            <div class="card-title">Retrieved Visual Evidence (Click any scan to enlarge)</div>
            <div id="gallery" class="gallery"></div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">Interactive Cross-Modal Evidence Reasoning Graph (Hover Nodes for Specialist Scores &amp; Findings)</div>
        <div id="evGraph" style="width:100%; height:380px;"></div>
      </div>

      <div class="card">
        <div class="sub-tabs">
          <button class="tab-btn active" data-sub="report">Clinical Diagnostic Report</button>
          <button class="tab-btn" data-sub="trace">5-Stage Agent Reasoning Trace</button>
          <button class="tab-btn" data-sub="spec">Specialist Model Audit (JSON)</button>
          <button class="tab-btn" data-sub="security">Privacy &amp; Cybersecurity Audit (HK PDPO)</button>
          <button class="tab-btn" data-sub="qa">Evidence-Grounded Follow-Up Q&amp;A</button>
        </div>
        <div id="sub-report" class="md-body">
          <div id="reportMd"></div>
          <hr style="border-color:var(--border); margin:16px 0;" />
          <div id="advisoryMd"></div>
        </div>
        <div id="sub-trace" class="md-body hidden"></div>
        <div id="sub-spec" class="hidden"><pre id="specJson" class="json-box"></pre></div>
        <div id="sub-security" class="md-body hidden"></div>
        <div id="sub-qa" class="hidden">
          <div id="qaBtns" class="qa-btns"></div>
          <div id="qaAnswer" class="md-body" style="padding:10px 12px; background:var(--surface2); border-radius:8px; min-height:80px;">Click any clinical question above to inspect the verified [E#]-cited response.</div>
        </div>
      </div>
    </div>

    <div id="top-benchmark" class="card hidden">
      <div id="benchmarkMd" class="md-body"></div>
    </div>
  </div>

  <div id="lightbox" class="lightbox hidden">
    <img id="lightboxImg" src="" alt="Enlarged medical image" />
    <p id="lightboxCap"></p>
  </div>

  <script>
    let currentData = null;
    let currentTheme = "dark";

    function renderMd(el, mdText) {
      el.innerHTML = marked.parse(mdText || "");
    }

    function applyThemeToPlotly(figObj, isLight) {
      const fig = JSON.parse(JSON.stringify(figObj));
      if (!isLight) return fig;
      fig.layout = fig.layout || {};
      fig.layout.paper_bgcolor = "#ffffff";
      fig.layout.plot_bgcolor = "#f8fafc";
      if (fig.layout.title && fig.layout.title.font) fig.layout.title.font.color = "#0f172a";
      if (fig.layout.title && typeof fig.layout.title.text === "string") {
        fig.layout.title.text = fig.layout.title.text.replaceAll("#94a3b8", "#475569");
      }
      if (fig.layout.scene) fig.layout.scene.bgcolor = "#e8eef6";
      if (fig.layout.legend) {
        fig.layout.legend.bgcolor = "rgba(255,255,255,0.92)";
        if (fig.layout.legend.font) fig.layout.legend.font.color = "#1e293b";
      }
      return fig;
    }

    function renderCase(data) {
      currentData = data;
      const isLight = currentTheme === "light";
      const blind = document.getElementById("blindToggle").checked;
      document.getElementById("statusBadge").textContent = `Loaded verified 5-stage trace · ${data.scenario}`;

      renderMd(document.getElementById("clinicalMd"), data.clinical_md);
      renderMd(document.getElementById("retrievalMd"), data.retrieval_md);
      renderMd(document.getElementById("reportMd"), blind ? data.report_blind_md : data.report_revealed_md);
      renderMd(document.getElementById("advisoryMd"), data.advisory_md);
      renderMd(document.getElementById("sub-trace"), data.trace_md);
      renderMd(document.getElementById("sub-security"), data.security_md);
      document.getElementById("specJson").textContent = data.specialist_json;

      // Gallery
      const gal = document.getElementById("gallery");
      gal.innerHTML = "";
      (data.visuals || []).forEach(v => {
        const div = document.createElement("div");
        div.className = "gallery-item";
        div.innerHTML = `<img src="${v.src}" loading="lazy" alt="${v.caption}" /><div class="gallery-cap">${v.caption}</div>`;
        div.onclick = () => openLightbox(v.src, v.caption);
        gal.appendChild(div);
      });

      // Longitudinal diff
      const lCard = document.getElementById("longitCard");
      if (data.longitudinal_src) {
        lCard.classList.remove("hidden");
        renderMd(document.getElementById("longitMd"), data.longitudinal_md);
        const lImg = document.getElementById("longitImg");
        lImg.src = data.longitudinal_src;
        lImg.onclick = () => openLightbox(data.longitudinal_src, "Longitudinal Prior vs. Current Progression Diff");
      } else {
        lCard.classList.add("hidden");
      }

      // Q&A presets
      const qaBtns = document.getElementById("qaBtns");
      qaBtns.innerHTML = "";
      (data.qa_presets || []).forEach((q, idx) => {
        const b = document.createElement("button");
        b.className = "qa-btn";
        b.textContent = q.label;
        b.onclick = () => renderMd(document.getElementById("qaAnswer"), q.answer);
        qaBtns.appendChild(b);
        if (idx === 0) renderMd(document.getElementById("qaAnswer"), q.answer);
      });

      // Plotly 3D & Evidence Graph
      const f3d = applyThemeToPlotly(data.fig_3d, isLight);
      Plotly.react("plot3d", f3d.data, f3d.layout, {responsive: true, displaylogo: false});
      const fev = applyThemeToPlotly(data.ev_graph, isLight);
      Plotly.react("evGraph", fev.data, fev.layout, {responsive: true, displaylogo: false});
    }

    async function loadCase(cid) {
      document.getElementById("statusBadge").textContent = `Loading ${cid}...`;
      const res = await fetch(`case_data/${cid}.json`);
      const data = await res.json();
      renderCase(data);
    }

    function openLightbox(src, cap) {
      document.getElementById("lightboxImg").src = src;
      document.getElementById("lightboxCap").textContent = cap;
      document.getElementById("lightbox").classList.remove("hidden");
    }
    document.getElementById("lightbox").onclick = () => document.getElementById("lightbox").classList.add("hidden");

    // Tabs
    document.querySelectorAll("[data-top]").forEach(btn => {
      btn.onclick = () => {
        document.querySelectorAll("[data-top]").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        const t = btn.dataset.top;
        document.getElementById("top-workstation").classList.toggle("hidden", t !== "workstation");
        document.getElementById("top-benchmark").classList.toggle("hidden", t !== "benchmark");
      };
    });
    document.querySelectorAll("[data-sub]").forEach(btn => {
      btn.onclick = () => {
        document.querySelectorAll("[data-sub]").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        const s = btn.dataset.sub;
        ["report", "trace", "spec", "security", "qa"].forEach(k => {
          document.getElementById(`sub-${k}`).classList.toggle("hidden", k !== s);
        });
      };
    });

    document.getElementById("blindToggle").onchange = () => {
      if (!currentData) return;
      const blind = document.getElementById("blindToggle").checked;
      renderMd(document.getElementById("reportMd"), blind ? currentData.report_blind_md : currentData.report_revealed_md);
    };

    document.getElementById("themeBtn").onclick = () => {
      currentTheme = currentTheme === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", currentTheme);
      document.getElementById("themeBtn").textContent = currentTheme === "dark" ? "☀️ Light Mode" : "🌙 Dark Mode";
      if (currentData) renderCase(currentData);
    };

    (async function init() {
      const res = await fetch("manifest.json");
      const meta = await res.json();
      renderMd(document.getElementById("benchmarkMd"), meta.benchmark_md);
      const sel = document.getElementById("caseSelect");
      const groups = {};
      meta.cases.forEach(c => {
        groups[c.scenario] = groups[c.scenario] || [];
        groups[c.scenario].push(c);
      });
      Object.entries(groups).forEach(([scen, items]) => {
        const og = document.createElement("optgroup");
        og.label = scen;
        items.forEach(c => {
          const opt = document.createElement("option");
          opt.value = c.case_id;
          opt.textContent = `${c.case_id} — ${c.dx}`;
          og.appendChild(opt);
        });
        sel.appendChild(og);
      });
      sel.value = meta.default_case;
      sel.onchange = () => loadCase(sel.value);
      await loadCase(meta.default_case);
    })();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & deploy free HF Static Space.")
    parser.add_argument("--repo-id", required=True, help="Target Space repo ID, e.g. Mipopapo/track9-medical-diagnostic-agent")
    parser.add_argument("--no-upload", action="store_true", help="Only build locally without uploading.")
    args = parser.parse_args()

    out_dir = Path(tempfile.mkdtemp(prefix="hf_static_space_"))
    try:
        print("Building 27-case interactive Static Space bundle...", flush=True)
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
            commit_message="Deploy interactive 27-case 3D Track 9 Medical Diagnostic Workstation (Static Space)",
        )
        print(f"\nLIVE PUBLIC URL: https://huggingface.co/spaces/{args.repo_id}", flush=True)
    finally:
        if not args.no_upload:
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
