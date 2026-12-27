"""Interactive Plotly Cross-Modal Evidence & Reasoning Graph for MedCase-Agent (Track 9)."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from agent.state import CaseManifest, CaseState


def _y_positions(n: int) -> list[float]:
    if n <= 1:
        return [0.5]
    return [1.0 - i / (n - 1) for i in range(n)]


def build_evidence_graph_figure(final_state: dict[str, Any] | None, theme: str = "dark") -> go.Figure:
    """Build a 4-layer interactive reasoning graph: Sources -> Specialists -> Evidence [E#] -> Diagnosis."""
    is_light = theme == "light"
    bg_paper = "#ffffff" if is_light else "#0b1220"
    bg_plot = "#f8fafc" if is_light else "#0b1220"
    title_col = "#0f172a" if is_light else "#f8fafc"
    sub_col = "#475569" if is_light else "#94a3b8"
    node_text_col = "#0f172a" if is_light else "#f1f5f9"
    node_border_col = "#ffffff" if is_light else "#0b1220"
    hdr_col = "#0284c7" if is_light else "#7dd3fc"
    edge_flow_col = "rgba(100,116,139,0.52)" if is_light else "rgba(148,163,184,0.45)"
    leg_bg = "rgba(241,245,249,0.92)" if is_light else "rgba(15,23,42,0.7)"
    leg_text = "#334155" if is_light else "#cbd5e1"

    fig = go.Figure()
    if not final_state or not final_state.get("case_state"):
        fig.update_layout(
            title=dict(text="<b>Cross-Modal Evidence Graph</b> (Run Agent to visualize evidence links)", font=dict(color=title_col, size=14)),
            paper_bgcolor=bg_paper,
            plot_bgcolor=bg_plot,
            height=380,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    manifest = CaseManifest.model_validate(final_state["manifest"])
    cs = CaseState.model_validate(final_state["case_state"])
    report = cs.final_report
    specialists = final_state.get("specialist_outputs") or []
    retrieved_set = set(cs.retrieved_study_ids)

    # Layer 0 (x=0.0): Clinical History + All Studies (Retrieved vs. Skipped)
    col0_nodes: list[dict[str, Any]] = [
        {
            "id": "CLINICAL_HISTORY",
            "label": "Clinical History",
            "color": "#38bdf8",
            "size": 22,
            "hover": f"<b>Clinical History</b><br>{manifest.clinical_context.history[:220]}",
        }
    ]
    for s in manifest.studies:
        is_ret = s.study_id in retrieved_set
        col0_nodes.append(
            {
                "id": s.study_id,
                "label": f"{'✓ ' if is_ret else '⊘ '}{s.study_id}",
                "color": "#10b981" if is_ret else "#475569",
                "size": 21 if is_ret else 15,
                "hover": (
                    f"<b>{s.study_id}</b> ({s.modality} / {s.view_or_phase})<br>"
                    f"Date: {s.exam_date}<br>Status: {'RETRIEVED' if is_ret else 'SKIPPED (saved call)'}"
                ),
            }
        )

    # Layer 1 (x=1.0): Specialist Vision & Temporal Tools Invoked
    col1_nodes: list[dict[str, Any]] = []
    seen_spec: set[str] = set()
    for idx, so in enumerate(specialists):
        tname = str(so.get("tool", "Specialist"))
        sid = str(so.get("study_id", ""))
        key = f"SPEC_{idx}_{tname}"
        if f"{tname}:{sid}" in seen_spec:
            continue
        seen_spec.add(f"{tname}:{sid}")
        res = so.get("results") or []
        if tname == "TorchXRayVision" and res:
            detail = "<br>".join(f"{r['pathology']}: {r['probability']:.2f}" for r in res[:4])
        elif tname == "BiomedCLIP" and res:
            detail = "<br>".join(f"Slice {r['slice_index']} (sim={r['score']:.3f})" for r in res[:3])
        elif tname == "BiomedCLIP-Differential" and res:
            detail = "<br>".join(f"{r['diagnosis']}: {r['probability']:.2f}" for r in res[:3])
        elif tname == "Nodule3D_HU" and res:
            detail = "<br>".join(f"{r['lobe']} ~{r['diameter_mm']}mm (Z={r['z']})" for r in res[:2])
        elif tname == "TemporalDelta":
            detail = str(so.get("summary", "Temporal comparison"))
        else:
            detail = str(res)[:160]
        col1_nodes.append(
            {
                "id": key,
                "study_id": sid,
                "label": tname,
                "color": "#a855f7",
                "size": 20,
                "hover": f"<b>{tname}</b> ({sid})<br>{detail}",
            }
        )
    if not col1_nodes:
        col1_nodes.append(
            {
                "id": "SPEC_VLM",
                "study_id": cs.retrieved_study_ids[0] if cs.retrieved_study_ids else "CLINICAL_HISTORY",
                "label": "VLM Vision Critic",
                "color": "#a855f7",
                "size": 19,
                "hover": "<b>Qwen2.5-VL Cross-Modal Critic</b>",
            }
        )

    # Layer 2 (x=2.0): Extracted Evidence Table [E0..En]
    col2_nodes: list[dict[str, Any]] = []
    for ev in cs.evidence_table[:10]:
        col2_nodes.append(
            {
                "id": ev.evidence_id,
                "study_id": ev.study_id,
                "label": f"[{ev.evidence_id}] {ev.modality}",
                "color": "#0ea5e9",
                "size": 19,
                "hover": f"<b>[{ev.evidence_id}] {ev.study_id}</b> ({ev.view_or_slice})<br>{ev.finding[:220]}",
                "contradicts": ev.contradicts,
            }
        )

    # Layer 3 (x=3.0): Primary Diagnosis + Top Differentials
    col3_nodes: list[dict[str, Any]] = []
    if report is not None:
        col3_nodes.append(
            {
                "id": "PRIMARY_DX",
                "label": f"★ {report.primary_diagnosis[:34]}",
                "color": "#f59e0b",
                "size": 28,
                "hover": (
                    f"<b>Primary Diagnosis: {report.primary_diagnosis}</b><br>"
                    f"Confidence: {report.confidence*100:.0f}%<br>"
                    f"Consistency: {report.cross_modal_consistency_notes[:180]}"
                ),
            }
        )
        for j, d in enumerate(report.differential_diagnoses[:3]):
            if d.lower() == report.primary_diagnosis.lower():
                continue
            col3_nodes.append(
                {
                    "id": f"DIFF_{j}",
                    "name_lc": d.lower(),
                    "label": d[:28],
                    "color": "#64748b",
                    "size": 17,
                    "hover": f"<b>Differential:</b> {d}",
                }
            )

    # Assign 2D coordinates
    pos: dict[str, tuple[float, float]] = {}
    all_nodes: list[dict[str, Any]] = []
    for x_col, group in ((0.0, col0_nodes), (1.0, col1_nodes), (2.0, col2_nodes), (3.0, col3_nodes)):
        ys = _y_positions(len(group))
        for n, y in zip(group, ys):
            pos[n["id"]] = (x_col, y)
            n["x"], n["y"] = x_col, y
            all_nodes.append(n)

    # Collect edges by category for clean colored rendering
    def _add_edge_trace(edges: list[tuple[str, str]], color: str, name: str, dash: str = "solid", width: float = 1.6):
        ex, ey = [], []
        for u, v in edges:
            if u in pos and v in pos:
                x0, y0 = pos[u]
                x1, y1 = pos[v]
                ex.extend([x0, x1, None])
                ey.extend([y0, y1, None])
        if ex:
            fig.add_trace(
                go.Scatter(
                    x=ex,
                    y=ey,
                    mode="lines",
                    line=dict(color=color, width=width, dash=dash),
                    hoverinfo="none",
                    name=name,
                )
            )

    source_edges: list[tuple[str, str]] = []
    support_edges: list[tuple[str, str]] = []
    contradict_edges: list[tuple[str, str]] = []

    # Connect Studies -> Specialists -> Evidence
    spec_by_study: dict[str, list[str]] = {}
    for sn in col1_nodes:
        sid = sn.get("study_id", "")
        if "->" in sid:
            for part in sid.split("->"):
                if part in pos:
                    source_edges.append((part, sn["id"]))
                    spec_by_study.setdefault(part, []).append(sn["id"])
        elif sid in pos:
            source_edges.append((sid, sn["id"]))
            spec_by_study.setdefault(sid, []).append(sn["id"])

    for evn in col2_nodes:
        sid = evn["study_id"]
        if sid in spec_by_study:
            for sp_id in spec_by_study[sid]:
                source_edges.append((sp_id, evn["id"]))
        elif sid in pos:
            source_edges.append((sid, evn["id"]))

    # Connect Cited Evidence [E#] -> Primary Diagnosis (emerald) & Contradicted Differentials (rose)
    cited_eids = set()
    if report is not None:
        for claim in list(report.findings) + list(report.impression):
            cited_eids.update(claim.evidence_ids)
    for evn in col2_nodes:
        if evn["id"] in cited_eids and "PRIMARY_DX" in pos:
            support_edges.append((evn["id"], "PRIMARY_DX"))
        for c_dx in evn.get("contradicts") or []:
            c_lc = str(c_dx).lower()
            for dn in col3_nodes:
                if dn["id"].startswith("DIFF_") and (c_lc in dn.get("name_lc", "") or dn.get("name_lc", "") in c_lc):
                    contradict_edges.append((evn["id"], dn["id"]))

    _add_edge_trace(source_edges, edge_flow_col, "Retrieval & Analysis Flow", width=1.5)
    _add_edge_trace(support_edges, "#10b981", "Cited Evidence Support [E#]", width=2.4)
    _add_edge_trace(contradict_edges, "#f43f5e", "Contradicts / Rules Out", dash="dot", width=2.0)

    # Render nodes
    fig.add_trace(
        go.Scatter(
            x=[n["x"] for n in all_nodes],
            y=[n["y"] for n in all_nodes],
            mode="markers+text",
            marker=dict(
                size=[n["size"] for n in all_nodes],
                color=[n["color"] for n in all_nodes],
                line=dict(color=node_border_col, width=2),
            ),
            text=[n["label"] for n in all_nodes],
            textposition="top center",
            textfont=dict(color=node_text_col, size=11),
            hoverinfo="text",
            hovertext=[n["hover"] for n in all_nodes],
            showlegend=False,
        )
    )

    # Layer column headers
    for xc, heading in (
        (0.0, "1. Patient & Studies"),
        (1.0, "2. Specialist AI Tools"),
        (2.0, "3. Verified Evidence [E#]"),
        (3.0, "4. Case Diagnosis"),
    ):
        fig.add_annotation(
            x=xc,
            y=1.14,
            text=f"<b>{heading}</b>",
            showarrow=False,
            font=dict(color=hdr_col, size=12),
        )

    fig.update_layout(
        title=dict(
            text=f"<b>Interactive Cross-Modal Evidence Graph — {manifest.case_id}</b> "
            f"<span style='font-size:11px;color:{sub_col}'>(Hover any node for findings &amp; probabilities)</span>",
            x=0.02,
            font=dict(color=title_col, size=14),
        ),
        paper_bgcolor=bg_paper,
        plot_bgcolor=bg_plot,
        margin=dict(l=24, r=24, t=58, b=24),
        height=410,
        xaxis=dict(visible=False, range=[-0.38, 3.45]),
        yaxis=dict(visible=False, range=[-0.16, 1.24]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.06,
            xanchor="center",
            x=0.5,
            font=dict(color=leg_text, size=11),
            bgcolor=leg_bg,
        ),
    )
    return fig
