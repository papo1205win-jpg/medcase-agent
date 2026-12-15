"""Compiled 5-stage LangGraph workflow for MedCase-Agent (Track 9)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from agent.llm_backend import LocalVLMClient
from agent.nodes import AgentGraphState, MedCaseNodes
from agent.state import CaseManifest, CaseState


def _should_continue(state: AgentGraphState) -> str:
    if state.get("needs_followup") and state.get("planned_actions"):
        return "execute_tools"
    return "synthesize_report"


def build_medcase_graph(vlm: LocalVLMClient | None = None):
    """Build and compile the bounded 5-stage hypothesis-driven diagnostic StateGraph."""
    nodes = MedCaseNodes(vlm=vlm)
    builder = StateGraph(AgentGraphState)

    builder.add_node("triage_planner", nodes.triage_planner)
    builder.add_node("execute_tools", nodes.execute_tools_and_extract)
    builder.add_node("cross_modal_verifier", nodes.cross_modal_verifier)
    builder.add_node("synthesize_report", nodes.report_synthesizer)
    builder.add_node("grounding_guardrail", nodes.grounding_guardrail)

    builder.add_edge(START, "triage_planner")
    builder.add_edge("triage_planner", "execute_tools")
    builder.add_edge("execute_tools", "cross_modal_verifier")
    builder.add_conditional_edges(
        "cross_modal_verifier",
        _should_continue,
        {
            "execute_tools": "execute_tools",
            "synthesize_report": "synthesize_report",
        },
    )
    builder.add_edge("synthesize_report", "grounding_guardrail")
    builder.add_edge("grounding_guardrail", END)

    return builder.compile()


def _make_init_state(
    case_path: Path,
    artifacts_dir: str | Path | None,
    max_tool_rounds: int | None,
    max_images: int | None,
) -> AgentGraphState:
    manifest = CaseManifest.model_validate_json((case_path / "case.json").read_text(encoding="utf-8"))
    if artifacts_dir is None:
        artifacts_path = Path(tempfile.mkdtemp(prefix=f"medcase_{manifest.case_id}_"))
    else:
        artifacts_path = Path(artifacts_dir)
        artifacts_path.mkdir(parents=True, exist_ok=True)

    return {
        "case_dir": str(case_path),
        "artifacts_dir": str(artifacts_path),
        "manifest": manifest.model_dump(),
        "case_state": CaseState(case_id=manifest.case_id).model_dump(),
        "catalog": [],
        "planned_actions": [],
        "retrieved_visuals": [],
        "specialist_outputs": [],
        "trace_steps": [],
        "needs_followup": False,
        "max_tool_rounds": max_tool_rounds or int(os.getenv("MAX_TOOL_ROUNDS", "3")),
        "max_images": max_images or int(os.getenv("MAX_IMAGES_PER_CASE", "6")),
        "metrics": {},
    }


def stream_case_diagnosis(
    case_dir: str | Path,
    artifacts_dir: str | Path | None = None,
    vlm: LocalVLMClient | None = None,
    max_tool_rounds: int | None = None,
    max_images: int | None = None,
):
    """Yield (stage_name, merged_state) live after each LangGraph node finishes."""
    case_path = Path(case_dir)
    current_state: dict[str, Any] = dict(
        _make_init_state(case_path, artifacts_dir, max_tool_rounds, max_images)
    )
    graph = build_medcase_graph(vlm=vlm)
    for event in graph.stream(current_state, stream_mode="updates"):
        for node_name, delta in event.items():
            if isinstance(delta, dict):
                current_state.update(delta)
            yield node_name, dict(current_state)


def run_case_diagnosis(
    case_dir: str | Path,
    artifacts_dir: str | Path | None = None,
    vlm: LocalVLMClient | None = None,
    max_tool_rounds: int | None = None,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Run the full 5-stage MedCase-Agent pipeline on a standardized case directory."""
    case_path = Path(case_dir)
    init_state = _make_init_state(case_path, artifacts_dir, max_tool_rounds, max_images)
    graph = build_medcase_graph(vlm=vlm)
    final_state = graph.invoke(init_state)
    return dict(final_state)


def format_report_markdown(final_state: dict[str, Any]) -> str:
    """Render FinalReport + Evidence Table + Ground Truth comparison into clean Markdown."""
    case_state = CaseState.model_validate(final_state["case_state"])
    manifest = CaseManifest.model_validate(final_state["manifest"])
    report = case_state.final_report
    metrics = final_state.get("metrics", {})

    if report is None:
        return "No final report generated."

    lines = [
        f"## Primary Diagnosis\n**{report.primary_diagnosis}** *(Confidence: {report.confidence*100:.0f}%)*\n",
    ]
    if report.differential_diagnoses:
        lines.append("**Differentials:** " + " · ".join(report.differential_diagnoses) + "\n")

    lines.append(f"### Clinical Indication\n{report.clinical_indication}\n")
    lines.append(f"### Comparison\n{report.comparison}\n")

    lines.append("### Structured Findings *(Evidence-Cited)*")
    for claim in report.findings:
        tags = " ".join(f"`[{eid}]`" for eid in claim.evidence_ids)
        lines.append(f"- {claim.statement} {tags}")

    lines.append("\n### Impression")
    for claim in report.impression:
        tags = " ".join(f"`[{eid}]`" for eid in claim.evidence_ids)
        lines.append(f"- {claim.statement} {tags}")

    lines.append(f"\n### Cross-Modal Consistency\n{report.cross_modal_consistency_notes}\n")

    lines.append("### Evidence Index")
    for ev in case_state.evidence_table:
        lines.append(f"- **`[{ev.evidence_id}]`** `{ev.study_id}` (*{ev.modality} / {ev.view_or_slice}*): {ev.finding}")

    if metrics:
        lines.append(
            "\n---\n### Track (9) Efficiency & Grounding Scorecard\n"
            f"- **Studies Retrieved:** `{metrics.get('studies_retrieved')}/{metrics.get('studies_available')}` "
            f"| **Images Loaded:** `{metrics.get('images_loaded')}` "
            f"| **Tool Calls:** `{metrics.get('tool_calls')}` "
            f"| **Tokens:** `{metrics.get('total_tokens')}`\n"
            f"- **Citation Grounding Rate:** `{metrics.get('citation_grounding_rate', 0)*100:.0f}%` "
            f"| **Retrieval P / R:** `{metrics.get('retrieval_precision', 0):.2f}` / `{metrics.get('retrieval_recall', 0):.2f}`"
        )

    if manifest.ground_truth_diagnosis:
        lines.append(
            "\n---\n<details><summary>Benchmark Reference (Hidden from Agent During Run)</summary>\n\n"
            f"- **Ground Truth Diagnosis:** {manifest.ground_truth_diagnosis}\n"
            f"- **Reference Report:**\n{manifest.reference_report or 'N/A'}\n</details>"
        )

    return "\n".join(lines)


def _relativize_path(raw: str, repo_root: Path) -> str:
    """Convert absolute local paths inside the repo into portable forward-slash relative paths."""
    if not raw:
        return raw
    try:
        p = Path(raw).resolve()
        if p.is_relative_to(repo_root.resolve()):
            return p.relative_to(repo_root.resolve()).as_posix()
    except Exception:
        pass
    return raw


def save_trace_json(final_state: dict[str, Any], out_path: str | Path) -> None:
    """Persist a real agent run with portable relative paths (no local machine usernames leaked)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parent.parent
    sanitized = json.loads(json.dumps(final_state))
    for key in ("case_dir", "artifacts_dir"):
        if isinstance(sanitized.get(key), str):
            sanitized[key] = _relativize_path(sanitized[key], repo_root)
    for item in sanitized.get("retrieved_visuals") or []:
        if isinstance(item, dict) and isinstance(item.get("path"), str):
            item["path"] = _relativize_path(item["path"], repo_root)
    path.write_text(json.dumps(sanitized, indent=2, ensure_ascii=False), encoding="utf-8")
