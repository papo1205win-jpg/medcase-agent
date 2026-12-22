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
    language: str = "en",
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
        "language": language if language in {"en", "zh"} else "en",
        "metrics": {},
    }


def stream_case_diagnosis(
    case_dir: str | Path,
    artifacts_dir: str | Path | None = None,
    vlm: LocalVLMClient | None = None,
    max_tool_rounds: int | None = None,
    max_images: int | None = None,
    language: str = "en",
):
    """Yield (stage_name, merged_state) live after each LangGraph node finishes."""
    case_path = Path(case_dir)
    current_state: dict[str, Any] = dict(
        _make_init_state(case_path, artifacts_dir, max_tool_rounds, max_images, language=language)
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
    language: str = "en",
) -> dict[str, Any]:
    """Run the full 5-stage MedCase-Agent pipeline on a standardized case directory."""
    case_path = Path(case_dir)
    init_state = _make_init_state(case_path, artifacts_dir, max_tool_rounds, max_images, language=language)
    graph = build_medcase_graph(vlm=vlm)
    final_state = graph.invoke(init_state)
    return dict(final_state)


def format_report_markdown(
    final_state: dict[str, Any],
    blind_mode: bool = True,
    lang: str = "en",
) -> str:
    """Render FinalReport + Evidence Table + optional Blind/Revealed Ground Truth comparison."""
    zh = lang == "zh"
    case_state = CaseState.model_validate(final_state["case_state"])
    manifest = CaseManifest.model_validate(final_state["manifest"])
    report = case_state.final_report
    metrics = final_state.get("metrics", {})

    if report is None:
        return "尚未生成最終診斷報告。" if zh else "No final report generated."

    lines = [
        f"## {'首要診斷 (Primary Diagnosis)' if zh else 'Primary Diagnosis'}\n"
        f"**{report.primary_diagnosis}** *({'信心度' if zh else 'Confidence'}: {report.confidence*100:.0f}%)*\n",
    ]
    if report.differential_diagnoses:
        lines.append(
            f"**{'鑑別診斷' if zh else 'Differentials'}:** " + " · ".join(report.differential_diagnoses) + "\n"
        )

    lines.append(f"### {'臨床適應症 (Clinical Indication)' if zh else 'Clinical Indication'}\n{report.clinical_indication}\n")
    lines.append(f"### {'歷次對比 (Comparison)' if zh else 'Comparison'}\n{report.comparison}\n")

    lines.append(f"### {'結構化影像與病理發現（附證據引用）' if zh else 'Structured Findings *(Evidence-Cited)*'}")
    for claim in report.findings:
        tags = " ".join(f"`[{eid}]`" for eid in claim.evidence_ids)
        lines.append(f"- {claim.statement} {tags}")

    lines.append(f"\n### {'綜合診斷意見 (Impression)' if zh else 'Impression'}")
    for claim in report.impression:
        tags = " ".join(f"`[{eid}]`" for eid in claim.evidence_ids)
        lines.append(f"- {claim.statement} {tags}")

    lines.append(
        f"\n### {'跨模態一致性驗證 (Cross-Modal Consistency)' if zh else 'Cross-Modal Consistency'}\n"
        f"{report.cross_modal_consistency_notes}\n"
    )

    lines.append(f"### {'已驗證證據索引 (Evidence Index)' if zh else 'Evidence Index'}")
    for ev in case_state.evidence_table:
        lines.append(f"- **`[{ev.evidence_id}]`** `{ev.study_id}` (*{ev.modality} / {ev.view_or_slice}*): {ev.finding}")

    if metrics:
        lines.append(
            f"\n---\n### {'場景 (9) 檢索效率與證據溯源評分卡' if zh else 'Track (9) Efficiency & Grounding Scorecard'}\n"
            f"- **{'已檢索檢查' if zh else 'Studies Retrieved'}:** `{metrics.get('studies_retrieved')}/{metrics.get('studies_available')}` "
            f"| **{'載入影像數' if zh else 'Images Loaded'}:** `{metrics.get('images_loaded')}` "
            f"| **{'工具呼叫數' if zh else 'Tool Calls'}:** `{metrics.get('tool_calls')}` "
            f"| **Tokens:** `{metrics.get('total_tokens')}`\n"
            f"- **{'引用合規率 (Guardrail)' if zh else 'Citation Validity (Guardrail)'}:** `{metrics.get('citation_grounding_rate', 0)*100:.0f}%` "
            f"| **{'檢索 P / R' if zh else 'Retrieval P / R'}:** `{metrics.get('retrieval_precision', 0):.2f}` / `{metrics.get('retrieval_recall', 0):.2f}`"
        )

    if manifest.ground_truth_diagnosis:
        if blind_mode:
            lines.append(
                "\n---\n"
                + (
                    "> **盲測模式啟用中 (Blind Mode ON)：** 真實醫師參考答案已隱藏。取消勾選上方「盲測模式」即可展開對比。"
                    if zh
                    else "> **Blind Mode Active:** Real doctor ground truth is hidden. Uncheck **Blind Mode** above to reveal side-by-side comparison."
                )
            )
        else:
            lines.append(
                f"\n---\n### {'真實醫師參考答案對比 (Ground Truth Revealed)' if zh else 'Ground Truth Reference Comparison (Revealed)'}\n"
                f"- **{'真實診斷 (Ground Truth)' if zh else 'Ground Truth Diagnosis'}:** {manifest.ground_truth_diagnosis}\n"
                f"- **{'參考報告 (Reference Report)' if zh else 'Reference Report'}:**\n{manifest.reference_report or 'N/A'}"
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


def answer_followup_question(
    final_state: dict[str, Any],
    question: str,
    chat_history: list[dict[str, str]] | None = None,
    vlm: LocalVLMClient | None = None,
    language: str = "en",
) -> str:
    """Evidence-grounded follow-up clinical Q&A over a completed case diagnosis."""
    zh = language == "zh"
    if not final_state or not final_state.get("case_state"):
        return (
            "請先執行 5 階段診斷 Agent（即時或 Instant Replay），再進行證據溯源問答。"
            if zh
            else "Please run the 5-Stage Diagnostic Agent (Live or Instant Replay) on a case first so I have verified evidence to answer from."
        )

    manifest = CaseManifest.model_validate(final_state["manifest"])
    cs = CaseState.model_validate(final_state["case_state"])
    report = cs.final_report
    specialists = final_state.get("specialist_outputs") or []

    ev_lines = "\n".join(
        f"- [{e.evidence_id}] ({e.study_id} | {e.modality} | {e.view_or_slice}): {e.finding}"
        for e in cs.evidence_table
    )
    tool_lines = "\n".join(
        f"- Step {l.step}: {l.tool_name}({l.arguments}) -> {l.summary}" for l in cs.tool_logs
    )
    skipped = [s.study_id for s in manifest.studies if s.study_id not in set(cs.retrieved_study_ids)]

    recent_chat = ""
    if chat_history:
        turns = [f"{m.get('role', 'user').upper()}: {m.get('content', '')}" for m in chat_history[-4:]]
        recent_chat = "Recent Q&A:\n" + "\n".join(turns) + "\n\n"

    lang_instr = " Answer in clear, professional Traditional Chinese (繁體中文) while keeping [E#] citation tags." if zh else ""
    sys_prompt = (
        "You are MedCase-Agent's Clinical Consultation Assistant answering follow-up questions about a completed "
        "multi-modal diagnostic case. Ground EVERY clinical claim in the Verified Evidence Table using inline "
        "citations like [E1], [E2], and explain tool-retrieval decisions accurately from the Tool Audit Log. "
        f"Be concise, clinically rigorous, and never fabricate unseen findings. Remind that this is a research prototype.{lang_instr}"
    )
    user_text = (
        f"Case: {manifest.case_id} ({manifest.dataset_source})\n"
        f"Clinical History: {manifest.clinical_context.history}\n"
        f"Primary Diagnosis: {report.primary_diagnosis if report else 'N/A'}\n"
        f"Differentials: {report.differential_diagnoses if report else []}\n"
        f"Cross-Modal Consistency: {report.cross_modal_consistency_notes if report else ''}\n\n"
        f"Retrieved Studies: {cs.retrieved_study_ids} | Skipped Studies: {skipped}\n"
        f"Verified Evidence Table:\n{ev_lines}\n\n"
        f"Specialist Outputs:\n{json.dumps(specialists, separators=(',', ':'), ensure_ascii=False)}\n\n"
        f"Tool Audit Log:\n{tool_lines}\n\n"
        f"{recent_chat}User Follow-Up Question: {question}"
    )

    client = vlm or LocalVLMClient()
    resp = client.chat(system_prompt=sys_prompt, user_text=user_text, temperature=0.15, max_tokens=450)
    return resp.content.strip()
