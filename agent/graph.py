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
from agent.state import CaseManifest, CaseState, build_doctor_consultation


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


def _md_cell(val: object, max_len: int = 260) -> str:
    """Escape pipe/newline characters so text never breaks a Markdown table row."""
    s = str(val or "").replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s or "—"


def _summarize_specialist_row(so: dict[str, Any]) -> str:
    """Format quantitative specialist outputs into a crisp, human-readable single-line summary."""
    tname = str(so.get("tool", "Specialist"))
    res = so.get("results") or []
    if tname == "TorchXRayVision" and res:
        return ", ".join(f"**{r['pathology']}** `{r['probability']:.2f}`" for r in res[:5])
    if tname == "KneeOsteoporosisNet" and res:
        return ", ".join(f"**{r['finding']}** `{r['probability']:.2f}`" for r in res[:3])
    if tname == "BoneFractureNet" and res:
        r0 = res[0]
        return f"**{r0['finding']}** (`p_fracture={r0.get('fracture_probability', r0['probability']):.2f}`, threshold `{r0.get('threshold', 0.5):.2f}`)"
    if tname == "BiomedCLIP" and res:
        return ", ".join(f"Slice `{r['slice_index']}` (sim `{r['score']:.3f}`)" for r in res[:3])
    if tname == "BiomedCLIP-Differential" and res:
        return ", ".join(f"{r['diagnosis']} (`{r['probability']:.2f}`)" for r in res[:4])
    if tname == "Nodule3D_HU" and res:
        return "; ".join(
            f"**{r['lobe']}** `~{r['diameter_mm']} mm` ({r['mean_hu']} HU, Z=`{r['z']}`)"
            for r in res[:3]
        )
    if tname == "TemporalDelta":
        if so.get("summary"):
            return _md_cell(so["summary"], 220)
        if res:
            return ", ".join(
                f"{r['pathology']}: `{r['prior']:.2f} → {r['current']:.2f}` ({r['trend']})"
                for r in res[:4]
            )
    return _md_cell(so.get("summary") or f"{len(res)} findings", 180)


def format_report_markdown(
    final_state: dict[str, Any],
    blind_mode: bool = True,
    lang: str = "en",
) -> str:
    """Render a structured, hospital-grade clinical report with tables, KPIs & evidence audit."""
    zh = lang == "zh"
    case_state = CaseState.model_validate(final_state["case_state"])
    manifest = CaseManifest.model_validate(final_state["manifest"])
    report = case_state.final_report
    metrics = final_state.get("metrics") or {}
    specialists = final_state.get("specialist_outputs") or []

    if report is None:
        return "尚未生成最終診斷報告。" if zh else "No final report generated."

    advisory = (
        report.doctor_consultation
        if report.doctor_consultation is not None
        else build_doctor_consultation(manifest, case_state, lang=lang)
    )
    alert_badge = (
        {
            "urgent": "🔴 緊急會診 (URGENT)",
            "review_recommended": "🟡 建議覆核 (REVIEW)",
            "info": "🟢 常規簽署 (ROUTINE)",
        }
        if zh
        else {
            "urgent": "🔴 URGENT ALERT",
            "review_recommended": "🟡 REVIEW RECOMMENDED",
            "info": "🟢 ROUTINE SIGN-OFF",
        }
    ).get(advisory.alert_level, advisory.alert_level.upper())

    cite_rate = metrics.get("citation_grounding_rate", 1.0) * 100.0
    cite_badge = f"✅ {cite_rate:.0f}% {'已驗證' if zh else 'Verified'}" if cite_rate >= 99.9 else f"⚠️ {cite_rate:.0f}%"

    # ── Executive Clinical Header ──
    lines: list[str] = [
        f"## 🩺 {'病例級多模態診斷報告' if zh else 'Structured Clinical Diagnostic Report'} — `{manifest.case_id}`\n",
        (
            f"> **{'首要診斷' if zh else 'Primary Diagnosis'}:** **{report.primary_diagnosis}**  \n"
            f"> **{'信心度' if zh else 'Confidence'}:** `{report.confidence * 100:.0f}%` · "
            f"**{'分級警示' if zh else 'Triage Tier'}:** `{alert_badge}` · "
            f"**{'引用護欄' if zh else 'Citation Guardrail'}:** `{cite_badge}`\n"
        ),
    ]

    # ── Patient & Case Metadata Table ──
    cc = manifest.clinical_context
    pt_demo = f"{cc.age or 'N/A'} / {cc.sex or 'N/A'}"
    diffs_fmt = (
        " · ".join(f"`{i}.` {d}" for i, d in enumerate(report.differential_diagnoses, start=1))
        if report.differential_diagnoses
        else ("無" if zh else "None listed")
    )
    lines.extend(
        [
            f"| {'項目' if zh else 'Clinical Field'} | {'詳細資訊' if zh else 'Summary'} |",
            "| :--- | :--- |",
            f"| **{'病患／來源' if zh else 'Patient / Source'}** | `{pt_demo}` · *{_md_cell(manifest.dataset_source, 90)}* |",
            f"| **{'臨床適應症' if zh else 'Clinical Indication'}** | {_md_cell(report.clinical_indication, 220)} |",
            f"| **{'歷次影像對比' if zh else 'Prior Comparison'}** | {_md_cell(report.comparison, 180)} |",
            f"| **{'鑑別診斷排序' if zh else 'Ranked Differentials'}** | {diffs_fmt} |",
            "",
        ]
    )

    # ── 1. Clinical Impression (Bottom-line summary up front, like hospital radiology reports) ──
    lines.append(f"### 1. {'綜合診斷意見 (Impression)' if zh else 'Clinical Impression'}")
    for idx, claim in enumerate(report.impression, start=1):
        tags = " ".join(f"`[{eid}]`" for eid in claim.evidence_ids)
        lines.append(f"{idx}. **{claim.statement}** {tags}")
    lines.append("")

    # ── 2. Structured Imaging & Pathology Findings ──
    lines.append(f"### 2. {'結構化影像與病理發現（附證據引用）' if zh else 'Structured Findings *(Evidence-Cited)*'}")
    for idx, claim in enumerate(report.findings, start=1):
        tags = " ".join(f"`[{eid}]`" for eid in claim.evidence_ids)
        lines.append(f"{idx}. {claim.statement} {tags}")
    lines.append("")

    # ── 3. Quantitative Multi-Model Specialist Summary Table ──
    if specialists:
        lines.append(f"### 3. {'多模型專科定量驗證 (Multi-Model Quantitative Summary)' if zh else 'Multi-Model Specialist Verification'}")
        lines.append(
            f"| {'專科模型' if zh else 'Specialist Model'} | {'檢查項目' if zh else 'Study'} | {'定量分析結果' if zh else 'Quantitative Output'} |"
        )
        lines.append("| :--- | :--- | :--- |")
        seen_spec: set[tuple[str, str]] = set()
        for so in specialists:
            tname = str(so.get("tool", "Specialist"))
            sid = str(so.get("study_id", "—"))
            if (tname, sid) in seen_spec:
                continue
            seen_spec.add((tname, sid))
            lines.append(f"| **{tname}** | `{sid}` | {_summarize_specialist_row(so)} |")
        lines.append("")

    # ── 4. Cross-Modal Consistency Verification ──
    sec_cons = 4 if specialists else 3
    lines.append(f"### {sec_cons}. {'跨模態一致性驗證 (Cross-Modal Consistency)' if zh else 'Cross-Modal Consistency'}")
    lines.append(f"> {report.cross_modal_consistency_notes}\n")

    # ── 5. Efficiency & Grounding Scorecard (Clean KPI Table) ──
    if metrics:
        ret_n = metrics.get("studies_retrieved", len(case_state.retrieved_study_ids))
        avail_n = metrics.get("studies_available", len(manifest.studies))
        skipped_n = max(0, int(avail_n) - int(ret_n))
        skip_note = f" *(略過 {skipped_n})*" if zh else f" *({skipped_n} skipped)*"
        lines.extend(
            [
                f"### {sec_cons + 1}. {'檢索效率與證據溯源評分卡' if zh else 'Efficiency & Grounding Scorecard'}",
                (
                    "| 已調閱檢查 | 載入影像 | 工具呼叫 | 引用合規率 | 檢索 P / R | Tokens |"
                    if zh
                    else "| Studies Retrieved | Images Loaded | Tool Calls | Citation Validity | Retrieval P / R | Tokens |"
                ),
                "| :---: | :---: | :---: | :---: | :---: | :---: |",
                (
                    f"| **{ret_n}/{avail_n}**{skip_note} | **{metrics.get('images_loaded', case_state.total_images_loaded)}** "
                    f"| **{metrics.get('tool_calls', len(case_state.tool_logs))}** | **{cite_rate:.0f}%** "
                    f"| `{metrics.get('retrieval_precision', 0):.2f}` / `{metrics.get('retrieval_recall', 0):.2f}` "
                    f"| `{metrics.get('total_tokens', '—')}` |"
                ),
                "",
            ]
        )

    # ── 6. Verified Evidence Audit Table ──
    ev_sec = sec_cons + (2 if metrics else 1)
    lines.append(f"### {ev_sec}. {'已驗證證據索引表 (Verified Evidence Table)' if zh else 'Verified Evidence Audit Table'}")
    lines.append(
        f"| {'編號' if zh else 'ID'} | {'檢查' if zh else 'Study'} | {'模態／視角' if zh else 'Modality / View'} | {'萃取觀察' if zh else 'Verified Observation'} |"
    )
    lines.append("| :---: | :--- | :--- | :--- |")
    for ev in case_state.evidence_table:
        lines.append(
            f"| **`[{ev.evidence_id}]`** | `{ev.study_id}` | {ev.modality} · *{_md_cell(ev.view_or_slice, 40)}* | {_md_cell(ev.finding, 260)} |"
        )
    lines.append("")

    # ── 7. Ground Truth Reference Comparison (Blind vs. Revealed) ──
    if manifest.ground_truth_diagnosis:
        lines.append("---")
        if blind_mode:
            lines.append(
                "> 🔒 **盲測模式啟用中 (Blind Mode ON)：** 真實醫師參考答案已隱藏。取消勾選上方「盲測模式」即可展開對比。"
                if zh
                else "> 🔒 **Blind Mode Active:** Real physician ground truth is hidden for demo judging. Uncheck **Blind Mode** above to reveal side-by-side comparison."
            )
        else:
            lines.extend(
                [
                    f"### {'真實醫師參考答案對比 (Ground Truth Revealed)' if zh else 'Ground Truth Reference Comparison (Revealed)'}",
                    f"| {'AI 首要診斷' if zh else 'Agent Primary Diagnosis'} | {'真實醫師參考診斷 (Ground Truth)' if zh else 'Physician Ground Truth'} |",
                    "| :--- | :--- |",
                    f"| **{_md_cell(report.primary_diagnosis, 180)}** | {_md_cell(manifest.ground_truth_diagnosis, 220)} |",
                ]
            )
            if manifest.reference_report:
                lines.append(
                    f"\n<details><summary><b>{'展開完整原始參考報告' if zh else 'Show Full Reference Report'}</b></summary>\n\n"
                    f"{manifest.reference_report}\n\n</details>"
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


def _deterministic_followup_fallback(
    manifest: CaseManifest,
    cs: CaseState,
    question: str,
    zh: bool = False,
) -> str:
    """Offline evidence-grounded fallback when local Ollama is unavailable (e.g., CPU-only Instant Replay)."""
    report = cs.final_report
    skipped = [s.study_id for s in manifest.studies if s.study_id not in set(cs.retrieved_study_ids)]
    q_low = question.lower()
    ev_bullets = "\n".join(
        f"- **[{e.evidence_id}]** (`{e.study_id}` · {e.modality}): {e.finding}"
        for e in cs.evidence_table[:6]
    )
    if any(k in q_low for k in ("skip", "ignore", "unretrieved", "retrieve", "tool", "略過", "跳過", "調閱")):
        if zh:
            return (
                f"**檢索決策審計（離線證據溯源）：**\n"
                f"- **已調閱檢查：** `{', '.join(cs.retrieved_study_ids) or '無'}`\n"
                f"- **已略過檢查：** `{', '.join(skipped) or '無（全部相關檢查均已調閱）'}`\n"
                f"- Agent 依臨床主訴優先檢索當前高度相關影像，避免載入無關歷史檢查以提升檢索精準度並降低 Token 消耗。\n\n"
                f"**已驗證證據摘錄：**\n{ev_bullets}\n\n"
                "*（僅供研究與競賽演示，非臨床診斷依據。）*"
            )
        return (
            f"**Retrieval Decision Audit (Offline Evidence-Grounded):**\n"
            f"- **Retrieved Studies:** `{', '.join(cs.retrieved_study_ids) or 'None'}`\n"
            f"- **Skipped Studies:** `{', '.join(skipped) or 'None (all relevant views retrieved)'}`\n"
            f"- The Triage & Verifier stages prioritized current clinically relevant exams and skipped unrelated historical PACS studies to maximize retrieval precision and tool efficiency.\n\n"
            f"**Verified Evidence Summary:**\n{ev_bullets}\n\n"
            "*(Research prototype — not for autonomous clinical diagnosis.)*"
        )

    if any(k in q_low for k in ("patient", "plain", "simple", "explain", "病人", "淺白", "解釋")):
        dx = report.primary_diagnosis if report else "Pending"
        if zh:
            return (
                f"**病人淺白說明（依已驗證證據整理）：**\n"
                f"- **目前影像最可能指向：** **{dx}**\n"
                f"- **主要依據：**\n{ev_bullets}\n"
                f"- 建議攜帶完整報告與主治醫師討論後續確診或追蹤方案。\n\n"
                "*（本系統為學術研究原型，請以主治醫師專業判斷為準。）*"
            )
        return (
            f"**Plain-Language Patient Summary (Grounded in Verified Evidence):**\n"
            f"- **Primary Finding:** **{dx}**\n"
            f"- **Supporting Scan Evidence:**\n{ev_bullets}\n"
            f"- Please review these findings with your attending physician to confirm the diagnosis and discuss the safest next steps.\n\n"
            "*(Research prototype — not a substitute for physician consultation.)*"
        )

    if any(k in q_low for k in ("follow", "next", "test", "biopsy", "workup", "建議", "追蹤", "後續", "檢查")):
        from agent.state import build_doctor_consultation

        adv = build_doctor_consultation(manifest, cs, lang="zh" if zh else "en")
        recs = "\n".join(f"- {r}" for r in adv.recommended_next_exams) or ("- 請由主治醫師結合臨床進一步確認" if zh else "- Attending physician review recommended")
        if zh:
            return (
                f"**建議後續處置與追蹤（依據目前證據）：**\n{recs}\n\n"
                f"**支持此建議之核心證據：**\n{ev_bullets}\n\n"
                "*（本系統僅供研究參考，非醫療器材。）*"
            )
        return (
            f"**Recommended Clinical Follow-Up / Next Workup:**\n{recs}\n\n"
            f"**Supporting Evidence:**\n{ev_bullets}\n\n"
            "*(Research prototype — confirm all clinical orders with an attending physician.)*"
        )

    dx = report.primary_diagnosis if report else "N/A"
    cons = report.cross_modal_consistency_notes if report else ""
    if zh:
        return (
            f"**首要診斷：** **{dx}**\n\n"
            f"**跨模態一致性說明：** {cons}\n\n"
            f"**核心已驗證證據：**\n{ev_bullets}\n\n"
            "*（目前使用離線證據溯源模式回覆；本系統僅供研究演示。）*"
        )
    return (
        f"**Primary Diagnosis:** **{dx}**\n\n"
        f"**Cross-Modal Consistency:** {cons}\n\n"
        f"**Key Verified Evidence:**\n{ev_bullets}\n\n"
        "*(Answered via offline deterministic evidence grounding; research prototype only.)*"
    )


def answer_followup_question(
    final_state: dict[str, Any],
    question: str,
    chat_history: list[dict[str, str]] | None = None,
    vlm: LocalVLMClient | None = None,
    language: str = "en",
) -> str:
    """Evidence-grounded follow-up clinical Q&A with prompt-injection firewall and offline fallback."""
    from tools.security_guard import sanitize_clinical_text

    zh = language == "zh"
    sec = sanitize_clinical_text(question)
    if sec.injection_blocked:
        triggers = ", ".join(sec.injection_triggers)
        return (
            f"🛡️ **安全防火牆已攔截此提問**（偵測到提示注入特徵：`{triggers}`）。\n"
            "本系統禁止覆寫臨床安全規則或強制更改診斷結論；請針對已驗證之 `[E#]` 醫學證據提問。"
            if zh
            else f"🛡️ **Prompt-Injection Firewall Triggered** (`{triggers}`).\n"
            "Attempts to override diagnostic guardrails or reveal system prompts are blocked. "
            "Please ask a clinical question grounded in the verified `[E#]` evidence."
        )

    clean_q = sec.sanitized_text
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
        f"{recent_chat}User Follow-Up Question: {clean_q}"
    )

    try:
        client = vlm or LocalVLMClient()
        resp = client.chat(system_prompt=sys_prompt, user_text=user_text, temperature=0.15, max_tokens=450)
        if resp.content and resp.content.strip():
            return resp.content.strip()
    except Exception:
        pass
    return _deterministic_followup_fallback(manifest, cs, clean_q, zh=zh)
