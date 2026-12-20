"""Full 6-metric evaluation suite for Track (9): Accuracy, Report Quality, Retrieval, Consistency, Grounding, Efficiency."""

from __future__ import annotations

import json
from typing import Any

from agent.llm_backend import LocalVLMClient, parse_json_lenient
from agent.state import CaseManifest, CaseState


def compute_retrieval_metrics(manifest: CaseManifest, state: CaseState) -> dict[str, float]:
    """Compute Precision, Recall, and F1 of retrieved studies against required_evidence_ids."""
    required = set(manifest.required_evidence_ids)
    retrieved = set(state.retrieved_study_ids)

    if not required:
        return {"retrieval_precision": 1.0, "retrieval_recall": 1.0, "retrieval_f1": 1.0}
    if not retrieved:
        return {"retrieval_precision": 0.0, "retrieval_recall": 0.0, "retrieval_f1": 0.0}

    tp = len(required & retrieved)
    precision = tp / len(retrieved)
    recall = tp / len(required)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "retrieval_precision": round(precision, 4),
        "retrieval_recall": round(recall, 4),
        "retrieval_f1": round(f1, 4),
    }


def compute_citation_grounding(state: CaseState) -> dict[str, float]:
    """Verify what fraction of report claims cite valid retrieved evidence IDs."""
    if state.final_report is None:
        return {"citation_grounding_rate": 0.0, "total_claims": 0}

    valid_ids = {item.evidence_id for item in state.evidence_table}
    all_claims = list(state.final_report.findings) + list(state.final_report.impression)
    if not all_claims:
        return {"citation_grounding_rate": 0.0, "total_claims": 0}

    grounded = sum(
        1 for claim in all_claims if claim.evidence_ids and all(eid in valid_ids for eid in claim.evidence_ids)
    )
    return {
        "citation_grounding_rate": round(grounded / len(all_claims), 4),
        "total_claims": len(all_claims),
    }


def compute_efficiency_metrics(state: CaseState) -> dict[str, float | int]:
    """Summarize tool invocation count, images loaded, and token usage."""
    total_latency_ms = sum(log.latency_ms for log in state.tool_logs)
    return {
        "tool_calls": len(state.tool_logs),
        "tool_rounds": state.tool_rounds_used,
        "images_loaded": state.total_images_loaded,
        "total_tokens": state.total_prompt_tokens + state.total_completion_tokens,
        "tool_latency_ms": round(total_latency_ms, 1),
    }


def compute_normalized_efficiency(manifest: CaseManifest, state: CaseState) -> float:
    """Normalized [0, 1] image efficiency score rewarding minimal image loads vs. naive dump-all."""
    # Naive baseline loads 6 slices per 3D CT + 1 image per 2D study
    naive_images = sum(6 if (s.num_slices and s.num_slices > 1) else 1 for s in manifest.studies)
    naive_images = max(1, naive_images)
    loaded = max(1, state.total_images_loaded)
    # 1.0 if loaded <= required (or <= 1/2 naive on CT), smoothly decays as loaded approaches/exceeds naive
    ratio = loaded / naive_images
    score = max(0.0, min(1.0, 1.25 - 0.75 * ratio))
    return round(score, 4)


def judge_clinical_quality(
    manifest: CaseManifest,
    state: CaseState,
    judge_client: LocalVLMClient,
) -> dict[str, Any]:
    """Blind clinical LLM-as-a-Judge scoring Diagnosis Accuracy, Report Quality, and Cross-Modal Consistency (0..1)."""
    report = state.final_report
    if report is None:
        return {
            "diagnosis_accuracy": 0.0,
            "report_quality": 0.0,
            "cross_modal_consistency": 0.0,
            "semantic_evidence_support": 0.0,
            "judge_rationale": "No report produced.",
        }

    findings_text = "\n".join(f"- {c.statement} [{','.join(c.evidence_ids)}]" for c in report.findings)
    impression_text = "\n".join(f"- {c.statement} [{','.join(c.evidence_ids)}]" for c in report.impression)
    evidence_text = "\n".join(
        f"- [{e.evidence_id}] ({e.study_id}/{e.modality}): {e.finding}" for e in state.evidence_table
    )

    judge_sys = (
        "You are an impartial, strict medical board evaluator grading a blind AI-generated radiology/pathology report "
        "against the ground-truth case reference. Grade each of the 4 dimensions strictly on an integer scale from 0 to 5 "
        "(reserve 5 ONLY for truly exemplary, error-free clinical output):\n"
        "1. diagnosis_score (0-5): Clinical match between predicted primary/differential diagnoses and ground truth "
        "(5=exact/clinically equivalent; 4=correct major condition/category; 3=partially right or in top differentials; "
        "2=related organ/syndrome; 1=mostly wrong; 0=completely wrong/normal when severely abnormal or vice versa).\n"
        "2. report_quality_score (0-5): Clinical structure (indication, structured findings, impression), pertinent negatives, "
        "conciseness, alignment with reference findings, and absence of hallucinated claims.\n"
        "3. cross_modal_consistency_score (0-5): Rigorous synthesis and logical agreement across clinical history, all retrieved "
        "views/modalities/timepoints, findings, and impression (deduct points for contradictions, ignoring a retrieved modality, "
        "or failing to reconcile conflicting evidence).\n"
        "4. evidence_support_score (0-5): Semantic faithfulness between EVERY claim in Findings/Impression and the exact [E#] "
        "Retrieved Evidence entry it cites (5=every claim is strictly, directly supported by its cited [E#] with zero overstatement; "
        "4=nearly all claims strongly supported with minor clinical phrasing extrapolation; 3=partially supported or relies on "
        "generic/broad citations; 2=weak/indirect link or mismatched [E#]; 1=mostly unsupported; 0=no valid citations, fabricated, or contradicts evidence).\n\n"
        "Return STRICT JSON ONLY:\n"
        '{"diagnosis_score": 4, "report_quality_score": 4, "cross_modal_consistency_score": 4, "evidence_support_score": 4, "rationale": "1-2 sentences"}'
    )
    judge_user = (
        f"=== GROUND TRUTH REFERENCE ===\n"
        f"Patient History: {manifest.clinical_context.history}\n"
        f"Ground Truth Diagnosis / Labels: {manifest.ground_truth_diagnosis or 'N/A'}\n"
        f"Reference Report / Captions:\n{manifest.reference_report or 'N/A'}\n\n"
        f"=== CANDIDATE SYSTEM OUTPUT (BLIND) ===\n"
        f"Primary Diagnosis: {report.primary_diagnosis}\n"
        f"Differentials: {report.differential_diagnoses}\n"
        f"Findings:\n{findings_text}\n"
        f"Impression:\n{impression_text}\n"
        f"Cross-Modal Consistency Notes: {report.cross_modal_consistency_notes}\n"
        f"Retrieved Evidence Logged:\n{evidence_text}\n"
        f"Unresolved Conflicts Flagged: {state.unresolved_conflicts}"
    )

    resp = judge_client.chat(
        system_prompt=judge_sys,
        user_text=judge_user,
        temperature=0.0,
        max_tokens=300,
        json_mode=True,
    )
    parsed = parse_json_lenient(resp.content)

    def _norm(key: str) -> float:
        val = parsed.get(key, 2.5)
        try:
            f = max(0.0, min(5.0, float(val)))
        except Exception:
            f = 2.5
        return round(f / 5.0, 4)

    return {
        "diagnosis_accuracy": _norm("diagnosis_score"),
        "report_quality": _norm("report_quality_score"),
        "cross_modal_consistency": _norm("cross_modal_consistency_score"),
        "semantic_evidence_support": _norm("evidence_support_score"),
        "judge_rationale": str(parsed.get("rationale", ""))[:240],
    }
