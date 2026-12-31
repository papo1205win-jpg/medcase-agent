"""Resumable 3-way Track (9) ablation runner: Dump-All VLM vs. Vanilla ReAct vs. MedCase-Agent (5-Stage)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.baselines import run_dump_all_baseline, run_vanilla_react_baseline
from agent.graph import run_case_diagnosis
from agent.llm_backend import LocalVLMClient
from agent.state import CaseManifest, CaseState
from eval.metrics import compute_normalized_efficiency, judge_clinical_quality

CASES_DIR = ROOT / "data" / "cases"
OUTPUTS_DIR = ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

METHODS = ["dump_all_vlm", "vanilla_react", "medcase_5stage"]
METHOD_LABELS = {
    "dump_all_vlm": "Baseline 1: Dump-All VLM",
    "vanilla_react": "Baseline 2: Vanilla ReAct",
    "medcase_5stage": "Ours: MedCase-Agent (5-Stage)",
}


def discover_benchmark_cases(limit: int | None = None) -> list[Path]:
    """Return sorted real case directories (excludes text-only sample_case_*)."""
    dirs = [
        p
        for p in sorted(CASES_DIR.iterdir())
        if p.is_dir() and (p / "case.json").exists() and not p.name.startswith("sample_")
    ]
    # Keep only cases that have at least one real file on disk
    valid: list[Path] = []
    for d in dirs:
        manifest = CaseManifest.model_validate_json((d / "case.json").read_text(encoding="utf-8"))
        if any((d / s.file_path).exists() for s in manifest.studies):
            valid.append(d)
    return valid[:limit] if limit else valid


def infer_scenario(manifest: CaseManifest) -> str:
    req_set = set(manifest.required_evidence_ids)
    core_studies = [s for s in manifest.studies if not req_set or s.study_id in req_set]
    dates = {s.exam_date for s in core_studies if s.exam_date}
    if len(dates) >= 2:
        return "Temporal-Longitudinal"
    mods = {s.modality for s in core_studies}
    if "Pathology" in mods:
        return "Imaging+Pathology"
    if any(s.modality == "CT" and (s.num_slices or 0) > 1 for s in core_studies):
        return "3D-CT"
    ct_phases = {
        s.view_or_phase.lower()
        for s in core_studies
        if s.modality == "CT" and s.view_or_phase
    }
    if len(ct_phases) >= 2 and any(
        k in ph for ph in ct_phases for k in ("arterial", "venous", "portal", "contrast", "delayed", "phase")
    ):
        return "Multi-Phase-CT"
    if "CXR" in mods:
        return "Multi-View-CXR"
    if manifest.case_id.startswith("fracture_"):
        return "Bone-Fracture-XRay"
    if manifest.case_id.startswith("knee_"):
        return "Knee-Osteoporosis-XRay"
    return "Multi-Modal"


def load_checkpoint(jsonl_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    if not jsonl_path.exists():
        return records
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        records[(rec["case_id"], rec["method"])] = rec
    return records


def save_checkpoint(jsonl_path: Path, records: dict[tuple[str, str], dict[str, Any]]) -> None:
    lines = [json.dumps(rec, ensure_ascii=False) for rec in records.values()]
    jsonl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def run_single_method(method: str, case_dir: Path, vlm: LocalVLMClient) -> dict[str, Any]:
    t0 = time.perf_counter()
    if method == "dump_all_vlm":
        res = run_dump_all_baseline(case_dir=case_dir, vlm=vlm)
    elif method == "vanilla_react":
        res = run_vanilla_react_baseline(case_dir=case_dir, vlm=vlm, max_steps=3)
    elif method == "medcase_5stage":
        tmp_art = Path(tempfile.mkdtemp(prefix=f"eval_{case_dir.name}_"))
        res = run_case_diagnosis(case_dir=case_dir, artifacts_dir=tmp_art, vlm=vlm)
    else:
        raise ValueError(f"Unknown method: {method}")
    elapsed_s = round(time.perf_counter() - t0, 2)
    res.setdefault("metrics", {})["elapsed_s"] = elapsed_s
    return res


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def write_summary_tables(
    records: list[dict[str, Any]],
    summary_md_path: Path,
    by_scenario_md_path: Path,
    csv_path: Path,
) -> str:
    # 1. Granular CSV
    csv_fields = [
        "case_id",
        "scenario",
        "method",
        "diagnosis_accuracy",
        "report_quality",
        "retrieval_precision",
        "retrieval_recall",
        "retrieval_f1",
        "cross_modal_consistency",
        "semantic_evidence_support",
        "citation_grounding_rate",
        "efficiency_score",
        "images_loaded",
        "tool_calls",
        "total_tokens",
        "elapsed_s",
        "primary_diagnosis",
        "ground_truth",
        "judge_rationale",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in csv_fields})

    # 2. Overall 6-Metric Ablation Table
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_method[r["method"]].append(r)

    unique_cases = sorted({r["case_id"] for r in records})
    lines = [
        f"# Track (9) 6-Metric Ablation Study ({len(unique_cases)} Real Open-Access Cases)",
        "",
        "| Method | Diag. Acc. | Report Qual. | Retr. Prec. | Retr. Rec. | Retr. F1 | Cross-Modal Consist. | Sem. Evidence Support | Cite Valid. (Guardrail) | Avg Images | Avg Tools | Avg Tokens | Eff. Score |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in METHODS:
        rows = by_method.get(m, [])
        if not rows:
            continue
        lines.append(
            f"| **{METHOD_LABELS[m]}** "
            f"| {_mean([r['diagnosis_accuracy'] for r in rows])*100:.1f}% "
            f"| {_mean([r['report_quality'] for r in rows])*100:.1f}% "
            f"| {_mean([r['retrieval_precision'] for r in rows])*100:.1f}% "
            f"| {_mean([r['retrieval_recall'] for r in rows])*100:.1f}% "
            f"| {_mean([r['retrieval_f1'] for r in rows])*100:.1f}% "
            f"| {_mean([r['cross_modal_consistency'] for r in rows])*100:.1f}% "
            f"| {_mean([r.get('semantic_evidence_support', 0.0) for r in rows])*100:.1f}% "
            f"| {_mean([r['citation_grounding_rate'] for r in rows])*100:.1f}% "
            f"| {_mean([r['images_loaded'] for r in rows]):.2f} "
            f"| {_mean([r['tool_calls'] for r in rows]):.2f} "
            f"| {_mean([r['total_tokens'] for r in rows]):.0f} "
            f"| {_mean([r['efficiency_score'] for r in rows])*100:.1f}% |"
        )

    summary_md = "\n".join(lines) + "\n"
    summary_md_path.write_text(summary_md, encoding="utf-8")

    # 3. Breakdown by Scenario (CXR / 3D-CT / Imaging+Pathology)
    scen_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    scenarios = sorted({r["scenario"] for r in records})
    for r in records:
        scen_groups[(r["scenario"], r["method"])].append(r)

    s_lines = [
        f"# Track (9) Breakdown by Modality Scenario ({len(unique_cases)} Cases)",
        "",
        "| Scenario | Method | Cases | Diag. Acc. | Report Qual. | Retr. Prec. | Retr. F1 | Consistency | Sem. Support | Cite Valid. | Avg Images |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sc in scenarios:
        for m in METHODS:
            rows = scen_groups.get((sc, m), [])
            if not rows:
                continue
            s_lines.append(
                f"| {sc} | {METHOD_LABELS[m]} | {len(rows)} "
                f"| {_mean([r['diagnosis_accuracy'] for r in rows])*100:.1f}% "
                f"| {_mean([r['report_quality'] for r in rows])*100:.1f}% "
                f"| {_mean([r['retrieval_precision'] for r in rows])*100:.1f}% "
                f"| {_mean([r['retrieval_f1'] for r in rows])*100:.1f}% "
                f"| {_mean([r['cross_modal_consistency'] for r in rows])*100:.1f}% "
                f"| {_mean([r.get('semantic_evidence_support', 0.0) for r in rows])*100:.1f}% "
                f"| {_mean([r['citation_grounding_rate'] for r in rows])*100:.1f}% "
                f"| {_mean([r['images_loaded'] for r in rows]):.2f} |"
            )

    by_scenario_md_path.write_text("\n".join(s_lines) + "\n", encoding="utf-8")
    return summary_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track (9) 3-way ablation benchmark.")
    parser.add_argument("--limit", type=int, default=None, help="Max number of cases to evaluate.")
    parser.add_argument("--judge-model", type=str, default="qwen2.5-coder:14b", help="Ollama judge model.")
    parser.add_argument("--reset", action="store_true", help="Ignore existing checkpoint and re-run from scratch.")
    args = parser.parse_args()

    cases = discover_benchmark_cases(limit=args.limit)
    print(f"Discovered {len(cases)} real benchmark cases: {[c.name for c in cases]}", flush=True)
    if not cases:
        print("No cases found in data/cases/. Run data/scripts/build_benchmark.py first.")
        sys.exit(1)

    ckpt_path = OUTPUTS_DIR / "benchmark_checkpoint.jsonl"
    if args.reset and ckpt_path.exists():
        ckpt_path.unlink()
    records_map = load_checkpoint(ckpt_path)

    # Phase 1: Inference pass (keeps qwen2.5vl:7b warm in VRAM — zero model swapping!)
    vlm = LocalVLMClient()
    print(f"\n=== Phase 1: Running 3 Systems on {len(cases)} Cases (VLM={vlm.model}) ===", flush=True)
    for idx, cdir in enumerate(cases, start=1):
        cid = cdir.name
        manifest = CaseManifest.model_validate_json((cdir / "case.json").read_text(encoding="utf-8"))
        scenario = infer_scenario(manifest)
        for m in METHODS:
            if (cid, m) in records_map and records_map[(cid, m)].get("case_state"):
                print(f"  [{idx}/{len(cases)}] {cid} | {m:<14} -> CACHED", flush=True)
                continue
            print(f"  [{idx}/{len(cases)}] {cid} ({scenario}) | {m:<14} -> running...", flush=True)
            res = run_single_method(m, cdir, vlm=vlm)
            cs = CaseState.model_validate(res["case_state"])
            met = res["metrics"]
            eff_score = compute_normalized_efficiency(manifest, cs)
            rec = {
                "case_id": cid,
                "scenario": scenario,
                "method": m,
                "retrieval_precision": met["retrieval_precision"],
                "retrieval_recall": met["retrieval_recall"],
                "retrieval_f1": met["retrieval_f1"],
                "citation_grounding_rate": met["citation_grounding_rate"],
                "images_loaded": met["images_loaded"],
                "tool_calls": met["tool_calls"],
                "total_tokens": met["total_tokens"],
                "elapsed_s": met["elapsed_s"],
                "efficiency_score": eff_score,
                "primary_diagnosis": cs.final_report.primary_diagnosis if cs.final_report else "",
                "ground_truth": manifest.ground_truth_diagnosis or "",
                "manifest": manifest.model_dump(),
                "case_state": cs.model_dump(),
                "judged": False,
            }
            records_map[(cid, m)] = rec
            save_checkpoint(ckpt_path, records_map)
            print(
                f"      done ({rec['elapsed_s']:.1f}s) | imgs={rec['images_loaded']} | "
                f"retr_F1={rec['retrieval_f1']:.2f} | ground={rec['citation_grounding_rate']*100:.0f}% | "
                f"dx={rec['primary_diagnosis'][:55]}",
                flush=True,
            )

    # Phase 2: Blind Clinical Judge pass (loads judge model ONCE for all records)
    judge_client = LocalVLMClient(model=args.judge_model)
    print(f"\n=== Phase 2: Blind Clinical Judging (Judge={judge_client.model}) ===", flush=True)
    target_keys = [(c.name, m) for c in cases for m in METHODS if (c.name, m) in records_map]
    for j_idx, key in enumerate(target_keys, start=1):
        rec = records_map[key]
        if rec.get("judged") and "semantic_evidence_support" in rec:
            continue
        manifest = CaseManifest.model_validate(rec["manifest"])
        cs = CaseState.model_validate(rec["case_state"])
        try:
            scores = judge_clinical_quality(manifest, cs, judge_client)
        except Exception as exc:
            print(f"  [WARN] Judge {judge_client.model} failed ({exc}); falling back to {vlm.model}", flush=True)
            judge_client = vlm
            scores = judge_clinical_quality(manifest, cs, judge_client)
        rec.update(scores)
        rec["judged"] = True
        save_checkpoint(ckpt_path, records_map)
        print(
            f"  [{j_idx}/{len(target_keys)}] {key[0]} | {key[1]:<14} -> "
            f"diag={rec['diagnosis_accuracy']*100:.0f}% qual={rec['report_quality']*100:.0f}% "
            f"consist={rec['cross_modal_consistency']*100:.0f}% sem={rec['semantic_evidence_support']*100:.0f}%",
            flush=True,
        )

    # Phase 3: Write competition Markdown & CSV tables
    active_records = [records_map[k] for k in target_keys]
    summary_md = write_summary_tables(
        active_records,
        OUTPUTS_DIR / "ablation_summary.md",
        OUTPUTS_DIR / "ablation_by_modality.md",
        OUTPUTS_DIR / "per_case_results.csv",
    )
    print("\n" + summary_md, flush=True)
    print(f"Saved tables to {OUTPUTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
