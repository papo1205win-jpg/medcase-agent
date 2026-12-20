"""End-to-end live test of the 5-stage MedCase-Agent across CXR, 3D CT, and Imaging+Pathology."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.graph import run_case_diagnosis, save_trace_json

CASES_DIR = ROOT / "data" / "cases"
TRACES_DIR = ROOT / "demo" / "precomputed_traces"
TRACES_DIR.mkdir(parents=True, exist_ok=True)

HERO_CASES = ["iuxray_002", "ct3d_001", "multicare_001"]


def main() -> None:
    targets = sys.argv[1:] if len(sys.argv) > 1 else HERO_CASES
    for cid in targets:
        case_dir = CASES_DIR / cid
        if not (case_dir / "case.json").exists():
            print(f"[SKIP] {cid} not found", flush=True)
            continue
        print(f"\n{'='*65}\nRunning 5-Stage Agent on: {cid}\n{'='*65}", flush=True)
        t0 = time.perf_counter()
        artifacts_dir = TRACES_DIR / f"{cid}_artifacts"
        final_state = run_case_diagnosis(case_dir=case_dir, artifacts_dir=artifacts_dir)
        elapsed = time.perf_counter() - t0

        trace_file = TRACES_DIR / f"{cid}.json"
        save_trace_json(final_state, trace_file)

        report = final_state["case_state"]["final_report"]
        metrics = final_state["metrics"]
        tools_used = [log["tool_name"] for log in final_state["case_state"]["tool_logs"]]

        print(f"Elapsed:       {elapsed:.1f}s", flush=True)
        print(f"Tools called:  {tools_used}", flush=True)
        print(f"Retrieved:     {final_state['case_state']['retrieved_study_ids']} ({metrics['studies_retrieved']}/{metrics['studies_available']})", flush=True)
        print(f"Images loaded: {metrics['images_loaded']} | Tokens: {metrics['total_tokens']}", flush=True)
        print(f"Grounding:     {metrics['pre_guardrail_grounding_rate']*100:.0f}% -> {metrics['citation_grounding_rate']*100:.0f}%", flush=True)
        print(f"Retrieval P/R: {metrics['retrieval_precision']:.2f} / {metrics['retrieval_recall']:.2f}", flush=True)
        print(f"Primary Dx:    {report['primary_diagnosis']} (conf={report['confidence']:.2f})", flush=True)
        print(f"Ground Truth:  {final_state['manifest'].get('ground_truth_diagnosis')}", flush=True)
        print(f"Saved replay:  {trace_file}", flush=True)


if __name__ == "__main__":
    main()
