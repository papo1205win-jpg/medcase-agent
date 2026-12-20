"""Verify interactive 3D viewer & pre-cache real CT marching-cubes meshes for all cases."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.state import CaseManifest
from demo.app import build_demo, list_available_cases, load_case_view
from tools.viewer_3d import build_case_3d_figure

CASES_DIR = ROOT / "data" / "cases"
CKPT = ROOT / "outputs" / "benchmark_checkpoint.jsonl"


def main() -> None:
    # Load real 5-stage completed states from the 15-case ablation run
    completed: dict[str, dict] = {}
    if CKPT.exists():
        for line in CKPT.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("method") == "medcase_5stage":
                completed[r["case_id"]] = r

    cases = [c for c in list_available_cases() if not c.startswith("sample_")]
    print(f"Testing 3D viewer across {len(cases)} real cases:\n")
    for cid in cases:
        cdir = CASES_DIR / cid
        manifest = CaseManifest.model_validate_json((cdir / "case.json").read_text(encoding="utf-8"))
        t0 = time.perf_counter()
        fig = build_case_3d_figure(cdir, manifest, final_state=completed.get(cid))
        dt = time.perf_counter() - t0
        trace_names = [tr.name for tr in fig.data]
        title = fig.layout.title.text.split("<br>")[0].replace("<b>", "").replace("</b>", "")
        print(f"  [OK] {cid:<14} ({dt:.2f}s) | traces={len(fig.data):2d} | {title} -> {trace_names[:4]}")

    # Verify Gradio app builds and load_case_view runs cleanly on all 3 modalities
    _ = build_demo()
    for sample_id in ("ct3d_002", "iuxray_002", "multicare_002"):
        if sample_id in cases:
            out = load_case_view(sample_id)
            assert out[3] is not None, f"3D figure missing for {sample_id}"
    print("\nALL 3D VIEWER & GRADIO CHECKS PASSED!")


if __name__ == "__main__":
    main()
