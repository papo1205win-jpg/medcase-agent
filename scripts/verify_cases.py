"""Verify all downloaded cases in data/cases/ and test Gradio loader + CT montage preview."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.state import CaseManifest
from demo.app import list_available_cases, load_case_view

CASES_DIR = ROOT / "data" / "cases"


def main() -> None:
    cases = list_available_cases()
    print(f"Found {len(cases)} cases in {CASES_DIR}: {cases}\n")
    real_count = 0
    for cid in cases:
        cdir = CASES_DIR / cid
        manifest = CaseManifest.model_validate_json((cdir / "case.json").read_text(encoding="utf-8"))
        summary, catalog_json, gallery = load_case_view(cid)
        existing_files = [
            f"{s.file_path} ({(cdir / s.file_path).stat().st_size // 1024} KB)"
            for s in manifest.studies
            if (cdir / s.file_path).exists()
        ]
        if existing_files:
            real_count += 1
        print(f"- {cid:<16} | source={manifest.dataset_source}")
        print(f"    studies={len(manifest.studies)} | files_on_disk={existing_files} | gallery_previews={len(gallery)}")
        print(f"    ground_truth={manifest.ground_truth_diagnosis}")
    print(f"\nVerified {real_count} real medical cases with image/volume files on disk.")


if __name__ == "__main__":
    main()
