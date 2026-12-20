"""Build longitudinal multi-timepoint (Prior vs. Current exam) benchmark cases from real IU X-Ray images."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.state import CaseManifest, ClinicalContext, StudyItem

CASES_DIR = ROOT / "data" / "cases"


def build_temporal_cases() -> list[str]:
    specs = [
        {
            "case_id": "temporal_001",
            "prior_src": "iuxray_001",
            "curr_src": "iuxray_005",
            "prior_date": "2025-04-10",
            "curr_date": "2026-12-10",
            "chief_complaint": "Worsening dyspnea and chest discomfort; compare against April 2025 baseline CXR",
            "history": (
                "Follow-up chest radiograph to evaluate new-onset shortness of breath and suspected interval pulmonary "
                "abnormality compared with prior normal baseline study (2025-04-10)."
            ),
            "gt_dx": "New interval pulmonary atelectasis and lung opacity compared to normal prior baseline",
            "ref_rep": (
                "COMPARISON: 2025-04-10 baseline normal chest radiograph.\n"
                "FINDINGS: Interval development of pulmonary atelectasis and opacity compared to clear prior baseline. "
                "No pneumothorax.\n"
                "IMPRESSION: New pulmonary atelectasis/opacity since prior exam."
            ),
        },
        {
            "case_id": "temporal_002",
            "prior_src": "iuxray_004",
            "curr_src": "iuxray_003",
            "prior_date": "2025-03-15",
            "curr_date": "2026-12-12",
            "chief_complaint": "Progressive cough and hypoxemia; assess interval change from March 2025 baseline",
            "history": (
                "Longitudinal thoracic follow-up for progressive dyspnea and chronic cough. Prior baseline chest "
                "radiograph from March 2025 is available for temporal comparison."
            ),
            "gt_dx": "New interval pulmonary opacity, consolidation/fibrosis, and COPD/emphysema changes vs. normal prior baseline",
            "ref_rep": (
                "COMPARISON: 2025-03-15 baseline chest radiograph.\n"
                "FINDINGS: Marked interval progression with new pulmonary opacity, consolidation/fibrosis, and "
                "hyperinflation/emphysematous changes compared to clear baseline.\n"
                "IMPRESSION: Significant interval worsening with new parenchymal opacity and chronic obstructive changes."
            ),
        },
    ]

    saved: list[str] = []
    for sp in specs:
        pri_dir = CASES_DIR / sp["prior_src"]
        cur_dir = CASES_DIR / sp["curr_src"]
        if not ((pri_dir / "cxr_frontal.png").exists() and (cur_dir / "cxr_frontal.png").exists()):
            print(f"[SKIP] Missing source images for {sp['case_id']}")
            continue

        out_dir = CASES_DIR / sp["case_id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cur_dir / "cxr_frontal.png", out_dir / "cxr_current_frontal.png")
        shutil.copy2(cur_dir / "cxr_lateral.png", out_dir / "cxr_current_lateral.png")
        shutil.copy2(pri_dir / "cxr_frontal.png", out_dir / "cxr_prior_frontal.png")

        manifest = CaseManifest(
            case_id=sp["case_id"],
            dataset_source=f"IU-XRay Longitudinal Pair ({sp['prior_src']} -> {sp['curr_src']})",
            clinical_context=ClinicalContext(
                chief_complaint=sp["chief_complaint"],
                history=sp["history"],
                symptoms=["dyspnea", "interval progression assessment"],
            ),
            studies=[
                StudyItem(
                    study_id="CXR_CURRENT_FRONTAL",
                    modality="CXR",
                    view_or_phase="frontal_current",
                    exam_date=sp["curr_date"],
                    file_path="cxr_current_frontal.png",
                    description=f"Current frontal chest radiograph ({sp['curr_date']})",
                ),
                StudyItem(
                    study_id="CXR_CURRENT_LATERAL",
                    modality="CXR",
                    view_or_phase="lateral_current",
                    exam_date=sp["curr_date"],
                    file_path="cxr_current_lateral.png",
                    description=f"Current lateral chest radiograph ({sp['curr_date']})",
                ),
                StudyItem(
                    study_id="CXR_PRIOR_FRONTAL",
                    modality="CXR",
                    view_or_phase="frontal_prior",
                    exam_date=sp["prior_date"],
                    file_path="cxr_prior_frontal.png",
                    description=f"Prior baseline frontal chest radiograph ({sp['prior_date']})",
                ),
            ],
            ground_truth_diagnosis=sp["gt_dx"],
            reference_report=sp["ref_rep"],
            required_evidence_ids=["CXR_CURRENT_FRONTAL", "CXR_PRIOR_FRONTAL", "CXR_CURRENT_LATERAL"],
        )
        (out_dir / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        saved.append(sp["case_id"])
        print(f"Saved {sp['case_id']} ({sp['prior_date']} -> {sp['curr_date']})")

    return saved


if __name__ == "__main__":
    build_temporal_cases()
