"""Add realistic historical PACS distractor studies (other anatomies/older exams) to 10 benchmark cases.

This turns Retrieval Precision into a genuine clinical selectivity stress-test: Dump-All VLM blindly loads
every scan in the patient's chart (including unrelated 2021-2022 exams from other body systems), while a
proactive Track (9) agent must read clinical history/symptoms first and skip irrelevant historical studies.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.state import CaseManifest, StudyItem

CASES_DIR = ROOT / "data" / "cases"

# Real open-access de-identified images already bundled in data/cases/ (reused strictly as other-organ historical PACS files)
DONOR_FILES = {
    "brain_mri": CASES_DIR / "multicare_001" / "img_01_mri.png",
    "lumbar_ct": CASES_DIR / "multicare_004" / "img_01_ct.png",
    "abdomen_ct": CASES_DIR / "multicare_003" / "img_01_ct.png",
    "sinus_ct": CASES_DIR / "longitudinal_001" / "current_ct.png",
    "routine_cxr": CASES_DIR / "iuxray_001" / "cxr_frontal.png",
}

# 10 cases spread across all 5 scenarios; ZERO giveaway words ("distractor"/"unrelated") — realistic hospital PACS metadata only!
PACS_ADDITIONS: dict[str, list[dict[str, str]]] = {
    "iuxray_002": [
        {
            "donor": "brain_mri",
            "study_id": "MRI_BRAIN_2022",
            "modality": "MRI",
            "view_or_phase": "brain_axial",
            "exam_date": "2022-04-12",
            "file_name": "pacs_prior_brain_mri_2022.png",
            "description": "Historical brain MRI (2022-04-12, outpatient migraine headache screening)",
        },
        {
            "donor": "lumbar_ct",
            "study_id": "CT_LUMBAR_2021",
            "modality": "CT",
            "view_or_phase": "lumbar_spine",
            "exam_date": "2021-09-18",
            "file_name": "pacs_prior_lumbar_ct_2021.png",
            "description": "Historical lumbar spine CT (2021-09-18, chronic lower back pain workup)",
        },
    ],
    "iuxray_003": [
        {
            "donor": "brain_mri",
            "study_id": "MRI_BRAIN_2021",
            "modality": "MRI",
            "view_or_phase": "brain_axial",
            "exam_date": "2021-11-03",
            "file_name": "pacs_prior_brain_mri_2021.png",
            "description": "Historical brain MRI (2021-11-03, dizziness evaluation)",
        },
    ],
    "iuxray_005": [
        {
            "donor": "abdomen_ct",
            "study_id": "CT_ABDOMEN_2022",
            "modality": "CT",
            "view_or_phase": "abdominal_pelvic",
            "exam_date": "2022-07-22",
            "file_name": "pacs_prior_abdomen_ct_2022.png",
            "description": "Historical abdominal CT (2022-07-22, renal colic / flank pain check)",
        },
    ],
    "iuxray_006": [
        {
            "donor": "sinus_ct",
            "study_id": "CT_SINUS_2022",
            "modality": "CT",
            "view_or_phase": "paranasal_sinus",
            "exam_date": "2022-03-10",
            "file_name": "pacs_prior_sinus_ct_2022.png",
            "description": "Historical paranasal sinus CT (2022-03-10, seasonal allergic rhinitis)",
        },
    ],
    "ct3d_001": [
        {
            "donor": "brain_mri",
            "study_id": "MRI_BRAIN_2021",
            "modality": "MRI",
            "view_or_phase": "brain_axial",
            "exam_date": "2021-06-14",
            "file_name": "pacs_prior_brain_mri_2021.png",
            "description": "Historical brain MRI (2021-06-14, tension headache screening)",
        },
        {
            "donor": "lumbar_ct",
            "study_id": "CT_LUMBAR_2022",
            "modality": "CT",
            "view_or_phase": "lumbar_spine",
            "exam_date": "2022-02-09",
            "file_name": "pacs_prior_lumbar_ct_2022.png",
            "description": "Historical lumbar spine CT (2022-02-09, L4-L5 disc check)",
        },
    ],
    "ct3d_003": [
        {
            "donor": "sinus_ct",
            "study_id": "CT_SINUS_2021",
            "modality": "CT",
            "view_or_phase": "paranasal_sinus",
            "exam_date": "2021-10-05",
            "file_name": "pacs_prior_sinus_ct_2021.png",
            "description": "Historical paranasal sinus CT (2021-10-05, sinusitis evaluation)",
        },
    ],
    "multiphase_ct_001": [
        {
            "donor": "brain_mri",
            "study_id": "MRI_BRAIN_2021",
            "modality": "MRI",
            "view_or_phase": "brain_axial",
            "exam_date": "2021-05-20",
            "file_name": "pacs_prior_brain_mri_2021.png",
            "description": "Historical brain MRI (2021-05-20, routine headache check)",
        },
        {
            "donor": "routine_cxr",
            "study_id": "CXR_ROUTINE_2022",
            "modality": "CXR",
            "view_or_phase": "frontal_screening",
            "exam_date": "2022-01-11",
            "file_name": "pacs_prior_cxr_2022.png",
            "description": "Historical pre-employment chest radiograph (2022-01-11, normal screening)",
        },
    ],
    "multiphase_ct_002": [
        {
            "donor": "routine_cxr",
            "study_id": "CXR_ROUTINE_2021",
            "modality": "CXR",
            "view_or_phase": "frontal_screening",
            "exam_date": "2021-08-30",
            "file_name": "pacs_prior_cxr_2021.png",
            "description": "Historical occupational health chest radiograph (2021-08-30, routine)",
        },
    ],
    "multicare_003": [
        {
            "donor": "brain_mri",
            "study_id": "MRI_BRAIN_2021",
            "modality": "MRI",
            "view_or_phase": "brain_axial",
            "exam_date": "2021-03-27",
            "file_name": "pacs_prior_brain_mri_2021.png",
            "description": "Historical brain MRI (2021-03-27, benign vertigo evaluation)",
        },
    ],
    "multicare_005": [
        {
            "donor": "lumbar_ct",
            "study_id": "CT_LUMBAR_2021",
            "modality": "CT",
            "view_or_phase": "lumbar_spine",
            "exam_date": "2021-04-19",
            "file_name": "pacs_prior_lumbar_ct_2021.png",
            "description": "Historical lumbar spine CT (2021-04-19, mechanical low back pain)",
        },
    ],
}


def main() -> None:
    updated = 0
    for cid, additions in PACS_ADDITIONS.items():
        cdir = CASES_DIR / cid
        cpath = cdir / "case.json"
        if not cpath.exists():
            print(f"  [SKIP] Missing {cid}")
            continue
        manifest = CaseManifest.model_validate_json(cpath.read_text(encoding="utf-8"))
        existing_ids = {s.study_id for s in manifest.studies}
        added_here = 0
        for item in additions:
            if item["study_id"] in existing_ids:
                continue
            donor_path = DONOR_FILES[item["donor"]]
            if not donor_path.exists():
                raise FileNotFoundError(f"Missing donor image: {donor_path}")
            dst_img = cdir / item["file_name"]
            shutil.copy2(donor_path, dst_img)
            manifest.studies.append(
                StudyItem(
                    study_id=item["study_id"],
                    modality=item["modality"],  # type: ignore[arg-type]
                    view_or_phase=item["view_or_phase"],
                    exam_date=item["exam_date"],
                    file_path=item["file_name"],
                    description=item["description"],
                )
            )
            added_here += 1
        if added_here:
            cpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            updated += 1
            print(f"  Updated {cid}: +{added_here} historical PACS studies (total={len(manifest.studies)}, required={len(manifest.required_evidence_ids)})")
    print(f"Done! Enhanced {updated} cases with realistic historical PACS charts.")


if __name__ == "__main__":
    main()
