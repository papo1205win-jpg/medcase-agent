"""Download curated real open-access seed cases (IU X-Ray, MultiCaRe, and 3D Chest CT) into data/cases/."""

from __future__ import annotations

import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.state import CaseManifest, ClinicalContext, StudyItem

CASES_DIR = ROOT / "data" / "cases"
CASES_DIR.mkdir(parents=True, exist_ok=True)


def _clean_text(val: object) -> str:
    if val is None:
        return ""
    if isinstance(val, list):
        return " ".join(str(x).strip() for x in val if x).strip()
    return re.sub(r"\s+", " ", str(val)).strip()


def _save_image_from_bytes_or_pil(obj: object, out_path: Path) -> bool:
    try:
        if isinstance(obj, Image.Image):
            img = obj
        elif isinstance(obj, (bytes, bytearray)):
            img = Image.open(io.BytesIO(obj))
        elif isinstance(obj, dict) and obj.get("bytes"):
            img = Image.open(io.BytesIO(obj["bytes"]))
        else:
            return False
        img.convert("RGB").save(out_path, format="PNG")
        return True
    except Exception:
        return False


def download_iuxray_cases(num_abnormal: int = 3, num_normal: int = 1) -> list[str]:
    """Download real paired Frontal + Lateral CXR cases from ykumards/open-i."""
    print("\n[1/3] Streaming real frontal+lateral Chest X-Ray cases from ykumards/open-i...", flush=True)
    ds = load_dataset("ykumards/open-i", split="train", streaming=True)

    abnormal_saved: list[str] = []
    normal_saved: list[str] = []
    seen_uids: set[str] = set()

    for idx, row in enumerate(ds):
        if len(abnormal_saved) >= num_abnormal and len(normal_saved) >= num_normal:
            break
        if idx > 800:
            break

        uid = str(row.get("uid", idx))
        if uid in seen_uids:
            continue

        indication = _clean_text(row.get("indication"))
        findings = _clean_text(row.get("findings"))
        impression = _clean_text(row.get("impression"))
        problems = _clean_text(row.get("Problems"))
        comparison = _clean_text(row.get("comparison"))
        frontal_raw = row.get("img_frontal")
        lateral_raw = row.get("img_lateral")

        # Require both frontal & lateral views, plus non-trivial indication & report
        if not (frontal_raw and lateral_raw and len(indication) >= 12 and len(impression) >= 15 and len(findings) >= 30):
            continue
        if "xxxx" in indication.lower() and len(indication) < 20:
            continue

        is_normal = problems.lower() in {"normal", ""} or "no acute" in impression.lower()
        if is_normal and len(normal_saved) >= num_normal:
            continue
        if (not is_normal) and len(abnormal_saved) >= num_abnormal:
            continue
        # Prefer richer abnormal cases (effusion, pneumonia, cardiomegaly, opacity, edema, nodule, atelectasis)
        if not is_normal and not any(
            kw in (problems + " " + impression).lower()
            for kw in ("effusion", "pneumonia", "consolidation", "cardiomegaly", "opacity", "edema", "nodule", "atelectasis", "mass", "infiltrate")
        ):
            continue

        seen_uids.add(uid)
        case_num = len(abnormal_saved) + len(normal_saved) + 1
        case_id = f"iuxray_{case_num:03d}"
        case_dir = CASES_DIR / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        ok_f = _save_image_from_bytes_or_pil(frontal_raw, case_dir / "cxr_frontal.png")
        ok_l = _save_image_from_bytes_or_pil(lateral_raw, case_dir / "cxr_lateral.png")
        if not (ok_f and ok_l):
            continue

        manifest = CaseManifest(
            case_id=case_id,
            dataset_source=f"IU-XRay (OpenI uid={uid})",
            clinical_context=ClinicalContext(
                chief_complaint=indication,
                history=f"Clinical indication: {indication}. Prior comparison noted: {comparison or 'None'}",
                symptoms=[indication],
            ),
            studies=[
                StudyItem(
                    study_id="CXR_FRONTAL",
                    modality="CXR",
                    view_or_phase="frontal",
                    exam_date="2020-01-01",
                    file_path="cxr_frontal.png",
                    description="Frontal chest radiograph (PA/AP view)",
                ),
                StudyItem(
                    study_id="CXR_LATERAL",
                    modality="CXR",
                    view_or_phase="lateral",
                    exam_date="2020-01-01",
                    file_path="cxr_lateral.png",
                    description="Lateral chest radiograph",
                ),
            ],
            ground_truth_diagnosis=problems if problems else impression,
            reference_report=f"FINDINGS: {findings}\nIMPRESSION: {impression}",
            required_evidence_ids=["CXR_FRONTAL", "CXR_LATERAL"],
        )
        (case_dir / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

        if is_normal:
            normal_saved.append(case_id)
        else:
            abnormal_saved.append(case_id)
        print(f"  Saved {case_id}: {manifest.ground_truth_diagnosis[:75]}", flush=True)

    return abnormal_saved + normal_saved


def _map_multicare_modality(img_type: str, img_subtype: str) -> str:
    combined = f"{img_type} {img_subtype}".lower()
    if "pathology" in combined or "h&e" in combined or "histolog" in combined or "stain" in combined:
        return "Pathology"
    if "ct" in combined:
        return "CT"
    if "mri" in combined:
        return "MRI"
    if "x_ray" in combined or "xray" in combined or "radiograph" in combined:
        return "CXR"
    if "ultrasound" in combined or "echo" in combined:
        return "Ultrasound"
    return "CT"


def download_multicare_cases(target_cases: int = 3, max_scan_rows: int = 6000) -> list[str]:
    """Download real multi-modal clinical cases (Radiology + Pathology) from OpenMed/multicare-images."""
    print("\n[2/3] Streaming multi-modal clinical cases from OpenMed/multicare-images...", flush=True)
    ds = load_dataset("OpenMed/multicare-images", split="train", streaming=True)

    by_patient: dict[str, list[dict]] = defaultdict(list)
    selected_patients: list[str] = []

    for idx, row in enumerate(ds):
        if idx >= max_scan_rows:
            break
        pid = _clean_text(row.get("patient_id"))
        img_type = _clean_text(row.get("image_type")).lower()
        img_subtype = _clean_text(row.get("image_subtype")).lower()
        if not pid or row.get("image") is None:
            continue
        if img_type not in {"radiology", "pathology"}:
            continue

        by_patient[pid].append(
            {
                "file_id": _clean_text(row.get("file_id")),
                "image_type": img_type,
                "image_subtype": img_subtype,
                "region": _clean_text(row.get("radiology_region")),
                "view": _clean_text(row.get("radiology_view")),
                "caption": _clean_text(row.get("caption")),
                "case_text": _clean_text(row.get("case_substring")),
                "labels": row.get("labels") or [],
                "image": row["image"],
            }
        )

        # Check if this patient has BOTH radiology AND pathology
        items = by_patient[pid]
        types = {it["image_type"] for it in items}
        if pid not in selected_patients and "radiology" in types and "pathology" in types and len(items) >= 2:
            if any(len(it["case_text"]) >= 40 for it in items):
                selected_patients.append(pid)
                print(f"  Found Radiology+Pathology patient {pid} ({len(items)} images) at row {idx}", flush=True)
                if len(selected_patients) >= target_cases:
                    break

    saved_ids: list[str] = []
    for i, pid in enumerate(selected_patients[:target_cases], start=1):
        all_items = by_patient[pid]
        rad_items = [it for it in all_items if it["image_type"] == "radiology"]
        path_items = [it for it in all_items if it["image_type"] == "pathology"]
        # Balance modalities: up to 3 radiology images + up to 2 pathology images
        items = rad_items[:3] + path_items[:2]

        case_id = f"multicare_{i:03d}"
        case_dir = CASES_DIR / case_id
        if case_dir.exists():
            for old_png in case_dir.glob("*.png"):
                old_png.unlink()
        case_dir.mkdir(parents=True, exist_ok=True)

        studies: list[StudyItem] = []
        captions: list[str] = []
        case_snippets: list[str] = []
        all_labels: list[str] = []

        for j, it in enumerate(items, start=1):
            fname = f"img_{j:02d}_{it['image_subtype'] or it['image_type']}.png"
            fname = re.sub(r"[^a-zA-Z0-9_.-]", "_", fname)
            if not _save_image_from_bytes_or_pil(it["image"], case_dir / fname):
                continue

            mod = _map_multicare_modality(it["image_type"], it["image_subtype"])
            view_str = "_".join(x for x in [it["image_subtype"], it["region"], it["view"]] if x) or mod
            study_id = f"{mod.upper()}_{j:02d}"

            studies.append(
                StudyItem(
                    study_id=study_id,
                    modality=mod,  # type: ignore[arg-type]
                    view_or_phase=view_str,
                    exam_date="2022-01-01",
                    file_path=fname,
                    description=f"{it['image_type'].title()} ({view_str.replace('_', ' ')})",
                )
            )
            if it["caption"]:
                captions.append(f"[{study_id}] {it['caption']}")
            if it["case_text"] and it["case_text"] not in case_snippets:
                case_snippets.append(it["case_text"])
            for lbl in it["labels"]:
                if lbl and lbl not in all_labels:
                    all_labels.append(str(lbl))

        if len(studies) < 2:
            continue

        required = []
        if rad_items:
            required.append(studies[0].study_id)
        for s in studies:
            if s.modality == "Pathology":
                required.append(s.study_id)
                break

        # Provide clinical history context (opening presentation snippet) and store full captions in reference_report
        clinical_narrative = " ".join(case_snippets)[:700]
        manifest = CaseManifest(
            case_id=case_id,
            dataset_source=f"MultiCaRe (PMC patient={pid})",
            clinical_context=ClinicalContext(
                chief_complaint=clinical_narrative[:180] + ("..." if len(clinical_narrative) > 180 else ""),
                history=clinical_narrative,
                symptoms=[],
            ),
            studies=studies,
            ground_truth_diagnosis=", ".join(all_labels[:5]) if all_labels else "See reference captions",
            reference_report="\n".join(captions),
            required_evidence_ids=required or [s.study_id for s in studies[:2]],
        )
        (case_dir / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        saved_ids.append(case_id)
        mods = [f"{s.modality}({s.view_or_phase})" for s in studies]
        print(f"  Saved {case_id}: {len(studies)} studies -> {', '.join(mods)}", flush=True)

    return saved_ids


def download_3d_ct_sample(max_volumes: int = 1) -> list[str]:
    """Download 1 real open-access 3D Chest CT (.nii.gz) from surajpaib/ReXGroundingCT if accessible."""
    print("\n[3/3] Checking open 3D Chest CT volume from surajpaib/ReXGroundingCT...", flush=True)
    saved: list[str] = []
    try:
        api = HfApi()
        files = api.list_repo_files("surajpaib/ReXGroundingCT", repo_type="dataset")
        nii_files = [f for f in files if f.endswith(".nii.gz") and "mask" not in f.lower() and "seg" not in f.lower()]
        json_files = [f for f in files if f.endswith(".json") or f.endswith(".csv")]
        print(f"  Found {len(nii_files)} NIfTI CT volumes and {len(json_files)} metadata files.", flush=True)
        if not nii_files:
            return saved

        target_nii = nii_files[0]
        case_id = "ct3d_001"
        case_dir = CASES_DIR / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        local_nii = Path(
            hf_hub_download(
                repo_id="surajpaib/ReXGroundingCT",
                filename=target_nii,
                repo_type="dataset",
                local_dir=str(ROOT / "data" / "raw" / "rexgroundingct"),
            )
        )
        dest_nii = case_dir / "chest_ct.nii.gz"
        if not dest_nii.exists():
            dest_nii.write_bytes(local_nii.read_bytes())

        # Verify volume loads & generate a lung-window 3x3 montage thumbnail
        from tools.ct_processor import build_ct_montage, load_nifti_volume

        vol = load_nifti_volume(dest_nii)
        montage, indices = build_ct_montage(dest_nii, window="lung", grid_size=3)
        montage.save(case_dir / "ct_lung_montage_preview.png")

        manifest = CaseManifest(
            case_id=case_id,
            dataset_source=f"ReXGroundingCT ({Path(target_nii).name})",
            clinical_context=ClinicalContext(
                chief_complaint="Thoracic CT evaluation for suspected pulmonary abnormality",
                history="3D non-contrast volumetric chest CT scan from ReXGroundingCT open benchmark.",
                symptoms=["thoracic evaluation"],
            ),
            studies=[
                StudyItem(
                    study_id="CT_CHEST_3D",
                    modality="CT",
                    view_or_phase="axial_3d_volume",
                    exam_date="2024-01-01",
                    file_path="chest_ct.nii.gz",
                    num_slices=int(vol.shape[2]),
                    description=f"3D Chest CT volume ({vol.shape[0]}x{vol.shape[1]}x{vol.shape[2]} slices)",
                )
            ],
            ground_truth_diagnosis="See ReXGroundingCT case annotation",
            reference_report=f"Volumetric chest CT ({target_nii}), {vol.shape[2]} axial slices; preview montage slices={indices}.",
            required_evidence_ids=["CT_CHEST_3D"],
        )
        (case_dir / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        saved.append(case_id)
        print(f"  Saved {case_id}: shape={vol.shape}, preview montage generated!", flush=True)
    except Exception as exc:
        print(f"  [WARN] Skipped 3D CT download ({type(exc).__name__}: {exc})", flush=True)
    return saved


def main() -> None:
    only_multicare = "--multicare-only" in sys.argv
    cxr_ids = [] if only_multicare else download_iuxray_cases(num_abnormal=3, num_normal=1)
    mc_ids = download_multicare_cases(target_cases=3, max_scan_rows=6000)
    ct_ids = [] if only_multicare else download_3d_ct_sample(max_volumes=1)
    all_ids = cxr_ids + mc_ids + ct_ids
    print(f"\nDONE! Saved {len(all_ids)} real open-access medical cases: {all_ids}", flush=True)


if __name__ == "__main__":
    main()
