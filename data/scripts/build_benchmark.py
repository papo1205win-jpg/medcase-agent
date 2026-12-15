"""Build a scalable, real open-access Track (9) benchmark (IU X-Ray + MultiCaRe + ReXGroundingCT)."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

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


def _save_image(obj: object, out_path: Path) -> bool:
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


def build_iuxray_subset(num_total: int = 8) -> list[str]:
    """Download balanced abnormal + normal frontal/lateral CXR cases from ykumards/open-i."""
    num_normal = max(1, num_total // 4)
    num_abnormal = num_total - num_normal
    print(f"\n[1/3] Building {num_total} IU X-Ray cases ({num_abnormal} abnormal, {num_normal} normal)...", flush=True)

    ds = load_dataset("ykumards/open-i", split="train", streaming=True)
    abnormal_ids: list[str] = []
    normal_ids: list[str] = []
    seen_uids: set[str] = set()

    for idx, row in enumerate(ds):
        if len(abnormal_ids) >= num_abnormal and len(normal_ids) >= num_normal:
            break
        if idx > 2500:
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

        if not (frontal_raw and lateral_raw and len(indication) >= 12 and len(impression) >= 15 and len(findings) >= 30):
            continue
        if "xxxx" in indication.lower() and len(indication) < 20:
            continue

        is_normal = problems.lower() in {"normal", ""} or (
            "no acute" in impression.lower() and problems.lower() == "normal"
        )
        if is_normal and len(normal_ids) >= num_normal:
            continue
        if (not is_normal) and len(abnormal_ids) >= num_abnormal:
            continue
        if not is_normal and not any(
            kw in (problems + " " + impression).lower()
            for kw in (
                "effusion",
                "pneumonia",
                "consolidation",
                "cardiomegaly",
                "opacity",
                "edema",
                "nodule",
                "atelectasis",
                "mass",
                "infiltrate",
                "emphysema",
                "fibrosis",
                "granuloma",
                "pneumothorax",
            )
        ):
            continue

        seen_uids.add(uid)
        case_num = len(abnormal_ids) + len(normal_ids) + 1
        case_id = f"iuxray_{case_num:03d}"
        case_dir = CASES_DIR / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        if not (_save_image(frontal_raw, case_dir / "cxr_frontal.png") and _save_image(lateral_raw, case_dir / "cxr_lateral.png")):
            continue

        # Clinical retrieval ground truth: clearly normal controls need only frontal CXR (early stop);
        # abnormal cases benefit from frontal + lateral 2-view localization & confirmation.
        req_ids = ["CXR_FRONTAL"] if is_normal else ["CXR_FRONTAL", "CXR_LATERAL"]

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
            required_evidence_ids=req_ids,
        )
        (case_dir / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        if is_normal:
            normal_ids.append(case_id)
        else:
            abnormal_ids.append(case_id)
        print(f"  Saved {case_id} ({'normal' if is_normal else 'abnormal'}): {manifest.ground_truth_diagnosis[:70]}", flush=True)

    return normal_ids + abnormal_ids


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


def build_multicare_subset(target_cases: int = 5, max_scan_rows: int = 12000) -> list[str]:
    """Download real Radiology + Pathology paired patient cases from OpenMed/multicare-images."""
    print(f"\n[2/3] Building {target_cases} MultiCaRe Radiology+Pathology cases...", flush=True)
    ds = load_dataset("OpenMed/multicare-images", split="train", streaming=True)

    by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    selected_patients: list[str] = []

    for idx, row in enumerate(ds):
        if idx >= max_scan_rows:
            break
        pid = _clean_text(row.get("patient_id"))
        img_type = _clean_text(row.get("image_type")).lower()
        img_subtype = _clean_text(row.get("image_subtype")).lower()
        if not pid or row.get("image") is None or img_type not in {"radiology", "pathology"}:
            continue

        by_patient[pid].append(
            {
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
        # Up to 3 radiology + up to 2 pathology (duplicate views serve as realistic efficiency distractors)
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
            fname = re.sub(r"[^a-zA-Z0-9_.-]", "_", f"img_{j:02d}_{it['image_subtype'] or it['image_type']}.png")
            if not _save_image(it["image"], case_dir / fname):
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
                if lbl and str(lbl) not in all_labels:
                    all_labels.append(str(lbl))

        if len(studies) < 2:
            continue

        # Required evidence = first primary radiology image + first pathology slide
        req: list[str] = []
        for s in studies:
            if s.modality != "Pathology":
                req.append(s.study_id)
                break
        for s in studies:
            if s.modality == "Pathology":
                req.append(s.study_id)
                break

        clinical_narrative = " ".join(case_snippets)[:700]
        # Build a meaningful ground-truth diagnosis summary from captions + labels
        gt_summary = "; ".join(captions)[:300] if captions else ", ".join(all_labels[:5])

        manifest = CaseManifest(
            case_id=case_id,
            dataset_source=f"MultiCaRe (PMC patient={pid})",
            clinical_context=ClinicalContext(
                chief_complaint=clinical_narrative[:180] + ("..." if len(clinical_narrative) > 180 else ""),
                history=clinical_narrative,
                symptoms=[],
            ),
            studies=studies,
            ground_truth_diagnosis=gt_summary,
            reference_report="\n".join(captions),
            required_evidence_ids=req,
        )
        (case_dir / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        saved_ids.append(case_id)
        print(f"  Saved {case_id}: {len(studies)} studies, required={req}", flush=True)

    return saved_ids


def _lookup_rexgrounding_annotations(api: HfApi, repo_id: str, raw_dir: Path) -> dict[str, str]:
    """Download small ReXGroundingCT JSON/CSV metadata to map volume filename -> real clinical findings."""
    mapping: dict[str, str] = {}
    try:
        files = api.list_repo_files(repo_id, repo_type="dataset")
        meta_files = [f for f in files if f.endswith("updated_dataset.json")] + [
            f for f in files if f.endswith(".json") and "updated_dataset" not in f and "seg" not in f.lower()
        ]
        for mf in meta_files[:3]:
            local_meta = Path(
                hf_hub_download(repo_id=repo_id, filename=mf, repo_type="dataset", local_dir=str(raw_dir))
            )
            data = json.loads(local_meta.read_text(encoding="utf-8"))
            rows = data if isinstance(data, list) else (data.get("training") or data.get("validation") or data.get("data") or [])
            for item in rows:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("image") or item.get("name") or item.get("file") or "")
                findings = item.get("prompt") or item.get("findings") or item.get("report") or item.get("text")
                if name and findings and Path(name).name not in mapping:
                    mapping[Path(name).name] = _clean_text(findings)[:600]
    except Exception as exc:
        print(f"  [WARN] Could not parse ReXGroundingCT metadata JSON ({exc})", flush=True)
    return mapping


def build_3d_ct_subset(num_volumes: int = 2) -> list[str]:
    """Download real 3D NIfTI Chest CT volumes + real findings annotations from surajpaib/ReXGroundingCT."""
    print(f"\n[3/3] Building {num_volumes} 3D Chest CT cases from surajpaib/ReXGroundingCT...", flush=True)
    saved: list[str] = []
    repo_id = "surajpaib/ReXGroundingCT"
    raw_dir = ROOT / "data" / "raw" / "rexgroundingct"
    try:
        api = HfApi()
        files = api.list_repo_files(repo_id, repo_type="dataset")
        nii_files = [f for f in files if f.endswith(".nii.gz") and "mask" not in f.lower() and "seg" not in f.lower()]
        annotations = _lookup_rexgrounding_annotations(api, repo_id, raw_dir)
        print(f"  Parsed {len(annotations)} ReXGroundingCT annotation entries.", flush=True)

        from tools.ct_processor import build_ct_montage, load_nifti_volume

        # Prefer volumes that have real parsed findings annotations!
        prioritized = [f for f in nii_files if Path(f).name in annotations]
        chosen = (prioritized + [f for f in nii_files if f not in prioritized])[:num_volumes]

        for idx, target_nii in enumerate(chosen, start=1):
            case_id = f"ct3d_{idx:03d}"
            case_dir = CASES_DIR / case_id
            case_dir.mkdir(parents=True, exist_ok=True)
            dest_nii = case_dir / "chest_ct.nii.gz"

            if not dest_nii.exists():
                local_nii = Path(
                    hf_hub_download(repo_id=repo_id, filename=target_nii, repo_type="dataset", local_dir=str(raw_dir))
                )
                dest_nii.write_bytes(local_nii.read_bytes())

            vol = load_nifti_volume(dest_nii)
            montage, indices = build_ct_montage(dest_nii, window="lung", grid_size=3)
            montage.save(case_dir / "ct_lung_montage_preview.png")

            fname = Path(target_nii).name
            real_ref = annotations.get(fname, "")
            gt_dx = real_ref[:180] if real_ref else "Thoracic CT case (see ReXGroundingCT volume findings)"
            ref_rep = real_ref or f"Volumetric chest CT ({target_nii}), {vol.shape[2]} slices; preview slices={indices}."

            manifest = CaseManifest(
                case_id=case_id,
                dataset_source=f"ReXGroundingCT ({fname})",
                clinical_context=ClinicalContext(
                    chief_complaint="Thoracic CT evaluation for suspected pulmonary or mediastinal abnormality",
                    history="3D non-contrast volumetric chest CT scan for diagnostic localization and reporting.",
                    symptoms=["thoracic CT evaluation"],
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
                ground_truth_diagnosis=gt_dx,
                reference_report=ref_rep,
                required_evidence_ids=["CT_CHEST_3D"],
            )
            (case_dir / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            saved.append(case_id)
            print(f"  Saved {case_id}: shape={vol.shape} | has_real_annotation={bool(real_ref)}", flush=True)
    except Exception as exc:
        print(f"  [WARN] 3D CT build issue: {type(exc).__name__}: {exc}", flush=True)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Build curated Track (9) multi-modal medical benchmark.")
    parser.add_argument("--cxr", type=int, default=8, help="Number of IU X-Ray frontal+lateral cases")
    parser.add_argument("--multicare", type=int, default=5, help="Number of MultiCaRe Radiology+Pathology cases")
    parser.add_argument("--ct", type=int, default=2, help="Number of ReXGroundingCT 3D chest CT volumes")
    args = parser.parse_args()

    cxr_ids = build_iuxray_subset(num_total=args.cxr)
    mc_ids = build_multicare_subset(target_cases=args.multicare)
    ct_ids = build_3d_ct_subset(num_volumes=args.ct)
    all_ids = cxr_ids + mc_ids + ct_ids
    print(f"\nBENCHMARK READY! Built {len(all_ids)} real open-access cases: {all_ids}", flush=True)


if __name__ == "__main__":
    main()
