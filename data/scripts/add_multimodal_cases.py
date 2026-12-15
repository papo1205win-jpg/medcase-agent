"""Add 3 more real Imaging+Pathology cases (from MultiCaRe) and 1 more 3D Chest CT case (ReXGroundingCT)."""

from __future__ import annotations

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


def _clean_text(val: object) -> str:
    if val is None:
        return ""
    if isinstance(val, list):
        return " ".join(str(x).strip() for x in val if x).strip()
    return re.sub(r"\s+", " ", str(val)).strip()


def _save_img(obj: object, out_path: Path) -> bool:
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


def _classify_caption_or_tag(tag: str, caption: str) -> tuple[str | None, str]:
    txt = f"{tag} {caption}".lower()
    if any(k in txt for k in ("h&e", "hematoxylin", "histolog", "histopath", "immunohistochem", "immunostain", "biopsy", "pathology", "microscop")):
        return "Pathology", "histopathology"
    if any(k in txt for k in ("computed tomography", " ct ", "ct scan", "chest ct", "abdominal ct", "ct image", "axial ct", "coronal ct")):
        return "CT", "ct_view"
    if any(k in txt for k in ("magnetic resonance", " mri", "t1-weighted", "t2-weighted", "flair", "brain mri")):
        return "MRI", "mri_view"
    if any(k in txt for k in ("chest x-ray", "radiograph", "x-ray", "cxr")):
        return "CXR", "frontal"
    return None, ""


def add_multicare_case_images(start_index: int = 2, need_count: int = 3, max_scan: int = 12000) -> list[str]:
    print(f"Scanning OpenMed/multicare-case-images for {need_count} Radiology+Pathology patients...", flush=True)
    ds = load_dataset("OpenMed/multicare-case-images", split="train", streaming=True)

    # Skip patient already used in multicare_001
    existing_pids: set[str] = set()
    for p in CASES_DIR.glob("multicare_*"):
        cj = p / "case.json"
        if cj.exists():
            src = json.loads(cj.read_text(encoding="utf-8")).get("dataset_source", "")
            m = re.search(r"patient=([^)]+)", src)
            if m:
                existing_pids.add(m.group(1))

    by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    picked: list[str] = []

    for idx, row in enumerate(ds):
        if idx >= max_scan:
            break
        pid = _clean_text(row.get("patient_id") or row.get("case_id") or row.get("article_id"))
        if not pid or pid in existing_pids or row.get("image") is None:
            continue
        tag = _clean_text(row.get("tag"))
        caption = _clean_text(row.get("caption"))
        text_ref = _clean_text(row.get("text_references"))
        mod, view = _classify_caption_or_tag(tag, caption)
        if mod is None:
            continue

        by_patient[pid].append(
            {
                "modality": mod,
                "view": view,
                "caption": caption,
                "text_ref": text_ref,
                "image": row["image"],
            }
        )

        items = by_patient[pid]
        mods = {it["modality"] for it in items}
        has_rad = bool(mods & {"CT", "MRI", "CXR"})
        has_path = "Pathology" in mods
        if pid not in picked and has_rad and has_path and len(items) >= 2:
            if any(len(it["caption"]) >= 30 for it in items):
                picked.append(pid)
                print(f"  Found {pid}: {len(items)} images ({sorted(mods)}) at row {idx}", flush=True)
                if len(picked) >= need_count:
                    break

    saved: list[str] = []
    for offset, pid in enumerate(picked[:need_count]):
        all_items = by_patient[pid]
        rad_items = [it for it in all_items if it["modality"] != "Pathology"]
        path_items = [it for it in all_items if it["modality"] == "Pathology"]
        items = rad_items[:2] + path_items[:2]

        case_id = f"multicare_{start_index + offset:03d}"
        case_dir = CASES_DIR / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        studies: list[StudyItem] = []
        captions: list[str] = []
        refs: list[str] = []

        for j, it in enumerate(items, start=1):
            fname = f"img_{j:02d}_{it['modality'].lower()}.png"
            if not _save_img(it["image"], case_dir / fname):
                continue
            sid = f"{it['modality'].upper()}_{j:02d}"
            studies.append(
                StudyItem(
                    study_id=sid,
                    modality=it["modality"],  # type: ignore[arg-type]
                    view_or_phase=it["view"],
                    exam_date="2023-01-01",
                    file_path=fname,
                    description=f"{it['modality']} ({it['view'].replace('_', ' ')})",
                )
            )
            if it["caption"]:
                captions.append(f"[{sid}] {it['caption']}")
            if it["text_ref"] and it["text_ref"] not in refs:
                refs.append(it["text_ref"])

        if len(studies) < 2:
            continue

        req = []
        for s in studies:
            if s.modality != "Pathology":
                req.append(s.study_id)
                break
        for s in studies:
            if s.modality == "Pathology":
                req.append(s.study_id)
                break

        clinical_text = " ".join(refs)[:650] or "Multi-modal clinical case combining diagnostic imaging and histopathology."
        gt_dx = "; ".join(captions)[:300]

        manifest = CaseManifest(
            case_id=case_id,
            dataset_source=f"MultiCaRe (PMC patient={pid})",
            clinical_context=ClinicalContext(
                chief_complaint=clinical_text[:180] + ("..." if len(clinical_text) > 180 else ""),
                history=clinical_text,
                symptoms=[],
            ),
            studies=studies,
            ground_truth_diagnosis=gt_dx,
            reference_report="\n".join(captions),
            required_evidence_ids=req,
        )
        (case_dir / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        saved.append(case_id)
        print(f"  Saved {case_id}: {[s.study_id for s in studies]} | required={req}", flush=True)

    return saved


def add_third_ct_volume() -> list[str]:
    """Download ct3d_003 (case_00004_0000.nii.gz: 4.5 mm left upper lobe pleural nodule) from ReXGroundingCT."""
    case_id = "ct3d_003"
    case_dir = CASES_DIR / case_id
    if (case_dir / "chest_ct.nii.gz").exists():
        print("  ct3d_003 already exists.", flush=True)
        return [case_id]

    print("\nDownloading ct3d_003 from ReXGroundingCT...", flush=True)
    raw_dir = ROOT / "data" / "raw" / "rexgroundingct"
    meta_file = raw_dir / "binary" / "updated_dataset.json"
    ann_map: dict[str, str] = {}
    if meta_file.exists():
        data = json.loads(meta_file.read_text(encoding="utf-8"))
        for row in data.get("training", []):
            ann_map[Path(row["image"]).name] = row["prompt"]

    api = HfApi()
    files = api.list_repo_files("surajpaib/ReXGroundingCT", repo_type="dataset")
    target = next((f for f in files if f.endswith("case_00004_0000.nii.gz")), None)
    if not target:
        return []

    local_nii = Path(
        hf_hub_download(
            repo_id="surajpaib/ReXGroundingCT",
            filename=target,
            repo_type="dataset",
            local_dir=str(raw_dir),
        )
    )
    case_dir.mkdir(parents=True, exist_ok=True)
    dest_nii = case_dir / "chest_ct.nii.gz"
    dest_nii.write_bytes(local_nii.read_bytes())

    from tools.ct_processor import build_ct_montage, load_nifti_volume

    vol = load_nifti_volume(dest_nii)
    montage, _ = build_ct_montage(dest_nii, window="lung", grid_size=3)
    montage.save(case_dir / "ct_lung_montage_preview.png")

    fname = Path(target).name
    prompt_gt = ann_map.get(fname, "4.5 mm diameter nodule extending to the pleura in the anterior segment of the left upper lobe")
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
        ground_truth_diagnosis=prompt_gt,
        reference_report=f"ReXGroundingCT finding: {prompt_gt} ({vol.shape[2]} axial slices).",
        required_evidence_ids=["CT_CHEST_3D"],
    )
    (case_dir / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    print(f"  Saved {case_id}: shape={vol.shape} | GT={prompt_gt}", flush=True)
    return [case_id]


def main() -> None:
    mc = add_multicare_case_images(start_index=2, need_count=3, max_scan=12000)
    ct = add_third_ct_volume()
    print(f"\nAdded cases: {mc + ct}", flush=True)


if __name__ == "__main__":
    main()
