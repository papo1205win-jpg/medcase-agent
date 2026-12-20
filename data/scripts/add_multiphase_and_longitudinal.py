"""Mine real Multi-Phase CT, Same-Patient Longitudinal, and extra Imaging+Pathology cases from MultiCaRe."""

from __future__ import annotations

import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.state import CaseManifest, ClinicalContext, StudyItem

CASES_DIR = ROOT / "data" / "cases"


def _clean(val: object) -> str:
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


def _detect_ct_phase(text: str) -> str | None:
    t = text.lower()
    if any(k in t for k in ("non-contrast", "noncontrast", "unenhanced", "pre-contrast", "plain ct", "without contrast")):
        return "non_contrast"
    if any(k in t for k in ("arterial phase", "early phase", "ct angiography", "cta ", "arterial-phase")):
        return "arterial_phase"
    if any(k in t for k in ("portal venous", "venous phase", "portal phase", "equilibrium phase")):
        return "portal_venous_phase"
    if any(k in t for k in ("delayed phase", "excretory phase", "late phase", "washout")):
        return "delayed_phase"
    if any(k in t for k in ("contrast-enhanced", "post-contrast", "enhanced ct", "with contrast")):
        return "contrast_enhanced"
    return None


def _detect_timepoint(text: str) -> str | None:
    t = text.lower()
    is_prior = any(
        k in t
        for k in (
            "on admission",
            "at admission",
            "at presentation",
            "initial ",
            "baseline",
            "before treatment",
            "before therapy",
            "preoperative",
            "pre-treatment",
            "day 1",
            "first ",
        )
    )
    is_followup = any(
        k in t
        for k in (
            "follow-up",
            "follow up",
            "after treatment",
            "after therapy",
            "post-treatment",
            "postoperative",
            "months later",
            "weeks later",
            "years later",
            "days later",
            "after chemotherapy",
            "after surgery",
            "at discharge",
            "resolved",
            "improvement",
            "recurrence",
        )
    )
    if is_prior and not is_followup:
        return "baseline"
    if is_followup and not is_prior:
        return "followup"
    return None


def _classify_modality(tag: str, caption: str) -> str | None:
    t = f"{tag} {caption}".lower()
    if any(k in t for k in ("h&e", "hematoxylin", "histolog", "histopath", "immunohistochem", "immunostain", "biopsy", "pathology", "microscop")):
        return "Pathology"
    if any(k in t for k in ("computed tomography", " ct ", "ct scan", "chest ct", "abdominal ct", "axial ct", "coronal ct", "ct image", "ct angiography")):
        return "CT"
    if any(k in t for k in ("chest x-ray", "chest radiograph", "cxr")):
        return "CXR"
    if any(k in t for k in ("magnetic resonance", " mri", "t1-weighted", "t2-weighted", "flair")):
        return "MRI"
    return None


def main(max_scan: int = 25000) -> None:
    existing_pids: set[str] = set()
    for p in CASES_DIR.iterdir():
        cj = p / "case.json"
        if cj.exists():
            src = json.loads(cj.read_text(encoding="utf-8")).get("dataset_source", "")
            m = re.search(r"patient=([^)]+)", src)
            if m:
                existing_pids.add(m.group(1))

    print(f"Streaming OpenMed/multicare-case-images (max {max_scan} rows; excluding {len(existing_pids)} existing patients)...", flush=True)
    ds = load_dataset("OpenMed/multicare-case-images", split="train", streaming=True)

    by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    multiphase_pids: list[str] = []
    longitudinal_pids: list[str] = []
    imgpath_pids: list[str] = []
    used_pids = set(existing_pids)

    need_mp = 3
    need_long = 3
    need_ip = 2

    for idx, row in enumerate(ds):
        if idx >= max_scan:
            break
        pid = _clean(row.get("patient_id") or row.get("case_id") or row.get("article_id"))
        if not pid or pid in used_pids or row.get("image") is None:
            continue
        tag = _clean(row.get("tag"))
        caption = _clean(row.get("caption"))
        text_ref = _clean(row.get("text_references"))
        if len(caption) < 25:
            continue
        mod = _classify_modality(tag, caption)
        if mod is None:
            continue

        phase = _detect_ct_phase(f"{tag} {caption}") if mod == "CT" else None
        tp = _detect_timepoint(f"{tag} {caption}")
        by_patient[pid].append(
            {
                "modality": mod,
                "phase": phase,
                "timepoint": tp,
                "caption": caption,
                "text_ref": text_ref,
                "image": row["image"],
            }
        )

        items = by_patient[pid]

        # 1. Check Multi-Phase CT (same patient, >=2 distinct CT contrast phases)
        if len(multiphase_pids) < need_mp:
            ct_phased = [it for it in items if it["modality"] == "CT" and it["phase"] is not None]
            distinct_phases = {it["phase"] for it in ct_phased}
            if len(distinct_phases) >= 2:
                multiphase_pids.append(pid)
                used_pids.add(pid)
                print(f"  [Multi-Phase CT {len(multiphase_pids)}/{need_mp}] {pid}: phases={sorted(distinct_phases)} (row {idx})", flush=True)
                continue

        # 2. Check True Same-Patient Longitudinal (same modality baseline + followup)
        if len(longitudinal_pids) < need_long:
            for target_mod in ("CXR", "CT", "MRI"):
                mod_items = [it for it in items if it["modality"] == target_mod]
                has_base = any(it["timepoint"] == "baseline" for it in mod_items)
                has_fu = any(it["timepoint"] == "followup" for it in mod_items)
                if has_base and has_fu:
                    longitudinal_pids.append(pid)
                    used_pids.add(pid)
                    print(f"  [Same-Patient Longitudinal {len(longitudinal_pids)}/{need_long}] {pid}: mod={target_mod} (row {idx})", flush=True)
                    break
            if pid in used_pids:
                continue

        # 3. Check extra Imaging + Pathology (CT/MRI + Pathology)
        if len(imgpath_pids) < need_ip:
            mods = {it["modality"] for it in items}
            if "Pathology" in mods and (mods & {"CT", "MRI"}):
                imgpath_pids.append(pid)
                used_pids.add(pid)
                print(f"  [Imaging+Pathology {len(imgpath_pids)}/{need_ip}] {pid}: mods={sorted(mods)} (row {idx})", flush=True)

        if len(multiphase_pids) >= need_mp and len(longitudinal_pids) >= need_long and len(imgpath_pids) >= need_ip:
            break

    # Save Multi-Phase CT cases
    for i, pid in enumerate(multiphase_pids, start=1):
        cid = f"multiphase_ct_{i:03d}"
        cdir = CASES_DIR / cid
        cdir.mkdir(parents=True, exist_ok=True)
        ct_items = [it for it in by_patient[pid] if it["modality"] == "CT" and it["phase"] is not None]
        seen_ph: set[str] = set()
        selected: list[dict[str, Any]] = []
        for it in ct_items:
            if it["phase"] not in seen_ph:
                seen_ph.add(it["phase"])
                selected.append(it)
            if len(selected) >= 3:
                break

        studies: list[StudyItem] = []
        captions: list[str] = []
        refs: list[str] = []
        for j, it in enumerate(selected, start=1):
            ph = str(it["phase"])
            fname = f"ct_{j:02d}_{ph}.png"
            if not _save_img(it["image"], cdir / fname):
                continue
            sid = f"CT_{ph.upper()}"
            studies.append(
                StudyItem(
                    study_id=sid,
                    modality="CT",
                    view_or_phase=ph,
                    exam_date="2024-06-01",
                    file_path=fname,
                    description=f"Multi-phase CT ({ph.replace('_', ' ')})",
                )
            )
            captions.append(f"[{sid}] {it['caption']}")
            if it["text_ref"] and it["text_ref"] not in refs:
                refs.append(it["text_ref"])

        if len(studies) < 2:
            continue
        hist = " ".join(refs)[:650] or "Multi-phase contrast-enhanced CT evaluation to characterize lesion enhancement and vascularity."
        cc = (refs[0][:180] if refs else "Multi-phase contrast-enhanced CT diagnostic workup")
        manifest = CaseManifest(
            case_id=cid,
            dataset_source=f"MultiCaRe Multi-Phase CT (PMC patient={pid})",
            clinical_context=ClinicalContext(chief_complaint=cc, history=hist, symptoms=["multi-phase contrast CT assessment"]),
            studies=studies,
            ground_truth_diagnosis="; ".join(captions)[:300],
            reference_report="\n".join(captions),
            required_evidence_ids=[s.study_id for s in studies[:2]],
        )
        (cdir / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved {cid} ({[s.study_id for s in studies]})")

    # Save True Same-Patient Longitudinal cases
    for i, pid in enumerate(longitudinal_pids, start=1):
        cid = f"longitudinal_{i:03d}"
        cdir = CASES_DIR / cid
        cdir.mkdir(parents=True, exist_ok=True)
        items = by_patient[pid]
        chosen_mod = next(
            m for m in ("CXR", "CT", "MRI")
            if any(it["modality"] == m and it["timepoint"] == "baseline" for it in items)
            and any(it["modality"] == m and it["timepoint"] == "followup" for it in items)
        )
        base_it = next(it for it in items if it["modality"] == chosen_mod and it["timepoint"] == "baseline")
        fu_it = next(it for it in items if it["modality"] == chosen_mod and it["timepoint"] == "followup")

        studies = []
        captions = []
        refs = []
        for sid, view, dt, fname, it in [
            (f"{chosen_mod}_CURRENT_FOLLOWUP", "followup_exam", "2024-09-15", f"current_{chosen_mod.lower()}.png", fu_it),
            (f"{chosen_mod}_PRIOR_BASELINE", "baseline_exam", "2024-03-15", f"prior_{chosen_mod.lower()}.png", base_it),
        ]:
            if _save_img(it["image"], cdir / fname):
                studies.append(
                    StudyItem(
                        study_id=sid,
                        modality=chosen_mod,  # type: ignore[arg-type]
                        view_or_phase=view,
                        exam_date=dt,
                        file_path=fname,
                        description=f"Same-patient {chosen_mod} ({view.replace('_', ' ')}, {dt})",
                    )
                )
                captions.append(f"[{sid}] {it['caption']}")
                if it["text_ref"] and it["text_ref"] not in refs:
                    refs.append(it["text_ref"])

        if len(studies) < 2:
            continue
        hist = " ".join(refs)[:650] or f"Longitudinal same-patient {chosen_mod} comparison between baseline and follow-up examination."
        cc = (refs[0][:180] if refs else f"Same-patient longitudinal {chosen_mod} follow-up comparison")
        manifest = CaseManifest(
            case_id=cid,
            dataset_source=f"MultiCaRe Same-Patient Longitudinal (PMC patient={pid})",
            clinical_context=ClinicalContext(chief_complaint=cc, history=hist, symptoms=["longitudinal follow-up assessment"]),
            studies=studies,
            ground_truth_diagnosis="; ".join(captions)[:300],
            reference_report="\n".join(captions),
            required_evidence_ids=[s.study_id for s in studies],
        )
        (cdir / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved {cid} ({[s.study_id for s in studies]})")

    # Save extra Imaging + Pathology cases (multicare_005, multicare_006)
    existing_mc = len(list(CASES_DIR.glob("multicare_*")))
    for offset, pid in enumerate(imgpath_pids):
        cid = f"multicare_{existing_mc + 1 + offset:03d}"
        cdir = CASES_DIR / cid
        cdir.mkdir(parents=True, exist_ok=True)
        all_items = by_patient[pid]
        rad_items = [it for it in all_items if it["modality"] != "Pathology"][:2]
        path_items = [it for it in all_items if it["modality"] == "Pathology"][:1]
        selected = rad_items + path_items

        studies = []
        captions = []
        refs = []
        for j, it in enumerate(selected, start=1):
            fname = f"img_{j:02d}_{it['modality'].lower()}.png"
            if not _save_img(it["image"], cdir / fname):
                continue
            sid = f"{it['modality'].upper()}_{j:02d}"
            studies.append(
                StudyItem(
                    study_id=sid,
                    modality=it["modality"],  # type: ignore[arg-type]
                    view_or_phase="histopathology" if it["modality"] == "Pathology" else f"{it['modality'].lower()}_view",
                    exam_date="2024-01-01",
                    file_path=fname,
                    description=f"{it['modality']} ({'histopathology' if it['modality'] == 'Pathology' else 'primary view'})",
                )
            )
            captions.append(f"[{sid}] {it['caption']}")
            if it["text_ref"] and it["text_ref"] not in refs:
                refs.append(it["text_ref"])

        if len(studies) < 2:
            continue
        req = [next(s.study_id for s in studies if s.modality != "Pathology"), next(s.study_id for s in studies if s.modality == "Pathology")]
        hist = " ".join(refs)[:650] or "Multi-modal radiology and histopathology diagnostic evaluation."
        cc = (refs[0][:180] if refs else "Combined imaging and histopathology workup")
        manifest = CaseManifest(
            case_id=cid,
            dataset_source=f"MultiCaRe (PMC patient={pid})",
            clinical_context=ClinicalContext(chief_complaint=cc, history=hist, symptoms=[]),
            studies=studies,
            ground_truth_diagnosis="; ".join(captions)[:300],
            reference_report="\n".join(captions),
            required_evidence_ids=req,
        )
        (cdir / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved {cid} ({[s.study_id for s in studies]})")


if __name__ == "__main__":
    main()
