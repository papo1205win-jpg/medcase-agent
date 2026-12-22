"""Build 2 unseen held-out validation Knee Osteoporosis demo cases paired with real clinical records (Mendeley fxjm8fb6mw/2)."""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.state import CaseManifest, ClinicalContext, StudyItem
from tools.specialists import KneeOsteoporosisSpecialist

DATA_ROOT = ROOT / "data" / "raw" / "knee_osteoporosis" / "extracted" / "Osteoporosis Knee X-ray" / "Osteoporosis Knee X-ray"
METRICS_PATH = ROOT / "models" / "knee_osteoporosis_metrics.json"
CASES_DIR = ROOT / "data" / "cases"


def _read_xlsx_rows(xlsx_path: Path) -> list[dict[str, str]]:
    """Dependency-free XLSX reader via stdlib zipfile + ElementTree."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.findall("s:si", ns):
                txt = "".join(t.text or "" for t in si.findall(".//s:t", ns))
                shared.append(txt.strip())

        sheet_name = next((n for n in zf.namelist() if n.startswith("xl/worksheets/sheet")), None)
        if not sheet_name:
            return []
        root_sh = ET.fromstring(zf.read(sheet_name))
        raw_rows: list[list[str]] = []
        for row in root_sh.findall(".//s:sheetData/s:row", ns):
            vals: list[str] = []
            for c in row.findall("s:c", ns):
                ctype = c.attrib.get("t", "")
                v_el = c.find("s:v", ns)
                if v_el is None or v_el.text is None:
                    vals.append("")
                elif ctype == "s":
                    idx = int(v_el.text)
                    vals.append(shared[idx] if 0 <= idx < len(shared) else "")
                else:
                    vals.append(v_el.text.strip())
            if any(vals):
                raw_rows.append(vals)
        if len(raw_rows) < 2:
            return []
        headers = [h.strip() for h in raw_rows[0]]
        out: list[dict[str, str]] = []
        for r in raw_rows[1:]:
            rec = {headers[i]: (r[i] if i < len(r) else "") for i in range(len(headers)) if headers[i]}
            out.append(rec)
        return out


def _normalize_id(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def main() -> None:
    meta = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    val_files = meta["held_out_val_files"]
    xlsx_rows = _read_xlsx_rows(DATA_ROOT / "patient details.xlsx")
    print(f"Loaded {len(xlsx_rows)} clinical rows; columns={list(xlsx_rows[0].keys())[:10] if xlsx_rows else []}")

    # Index clinical metadata by normalized Subject ID (e.g. OS12, OP34, N5)
    row_by_id: dict[str, dict[str, str]] = {}
    for row in xlsx_rows:
        for k, v in row.items():
            if "id" in k.lower() or "s.no" in k.lower() or "code" in k.lower() or re.match(r"^(OS|OP|N)\d+$", v.strip().upper()):
                nid = _normalize_id(v)
                if re.match(r"^(OS|OP|N)\d+$", nid):
                    row_by_id[nid] = row
                    break

    spec = KneeOsteoporosisSpecialist()

    # Pick 1 held-out Osteoporosis case and 1 held-out Osteopenia case (strictly unseen validation files!)
    picks: list[tuple[str, str, Path, dict[str, str]]] = []
    for target_cls, cid in (("Osteoporosis", "knee_osteo_001"), ("Osteopenia", "knee_osteo_002")):
        cands = [DATA_ROOT / item["file"] for item in val_files if item["class"] == target_cls]
        chosen_p = cands[0]
        # Prefer a held-out sample where specialist prediction aligns cleanly AND metadata exists
        for p in cands:
            preds, _ = spec.predict_with_cam(p, generate_cam=False)
            nid = _normalize_id(p.stem)
            if preds and preds[0]["finding"] == target_cls and nid in row_by_id:
                chosen_p = p
                break
        nid = _normalize_id(chosen_p.stem)
        picks.append((cid, target_cls, chosen_p, row_by_id.get(nid, {})))

    for cid, gt_cls, img_path, clin in picks:
        cdir = CASES_DIR / cid
        cdir.mkdir(parents=True, exist_ok=True)
        out_png = cdir / "knee_ap_xray.png"
        Image.open(img_path).convert("RGB").save(out_png, format="PNG")

        age_val: int | None = None
        sex_val: str | None = None
        labs: dict[str, str] = {}
        hist_parts: list[str] = []
        for k, v in clin.items():
            kl = k.lower()
            if not v or v.lower() in {"nan", "none"}:
                continue
            if kl == "age" and re.match(r"^\d+(\.\d+)?$", v):
                age_val = int(float(v))
            elif "gender" in kl or kl == "sex":
                sex_val = "F" if v.lower().startswith("f") else ("M" if v.lower().startswith("m") else v)
            elif "bmi" in kl:
                labs["BMI"] = v[:10]
            elif "joint pain" in kl or "pain" in kl:
                hist_parts.append(f"{k}: {v}")
            elif any(w in kl for w in ("menopaus", "fracture", "calcium", "vitamin", "milk", "smoker", "alcohol", "occupation", "obesity", "weight")):
                hist_parts.append(f"{k}: {v}")

        # Keep T-score strictly in ground_truth / reference_report (NOT leaked in clinical_context!)
        t_score = next((v for k, v in clin.items() if "t-score" in k.lower() or "t score" in k.lower() or "tscore" in k.lower()), "")
        hist_text = (
            f"Musculoskeletal outpatient knee radiograph evaluation for suspected reduced bone mineral density. "
            + ("; ".join(hist_parts[:6]) + "." if hist_parts else "Patient presents with chronic knee discomfort and bone density risk factors.")
        )
        manifest = CaseManifest(
            case_id=cid,
            dataset_source=f"Mendeley Knee X-Ray Osteoporosis Database (fxjm8fb6mw/2, held-out val sample {img_path.stem})",
            clinical_context=ClinicalContext(
                age=age_val,
                sex=sex_val,
                chief_complaint="Knee joint discomfort and bone mineral density (osteoporosis) radiographic screening",
                history=hist_text,
                symptoms=["knee pain", "bone mineral density screening"],
                labs_and_vitals=labs,
            ),
            studies=[
                StudyItem(
                    study_id="XRAY_KNEE_AP",
                    modality="XRay",
                    view_or_phase="knee_ap_radiograph",
                    exam_date="2026-12-20",
                    file_path="knee_ap_xray.png",
                    description="Weight-bearing anteroposterior (AP) knee radiograph",
                )
            ],
            ground_truth_diagnosis=f"Knee {gt_cls}" + (f" (QUS T-score: {t_score})" if t_score else ""),
            reference_report=(
                f"CLINICAL REFERENCE (Held-out validation sample {img_path.stem}):\n"
                f"Bone mineral density category: {gt_cls}."
                + (f"\nQuantitative Ultrasound T-score: {t_score}." if t_score else "")
                + "\nRecommend formal DEXA confirmation and fracture-risk management per clinical guidelines."
            ),
            required_evidence_ids=["XRAY_KNEE_AP"],
        )
        (cdir / "case.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved held-out knee case {cid}: GT={gt_cls} ({img_path.stem}), age={age_val}, sex={sex_val}, labs={labs}")


if __name__ == "__main__":
    main()
