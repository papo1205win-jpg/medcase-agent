"""Structured schemas for Case Manifests, Evidence Tracking, and Grounded Reports."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


ModalityType = Literal["CXR", "XRay", "CT", "MRI", "Pathology", "Ultrasound", "ClinicalNote"]


class StudyItem(BaseModel):
    study_id: str = Field(..., description="Unique study/view identifier, e.g. 'CXR_PA_2026'")
    modality: ModalityType
    view_or_phase: str = Field(..., description="e.g. 'frontal_PA', 'lateral', 'arterial_CT', 'H&E_20x'")
    exam_date: str = Field(..., description="ISO date YYYY-MM-DD for temporal comparison")
    file_path: str = Field(..., description="Path relative to the case directory")
    num_slices: int | None = Field(default=None, description="Slice count for 3D volumes like CT/MRI")
    description: str = Field(default="", description="Short catalog description (no diagnosis leak)")


class ClinicalContext(BaseModel):
    age: int | None = None
    sex: str | None = None
    chief_complaint: str
    history: str
    symptoms: list[str] = Field(default_factory=list)
    labs_and_vitals: dict[str, str] = Field(default_factory=dict)


class CaseManifest(BaseModel):
    case_id: str
    dataset_source: str = Field(..., description="e.g. 'IU-XRay', 'CT-RATE', 'MultiCaRe', 'TCGA'")
    clinical_context: ClinicalContext
    studies: list[StudyItem]
    # Ground-truth fields (used only by eval/, never shown to the agent)
    ground_truth_diagnosis: str | None = None
    reference_report: str | None = None
    required_evidence_ids: list[str] = Field(default_factory=list)


class Differential(BaseModel):
    diagnosis: str
    rationale: str
    priority: Literal["high", "medium", "low"] = "medium"
    needed_evidence: list[str] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    evidence_id: str = Field(..., description="Citation key such as 'E1', 'E2'")
    study_id: str
    modality: str
    view_or_slice: str
    finding: str
    supports: list[str] = Field(default_factory=list)
    contradicts: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class ToolCallLog(BaseModel):
    step: int
    tool_name: str
    arguments: dict
    images_loaded: int = 0
    latency_ms: float = 0.0
    summary: str = ""


class CitedClaim(BaseModel):
    statement: str
    evidence_ids: list[str] = Field(..., min_length=1)


class DoctorConsultation(BaseModel):
    required: bool = False
    alert_level: Literal["info", "review_recommended", "urgent"] = "info"
    conflict_summary: str = ""
    recommended_next_exams: list[str] = Field(default_factory=list)
    questions_for_doctor: list[str] = Field(default_factory=list)


class DoctorSignOff(BaseModel):
    doctor_name: str = "Attending Physician"
    decision: Literal["agree", "modify", "order_additional_exam"] = "agree"
    comment: str = ""
    submitted_at: str = ""


class FinalReport(BaseModel):
    primary_diagnosis: str
    differential_diagnoses: list[str] = Field(default_factory=list)
    clinical_indication: str
    comparison: str = "None available."
    findings: list[CitedClaim] = Field(default_factory=list)
    impression: list[CitedClaim] = Field(default_factory=list)
    cross_modal_consistency_notes: str = ""
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    doctor_consultation: DoctorConsultation | None = None


class CaseState(BaseModel):
    case_id: str
    differentials: list[Differential] = Field(default_factory=list)
    retrieved_study_ids: list[str] = Field(default_factory=list)
    evidence_table: list[EvidenceItem] = Field(default_factory=list)
    tool_logs: list[ToolCallLog] = Field(default_factory=list)
    unresolved_conflicts: list[str] = Field(default_factory=list)
    tool_rounds_used: int = 0
    total_images_loaded: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    final_report: FinalReport | None = None


def build_doctor_consultation(
    manifest: CaseManifest,
    case_state: CaseState,
    lang: str = "en",
) -> DoctorConsultation:
    """Derive a structured human-in-the-loop physician advisory from conflicts, confidence, and clinical findings."""
    zh = lang == "zh"
    report = case_state.final_report
    dx_low = (report.primary_diagnosis if report else "").lower()
    full_low = (
        dx_low
        + " "
        + " ".join(e.finding.lower() for e in case_state.evidence_table)
        + " "
        + (report.cross_modal_consistency_notes.lower() if report else "")
    )
    conflicts = [c for c in case_state.unresolved_conflicts if c and c.strip()]
    conf = float(report.confidence) if report else 0.5
    is_normal = any(k in dx_low for k in ("normal", "no acute", "unremarkable", "無急性", "正常")) and not conflicts

    next_exams: list[str] = []
    questions: list[str] = []

    if any(k in full_low for k in ("nodule", "mass", "carcinoma", "tumor", "glioma", "meningioma", "結節", "腫塊", "癌")):
        next_exams.append(
            "薄層增強 CT / PET-CT 或組織活檢與 MDT 多學科腫瘤會診（依 Fleischner 指南追蹤）"
            if zh
            else "Thin-slice contrast CT / PET-CT or tissue biopsy & MDT tumor board review (per Fleischner / oncology guidelines)"
        )
        questions.append(
            "此病灶是否符合進一步組織切片或短期薄層 CT 追蹤適應症？"
            if zh
            else "Does this lesion warrant tissue biopsy or short-interval thin-slice CT surveillance?"
        )
    if any(k in full_low for k in ("aneurysm", "pseudoaneurysm", "extravasation", "fistula", "動脈瘤", "外滲", "瘺")):
        next_exams.append(
            "緊急血管攝影（CTA / DSA）與介入放射科／血管外科會診"
            if zh
            else "Urgent CT angiography (CTA) / DSA and interventional radiology or vascular surgery consult"
        )
        questions.append(
            "病患目前血流動力學是否穩定，是否需緊急栓塞或手術介入？"
            if zh
            else "Is the patient hemodynamically stable, or is urgent embolization / surgical intervention indicated?"
        )
    if any(k in full_low for k in ("cardiomegaly", "edema", "effusion", "心臟擴大", "肺水腫", "積液")):
        next_exams.append(
            "心臟超音波（Echocardiography）、BNP / NT-proBNP 及體液平衡評估"
            if zh
            else "Transthoracic echocardiography, BNP / NT-proBNP, and volume-status assessment"
        )
        questions.append(
            "是否需啟動或調整利尿劑治療，或進一步評估胸腔積液穿刺指徵？"
            if zh
            else "Should diuretic therapy or diagnostic thoracentesis be considered?"
        )
    if any(k in full_low for k in ("atelectasis", "consolidation", "pneumonia", "opacity", "肺不張", "實變", "肺炎")):
        next_exams.append(
            "結合發炎指標（WBC / CRP / 降鈣素原）與臨床症狀，4–6 週後複查胸片確認消退"
            if zh
            else "Correlate with inflammatory markers (WBC / CRP / procalcitonin) and repeat CXR in 4–6 weeks to confirm resolution"
        )
        questions.append(
            "影像變化是否與新發感染或肺不張相符？是否需經驗性抗生素治療？"
            if zh
            else "Do the interval findings represent acute infection vs. atelectasis, and is empiric therapy indicated?"
        )
    if any(k in full_low for k in ("osteopor", "osteopen", "bone density", "bmd", "fracture", "骨質疏鬆", "骨質減少", "骨折")):
        next_exams.append(
            "建議安排雙能量 X 光吸收儀（DEXA）骨密度 T-score 確診、血清鈣／維生素 D／PTH 檢驗及 FRAX 十年骨折風險評估"
            if zh
            else "Dual-energy X-ray absorptiometry (DEXA) BMD T-score confirmation, serum Calcium/Vitamin D/PTH panel, and FRAX 10-year fracture risk scoring"
        )
        questions.append(
            "病患是否符合抗骨質疏鬆藥物（如雙磷酸鹽）或鈣質與維生素 D 補充治療指徵？"
            if zh
            else "Does the patient meet criteria for antiresorptive therapy (e.g., bisphosphonate) and Calcium/Vitamin D supplementation?"
        )
    if not next_exams and not is_normal:
        next_exams.append(
            "由主治醫師結合完整臨床理學檢查與實驗室數據覆核已檢索影像"
            if zh
            else "Attending physician correlation with physical examination, laboratory panel, and retrieved imaging"
        )
    if not questions and not is_normal:
        questions.append(
            "主治醫師是否同意目前首要診斷與跨模態證據詮釋，或需追加其他視角／模態檢查？"
            if zh
            else "Do you concur with the primary diagnosis and cross-modal evidence synthesis, or order an additional view/modality?"
        )

    is_urgent_vascular = any(k in full_low for k in ("pseudoaneurysm", "extravasation", "aortic fistula", "pneumothorax"))
    if conflicts or is_urgent_vascular:
        level: Literal["info", "review_recommended", "urgent"] = "urgent"
        required = True
        summary = (
            ("偵測到跨模態矛盾或危急影像徵象：" + "；".join(conflicts))
            if (zh and conflicts)
            else (
                "Cross-modal discrepancy detected: " + "; ".join(conflicts)
                if conflicts
                else (
                    "偵測到高風險血管／急症徵象，建議立即由主治醫師覆核。"
                    if zh
                    else "High-acuity vascular/emergent finding detected — immediate attending review recommended."
                )
            )
        )
    elif not is_normal or conf < 0.78:
        level = "review_recommended"
        required = True
        summary = (
            f"已識別具臨床意義之異常發現（信心度 {conf*100:.0f}%），請主治醫師覆核並簽署臨床意見。"
            if zh
            else f"Clinically actionable abnormality identified (confidence {conf*100:.0f}%) — attending review & sign-off recommended."
        )
    else:
        level = "info"
        required = False
        summary = (
            "跨模態證據一致且未見急性異常，可進行常規醫師覆核簽署。"
            if zh
            else "Cross-modal evidence is consistent with no acute abnormality; routine physician sign-off only."
        )
        questions = [
            "確認臨床症狀已穩定，無需額外影像檢查？" if zh else "Confirm symptoms are clinically stable with no further imaging needed?"
        ]

    return DoctorConsultation(
        required=required,
        alert_level=level,
        conflict_summary=summary,
        recommended_next_exams=next_exams[:3],
        questions_for_doctor=questions[:3],
    )
