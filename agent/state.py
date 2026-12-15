"""Structured schemas for Case Manifests, Evidence Tracking, and Grounded Reports."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


ModalityType = Literal["CXR", "CT", "MRI", "Pathology", "Ultrasound", "ClinicalNote"]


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


class FinalReport(BaseModel):
    primary_diagnosis: str
    differential_diagnoses: list[str] = Field(default_factory=list)
    clinical_indication: str
    comparison: str = "None available."
    findings: list[CitedClaim] = Field(default_factory=list)
    impression: list[CitedClaim] = Field(default_factory=list)
    cross_modal_consistency_notes: str = ""
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)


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
