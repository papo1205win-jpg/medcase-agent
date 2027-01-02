# Clinical Privacy & Cybersecurity Architecture (`SECURITY.md`)

This project implements a **5-Layer Defense-in-Depth Security Architecture** designed for Hong Kong & Greater Bay Area clinical environments, aligned with **Hong Kong Personal Data (Privacy) Ordinance (PDPO, Cap. 486)**, **HIPAA Safe Harbor**, and **DICOM PS3.15 Basic Application Level Confidentiality Profile**.

All runtime security controls are implemented and testable directly in [`tools/security_guard.py`](tools/security_guard.py), [`agent/graph.py`](agent/graph.py), and [`demo/app.py`](demo/app.py).

---

## 5-Layer Clinical Defense-in-Depth

### Layer 1 — Zero-Cloud-Egress & Data Sovereignty
- All foundation (`Qwen2.5-VL-7B` via Ollama) and domain specialist models (`TorchXRayVision`, `BoneFractureNet`, `KneeOsteoporosisNet`, `BiomedCLIP`) execute **100% locally on-premise**.
- `verify_zero_cloud_egress()` inspects the active inference endpoint at runtime and verifies loopback (`127.0.0.1`, `localhost`, `::1`) or private LAN boundaries—flagging any external endpoint immediately.

### Layer 2 — Automated Medical Media De-Identification (DICOM PS3.15 / EXIF / NIfTI)
Every uploaded file passes through `sanitize_uploaded_file()` before entering any AI model:
- **Hospital DICOM (`.dcm`):** Decodes pixel arrays (handling VOI LUT, `RescaleSlope`/`Intercept`, and `MONOCHROME1` polarity) while stripping **17 patient-identifying DICOM PS3.15 tags**:
  `PatientName`, `PatientID`, `PatientBirthDate`, `PatientBirthTime`, `PatientAddress`, `PatientTelephoneNumbers`, `OtherPatientIDs`, `OtherPatientNames`, `InstitutionName`, `InstitutionAddress`, `ReferringPhysicianName`, `PerformingPhysicianName`, `OperatorsName`, `AccessionNumber`, `StudyID`, `IssuerOfPatientID`, `MedicalAlerts`.
- **Standard Images (`.png`, `.jpg`, `.jpeg`):** Re-encoded purely from raw RGB pixel buffers, stripping all hidden EXIF, IPTC, XMP, ICC, GPS, Author, and comment metadata chunks.
- **3D Volumetric NIfTI (`.nii`, `.nii.gz`):** Preserves voxel geometry and affine matrix while clearing `descrip` and `aux_file` header fields.

### Layer 3 — Clinical Text PII / PHI Redaction
`sanitize_clinical_text()` scans uploaded chief complaints and clinical histories prior to LLM ingestion and redacts:
- **Hong Kong Identity Card (HKID)** numbers → `[REDACTED-HKID]`
- **HK (`+852`) & international phone numbers** → `[REDACTED-PHONE]`
- **Email addresses** → `[REDACTED-EMAIL]`
- **Hospital MRN / Patient ID labels** → `[REDACTED-MRN]`
- **Explicit Patient Name tags** (`Patient Name:` / `病人姓名：`) → `[REDACTED-NAME]`

### Layer 4 — Adversarial Prompt-Injection & Jailbreak Firewall
Applied uniformly across **uploaded clinical notes** and **interactive Follow-Up Clinical Q&A** (`answer_followup_question`):
- Detects and blocks:
  - Instruction overrides (`ignore/disregard/override previous/system instructions`)
  - System prompt exfiltration (`reveal/dump/print system prompt`)
  - Forced diagnostic manipulation (`always output normal regardless`, `force diagnosis`)
  - Role-hijack & jailbreak markers (`<|im_start|>`, `<|system|>`, `[SYSTEM]`, `DAN mode`, `jailbreak`)
- Malicious payloads in clinical uploads are replaced with `[BLOCKED-PROMPT-INJECTION]`; adversarial Q&A queries are rejected immediately by the firewall before reaching the VLM.

### Layer 5 — Application Hardening, Deterministic Citation Guardrail & HITL Sign-Off
- **Path-Traversal Containment:** `_safe_case_dir()`, `_safe_nifti_path()`, and `_safe_pacs_image_path()` enforce strict `Path.resolve().is_relative_to(...)` bounds on all file operations.
- **100% Anti-Hallucination Citation Guardrail (Stage 5):** Programmatically validates every inline `[E#]` reference against the verified Evidence Table (achieving **100.0% citation validity** across 30 real benchmark cases vs. 60.0% for Dump-All VLM).
- **Auditable Compliance Exports & Physician Sign-Off:** Every run exposes a live **Privacy & Cybersecurity Audit** panel, exports a downloadable **Security Audit JSON**, and mandates **Attending Physician Sign-Off** (`Agree / Modify / Order Exam`) archived into printable HTML/PDF and **FHIR-style JSON** bundles.

---

## Phase 2 Hospital Production Hardening Roadmap
For clinical hospital deployment beyond this competition prototype:
1. Package the Python AI engine inside a **non-root, read-only Docker container** with `--network=none` (OS-enforced zero internet egress).
2. Front the container with a memory-safe **Rust or Go hospital API gateway** providing hospital SSO/OAuth2, Role-Based Access Control (RBAC), mutual TLS (mTLS), rate limiting, and append-only WORM audit logs.
3. Encrypt archived clinical reports and FHIR exports at rest using hospital-managed KMS keys (AES-256) with continuous SBOM / CVE scanning.
