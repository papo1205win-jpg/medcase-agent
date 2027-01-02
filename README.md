# Multi-Modal, Longitudinal & 3D Medical Diagnostic AI Agent

<p align="center">
  <a href="https://huggingface.co/spaces/Mipopapo/track9-medical-diagnostic-agent"><img src="https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Space-blue?style=for-the-badge&logo=huggingface" alt="Live Interactive Demo"></a>
  <a href="Track9_Competition_Proposal_Overview.pdf"><img src="https://img.shields.io/badge/Proposal%20Overview-8--Page%20PDF-orange?style=for-the-badge" alt="Proposal PDF"></a>
  <a href="SECURITY.md"><img src="https://img.shields.io/badge/Security-HK%20PDPO%20%26%20DICOM%20De--ID-16a34a?style=for-the-badge" alt="Security Architecture"></a>
  <a href="outputs/ablation_summary.md"><img src="https://img.shields.io/badge/30--Case%20Benchmark-74.0%25%20Acc%20%7C%20100%25%20Cite-0284c7?style=for-the-badge" alt="Benchmark Results"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-slate?style=for-the-badge" alt="MIT License"></a>
</p>

> **Live 24/7 Interactive Web App (EN / 繁體中文 · Dark / Light Mode):** **[https://huggingface.co/spaces/Mipopapo/track9-medical-diagnostic-agent](https://huggingface.co/spaces/Mipopapo/track9-medical-diagnostic-agent)**
>
> **Clinical Disclaimer:** Research & competition prototype only — not a certified medical device (not FDA/CE/NMPA/MDACS cleared) and not intended for autonomous clinical diagnosis. All 30 bundled benchmark cases are sourced strictly from de-identified open-access public datasets.

An **on-premise, privacy-first, 5-stage medical diagnostic AI agent** built for **Healthcare & Wellness Track (9): Case-level Diagnosis of Multi-modal and Multi-view Medical Imaging**. Running 100% locally on open-weight models (**zero cloud data egress**), the agent reads clinical history and PACS metadata first, proactively skips unrelated historical scans, invokes calibrated vision specialists across **7 clinical modalities**, cross-verifies conflicting evidence, enforces **5-layer HK PDPO / DICOM PS3.15 cybersecurity controls**, and renders **real MRI-segmented 3D anatomy**—including **physical 3D broken-bone mesh splitting**.

---

## Visual Highlights

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/3d_distal_radius_fracture.png" alt="3D Physical Distal Radius Fracture Split" width="100%" /><br/>
      <b>Physical 3D Fracture Splitting (Hand &amp; Wrist)</b><br/>
      <sub>Real BodyParts3D Radius snapped &amp; dorsally displaced next to intact Ulna (<code>fracture_002</code>)</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/3d_tibia_fibula_fracture.png" alt="3D Physical Tibia and Fibula Shaft Fracture Split" width="100%" /><br/>
      <b>Physical 3D Fracture Splitting (Full Lower Leg)</b><br/>
      <sub>Real BodyParts3D Tibia &amp; Fibula snapped mid-shaft with solid crimson break caps (<code>fracture_001</code>)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/fracture_gradcam_tibia.png" alt="Bone Fracture DenseNet-121 Grad-CAM" width="88%" /><br/>
      <b>Custom Bone Fracture DenseNet-121 Grad-CAM</b><br/>
      <sub>91.6% AUROC on 614 unseen FracAtlas X-rays; saliency pinpoints exact tibial shaft break</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/longitudinal_progression_diff.png" alt="Longitudinal Prior vs Current Progression Diff" width="100%" /><br/>
      <b>Longitudinal Prior vs. Current Progression Diff</b><br/>
      <sub>Eroded ROI-masked intensity delta heatmap quantifying interval progression (<code>temporal_001</code>)</sub>
    </td>
  </tr>
</table>

---

## 5-Stage Hypothesis-Driven Architecture

```mermaid
flowchart TD
    A["Patient History + PACS Metadata (0 Images Loaded)"] --> S1
    S1["Stage 1: Clinical Triage & Differential Planner<br/>Ranks differentials & filters unrelated historical exams"] --> S2
    S2["Stage 2: On-Demand Retrieval & Vision Specialists<br/>TorchXRayVision · BoneFractureNet · KneeOsteoporosisNet · BiomedCLIP · 3D CT HU"] --> S3
    S3{"Stage 3: Cross-Modal Consistency Critic<br/>Conflict or complementary view needed?"}
    S3 -- "Escalate (bounded ≤3 rounds)<br/>Lateral · Contrast Phase · Prior · Pathology · 3-Plane MPR" --> S2
    S3 -- "Consistent / Early-Stop Normal" --> S4
    S4["Stage 4: Structured Report Synthesizer<br/>Findings, Impression & Differentials citing [E0..En]"] --> S5
    S5["Stage 5: Deterministic Guardrail, Security Audit & Physician Sign-Off<br/>100% [E#] Validation · 3D Organ/Fracture Map · Evidence Graph · HTML/FHIR/Audit JSON"]
```

---

## 5-Layer Clinical Cybersecurity & HK PDPO Shield

Built specifically for Hong Kong hospital data sovereignty (**PDPO Cap. 486**, **HIPAA Safe Harbor**, and **DICOM PS3.15**). Full threat model & verification details in **[SECURITY.md](SECURITY.md)** and **[tools/security_guard.py](tools/security_guard.py)**:

| Defense Layer | Mechanism Implemented | Auditable Verification |
| :--- | :--- | :--- |
| **1. Zero-Cloud-Egress** | 100% local open-weight inference (`Ollama` + PyTorch); runtime `verify_zero_cloud_egress()` enforces loopback/LAN endpoints | Live **Privacy & Cybersecurity Audit** tab |
| **2. Medical Media De-ID** | Native `.dcm` DICOM upload strips **17 PS3.15 PHI tags** (`PatientName`, `PatientID`, `DOB`, `Institution`, `Accession#`); PNG/JPG re-encoded pixel-only (zero EXIF/XMP); NIfTI headers scrubbed | Downloadable **Security Audit JSON** |
| **3. Clinical Text PII Masking** | Automatic pre-LLM redaction of **HKID**, HK/international phone numbers, emails, MRNs, and patient name tags | Redaction count & categories logged |
| **4. Prompt-Injection Firewall** | Deterministic firewall inspects uploaded clinical notes & Follow-Up Q&A to block instruction overrides, forced-diagnosis attacks, jailbreak tokens, and system-prompt exfiltration | Blocked trigger log & safe refusal |
| **5. Grounding & HITL Gate** | Path-traversal containment (`_safe_*` resolvers), **100% deterministic `[E#]` citation guardrail**, and mandatory **Attending Physician Sign-Off** (`Agree / Modify / Order Exam`) | Printable HTML/PDF + **FHIR JSON** |

---

## Multi-Modal Specialists & Real 3D Visualization

- **Calibrated Chest X-Ray Specialist (`TorchXRayVision` DenseNet-121):** 18 chest pathologies with per-pathology specificity calibration + pixel-aligned **Grad-CAM** overlays.
- **Custom-Trained Bone Fracture Specialist (`models/bone_fracture_densenet121.pt`):** Trained on **4,083 FracAtlas hospital X-rays** (`scripts/train_fracture_specialist.py`) achieving **91.6% AUROC**, **90.9% accuracy**, and **94.7% specificity** on 614 unseen held-out trauma X-rays + pixel-aligned Fracture Grad-CAM.
- **Custom-Trained Knee Osteoporosis Specialist (`models/knee_osteoporosis_densenet121.pt`):** Trained on stratified knee radiographs (`Normal / Osteopenia / Osteoporosis`, `87.8%` Low-BMD sensitivity) + Knee BMD Grad-CAM (`+20%` vs. Dump-All VLM).
- **Volumetric 3D CT Navigation (`tools/ct_processor.py`):** Coarse 3×3 montage → `BiomedCLIP` zero-shot slice ranking → crosshair-locked **3-Plane Orthogonal MPR** (Axial/Coronal/Sagittal) with HU windowing (`lung / mediastinum / soft_tissue / bone`) + automated 3D XYZ lung-nodule diameter & HU quantification.
- **Real MRI-Segmented 3D Anatomy & Physical Fracture Splitting (`tools/viewer_3d.py`):** 6 real **BodyParts3D** anatomical atlases (**Thorax, Brain, Abdomen/Spine, Knee Joint, Full Lower-Leg Tibia/Fibula, Hand & Wrist**) + real 3D CT `marching_cubes` reconstructions. On fracture cases, `_add_fractured_bone_traces()` physically cuts bone meshes along the oblique cortical break plane, applies realistic fragment displacement & angulation, and renders solid crimson marrow break caps.
- **Workstation UX (`demo/app.py`):** Interactive 4-layer **Cross-Modal Evidence Graph**, automatic **Longitudinal Prior vs. Current Diff**, 2D PACS Enhancer (`Brightness / Contrast / Invert`), **Blind Mode** toggle, **Dark / Light Mode**, **English / 繁體中文** bilingual support, offline-resilient **Follow-Up Clinical Q&A**, and **30/30 saved Instant Replay traces**.

---

## Track (9) 6-Metric Ablation Study (30 Real Open-Access Cases)

Controlled 3-way ablation across **30 visually audited real clinical cases** spanning **7 clinical scenarios** (including multi-exam hospital PACS charts with unrelated historical distractors). All 3 methods share the **exact same base local VLM** and are graded blindly across 4 clinical dimensions by `qwen2.5-coder:14b` alongside deterministic retrieval, citation validity, and efficiency metrics ([outputs/ablation_summary.md](outputs/ablation_summary.md)):

| Method (30 Real Open-Access Cases) | Diag. Acc. | Report Qual. | Retr. Prec. | Retr. Rec. | Retr. F1 | Cross-Modal Consist. | Sem. Evidence Support | Cite Valid. (Guardrail) | Avg Images | Eff. Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: Dump-All VLM** | 62.0% | 70.0% | 79.4% | 100.0% | 86.8% | 72.7% | 70.0% | 60.0% | 2.93 | 50.0% |
| **Baseline 2: Vanilla ReAct** | 60.0% | 65.3% | 93.3% | 74.4% | 80.3% | 66.0% | 64.0% | 88.3% | 1.77 | 70.8% |
| **Ours: 5-Stage Hypothesis-Driven Agent** | **74.0%** | **79.3%** | **97.8%** | **95.0%** | **95.3%** | **78.7%** | **80.0%** | **100.0%** | **1.93** | **70.1%** |

> **Key Gains vs. Dump-All VLM:** **+12.0%** Diagnostic Accuracy · **+18.4%** Retrieval Precision · **+8.5%** Retrieval F1 · **+40.0%** Citation Validity · **34% fewer images loaded**.

### Breakdown by Modality Scenario ([outputs/ablation_by_modality.md](outputs/ablation_by_modality.md))

| Scenario (Cases) | Dump-All / ReAct / **Ours** — Diag. Acc. | Retr. Prec. (Dump-All → **Ours**) | Retr. F1 (Ours) | Consist. / Sem. Support (Ours) | Avg Images (Dump-All → **Ours**) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multi-View CXR (8)** | 25.0% / 32.5% / **70.0%** | 68.8% → **91.7%** | **86.7%** | **72.5% / 77.5%** | 2.62 → **1.75** |
| **Bone Fracture Multi-View X-Ray (3)** | 93.3% / 86.7% / **93.3%** | 77.8% → **100.0%** | **100.0%** | **93.3% / 93.3%** | 2.67 → **2.00** |
| **Imaging + Histopathology (5)** | 92.0% / 92.0% / **88.0%** | 86.7% → **100.0%** | **100.0%** | **88.0% / 88.0%** | 2.40 → **2.00** |
| **Temporal-Longitudinal (5)** | 64.0% / 68.0% / **72.0%** | 100.0% → **100.0%** | **100.0%** | **80.0% / 80.0%** | 2.40 → **2.00** |
| **Multi-Phase Contrast CT (3)** | 86.7% / 80.0% / **80.0%** | 72.2% → **100.0%** | **100.0%** | **80.0% / 80.0%** | 3.00 → **2.00** |
| **3D Volumetric Chest CT (3)** | 66.7% / 33.3% / **53.3%** | 61.1% → **100.0%** | **100.0%** | **73.3% / 73.3%** | 7.00 → **3.00** |
| **Knee Osteoporosis & Multi-View MRI (3)** | 46.7% / 46.7% / **60.0%** | 88.9% → **100.0%** | **88.9%** | **66.7% / 66.7%** | 1.67 → **1.00** |

---

## Quick Start (Local On-Premise Workstation)

### 1. Prerequisites
- Python 3.11+ (`uv` or `pip`)
- [Ollama](https://ollama.com/) running locally on a single workstation with `qwen2.5vl:7b` (no external API keys required)

### 2. Install & Launch
```bash
git clone -b pro https://github.com/papo1205win-jpg/medcase-agent.git
cd medcase-agent
uv sync --no-install-project
ollama pull qwen2.5vl:7b

# Launch interactive Gradio workstation (http://127.0.0.1:7860)
python demo/app.py
```
- **Works Immediately Out of the Box:** All **30/30 real clinical cases** include verified saved Instant Replay traces, pre-cached 3D CT meshes, 6 BodyParts3D anatomical atlases, and both trained orthopedic DenseNet-121 checkpoints (`models/*.pt`).
- **Live Upload & DICOM De-ID (Tab 2):** Upload `.png`, `.jpg`, `.dcm` DICOM, or `.nii.gz` CT files — works with local Ollama OR automatically runs live CPU PyTorch specialists (`TorchXRayVision`, `BoneFractureNet`, `KneeOsteoporosisNet`) when Ollama is offline.

### 3. Reproduce the 30-Case Benchmark & Static Space Export
```bash
# Run full 3-way ablation benchmark (resumable checkpoint)
python eval/run_benchmark.py --judge-model qwen2.5-coder:14b

# Build / update the 30-case Static Hugging Face Space
python scripts/deploy_hf_static_space.py --repo-id <your-hf-username>/track9-medical-diagnostic-agent
```

---

## Repository Structure

```text
├── app.py                                 # Root entry point (auto-detects cloud vs. local mode)
├── Track9_Competition_Proposal_Overview.pdf  # 8-page Security & Innovation Proposal Overview PDF
├── SECURITY.md                            # 5-Layer HK PDPO, DICOM PS3.15 & Prompt-Firewall docs
├── agent/
│   ├── state.py                           # Pydantic CaseManifest, EvidenceItem, FinalReport schemas
│   ├── llm_backend.py                     # Local Ollama 16k-ctx & OpenAI-compatible VLM client
│   ├── nodes.py                           # 5-stage diagnostic nodes + adaptive multi-modal escalation
│   ├── graph.py                           # Compiled LangGraph StateGraph, streaming & offline-safe Q&A
│   └── baselines.py                       # Dump-All VLM & Vanilla ReAct ablation baselines
├── tools/
│   ├── security_guard.py                  # HK PDPO PII masker, DICOM PS3.15 De-ID & Prompt Firewall
│   ├── specialists.py                     # TorchXRayVision, BoneFractureNet, KneeOsteoporosisNet, BiomedCLIP
│   ├── viewer_3d.py                       # 6 BodyParts3D atlases, 3D CT meshes & Physical Fracture Splitter
│   ├── ct_processor.py                    # HU windowing, 3×3 montage, 3-Plane MPR & 3D HU nodule detector
│   ├── longitudinal_view.py               # Prior vs. Current ROI-masked intensity delta heatmaps
│   ├── evidence_graph.py                  # Interactive 4-layer Cross-Modal Evidence & Causal Graph
│   ├── registry.py                        # Case-scoped tool registry with efficiency telemetry
│   └── report_exporter.py                 # Printable clinical HTML & FHIR-style JSON exporter
├── models/
│   ├── bone_fracture_densenet121.pt       # Custom FracAtlas DenseNet-121 (91.6% AUROC, FP16)
│   └── knee_osteoporosis_densenet121.pt   # Custom Knee BMD DenseNet-121 (FP16)
├── assets/anatomy_3d/                     # 6 MRI-segmented BodyParts3D atlases (.npz)
├── data/cases/                            # 30 visually audited multi-modal clinical cases
├── demo/
│   ├── app.py                             # Gradio 6 workstation UI (EN/繁體中文, Dark/Light, DICOM De-ID)
│   └── precomputed_traces/                # 30/30 verified real Instant Replay traces & visual artifacts
├── eval/                                  # 6-metric Track (9) ablation runner & blind LLM judge
├── outputs/                               # 30-case ablation tables & granular per_case_results.csv
└── scripts/                               # Model trainers, 3D atlas builder & HF Space deployer
```

---

## Dataset Citations, Originality & Licensing

All medical cases are curated strictly for **non-commercial research and competition evaluation** from de-identified open-access datasets:

- **Indiana University Chest X-Ray Collection (Open-i / US NLM)** — via [`ykumards/open-i`](https://huggingface.co/datasets/ykumards/open-i) (**CC BY-NC-ND 4.0**).
- **FracAtlas Musculoskeletal Fracture Dataset (Abedeen et al., Nature Scientific Data)** — 4,083 hospital X-rays (**CC-BY 4.0**) used strictly with an 85/15 stratified split to train `models/bone_fracture_densenet121.pt`, with unseen validation demos `fracture_001`–`003`.
- **MultiCaRe Multimodal Clinical Case Dataset (PubMed Central Open Access)** — via [`OpenMed/multicare-case-images`](https://huggingface.co/datasets/OpenMed/multicare-case-images) (**CC BY-NC-SA 4.0**; original PMC IDs preserved in each `case.json`).
- **ReXGroundingCT (Harvard Rajpurkar Lab / derived from CT-RATE)** — via [`surajpaib/ReXGroundingCT`](https://huggingface.co/datasets/surajpaib/ReXGroundingCT) (**CC BY-NC-SA 4.0**).
- **Osteoporosis Knee X-Ray Database (Wani & Arora)** — via [Mendeley Data `fxjm8fb6mw/2`](https://data.mendeley.com/datasets/fxjm8fb6mw/2) (**CC BY 4.0**; 80/20 stratified split for `models/knee_osteoporosis_densenet121.pt`, unseen demos `knee_osteo_001`–`002`).
- **BodyParts3D Human Anatomical 3D Meshes (DBCLS / University of Tokyo)** — MRI-segmented meshes for Thorax/Spine, Brain, Abdomen, Knee, Lower Leg, and Hand & Wrist ([BodyParts3D](https://lifesciencedb.jp/bp3d/) / [`Kevin-Mattheus-Moerman/BodyParts3D`](https://github.com/Kevin-Mattheus-Moerman/BodyParts3D), **CC BY-SA 2.1 JP**; © DBCLS).
- **Open-Weight Models:** `Qwen2.5-VL-7B` & `Qwen2.5-Coder-14B` (Ollama, Apache-2.0), Microsoft `BiomedCLIP`, `TorchXRayVision` (`densenet121-res224-all`), plus our original trained `BoneFractureNet` and `KneeOsteoporosisNet` checkpoints.
