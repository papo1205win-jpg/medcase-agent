# MedCase-Agent Pro: Case-Level Multi-Modal, Longitudinal & 3D CT Medical Diagnostic Workstation

> **Disclaimer:** Research & competition prototype only — not a certified medical device and not intended for clinical diagnosis. All bundled cases come from de-identified open-access medical datasets (IU X-Ray / OpenI, MultiCaRe / PubMed Central, ReXGroundingCT).

**MedCase-Agent Pro** is a fully local, privacy-preserving, hypothesis-driven AI agent built for **Healthcare & Wellness Track (9): Case-level Diagnosis of Multi-modal and Multi-view Medical Imaging**. Running entirely on open-weight models (`Qwen2.5-VL-7B`, `TorchXRayVision`, `BiomedCLIP`) on a single 16 GB GPU (RTX 4070 Ti Super), it proactively retrieves only high-yield views/slices on demand, compares longitudinal prior exams, cross-verifies findings across modalities, and proves every conclusion four ways: **100% evidence-cited reports**, **2D pixel-level Grad-CAM & Temporal Change Maps**, **3-Plane Orthogonal CT MPR + real 3D HU nodule coordinates**, and an **interactive 360° 3D organ/CT viewer + Cross-Modal Evidence Graph**.

---

## 5-Stage Hypothesis-Driven Architecture

```text
Patient History + Study Metadata (0 images loaded)
  │
  ▼
[Stage 1] Triage & Differential Planner
  │  Generates ranked differentials & selects minimum high-yield Round 1 actions
  ▼
[Stage 2] On-Demand Tool Executor & Specialist Evidence Extractor
  │  • CXR: frontal view + TorchXRayVision DenseNet (+ 2D Grad-CAM saliency)
  │  • 3D CT: HU-windowed 3×3 montage + BiomedCLIP 36-slice nodule localization
  │  • MRI / Pathology / 2D CT: primary view + BiomedCLIP zero-shot differential scoring
  ▼
[Stage 3] Cross-Modal Consistency Critic & Adaptive Router (bounded loop)
  │  • Early-stops clearly normal CXRs (saves calls)
  │  • Escalates abnormal CXRs to orthogonal lateral view
  │  • Escalates prior-exam cases to compare_temporal_exam (PRIOR | CURRENT | Change Map + Δp)
  │  • Escalates 3D CTs to 3-Plane Orthogonal MPR + 3D HU Nodule Localization (mm & HU)
  │  • Escalates MRI/CT cases to Pathology slide for histological confirmation
  ▼
[Stage 4] Evidence-Grounded Report Synthesizer
  │  Structured Findings, Impression & Differentials citing verified [E#] entries
  ▼
[Stage 5] Deterministic Grounding Guardrail, Evidence Graph & Follow-Up Q&A
     Verifies every claim against the Evidence Table, builds the Interactive Evidence Graph,
     enables grounded Follow-Up Clinical Q&A, and exports Printable HTML/PDF & FHIR JSON
```

---

## Key Features

- **Adaptive Multi-Modal & Longitudinal Tool Suite (`tools/`):**
  - **3-Plane Orthogonal CT MPR & 3D HU Nodule Localization (`tools/ct_processor.py`):** Automatically detects focal lung parenchymal densities directly in raw NIfTI Hounsfield Units (measuring equivalent mm diameter, HU density, and anatomical lobe — e.g. locating a `6.7 mm` right lung nodule vs. `6.2 mm` ground truth on `ct3d_002`) and renders crosshair-locked **Axial | Coronal | Sagittal** MPR views.
  - **Longitudinal Temporal Exam Comparison (`tools/specialists.py`):** Compares prior vs. current radiographs side-by-side (`PRIOR | CURRENT | INTERVAL CHANGE MAP`) and quantifies `TorchXRayVision Δp` across 18 pathologies (`NEW/WORSENED`, `IMPROVED`, `STABLE`).
  - **Universal Cross-Modal & Musculoskeletal Specialist Grounding (`tools/specialists.py`):** Combines `TorchXRayVision` 18-pathology CXR screening (+ pixel-aligned Grad-CAM), a custom GPU-trained **`KneeOsteoporosisNet` (`DenseNet121` + Knee BMD Grad-CAM, `87.8%` Low-BMD sensitivity on 48 unseen held-out radiographs)** for musculoskeletal knee X-rays (`XRay` modality + interactive 3D Knee Joint viewer), and `BiomedCLIP` zero-shot differential scoring across **MRI, Histopathology, 2D CT, and general Bone X-Rays**, with strict modality-compatibility guardrails.
- **Quad-Grounded Interactive Explainability:**
  1. **100% Evidence-Cited Reports** (`[E1]`, `[E2]`, …) audited by a deterministic guardrail.
  2. **2D CXR Grad-CAM & Temporal Change Heatmaps** aligned pixel-for-pixel on radiographs.
  3. **Interactive 360° 3D Organ & Real CT Viewer (`tools/viewer_3d.py`):** Reconstructs skin-free real patient 3D lungs, heart, and continuous spine/ribcage from NIfTI HU (`marching_cubes`), pins detected `Nodule3D_HU` targets to exact 3D millimeter `(X, Y, Z)` coordinates, and renders real MRI-segmented **BodyParts3D** human anatomical meshes for **Knee Joint** (Femur, Tibia, Fibula, Patella with trabecular BMD shading), **Lumbar Spine** (L1–L5, Sacrum, Intervertebral Discs), **Brain & Neuroanatomy** (Cortical Gyri, Cerebellum, Brainstem, Ventricles, Deep Nuclei), and **Abdomen & Vascular** (Liver, Spleen, Pancreas, Kidneys, Adrenals, Aorta, Splenic Vessels).
  4. **Interactive Cross-Modal Evidence Graph (`tools/evidence_graph.py`):** 4-layer Plotly causal graph (`Patient & Studies → Specialist AI Tools → Verified Evidence [E#] → Case Diagnosis`) with emerald support and rose contradiction edges.
- **Interactive 2D CT Slice Scrubber, 3-Plane MPR & PACS Enhancer:** Live axial slider with `(-)` / `(+)` slice stepper, `lung` / `mediastinum` / `soft_tissue` / `bone` HU presets, 1-click **Jump to Nodule / Slice #1**, toggleable **3-Plane Orthogonal MPR**, and live **Brightness / Contrast / Negative Film Invert** controls on both 3D CT and 2D radiographs/scans.
- **Human-in-the-Loop Physician Advisory & Sign-Off:** Automatically generates tiered clinical advisories (`ROUTINE` / `REVIEW RECOMMENDED` / `URGENT`) with tailored next-exam recommendations and physician review questions; attending physicians can record **Agree / Modify / Order Exam** sign-offs directly into exported **Printable Clinical HTML** and **FHIR JSON** (`status: final`).
- **Blind Demo Mode & Bilingual (`English / 繁體中文`) Support:** Toggle **Blind Mode** on during live demos to hide ground truth, then reveal side-by-side comparison afterward; switch UI labels, live Stage 4 reports, physician advisories, and Follow-Up Q&A between **English** and **Traditional Chinese**.
- **Evidence-Grounded Follow-Up Clinical Q&A:** Interactive post-diagnosis chat panel (`answer_followup_question`) answering clinician questions with strict `[E#]` citations and tool-audit explanations, plus 1-click bilingual clinical prompt buttons.
- **Live Stage Streaming & Clinical Export:** Streams each LangGraph stage in real time, supports drag-and-drop **Custom Case Upload**, includes **Instant Replay** on 7 verified hero traces, and exports **Printable Clinical Reports (HTML / Print-to-PDF)** and **FHIR-style JSON bundles**.

---

## Track (9) 6-Metric Ablation Study (25 Real Open-Access Cases, 5 Scenarios + PACS Distractor Stress-Test)

Evaluated across **25 real cases** spanning all five Track (9) scenarios (`8 Multi-View CXR`, `6 Combined Imaging+Pathology`, `3 Volumetric 3D Chest CT`, `3 Multi-Phase Contrast CT`, `5 Longitudinal Multi-Time Exams`) — including **10 multi-exam hospital PACS charts** containing realistic unrelated historical scans (e.g., prior 2021–2022 brain MRI, lumbar spine CT, or sinus CT from other complaints) to stress-test proactive retrieval selectivity. Graded by a strict 4-dimension blind clinical judge (`qwen2.5-coder:14b`) measuring Diagnosis Accuracy, Report Quality, Cross-Modal Consistency, and **Semantic Evidence Support** alongside deterministic retrieval, citation validity, and efficiency metrics ([outputs/ablation_summary.md](outputs/ablation_summary.md)):

| Method | Diag. Acc. | Report Qual. | Retr. Prec. / Rec. | Retr. F1 | Cross-Modal Consist. | Sem. Evidence Support | Cite Valid. (Guardrail) | Avg Images | Eff. Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: Dump-All VLM** | 57.6% | 67.2% | 76.0% / 100.0% | 84.4% | 71.2% | 67.2% | 68.0% | 3.20 | 50.0% |
| **Baseline 2: Vanilla ReAct** | 54.4% | 60.8% | 92.0% / 69.3% | 76.4% | 60.8% | 59.2% | 88.0% | 1.80 | 74.5% |
| **Ours: MedCase-Agent Pro (5-Stage)** | **72.0%** | **77.6%** | **95.3% / 94.0%** | **93.7%** | **76.8%** | **78.4%** | **100.0%** | **2.04** | **72.6%** |

> *Note on Evidence Support metrics:* **Sem. Evidence Support** (`78.4%` vs `67.2%`/`59.2%`) is graded blindly by `qwen2.5-coder:14b` checking whether every claim is strictly proven by its cited `[E#]` entry; **Cite Valid. (Guardrail)** (`100.0%`) measures deterministic structural citation traceability enforced by Stage 5 (zero missing or fabricated `[E#]` IDs).

### Breakdown by Modality & Clinical Scenario ([outputs/ablation_by_modality.md](outputs/ablation_by_modality.md))

| Scenario (Cases) | Dump-All / ReAct / **Ours** — Diag. Acc. | Retr. Prec. (Dump-All → **Ours**) | Retr. F1 (Ours) | Consist. / Sem. Support (Ours) | Avg Images (Dump-All → **Ours**) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3D Chest CT (3)** | 66.7% / 33.3% / **53.3%** | 61.1% → **100.0%** | **100.0%** | **73.3% / 73.3%** | 7.00 → **3.00** *(out of 438–528 slices)* |
| **Multi-Phase Contrast CT (3)** | 86.7% / 80.0% / **80.0%** | 72.2% → **83.3%** | **83.3%** | **80.0% / 80.0%** | 3.00 → **2.00** |
| **Multi-View CXR (8)** | 25.0% / 32.5% / **70.0%** | 68.8% → **91.7%** | **86.7%** | **72.5% / 77.5%** | 2.62 → **1.75** *(early-stops normals)* |
| **Imaging + Pathology (6)** | 76.7% / 70.0% / **80.0%** | 75.0% → **100.0%** | **100.0%** | **80.0% / 80.0%** | 2.83 → **2.00** |
| **Temporal-Longitudinal (5)** | 64.0% / 68.0% / **72.0%** | 100.0% → **100.0%** | **100.0%** | **80.0% / 80.0%** | 2.40 → **2.00** |

---

## Quick Start (Local Open-Weight Setup)

### 1. Prerequisites
- Python 3.11+ (`uv` recommended)
- [Ollama](https://ollama.com/) with `qwen2.5vl:7b` (runs on a 16 GB GPU such as RTX 4070 Ti Super)

### 2. Install & Pull Model
```bash
git clone -b pro https://github.com/papo1205win-jpg/medcase-agent.git
cd medcase-agent
uv sync --no-install-project
ollama pull qwen2.5vl:7b
```

### 3. Launch the Interactive Demo
```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python demo\app.py
```
Open `http://127.0.0.1:7860`:
- Pre-cached **3D CT meshes** and **Instant Replay** traces for 9 hero cases (`ct3d_002`, `iuxray_002`, `iuxray_005`, `multicare_002`, `multicare_003`, `multiphase_ct_001`, `longitudinal_001`, `temporal_001`, `temporal_002`) work immediately out of the box.
- To also download the full raw `.nii.gz` 3D CT volumes (excluded from Git due to GitHub's 100 MB limit) for live 2D CT slice scrubbing and full benchmark re-runs:
  ```bash
  python data\scripts\build_benchmark.py --cxr 8 --multicare 5 --ct 2
  python data\scripts\add_multimodal_cases.py
  python data\scripts\build_temporal_cases.py
  python data\scripts\add_multiphase_and_longitudinal.py
  ```

### 4. Reproduce the 3-Way Ablation Benchmark
```bash
python eval\run_benchmark.py --judge-model qwen2.5-coder:14b
```

---

## Project Structure

```text
medcase-agent-pro/
├── agent/
│   ├── state.py              # Pydantic CaseManifest, EvidenceItem, FinalReport schemas
│   ├── llm_backend.py        # Native Ollama 16k-ctx & OpenAI-compatible VLM client
│   ├── nodes.py              # 5-stage diagnostic nodes + temporal/MPR/multimodal escalation
│   ├── graph.py              # Compiled LangGraph StateGraph, streaming & Follow-Up Q&A
│   └── baselines.py          # Dump-All VLM & Vanilla ReAct ablation baselines
├── tools/
│   ├── registry.py           # Case-scoped tool registry with efficiency telemetry
│   ├── ct_processor.py       # HU windowing, 3×3 montage, 3-Plane MPR & 3D HU nodule detector
│   ├── specialists.py        # TorchXRayVision (+ Grad-CAM), Temporal Delta & BiomedCLIP ranker
│   ├── viewer_3d.py          # Real 3D CT marching_cubes (pinned to real mm nodules) & organ viewer
│   ├── evidence_graph.py     # Interactive 4-layer Cross-Modal Evidence & Causal Graph
│   └── report_exporter.py    # Printable clinical HTML & FHIR-style JSON exporter
├── eval/
│   ├── metrics.py            # 6-metric evaluator + blind LLM-as-a-Judge
│   └── run_benchmark.py      # Resumable 3-way ablation runner (5 Track (9) scenarios)
├── demo/
│   ├── app.py                # Gradio 6 workstation UI (MPR + +/- stepper, 3D Viewer, Evidence Graph, Q&A)
│   └── precomputed_traces/   # 9 verified real Instant Replay traces & visual artifacts
├── data/
│   ├── cases/                # 25 standardized multi-modal cases + cached 3D CT meshes
│   └── scripts/              # Open-access dataset builders (IU X-Ray, MultiCaRe, ReXGroundingCT, Multi-Phase, Longitudinal & PACS distractors)
└── outputs/                  # 25-case 6-metric ablation tables & granular CSV
```

---

## Dataset Citations, Ethics & Licensing

All medical cases are assembled strictly for **non-commercial academic, research, and competition evaluation** from de-identified open-access public datasets (no private hospital records or patient-identifying information):

- **Indiana University Chest X-Ray Collection (Open-i / US NLM)** — accessed via [`ykumards/open-i`](https://huggingface.co/datasets/ykumards/open-i) (**CC BY-NC-ND 4.0**).
- **MultiCaRe Multimodal Clinical Case Dataset (PubMed Central Open Access)** — accessed via [`OpenMed/multicare-case-images`](https://huggingface.co/datasets/OpenMed/multicare-case-images) & [`OpenMed/multicare-images`](https://huggingface.co/datasets/OpenMed/multicare-images) (**CC BY-NC-SA 4.0**; individual PMC source article IDs preserved in each `case.json`).
- **ReXGroundingCT (Harvard Rajpurkar Lab / derived from CT-RATE)** — accessed via [`surajpaib/ReXGroundingCT`](https://huggingface.co/datasets/surajpaib/ReXGroundingCT) (**CC BY-NC-SA 4.0**; raw `.nii.gz` CT volumes are excluded from Git and downloaded on demand via `data/scripts/`).
- **Osteoporosis Knee X-ray Database (Wani & Arora, Shri Mata Vaishno Devi Univ.)** — accessed via [Mendeley Data `fxjm8fb6mw/2`](https://data.mendeley.com/datasets/fxjm8fb6mw/2) (**CC BY 4.0**, non-commercial research; 239 knee radiographs + clinical factors used strictly with an 80/20 stratified split to train `models/knee_osteoporosis_densenet121.pt`, with unseen validation demos `knee_osteo_001`–`002`).
- **BodyParts3D Human Anatomical 3D Meshes (DBCLS / University of Tokyo)** — MRI-segmented 3D anatomical surface meshes for Knee Joint, Lumbar Spine, Brain, and Abdominal Organs (`assets/anatomy_3d/*.npz`, built via `scripts/build_anatomy_3d_assets.py` from [BodyParts3D](https://lifesciencedb.jp/bp3d/) / [`Kevin-Mattheus-Moerman/BodyParts3D`](https://github.com/Kevin-Mattheus-Moerman/BodyParts3D), **CC BY-SA 2.1 JP**; Copyright © The Database Center for Life Science).
- **Open-Weight Models:** `Qwen2.5-VL-7B` & `Qwen2.5-Coder-14B` (via Ollama), Microsoft `BiomedCLIP` (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`), `TorchXRayVision` (`densenet121-res224-all`), and local FP16 `KneeOsteoporosisNet` (`models/knee_osteoporosis_densenet121.pt`).

*Research & competition prototype only — not FDA/CE/NMPA cleared and not intended for clinical decision-making.*
