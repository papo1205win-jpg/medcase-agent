# MedCase-Agent: Case-Level Multi-Modal & Multi-View Medical Diagnostic Agent

> **Disclaimer:** Research & competition prototype only — not a certified medical device and not intended for clinical diagnosis. All bundled cases come from de-identified open-access medical datasets (IU X-Ray / OpenI, MultiCaRe / PubMed Central, ReXGroundingCT).

**MedCase-Agent** is a fully local, privacy-preserving, hypothesis-driven AI agent built for **Healthcare & Wellness Track (9): Case-level Diagnosis of Multi-modal and Multi-view Medical Imaging**. Running entirely on open-weight models (`Qwen2.5-VL-7B`, `TorchXRayVision`, `BiomedCLIP`) on a single 16 GB GPU (RTX 4070 Ti Super), it proactively retrieves only high-yield views/slices on demand, cross-verifies findings across modalities, and proves every conclusion three ways: **100% evidence-cited reports**, **2D pixel-level Grad-CAM saliency heatmaps**, and an **interactive 360°-rotatable 3D organ & real CT viewer**.

---

## 5-Stage Hypothesis-Driven Architecture

```text
Patient History + Study Metadata (0 images loaded)
  │
  ▼
[Stage 1] Triage & Differential Planner
  │  Generates ranked differentials & selects minimum high-yield Round 1 actions
  ▼
[Stage 2] On-Demand Tool Executor & Evidence Extractor
  │  • CXR: fetches frontal view + TorchXRayVision DenseNet (+ 2D Grad-CAM saliency)
  │  • 3D CT: 1 HU-windowed 3×3 montage + BiomedCLIP 36-slice nodule localization
  │  • Imaging + Pathology: primary radiology view first (skips duplicate planes)
  ▼
[Stage 3] Cross-Modal Consistency Critic & Adaptive Router (bounded loop)
  │  • Early-stops clearly normal CXRs (saves calls)
  │  • Escalates abnormal CXRs to orthogonal lateral view
  │  • Zooms 3D CTs into top 3 well-spaced high-res axial slices (3 / 438–528 slices)
  │  • Escalates MRI/CT cases to Pathology slide for histological confirmation
  ▼
[Stage 4] Evidence-Grounded Report Synthesizer
  │  Structured Findings, Impression & Differentials citing verified [E#] entries
  ▼
[Stage 5] Deterministic Grounding Guardrail & Efficiency Audit
     Verifies every claim against the Evidence Table + exports HTML/PDF & FHIR JSON
```

---

## Key Features

- **Adaptive Multi-Modal Tool Suite (`tools/`):** Metadata-first catalog inspection, HU-windowed 3×3 CT montage browsing, BiomedCLIP multi-prompt slice localization, targeted high-res CT slice zoom, `TorchXRayVision` 18-pathology screening, and modality compatibility guardrails.
- **Triple-Grounded Explainability:**
  1. **100% Evidence-Cited Reports** (`[E1]`, `[E2]`, …) backed by a verified Evidence Table.
  2. **2D CXR Grad-CAM Attention Heatmaps** aligned pixel-for-pixel on chest radiographs.
  3. **Interactive 360° 3D Organ & Real CT Viewer** (`tools/viewer_3d.py`) — reconstructs real patient 3D lungs, heart, and continuous spine/ribcage directly from NIfTI Hounsfield Units (`marching_cubes`), overlays `BiomedCLIP` axial slice planes, and maps 2D CXR/MRI/Pathology diagnoses onto negation-aware 3D organ models.
- **Interactive 2D CT Slice Scrubber & HU Window Switcher:** Live axial slider (`lung` / `mediastinum` / `soft_tissue` / `bone` HU presets) with 1-click **Jump to Agent Top Localized Slice**.
- **Live Stage Streaming & Clinical Export:** Streams each LangGraph stage in real time, supports drag-and-drop **Custom Case Upload**, includes **Instant Replay** on saved verified hero traces, and exports **Printable Clinical Reports (HTML / Print-to-PDF)** and **FHIR-style JSON bundles**.

---

## Track (9) 6-Metric Ablation Study (15 Real Open-Access Cases)

Evaluated across **15 real cases** (`8 Multi-View CXR`, `4 Combined Imaging+Pathology`, `3 Volumetric 3D Chest CT`) using a blind clinical judge (`qwen2.5-coder:14b`) + deterministic retrieval, grounding, and efficiency metrics ([outputs/ablation_summary.md](outputs/ablation_summary.md)):

| Method | Diag. Acc. | Report Qual. | Retr. Prec. / Rec. | Retr. F1 | Cross-Modal Consist. | Evidence Grounding | Avg Images | Eff. Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: Dump-All VLM** | 45.3% | 62.7% | 87.8% / 100.0% | 92.0% | 93.3% | 60.0% | 3.00 | 50.0% |
| **Baseline 2: Vanilla ReAct** | 38.7% | 50.7% | 96.7% / 73.3% | 80.0% | 77.3% | 86.7% | 1.67 | 74.2% |
| **Ours: MedCase-Agent (5-Stage)** | **68.0%** | **76.0%** | **93.3% / 96.7%** | **93.3%** | **88.0%** | **100.0%** | **2.13** | **64.2%** |

### Breakdown by Modality ([outputs/ablation_by_modality.md](outputs/ablation_by_modality.md))

| Scenario (Cases) | Dump-All / ReAct / **Ours** — Diag. Acc. | Report Qual. (Ours) | Retr. F1 (Ours) | Grounding (Ours) | Avg Images (Dump-All → **Ours**) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3D Chest CT (3)** | 66.7% / 40.0% / **73.3%** | **80.0%** | **100.0%** | **100.0%** | 6.00 → **3.00** *(out of 438–528 slices)* |
| **Multi-View CXR (8)** | 25.0% / 27.5% / **67.5%** | **77.5%** | **87.5%** | **100.0%** | 2.00 → **1.88** |
| **Imaging + Pathology (4)** | 70.0% / 60.0% / **65.0%** | **70.0%** | **100.0%** | **100.0%** | 2.75 → **2.00** |

---

## Quick Start (Local Open-Weight Setup)

### 1. Prerequisites
- Python 3.11+ (`uv` recommended)
- [Ollama](https://ollama.com/) with `qwen2.5vl:7b` (runs on a 16 GB GPU such as RTX 4070 Ti Super)

### 2. Install & Pull Model
```bash
git clone <your-repo-url>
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
- Pre-cached **3D CT meshes** and **Instant Replay** traces for 5 hero cases (`ct3d_002`, `iuxray_002`, `iuxray_005`, `multicare_002`, `multicare_003`) work immediately out of the box.
- To also download the full raw `.nii.gz` 3D CT volumes (excluded from Git due to GitHub's 100 MB limit) for live 2D CT slice scrubbing and full benchmark re-runs:
  ```bash
  python data\scripts\build_benchmark.py --cxr 8 --multicare 5 --ct 2
  python data\scripts\add_multimodal_cases.py
  ```

### 4. Reproduce the 3-Way Ablation Benchmark
```bash
python eval\run_benchmark.py --judge-model qwen2.5-coder:14b
```

---

## Project Structure

```text
medcase-agent/
├── agent/
│   ├── state.py              # Pydantic CaseManifest, EvidenceItem, FinalReport schemas
│   ├── llm_backend.py        # Native Ollama 16k-ctx & OpenAI-compatible VLM client
│   ├── nodes.py              # 5-stage diagnostic nodes + grounding guardrail
│   ├── graph.py              # Compiled LangGraph StateGraph + live streaming
│   └── baselines.py          # Dump-All VLM & Vanilla ReAct ablation baselines
├── tools/
│   ├── registry.py           # Case-scoped tool registry with efficiency telemetry
│   ├── ct_processor.py       # HU windowing, 3×3 montage, cached 2D CT slice scrubber
│   ├── specialists.py        # TorchXRayVision (+ Grad-CAM) & BiomedCLIP slice ranker
│   ├── viewer_3d.py          # Real 3D CT marching_cubes & negation-aware 3D organ viewer
│   └── report_exporter.py    # Printable clinical HTML & FHIR-style JSON exporter
├── eval/
│   ├── metrics.py            # 6-metric evaluator + blind LLM-as-a-Judge
│   └── run_benchmark.py      # Resumable 3-way ablation runner
├── demo/
│   ├── app.py                # Gradio 6 interactive workstation UI
│   └── precomputed_traces/   # Verified real Instant Replay traces & visual artifacts
├── data/
│   ├── cases/                # Standardized multi-modal cases + cached 3D CT meshes
│   └── scripts/              # Open-access dataset builders (IU X-Ray, MultiCaRe, ReXGroundingCT)
└── outputs/                  # 15-case 6-metric ablation tables & granular CSV
```
