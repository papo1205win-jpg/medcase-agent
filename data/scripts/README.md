# Mini-Benchmark Data Sources (Open Access, HK-Friendly)

Assemble 30–60 curated cases covering all 3 Track (9) scenarios into `data/cases/<case_id>/case.json`:

1. **Multi-view Chest X-Ray (15–20 cases)** — **IU X-Ray (OpenI)**
   - Contains paired frontal + lateral CXRs, clinical indications, Findings, and Impression.
   - Tip: Include both normal/obvious cases and lateral-dependent cases (retrocardiac opacity, small pleural effusion, vertebral compression).

2. **Multi-slice Chest CT (10–20 cases)** — **CT-RATE** (Hugging Face)
   - Download individual `.nii.gz` validation volumes selectively (do not download the entire archive).
   - Pair each volume with its report and abnormality labels.

3. **Combined Imaging + Pathology + History (10–20 cases)** — **MultiCaRe (PMC Open Access)** or **TCIA + TCGA**
   - MultiCaRe bundles clinical case reports with patient history, multiple imaging modalities, pathology images, and final diagnosis.
   - Add 2–4 non-essential distractor views/slices per case and label `required_evidence_ids` in `case.json` so `eval/metrics.py` can measure Retrieval Precision/Recall and Tool Efficiency.
