# Track (9) 6-Metric Ablation Study (25 Real Open-Access Cases)

| Method | Diag. Acc. | Report Qual. | Retr. Prec. | Retr. Rec. | Retr. F1 | Cross-Modal Consist. | Sem. Evidence Support | Cite Valid. (Guardrail) | Avg Images | Avg Tools | Avg Tokens | Eff. Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: Dump-All VLM** | 57.6% | 67.2% | 76.0% | 100.0% | 84.4% | 71.2% | 67.2% | 68.0% | 3.20 | 2.60 | 3915 | 50.0% |
| **Baseline 2: Vanilla ReAct** | 54.4% | 60.8% | 92.0% | 69.3% | 76.4% | 60.8% | 59.2% | 88.0% | 1.80 | 2.80 | 5059 | 74.5% |
| **Ours: MedCase-Agent (5-Stage)** | 72.0% | 77.6% | 95.3% | 94.0% | 93.7% | 76.8% | 78.4% | 100.0% | 2.04 | 4.32 | 8485 | 72.6% |
