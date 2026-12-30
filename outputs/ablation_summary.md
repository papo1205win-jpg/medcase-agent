# Track (9) 6-Metric Ablation Study (27 Real Open-Access Cases)

| Method | Diag. Acc. | Report Qual. | Retr. Prec. | Retr. Rec. | Retr. F1 | Cross-Modal Consist. | Sem. Evidence Support | Cite Valid. (Guardrail) | Avg Images | Avg Tools | Avg Tokens | Eff. Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: Dump-All VLM** | 58.5% | 68.1% | 79.6% | 100.0% | 86.8% | 71.9% | 68.1% | 66.7% | 2.96 | 2.41 | 3641 | 50.0% |
| **Baseline 2: Vanilla ReAct** | 57.0% | 63.0% | 92.6% | 71.6% | 78.1% | 63.7% | 61.5% | 87.0% | 1.74 | 2.74 | 4825 | 71.3% |
| **Ours: MedCase-Agent (5-Stage)** | 71.9% | 77.8% | 97.5% | 94.4% | 94.8% | 77.0% | 78.5% | 100.0% | 1.93 | 4.22 | 8015 | 70.5% |
