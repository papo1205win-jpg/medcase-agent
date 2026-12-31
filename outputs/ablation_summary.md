# Track (9) 6-Metric Ablation Study (30 Real Open-Access Cases)

| Method | Diag. Acc. | Report Qual. | Retr. Prec. | Retr. Rec. | Retr. F1 | Cross-Modal Consist. | Sem. Evidence Support | Cite Valid. (Guardrail) | Avg Images | Avg Tools | Avg Tokens | Eff. Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: Dump-All VLM** | 62.0% | 70.0% | 79.4% | 100.0% | 86.8% | 72.7% | 70.0% | 60.0% | 2.93 | 2.43 | 3613 | 50.0% |
| **Baseline 2: Vanilla ReAct** | 60.0% | 65.3% | 93.3% | 74.4% | 80.3% | 66.0% | 64.0% | 88.3% | 1.77 | 2.77 | 4906 | 70.8% |
| **Ours: MedCase-Agent (5-Stage)** | 74.0% | 79.3% | 97.8% | 95.0% | 95.3% | 78.7% | 80.0% | 100.0% | 1.93 | 4.50 | 8153 | 70.1% |
