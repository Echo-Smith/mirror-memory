# Cross-Model Independent Judge Audit Report

- **Date**: `2026-12-09T09:31:47.687417+00:00` | **Git**: `c4929e5`
- **Original Answering & Judge Model**: `deepseek-v4.1-flash-1017-direct`
- **Independent Audit Judge Model**: `qwen3.8-flash`
- **Total Audited Verdicts**: `882` (errors=0, cache_hits=0)

## Dataset: `locomo` (N = 200 non-abstention/non-adversarial QAs × 3 tiers)

- **Inter-Judge Raw Agreement**: **98.5%** | **Cohen's κ**: **0.964**
- **Self-Preference Bias (`(Orig-Indep)_PA - (Orig-Indep)_RAG`)**: **+0.0%** (near 0% refutes self-preference bias)

| Tier | Orig Judge Acc | **Indep Judge Acc** | Orig − Indep | Raw Agreement | Cohen's κ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pure_rag` | 68.0% | **69.0%** | -1.0% | 99.0% | 0.977 |
| `pa_l1` | 68.0% | **67.5%** | +0.5% | 98.5% | 0.966 |
| `pa_full` | 76.0% | **77.0%** | -1.0% | 98.0% | 0.944 |

- **Under Independent Judge (`PA Full` vs `Pure-RAG@15`)**: **+8.0%** (24 vs 8, exact McNemar `p = 7.000e-03`)
- **Under Independent Judge (`PA Full` vs `PA-L1 Only` Layer-2 Ablation)**: **+9.5%** (26 vs 7, exact McNemar `p = 1.319e-03`)

## Dataset: `longmemeval_s` (N = 94 non-abstention/non-adversarial QAs × 3 tiers)

- **Inter-Judge Raw Agreement**: **97.9%** | **Cohen's κ**: **0.936**
- **Self-Preference Bias (`(Orig-Indep)_PA - (Orig-Indep)_RAG`)**: **+0.0%** (near 0% refutes self-preference bias)

| Tier | Orig Judge Acc | **Indep Judge Acc** | Orig − Indep | Raw Agreement | Cohen's κ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pure_rag` | 81.9% | **80.8%** | +1.1% | 98.9% | 0.965 |
| `pa_l1` | 73.4% | **73.4%** | +0.0% | 95.7% | 0.891 |
| `pa_full` | 83.0% | **81.9%** | +1.1% | 98.9% | 0.963 |

- **Under Independent Judge (`PA Full` vs `Pure-RAG@15`)**: **+1.1%** (5 vs 4, exact McNemar `p = 1.000e+00`)
- **Under Independent Judge (`PA Full` vs `PA-L1 Only` Layer-2 Ablation)**: **+8.5%** (10 vs 2, exact McNemar `p = 3.857e-02`)
