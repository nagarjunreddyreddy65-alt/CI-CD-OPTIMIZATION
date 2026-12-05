# ML-Driven Intelligent CI/CD Pipeline Optimization

Leakage-safe machine learning system for **pre-build CI failure prediction**, **execution-time regression**, and **risk-gated CI compute optimization**, trained and evaluated chronologically on **925,897 genuine builds** (collapsed from **3,881,992 job rows**) across **948 open-source repositories** in Python, Ruby, Java, and Go from the TravisTorrent (`final-2017-01-25`) release.

---

## Key Measured Results (Untouched Chronological 15% Holdout Test Set)

All thresholds and model choices were selected strictly on the chronological validation split (zero test peeking; zero post-build `tr_log_*` features).

### 1. Build Failure Classification (`passed` vs `failed`, $N_{\text{test}} = 128,756$ builds)

| Model / Baseline | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | ECE (Calibration Error) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always Predict "Pass" | 0.5000 | 0.1791 | 82.09% | 0.00% | 0.00% | 0.0000 | 17.91% |
| Heuristic: Same as Previous Build | 0.7565 | 0.4410 | 86.19% | 62.12% | 58.64% | 0.6033 | 13.74% |
| Heuristic: Rolling-20 Failure Rate | 0.8294 | 0.6079 | 86.31% | 71.21% | 39.56% | 0.5087 | 2.84% |
| Logistic Regression (Val-F1 Threshold) | 0.8892 | 0.7433 | 88.00% | 66.20% | 67.42% | 0.6680 | 0.92% |
| Random Forest (Val-F1 Threshold) | 0.8911 | 0.7546 | 88.80% | 70.46% | 64.46% | 0.6733 | 1.72% |
| **HGB — Full (57 features, $\tau = 0.50$)** | **0.8968** | **0.7662** | **89.86%** | **81.25%** | 56.42% | 0.6659 | **0.64%** |
| **HGB — Full (57 features, Val-F1 $\tau = 0.306$)** | **0.8968** | **0.7662** | 88.34% | 67.32% | **67.75%** | **0.6754** | **0.64%** |
| **HGB — Portable (48 Git+CI features, $\tau = 0.50$)** | **0.8964** | **0.7662** | **89.89%** | **81.42%** | 56.40% | 0.6664 | **0.61%** |
| **HGB — Portable (48 Git+CI features, Val-F1 $\tau = 0.365$)** | **0.8964** | **0.7662** | 89.19% | 72.27% | 64.32% | **0.6806** | **0.61%** |

* **Cross-Project Generalization (Leave-190-Projects-Out, $N = 166,796$ builds on unseen repos):** **0.8910 ROC-AUC**, **0.7473 PR-AUC**, **89.66% accuracy**, **80.31% precision**, **0.30% ECE**.
* **Secondary Target (`passed` vs `failed + errored`, $N_{\text{test}} = 138,394$):** **0.8855 ROC-AUC**, **0.7826 PR-AUC**, **0.6880 F1**.

### 2. Build Duration Regression ($N_{\text{test}} = 138,033$ builds, median = 769 s)

| Predictor | MAE (s) | RMSE (s) | $R^2$ | $R^2$ (log) | Within $\pm 25\%$ |
|---|---:|---:|---:|---:|---:|
| Global Median | 1,628.2 | 3,976.3 | -0.1417 | -0.0581 | 18.47% |
| Per-Project Median | 1,280.4 | 3,044.4 | 0.3307 | 0.0939 | 17.51% |
| Previous Build Duration | 346.9 | 1,483.6 | 0.8411 | 0.8457 | 80.76% |
| Project Rolling-5 Median | 303.2 | 1,300.6 | 0.8779 | 0.8846 | 83.86% |
| **HGB L1 Log-Duration — Full (57 feat)** | **283.7** | **1,052.4** | **0.9200** | **0.9184** | **85.12%** |
| **HGB L1 Log-Duration — Portable (48 feat)** | **281.6** | **1,046.8** | **0.9209** | **0.9185** | **85.24%** |

### 3. CI Compute-Time Optimization Replay ($N_{\text{test}} = 128,755$ builds, 74,993.3 CI hours)

| Gating Policy (Thresholds Selected Strictly on Validation) | Builds Skipped | Wall-Clock CI Time Saved | CI Hours Saved | Failing Builds Caught Immediately | Caught Within $\le 1$ Build |
|---|---:|---:|---:|---:|---:|
| Heuristic: Rolling-20 Fail Rate $\le 5\%$ | 42.34% | 33.11% | 24,829 h | 86.99% | — |
| **ML Pure Skip — Balanced (Full)** | 50.39% | **30.57%** | **22,927 h** | **91.62%** | — |
| **ML Pure Skip — Balanced (Portable)** | 51.18% | **31.31%** | **23,478 h** | **91.20%** | — |
| **ML Streak-Capped Online ($\le 3$ skips, Full)** | 48.57% | **33.88%** | **25,406 h** | **89.52%** | **99.88%** |
| **ML Streak-Capped Online ($\le 3$ skips, Portable)** | 49.17% | **34.22%** | **25,663 h** | **88.96%** | **99.86%** |
| **ML Fast-Path Smoke Stage (15% smoke cost, Portable)** | 58.96% | **33.12%** | **24,835 h** | **87.96%** | — |

---

## Visual Overview

![CI Optimization Pareto Frontier](reports/figures/05_ci_time_savings_pareto_frontier.png)

![ROC and Precision-Recall Curves](reports/figures/01_roc_and_pr_curves.png)

See [reports/EVALUATION_REPORT.md](reports/EVALUATION_REPORT.md) for all five diagnostic plots, subgroup analyses, and methodology notes, and [docs/PLACEMENT_AND_VIVA_GUIDE.md](docs/PLACEMENT_AND_VIVA_GUIDE.md) for interview preparation.

---

## Repository Structure

```text
CI-CD-OPTIMIZATION/
├── configs/default.yaml              # Paths, split ratios, seed, replay targets
├── src/cicd_opt/
│   ├── data.py                       # Chunked 3.3 GB CSV -> 1-row-per-build + SHA-256 manifest
│   ├── features.py                   # Strictly causal pre-build features (57 Full / 48 Portable)
│   ├── splits.py                     # Chronological 70/15/15 split on gh_build_started_at
│   ├── metrics.py                    # Classification, ECE, Brier, bootstrap CIs, regression
│   ├── classify.py                   # HGB + LogReg + RF + baselines + cross-project check
│   ├── regress.py                    # Log-duration L1/L2 HGB + Ridge + per-project baselines
│   ├── replay.py                     # Wall-clock CI time-saving replay & streak-capped policy
│   ├── plots.py                      # Reproducible Matplotlib evaluation figures
│   ├── cli.py                        # `python -m cicd_opt` CLI
│   └── runtime/
│       ├── collect.py                # Extracts 48 portable features from live Git + history.json
│       ├── predict.py                # Emits risk.json, safety overrides & $GITHUB_OUTPUT
│       └── api.py                    # FastAPI microservice (/health, /model-info, /predict)
├── models/                           # Serialized joblib artifacts (~2.5 MB each)
├── reports/                          # JSON metrics, dataset manifest, and figures/
├── integrations/Jenkinsfile          # Declarative Jenkins pipeline with ML stage gating
├── .github/workflows/ci.yml          # GitHub Actions workflow using `cicd_opt predict-repo`
├── docs/PLACEMENT_AND_VIVA_GUIDE.md  # Resume bullets, architecture walkthrough & viva Q&A
└── tests/                            # Leakage, causality, replay, CLI & FastAPI test suite
```

---

## Quickstart

### 1. Install

```bash
pip install -e ".[dev]"
```

### 2. Launch the 8-Page Interactive Command Center Dashboard

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000/dashboard** in your browser:
- **`/dashboard/overview`** — Executive Pipeline Overview, live KPIs, clickable 6-stage architecture flow & run inspector modals.
- **`/dashboard/simulator`** — **Interactive Live Commit, AST, 21-Rule Safety & 128,755-Build Pareto Explorer** (tweak files, diff churn, PR/branch flags, execute real `pytest` subsets live, and drag the CI time-saving threshold slider).
- **`/dashboard/ai-insights`** — Certified 925,897-Build Histogram GBDT Registry (`0.8968` ROC-AUC, `0.61%` ECE, $R^2 = 0.9209$), benchmark comparison table, and 6 empirical evaluation curves.
- **`/dashboard/optimization`** — Python AST + NetworkX transitive test mapping & the 21 Deterministic Safety Fallback Rules.
- **`/dashboard/history`** — Searchable, filterable CI pipeline execution ledger.
- **`/dashboard/security`** — DevSecOps SAST (`Bandit`), SCA (`pip-audit`), and Secret (`Gitleaks`) audit ledger.
- **`/dashboard/observability`** — Hardware CPU/RAM telemetry, statistical Z-score ($\ge 2.5\sigma$) anomaly detection & failure event correlation.
- **`/dashboard/health`** — PostgreSQL/SQLite connectivity, SHA-256 artifact integrity verification & OpenAPI `/docs`.

### 3. Score Any Git Repository via CLI (GitHub Actions / Jenkins Gate)

```bash
python -m cicd_opt predict-repo . --mode balanced --out risk.json
```

### 4. Reproduce the Full 925,897-Build Pipeline from Raw TravisTorrent CSV

Place `final-2017-01-25.csv` (DOI: `10.6084/m9.figshare.19314170`, SHA-256: `53c609755818de02a016077927e9829d7765e182dd3d3b1cd8c550c7f0ea75ed`) at `../final-2017-01-25.csv` (or pass `--raw-csv <path>`), then run:

```bash
python -m cicd_opt all
```

Or run individual stages (`prepare`, `featurize`, `classify`, `regress`, `replay`, `plots`).

### 5. Run Verification & Anti-Leakage Tests

```bash
python -m pytest -v
```
