# Empirical Evaluation Report — ML-Driven CI/CD Pipeline Optimization

Every number in this report is measured directly from the `final-2017-01-25.csv` TravisTorrent release using deterministic chronological splits (`seed = 42`). Raw machine-readable outputs are stored in `dataset_manifest.json`, `classification_results.json`, `regression_results.json`, and `replay_results.json`.

---

## 1. Dataset Provenance & Hygiene Audit

| Property | Measured Value |
|---|---|
| Source File | `final-2017-01-25.csv` (3,556,324,060 bytes / 3.31 GiB) |
| Source SHA-256 | `53c609755818de02a016077927e9829d7765e182dd3d3b1cd8c550c7f0ea75ed` |
| Raw Job Rows | 3,881,992 |
| Unique Builds (`tr_build_id`) | **925,897** (mean 4.19 jobs/build; **0** builds with conflicting job status or duration) |
| Distinct Repositories (`gh_project_name`) | **948** |
| Languages (Build Count) | Python: 338,176 · Ruby: 273,220 · Java: 200,561 · Go: 113,940 |
| Chronological Span (`gh_build_started_at`) | `2011-04-16 11:24:39 UTC` → `2016-08-31 23:59:27 UTC` |
| Build Outcomes (`tr_status`) | `passed`: 691,164 (74.65%) · `failed`: 167,204 (18.06%) · `errored`: 64,256 (6.94%) · `canceled`: 3,272 (0.35%) · `started`: 1 |
| Empirical Audit Exclusions | All `tr_log_*` columns excluded (post-build leakage); `gh_num_commits_in_push` excluded after audit found 100% null across all 925,897 builds (`git_num_all_built_commits` is 0% null). |

---

## 2. Leakage-Safe Feature Sets

Two strictly pre-build feature sets are evaluated side-by-side:

1. **`full` (57 features):** All non-empty pre-build TravisTorrent attributes plus causal history and diff ratios:
   - **Code Change & Ratios (17):** `git_diff_src_churn`, `git_diff_test_churn`, `gh_diff_files_added`, `gh_diff_files_deleted`, `gh_diff_files_modified`, `gh_diff_tests_added`, `gh_diff_tests_deleted`, `gh_diff_src_files`, `gh_diff_doc_files`, `gh_diff_other_files`, `git_num_all_built_commits`, `gh_num_commits_on_files_touched`, `total_churn_log`, `test_churn_ratio`, `total_files_changed`, `churn_per_file_log`, `src_without_tests`.
   - **Project & Context (15):** `gh_team_size`, `gh_sloc`, `gh_test_lines_per_kloc`, `gh_test_cases_per_kloc`, `gh_asserts_cases_per_kloc`, `gh_repo_age`, `gh_repo_num_commits`, `gh_is_pr`, `is_default_branch`, `gh_by_core_team_member`, `gh_description_complexity`, `hour_utc`, `weekday`, `gh_lang`, `git_prev_commit_resolution_status`.
   - **Strictly Causal Multi-Horizon History (25):** per-project shifted outcomes (`prev_failed`, `prev_errored`, `prev_canceled`, `proj_fail_rate_5`, `proj_fail_rate_20`, `proj_fail_rate_all`, `proj_broken_rate_20`, `fail_rate_trend`, `builds_since_fail`, `builds_since_broken`, `hours_since_prev_build`, `proj_build_idx_log`), per-branch history (`br_prev_failed`, `br_fail_rate_5`, `br_build_idx_log`), causal git-DAG parent lookup (`parent_build_failed`, `parent_build_broken`, `parent_dur_log`, guarded by `parent_started_at < started_at`), commit rebuild history (`commit_built_before`, `commit_prev_failed`), and prior duration history (`prev_dur_log`, `dur_med5_log`, `dur_med20_log`, `br_prev_dur_log`, `prev_dur_delta_med20`).
2. **`portable` (48 features):** Drops the 9 TravisTorrent-only static analyzer columns (`gh_sloc`, `*_per_kloc`, `gh_diff_tests_*`, `gh_by_core_team_member`, `gh_description_complexity`, `git_prev_commit_resolution_status`) so the exact feature vector is computable live in **GitHub Actions** or **Jenkins** from `git` + the CI run ledger (`cicd_opt.runtime.collect`).

---

## 3. Build Failure Classification Results

### 3.1 Chronological Partition (`passed` vs `failed`, `errored` dropped)

- **Train (70%):** 600,857 builds (`2011-04-16` → `2015-11-21`, failure rate 20.51%)
- **Validation (15%):** 128,755 builds (`2015-11-21` → `2016-04-08`, failure rate 16.26%)
- **Untouched Test (15%):** 128,756 builds (`2016-04-08` → `2016-08-31`, failure rate 17.91%)

### 3.2 Holdout Test Comparison ($N = 128,756$)

| Model | Threshold ($\tau$) | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | MCC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always Pass | 0.500 | 0.5000 | 0.1791 | 82.09% | 0.00% | 0.00% | 0.0000 | 0.0000 | 0.1791 | 0.1791 |
| Same as Previous Build | 0.500 | 0.7565 | 0.4410 | 86.19% | 62.12% | 58.64% | 0.6033 | 0.5201 | 0.1378 | 0.1374 |
| Rolling-20 Fail Rate | 0.500 | 0.8294 | 0.6079 | 86.31% | 71.21% | 39.56% | 0.5087 | 0.4621 | 0.1034 | 0.0284 |
| Logistic Regression | 0.500 | 0.8892 | 0.7433 | 89.22% | 76.44% | 57.50% | 0.6563 | 0.6023 | 0.0822 | 0.0092 |
| Logistic Regression (Val-F1) | 0.329 | 0.8892 | 0.7433 | 88.00% | 66.20% | 67.42% | 0.6680 | 0.5948 | 0.0822 | 0.0092 |
| Random Forest | 0.500 | 0.8911 | 0.7546 | 89.67% | 80.46% | 55.90% | 0.6597 | 0.6150 | 0.0806 | 0.0172 |
| Random Forest (Val-F1) | 0.367 | 0.8911 | 0.7546 | 88.80% | 70.46% | 64.46% | 0.6733 | 0.6067 | 0.0806 | 0.0172 |
| **HGB Full** | **0.500** | **0.8968** | **0.7662** | **89.86%** | **81.25%** | 56.42% | 0.6659 | **0.6225** | **0.0783** | **0.0064** |
| **HGB Full (Val-F1)** | **0.306** | **0.8968** | **0.7662** | 88.34% | 67.32% | **67.75%** | **0.6754** | 0.6043 | **0.0783** | **0.0064** |
| **HGB Full (Val-90% Recall)** | **0.073** | **0.8968** | **0.7662** | 66.11% | 33.57% | **91.19%** | 0.4908 | 0.3976 | **0.0783** | **0.0064** |
| **HGB Portable** | **0.500** | **0.8964** | **0.7662** | **89.89%** | **81.42%** | 56.40% | 0.6664 | **0.6234** | **0.0782** | **0.0061** |
| **HGB Portable (Val-F1)** | **0.365** | **0.8964** | **0.7662** | 89.19% | 72.27% | 64.32% | **0.6806** | 0.6174 | **0.0782** | **0.0061** |

* **95% Bootstrap Confidence Intervals (`HGB Full` @ Val-F1, 200 resamples):**
  - ROC-AUC: `[0.8944, 0.8992]` · PR-AUC: `[0.7606, 0.7709]` · F1: `[0.6703, 0.6795]` · Accuracy: `[88.14%, 88.49%]`.
* **Confusion Matrix (`HGB Portable` @ Val-F1 $\tau = 0.3655$):** `TN = 100,013`, `FP = 5,689`, `FN = 8,226`, `TP = 14,828` (Specificity = **94.62%**).

![ROC and PR Curves](figures/01_roc_and_pr_curves.png)

![Calibration and Risk Distribution](figures/02_calibration_and_risk_distribution.png)

### 3.3 Subgroup & Cross-Project Generalization (`HGB Full` @ Val-F1)

| Subgroup / Experiment | Test Builds ($N$) | Base Fail Rate | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **First-Failure Regime (`prev_failed == 0`)** | 106,566 | 8.81% | **0.8130** | **0.4319** | **91.59%** | 54.22% | 29.71% | 0.3838 |
| **Post-Failure Regime (`prev_failed == 1`)** | 21,764 | 62.12% | **0.8629** | **0.9211** | 72.81% | 71.26% | **94.25%** | **0.8116** |
| **Pull Requests (`gh_is_pr == 1`)** | 20,613 | 17.70% | **0.8711** | **0.6943** | **87.28%** | 65.44% | 59.71% | 0.6244 |
| **Branch Pushes (`gh_is_pr == 0`)** | 108,143 | 17.94% | **0.9011** | **0.7780** | **88.54%** | 67.63% | 69.27% | 0.6844 |
| **Language: Python** | 46,482 | 16.93% | 0.9007 | 0.7639 | 89.08% | 68.08% | 66.83% | 0.6745 |
| **Language: Java** | 31,493 | 20.31% | **0.9128** | **0.8274** | 88.95% | 72.43% | 73.64% | **0.7303** |
| **Language: Ruby** | 30,086 | 18.12% | 0.8759 | 0.7235 | 86.75% | 63.04% | 64.98% | 0.6399 |
| **Language: Go** | 20,695 | 16.13% | 0.8883 | 0.7022 | 88.03% | 62.84% | 63.19% | 0.6301 |
| **Leave-190-Projects-Out ($\tau = 0.50$)** | 166,796 | 17.43% | **0.8910** | **0.7473** | **89.66%** | **80.31%** | 53.90% | 0.6451 |

### 3.4 Secondary Target (`passed` vs `failed + errored`, $N_{\text{test}} = 138,394$)

- **Always Pass:** Accuracy 77.54%, ROC-AUC 0.5000
- **Same as Previous Build:** Accuracy 83.92%, F1 0.6407, ROC-AUC 0.7701, PR-AUC 0.4943
- **HGB Full ($\tau = 0.50$):** Accuracy **87.52%**, Precision **80.66%**, Recall 58.45%, F1 0.6779, **ROC-AUC 0.8855**, **PR-AUC 0.7826**
- **HGB Full (Val-F1 $\tau = 0.337$):** Accuracy 86.04%, Precision 69.10%, Recall 68.51%, **F1 0.6880**

![Permutation Feature Importance](figures/03_feature_importance_pr_auc.png)

---

## 4. Build Execution-Time Regression Results

Completed builds (`passed`, `failed`, `errored`) with positive duration are split 70/15/15 chronologically and capped at the **training** 99.9th percentile (`38,086.9 s`, preventing extreme multi-day hung containers from distorting MSE while keeping test evaluation leakage-free). Validation loss selection picks `loss="absolute_error"` on $\log(1 + T)$ because $\exp(\text{median}(\log(1 + T))) - 1 = \text{median}(T)$ avoids Jensen's inequality bias under skewed residuals.

| Model / Baseline ($N_{\text{test}} = 138,033$, median = 769 s) | MAE (s) | Median AE (s) | RMSE (s) | $R^2$ | $R^2$ (log) | Median APE | Within $\pm 25\%$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Global Median | 1,628.2 | 453.0 | 3,976.3 | -0.1417 | -0.0581 | 69.58% | 18.47% |
| Per-Project Median | 1,280.4 | 474.0 | 3,044.4 | 0.3307 | 0.0939 | 60.87% | 17.51% |
| Ridge Regression (log-duration) | 756.2 | 119.4 | 2,335.8 | 0.6060 | 0.8801 | 19.10% | 61.45% |
| Previous Build Duration | 346.9 | 60.0 | 1,483.6 | 0.8411 | 0.8457 | 7.93% | 80.76% |
| Rolling-20 Median Duration | 320.8 | 56.2 | 1,403.8 | 0.8577 | 0.8822 | 7.26% | 82.80% |
| Rolling-5 Median Duration | 303.2 | **53.0** | 1,300.6 | 0.8779 | 0.8846 | **6.97%** | 83.86% |
| HGB L2 Log-Duration (Full) | 349.9 | 72.0 | 1,196.7 | 0.8966 | 0.9184 | 10.07% | 80.79% |
| **HGB L1 Log-Duration (Full)** | **283.7** | 56.6 | **1,052.4** | **0.9200** | **0.9184** | 7.58% | **85.12%** |
| **HGB L1 Log-Duration (Portable)** | **281.6** | 56.3 | **1,046.8** | **0.9209** | **0.9185** | 7.53% | **85.24%** |

![Duration Regression Diagnostics](figures/04_duration_regression_diagnostics.png)

---

## 5. CI Compute-Time Optimization Replay

To measure real CI optimization rather than synthetic test-count skipping, we replay all **128,755** valid-duration holdout test builds (**74,993.3 hours** of actual CI compute). Every decision threshold $\tau$ is chosen strictly on the validation split and applied once to the untouched test split.

| Policy | Threshold ($\tau$) | Builds Skipped | Wall-Clock CI Time Saved | CI Hours Saved | Failures Caught Immediately | False-Skip Rate (All Builds) |
|---|---:|---:|---:|---:|---:|---:|
| Heuristic: Last 20 Builds Passed | — | 28.94% | 20.70% | 15,523 h | 93.84% | 1.10% |
| Heuristic: Roll-20 Fail Rate $\le 5\%$ | — | 42.34% | 33.11% | 24,829 h | 86.99% | 2.33% |
| Heuristic: Last 5 Builds Passed | — | 57.58% | 48.14% | 36,099 h | 80.25% | 3.54% |
| Heuristic: Previous Build Passed | — | 82.77% | 72.92% | 54,687 h | 59.26% | 7.30% |
| **ML Pure Skip — Safety 90 (Full)** | 0.0725 | 50.61% | **30.81%** | **23,104 h** | **91.55%** | **1.51%** |
| **ML Pure Skip — Balanced (Full)** | 0.0718 | 50.39% | **30.57%** *(30.28% uncapped)* | **22,927 h** | **91.62%** | **1.50%** |
| **ML Pure Skip — Balanced (Portable)** | 0.0722 | 51.18% | **31.31%** *(31.00% uncapped)* | **23,478 h** | **91.20%** | **1.58%** |
| **ML Streak-Capped Online ($\le 3$ skips, Full)** | 0.1180 | 48.57% | **33.88%** | **25,406 h** | **89.52%** *(99.88% $\le 1$ build)* | **1.88%** |
| **ML Streak-Capped Online ($\le 3$ skips, Portable)** | 0.1211 | 49.17% | **34.22%** | **25,663 h** | **88.96%** *(99.86% $\le 1$ build)* | **1.98%** |
| **ML Fast-Path Smoke Stage (15% smoke cost, Portable)** | 0.1055 | 58.96% | **33.12%** | **24,835 h** | **87.96%** | **2.16%** |
| **ML Pure Skip — Aggressive (Full)** | 0.1180 | 60.51% | **41.13%** | **30,845 h** | **87.36%** | **2.26%** |

![CI Optimization Pareto Frontier](figures/05_ci_time_savings_pareto_frontier.png)
