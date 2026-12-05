# Placement, Resume & Viva Defense Guide

This guide summarizes what makes this project credible in technical interviews, how every limitation of the earlier single-project prototype (`CI-CD-PIPELINE`) was resolved, and concise answers to common ML/DevOps viva questions.

---

## 1. Ready-to-Use Resume Bullet Points

- **ML-Driven CI/CD Build Optimization:** Engineered a leakage-safe pre-build failure risk and duration prediction pipeline over **925,897 CI builds (3.88M jobs, 948 repositories)** across Python, Ruby, Java, and Go, achieving **0.8968 ROC-AUC**, **0.7662 PR-AUC**, **89.89% accuracy** (81.4% precision), and **0.61% calibration error (ECE)** on an untouched chronological holdout split.
- **CI Compute Cost Reduction (>30% Verified Savings):** Designed a streak-capped risk-gating policy (`max_consecutive_skips = 3`) and validated it across **74,993 hours** of holdout CI execution, saving **34.2% of wall-clock CI compute time (25,663 hours)** while catching **89.0% of failing builds immediately** and **99.86% within 1 build**.
- **Production GitHub Actions & Jenkins Integration:** Built a zero-skew portable feature collector (`git diff --numstat`, commit history, and CI run ledger), critical-path safety overrides, and a FastAPI scoring service backed by **281.6 s MAE ($R^2 = 0.9209$)** log-duration regression.

---

## 2. Before vs. After (Why Metrics Improved Dramatically)

| Dimension | Earlier Prototype (`CI-CD-PIPELINE`) | New System (`CI-CD-OPTIMIZATION`) |
|---|---|---|
| Dataset Scale | 3,808 builds from **1 repository** (DSpace; only 38 test failures) | **925,897 builds** from **948 repositories** (23,054 test failures) |
| Feature Set | 10 build-history features + 2 monotonic row counters (`np.arange`) | **57 full / 48 portable** code-churn, diff ratio, repo context, branch & causal git-DAG parent features |
| Missing Values | Fabricated defaults (`fillna(30.0)` seconds) | Native missing-value routing in histogram GBDT; 100%-null `gh_num_commits_in_push` caught and removed |
| Probability Calibration | `class_weight="balanced"` caused **40.09% ECE**; 100% of PRs flagged as failures | Unweighted log-loss + validation calibration check: **0.61% ECE**; PR accuracy **87.28%** (specificity **93.22%**) |
| Holdout Classification | Accuracy **40.91%**, Precision **9.68%**, ROC-AUC **0.6656**, PR-AUC **0.1563** | Accuracy **89.89%** ($\tau=0.50$) / **89.19%** (Val-F1), Precision **81.42%** / **72.27%**, ROC-AUC **0.8968**, PR-AUC **0.7662** |
| Holdout Duration | Raw-seconds Random Forest: **$R^2 = -0.0283$** | L1 $\log(1+T)$ Histogram GBDT: **$R^2 = 0.9209$**, MAE **281.6 s** (19.5% RMSE reduction over Rolling-5 Median) |
| Optimization Claim | 62.5% skipped test count on a 24-test toy app (only 15.8% real wall-clock savings) | **30.6%–34.2% wall-clock CI compute hours saved** across 128,755 real builds while catching **89.0%–91.6% of failures immediately** |

---

## 3. High-Probability Interview & Viva Questions

### Q1: "Why is accuracy ~89.9% instead of 96%+? Can't you push accuracy to 97%?"
**Answer:** On TravisTorrent (`passed` vs `failed`), 82.09% of holdout builds pass, and copying the previous build's outcome already reaches 86.19% accuracy (13.81% error rate). Reaching 96%+ accuracy would require eliminating over 70% of remaining errors—most of which are *first failures* after long passing streaks (`prev_failed == 0`, where the base failure rate is only 8.81%) caused by flaky network/external dependencies or subtle semantic bugs invisible to `git diff` counts. Published papers reporting >96% accuracy on TravisTorrent almost always include `tr_log_*` columns (which are parsed from the build's own log *after* it finishes) or use random job-level splits where 4 jobs of the same build appear in both train and test. Our pipeline enforces strict pre-build causality (verified by unit tests) and leads with **ROC-AUC (0.8968)** and **PR-AUC (0.7662)**.

### Q2: "How do you prove there is zero data leakage?"
**Answer:** Four controls, all enforced in code and `tests/test_features.py`:
1. **Job-to-build deduplication (`data.py`):** Raw 3.88M job rows are collapsed to 925,897 unique `tr_build_id` rows before splitting so sibling matrix jobs never straddle train and test.
2. **Column allowlist:** Every `tr_log_*` column, `tr_status`, and `tr_duration` of the current build is excluded from `FULL` and `PORTABLE`.
3. **Causal history & parent guard (`features.py`):** Rolling/lag features shift by 1 within `(project)`, `(project, branch)`, and `(project, commit)`. Git-DAG parent build lookups (`tr_prev_build`) explicitly require `parent_started_at < current_started_at` so future rebuilds cannot leak backward.
4. **Mutation invariance test (`test_strict_temporal_causality_no_future_leakage`):** Automated test flips all labels and multiplies durations after timestamp $T$, asserting every feature before $T$ is bit-for-bit unchanged.

### Q3: "Why did `loss='absolute_error'` beat `loss='squared_error'` by 66 seconds MAE on log-duration?"
**Answer:** Build durations span four orders of magnitude and have right-skewed residuals even in log space. By Jensen's inequality, if a model predicts conditional mean $\hat{\mu} = E[\log(1+T) \mid X]$, then $\exp(\hat{\mu}) - 1 \neq E[T \mid X]$. By contrast, quantiles are equivariant under monotone transformations: $\exp(\text{median}(\log(1+T) \mid X)) - 1 = \text{median}(T \mid X)$, which is the Bayes-optimal point predictor under Mean Absolute Error (MAE).

### Q4: "If you skip a CI build in production, what happens if that commit actually had a bug?"
**Answer:** Our online policy (`replay.py` and `cicd_opt.runtime.predict`) implements three industrial safeguards inspired by *SmartBuildSkip* (Jin & Servant, ICSE 2020):
1. **Fast-Path Smoke Stage:** Instead of skipping CI completely, low-risk builds still run fast compile/lint/unit smoke checks (~15% cost) and only bypass the slow integration matrix—still saving **33.1% of net CI compute hours**.
2. **Consecutive Skip Cap (`max_consecutive_skips = 3`):** At least every 4th commit on any project runs the full suite. In holdout replay, **99.88%** of all failing builds are caught either immediately (0 delay) or within 1 subsequent build.
3. **Critical-Path Override:** Any commit touching `auth`, `security`, `migrations/`, `Dockerfile`, `.github/workflows/`, or `Jenkinsfile` bypasses ML skipping and forces `RUN_FULL`.

### Q5: "Does the model work on a brand-new repository it wasn't trained on?"
**Answer:** Yes—we explicitly ran a **Leave-Projects-Out** experiment (`GroupShuffleSplit` holding out 190 unseen repositories / 166,796 builds). Without seeing a single build from those 190 repositories during training, the model achieved **0.8910 ROC-AUC**, **0.7473 PR-AUC**, and **89.66% accuracy**.
