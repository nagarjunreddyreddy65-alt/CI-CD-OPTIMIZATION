# System Architecture — ML-Driven CI/CD Pipeline Optimization

The system is organized into two tightly aligned halves that share the exact same feature-engineering logic (`cicd_opt.features`) to eliminate training–serving skew:

1. **Offline Training, Calibration & Replay Pipeline** (`data.py` → `features.py` → `classify.py` / `regress.py` → `replay.py` → `plots.py`)
2. **Live CI/CD Runtime Risk Gate** (`runtime/collect.py` → `runtime/predict.py` / `runtime/api.py` → GitHub Actions & Jenkins)

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart LR
    subgraph Offline["1. Offline Training & Empirical Evaluation Pipeline"]
        RAW["TravisTorrent CSV\n(3.88M jobs, 3.31 GiB)"] --> PREP["Stage 1: Build Deduplication\nsrc/cicd_opt/data.py\n(925,897 unique builds,\n948 repos, strip tr_log_*)"]
        PREP --> FEAT["Stage 2: Causal Feature Engine\nsrc/cicd_opt/features.py\n(57 Full / 48 Portable features,\nstrict shift(1) & parent guard)"]
        FEAT --> SPLIT["Stage 3: Chronological Split\nsrc/cicd_opt/splits.py\n(70% Train / 15% Val / 15% Test)"]
        SPLIT --> CLF["Failure Classifier\nsrc/cicd_opt/classify.py\n(HGB: 0.8968 ROC-AUC,\n0.7662 PR-AUC, 0.61% ECE)"]
        SPLIT --> REG["Duration Regressor\nsrc/cicd_opt/regress.py\n(L1 Log-HGB: R²=0.9209,\nMAE=281.6s)"]
        CLF --> REPLAY["Stage 5: CI-Hour Replay\nsrc/cicd_opt/replay.py\n(30.6%–34.2% CI hours saved,\n99.88% caught ≤1 build)"]
        REG --> REPLAY
        REPLAY --> PLOTS["Stage 6: Reports & Plots\nsrc/cicd_opt/plots.py\n(reports/*.json & figures/*.png)"]
    end

    subgraph Registry["Serialized Model Artifacts (models/)"]
        M_FAIL["failure_portable.joblib\n(Calibrated HGB + Val τ)"]
        M_DUR["duration_portable.joblib\n(L1 Log-Duration HGB)"]
    end

    CLF ==> M_FAIL
    REG ==> M_DUR

    subgraph Runtime["2. Live CI/CD Runtime Gate (GitHub Actions / Jenkins / FastAPI)"]
        GIT["Git Commit / PR\n+ CI History Ledger\n(history.json)"] --> SMOKE["Fast Smoke Checks\n(Compile, Lint, Fast Unit)"]
        SMOKE --> COLLECT["Live Git Feature Collector\nsrc/cicd_opt/runtime/collect.py\n(48 Portable features, zero skew)"]
        FEAT -. "shared add_history_features()\n& add_change_ratios()" .-> COLLECT
        COLLECT --> SCORE["Risk & Duration Scorer\nsrc/cicd_opt/runtime/predict.py\n& runtime/api.py (FastAPI)"]
        M_FAIL ==> SCORE
        M_DUR ==> SCORE
        SCORE --> GUARD{"Safety Guardrails\n1. Critical paths?\n2. Prev build failed?\n3. Consecutive skips ≥ 3?"}
        GUARD -- "Yes OR P(fail) ≥ τ" --> FULL_CI["RUN_FULL\nExecute Full Integration Matrix"]
        GUARD -- "No AND P(fail) < τ" --> FAST_CI["FAST_PATH_SKIP_HEAVY\nBypass Slow Matrix (Save ~85% time)"]
    end
```

---

## 2. Live CI Execution Sequence (GitHub Actions / Jenkins)

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer (Push / PR)
    participant CI as GitHub Actions / Jenkins
    participant Col as runtime/collect.py
    participant Pred as runtime/predict.py
    participant Heavy as Heavy Integration Matrix

    Dev->>CI: git push / open Pull Request
    CI->>CI: Run fast smoke checks (lint / compile / unit)
    CI->>Col: Invoke `python -m cicd_opt predict-repo .`
    Col->>Col: Run `git diff --numstat`, `git log`, read `history.json`
    Col->>Col: Compute 48 portable features via shared `cicd_opt.features`
    Col-->>Pred: 1-row DataFrame + touched files + skip streak
    Pred->>Pred: Score `failure_portable.joblib` -> P(fail)
    Pred->>Pred: Score `duration_portable.joblib` -> Est. seconds
    Pred->>Pred: Check critical paths, prev failure & max_consecutive_skips=3
    Pred-->>CI: Write `risk.json` + `$GITHUB_OUTPUT` (`skip_heavy=true|false`)
    alt decision == RUN_FULL
        CI->>Heavy: Run full integration & E2E matrix
    else decision == FAST_PATH_SKIP_HEAVY
        CI-->>Dev: Fast feedback (heavy stage bypassed; streak incremented)
    end
```

---

## 3. Module Responsibilities & Data Boundaries

| Layer | Module | Responsibility | Anti-Leakage / Safety Contract |
|---|---|---|---|
| **Ingestion** | `src/cicd_opt/data.py` | Streams 3.31 GiB CSV in 500k chunks; deduplicates 3.88M job rows to 925,897 unique `tr_build_id` rows; writes SHA-256 manifest. | Never reads any `tr_log_*` column from disk. |
| **Feature Engine** | `src/cicd_opt/features.py` | Builds 57 `full` and 48 `portable` pre-build features (change churn, ratios, repo stats, multi-horizon history, git-DAG parent status). | All lags/rollings shifted by 1 within group; `tr_prev_build` masked unless `parent_started_at < started_at`. |
| **Splitting** | `src/cicd_opt/splits.py` | Global chronological 70% / 15% / 15% partition sorted by `(started_at, tr_build_id)`. | `max(train.t) <= min(val.t) <= min(test.t)`. |
| **Classification** | `src/cicd_opt/classify.py` | Benchmarks Always-Pass, Prev-Build, Roll-20, Logistic Regression, Random Forest, and Histogram GBDT; calibrates probabilities; runs Leave-190-Projects-Out check. | Calibration and decision thresholds ($\tau$) selected strictly on Validation; Test evaluated once. |
| **Regression** | `src/cicd_opt/regress.py` | Fits L1 & L2 $\log(1+T)$ Histogram GBDT and Ridge against 5 per-project duration baselines. | 99.9th-percentile outlier cap (`38,087 s`) computed strictly on Train. |
| **Optimization Replay** | `src/cicd_opt/replay.py` | Simulates pure build-skipping, 15%-cost fast-path smoke gating, and streak-capped online gating across 74,993 CI hours. | Uses validation-locked thresholds; enforces `max_consecutive_skips = 3` and tracks build delay. |
| **Runtime Collector** | `src/cicd_opt/runtime/collect.py` | Extracts all 48 `portable` features from any live Git repo (`git diff`, `git log`) + optional `history.json`. | Calls the exact same `add_history_features()` and `add_change_ratios()` functions as training. |
| **Risk Gate & API** | `src/cicd_opt/runtime/predict.py`, `api.py` | Emits `risk.json` + `$GITHUB_OUTPUT`, enforces critical-path & streak overrides, and serves `/health`, `/model-info`, `/predict` over FastAPI. | Hard safety override forces `RUN_FULL` on `auth`, `security`, `migrations/`, CI workflow files, prior failure, or 3 consecutive skips. |
