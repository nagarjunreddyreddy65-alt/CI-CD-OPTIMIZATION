"""Stage 4: build execution-time regression (log-duration target, strong baselines)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from cicd_opt.classify import signed_log1p
from cicd_opt.features import CATEGORICAL, FEATURE_SETS, KNOWN_STATUSES
from cicd_opt.metrics import regression_report
from cicd_opt.splits import split_boundaries, time_split


@dataclass
class DurationModelArtifact:
    """Pickleable wrapper predicting build execution time in seconds."""
    estimator: Any
    feature_names: list[str]
    categorical_cols: list[str]
    cap_seconds: float
    loss_name: str
    model_version: str = "2.0.0"

    def predict_seconds(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.feature_names].copy()
        for c in self.categorical_cols:
            if c in x.columns and not isinstance(x[c].dtype, pd.CategoricalDtype):
                x[c] = x[c].astype("category")
        pred_log = self.estimator.predict(x)
        return np.clip(np.expm1(pred_log), 1.0, self.cap_seconds)


def _make_hgb_reg(loss: str, seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss=loss,
        categorical_features="from_dtype",
        max_iter=350,
        learning_rate=0.06,
        max_leaf_nodes=63,
        min_samples_leaf=50,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.10,
        n_iter_no_change=20,
        random_state=seed,
    )


def _make_ridge(feature_names: list[str], seed: int) -> Pipeline:
    cats = [c for c in feature_names if c in CATEGORICAL]
    nums = [c for c in feature_names if c not in CATEGORICAL]
    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("log", FunctionTransformer(signed_log1p, validate=False)),
        ("sc", StandardScaler()),
    ])
    pre = ColumnTransformer([
        ("num", num_pipe, nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
    ])
    return Pipeline([("pre", pre), ("reg", Ridge(alpha=10.0, random_state=seed))])


def _duration_baselines(tr: pd.DataFrame, ev: pd.DataFrame) -> dict[str, dict]:
    y = ev["duration"].to_numpy(dtype=float)
    global_med = float(tr["duration"].median())
    proj_med_map = tr.groupby("project")["duration"].median()
    proj_med = ev["project"].map(proj_med_map).astype(float).fillna(global_med).to_numpy()
    prev_dur = np.expm1(ev["prev_dur_log"].to_numpy(dtype=float))
    prev_dur = np.where(np.isnan(prev_dur), proj_med, prev_dur)
    med5_dur = np.expm1(ev["dur_med5_log"].to_numpy(dtype=float))
    med5_dur = np.where(np.isnan(med5_dur), proj_med, med5_dur)
    med20_dur = np.expm1(ev["dur_med20_log"].to_numpy(dtype=float))
    med20_dur = np.where(np.isnan(med20_dur), proj_med, med20_dur)

    return {
        "global_median": regression_report(y, np.full_like(y, global_med)),
        "per_project_median": regression_report(y, proj_med),
        "previous_build_duration": regression_report(y, prev_dur),
        "rolling_5_median": regression_report(y, med5_dur),
        "rolling_20_median": regression_report(y, med20_dur),
    }


def train_and_evaluate_regression(
    feat_df: pd.DataFrame,
    models_dir: Path,
    reports_dir: Path,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    cap_quantile: float = 0.999,
    seed: int = 42,
) -> dict[str, Any]:
    """Train and evaluate log-duration regressors against strong per-project baselines."""
    valid = feat_df[
        feat_df["tr_status"].isin(KNOWN_STATUSES)
        & feat_df["duration"].notna()
        & (feat_df["duration"] > 0)
    ].copy().reset_index(drop=True)

    split = time_split(valid, train=train_frac, val=val_frac)
    tr_raw = valid[split == "train"]
    # Quantile cap computed strictly on TRAIN to prevent peeking into validation/test
    cap_sec = float(tr_raw["duration"].quantile(cap_quantile))

    capped = valid[valid["duration"] <= cap_sec].copy().reset_index(drop=True)
    split_c = time_split(capped, train=train_frac, val=val_frac)
    tr = capped[split_c == "train"].reset_index(drop=True)
    va = capped[split_c == "val"].reset_index(drop=True)
    te = capped[split_c == "test"].reset_index(drop=True)

    y_tr_log = np.log1p(tr["duration"].to_numpy(dtype=float))
    y_va = va["duration"].to_numpy(dtype=float)
    y_te = te["duration"].to_numpy(dtype=float)

    print(f"[regress] Duration builds={len(capped):,} (cap p{cap_quantile*100:.1f}={cap_sec:.0f}s) "
          f"train={len(tr):,} val={len(va):,} test={len(te):,}", flush=True)

    full_cols = FEATURE_SETS["full"]
    print("[regress] Fitting Ridge log-duration baseline...", flush=True)
    ridge = _make_ridge(full_cols, seed).fit(tr[full_cols], y_tr_log)
    ridge_te_sec = np.clip(np.expm1(ridge.predict(te[full_cols])), 1.0, cap_sec)

    # Compare L1 (median in log space) vs L2 (mean in log space) on validation
    print("[regress] Fitting HGB log-duration candidates (L1 vs L2)...", flush=True)
    hgb_l1 = _make_hgb_reg("absolute_error", seed).fit(tr[full_cols], y_tr_log)
    hgb_l2 = _make_hgb_reg("squared_error", seed).fit(tr[full_cols], y_tr_log)
    va_l1 = regression_report(y_va, np.clip(np.expm1(hgb_l1.predict(va[full_cols])), 1.0, cap_sec))
    va_l2 = regression_report(y_va, np.clip(np.expm1(hgb_l2.predict(va[full_cols])), 1.0, cap_sec))
    best_loss = "absolute_error" if va_l1["mae_sec"] <= va_l2["mae_sec"] else "squared_error"
    best_full_est = hgb_l1 if best_loss == "absolute_error" else hgb_l2

    art_full = DurationModelArtifact(
        estimator=best_full_est,
        feature_names=full_cols,
        categorical_cols=[c for c in full_cols if c in CATEGORICAL],
        cap_seconds=cap_sec,
        loss_name=best_loss,
    )
    joblib.dump(art_full, models_dir / "duration_full.joblib")

    port_cols = FEATURE_SETS["portable"]
    print(f"[regress] Fitting HGB portable log-duration ({best_loss})...", flush=True)
    est_port = _make_hgb_reg(best_loss, seed).fit(tr[port_cols], y_tr_log)
    art_port = DurationModelArtifact(
        estimator=est_port,
        feature_names=port_cols,
        categorical_cols=[c for c in port_cols if c in CATEGORICAL],
        cap_seconds=cap_sec,
        loss_name=best_loss,
    )
    joblib.dump(art_port, models_dir / "duration_portable.joblib")

    pred_full_te = art_full.predict_seconds(te)
    pred_port_te = art_port.predict_seconds(te)

    # Save test sample for scatter/residual plots
    dur_pred_df = te[["tr_build_id", "project", "started_at", "tr_status", "duration",
                      "dur_med5_log"]].copy()
    dur_pred_df["pred_sec_full"] = pred_full_te
    dur_pred_df["pred_sec_portable"] = pred_port_te
    dur_pred_df.to_pickle(reports_dir / "test_predictions_duration.pkl")

    results = {
        "cap_quantile": cap_quantile,
        "train_cap_seconds": cap_sec,
        "split_boundaries": split_boundaries(capped, split_c),
        "test_median_duration_sec": float(np.median(y_te)),
        "validation_candidate_loss_comparison": {
            "hgb_l1_absolute_error": va_l1,
            "hgb_l2_squared_error": va_l2,
            "selected_loss": best_loss,
        },
        "baselines_test": {
            **_duration_baselines(tr, te),
            "ridge_log_duration": regression_report(y_te, ridge_te_sec),
        },
        "models_test": {
            "hgb_full_l1": regression_report(
                y_te, np.clip(np.expm1(hgb_l1.predict(te[full_cols])), 1.0, cap_sec)
            ),
            "hgb_full_l2": regression_report(
                y_te, np.clip(np.expm1(hgb_l2.predict(te[full_cols])), 1.0, cap_sec)
            ),
            "hgb_full_selected": regression_report(y_te, pred_full_te),
            "hgb_portable_selected": regression_report(y_te, pred_port_te),
        },
    }
    with open(reports_dir / "regression_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results
