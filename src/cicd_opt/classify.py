"""Stage 3: build-failure classification, calibration, baselines and diagnostics."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from cicd_opt.features import CATEGORICAL, FEATURE_SETS
from cicd_opt.metrics import (
    best_f1_threshold, bootstrap_ci, classification_report, recall_threshold, score_metrics,
)
from cicd_opt.splits import split_boundaries, time_split


def signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def _logit(p: np.ndarray) -> np.ndarray:
    c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(c / (1.0 - c)).reshape(-1, 1)


@dataclass
class FailureModelArtifact:
    """Pickleable wrapper bundling the estimator, probability calibrator and metadata."""
    estimator: Any
    calibrator_kind: str  # "none" | "platt" | "isotonic"
    calibrator: Any
    feature_names: list[str]
    categorical_cols: list[str]
    target_name: str
    thresholds: dict[str, float] = field(default_factory=dict)
    model_version: str = "2.0.0"

    def predict_proba_pos(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.feature_names].copy()
        for c in self.categorical_cols:
            if c in x.columns and not isinstance(x[c].dtype, pd.CategoricalDtype):
                x[c] = x[c].astype("category")
        raw = self.estimator.predict_proba(x)[:, 1]
        if self.calibrator_kind == "platt" and self.calibrator is not None:
            return self.calibrator.predict_proba(_logit(raw))[:, 1]
        if self.calibrator_kind == "isotonic" and self.calibrator is not None:
            return np.asarray(self.calibrator.predict(raw), dtype=float)
        return raw


def _make_hgb(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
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


def _make_logreg(feature_names: list[str], seed: int) -> Pipeline:
    cats = [c for c in feature_names if c in CATEGORICAL]
    nums = [c for c in feature_names if c not in CATEGORICAL]
    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("log", FunctionTransformer(signed_log1p, validate=False)),
        ("sc", StandardScaler()),
    ])
    cat_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    pre = ColumnTransformer([("num", num_pipe, nums), ("cat", cat_pipe, cats)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=400, random_state=seed))])


def _make_rf(feature_names: list[str], seed: int) -> Pipeline:
    cats = [c for c in feature_names if c in CATEGORICAL]
    nums = [c for c in feature_names if c not in CATEGORICAL]
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), nums),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats),
    ])
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=16, min_samples_leaf=20,
        max_samples=150_000, n_jobs=-1, random_state=seed,
    )
    return Pipeline([("pre", pre), ("clf", rf)])


def _fit_best_calibrator(raw_val: np.ndarray, y_val: np.ndarray, seed: int) -> tuple[str, Any, np.ndarray]:
    """Fit Platt & Isotonic on first chronological half of validation; select on second half."""
    mid = len(y_val) // 2
    r_cal, y_cal = raw_val[:mid], y_val[:mid]
    r_sel, y_sel = raw_val[mid:], y_val[mid:]

    platt = LogisticRegression(random_state=seed).fit(_logit(r_cal), y_cal)
    iso = IsotonicRegression(out_of_bounds="clip").fit(r_cal, y_cal)

    candidates = {
        "none": (None, r_sel, raw_val),
        "platt": (platt, platt.predict_proba(_logit(r_sel))[:, 1],
                  platt.predict_proba(_logit(raw_val))[:, 1]),
        "isotonic": (iso, np.asarray(iso.predict(r_sel), dtype=float),
                     np.asarray(iso.predict(raw_val), dtype=float)),
    }
    best_kind = min(candidates, key=lambda k: score_metrics(y_sel, candidates[k][1])["brier"])
    # Refit chosen calibrator on full validation for final deployment/test evaluation,
    # while returning out-of-fold-style `val_sel` probabilities for threshold selection.
    if best_kind == "platt":
        cal_full = LogisticRegression(random_state=seed).fit(_logit(raw_val), y_val)
    elif best_kind == "isotonic":
        cal_full = IsotonicRegression(out_of_bounds="clip").fit(raw_val, y_val)
    else:
        cal_full = None
    return best_kind, cal_full, candidates[best_kind][1]


def _select_thresholds(y_sel: np.ndarray, p_sel: np.ndarray, high_recall: float = 0.90) -> dict[str, float]:
    return {
        "bayes_050": 0.50,
        "f1_optimal": best_f1_threshold(y_sel, p_sel),
        "high_recall_90": recall_threshold(y_sel, p_sel, high_recall),
    }


def _heuristic_baselines(train_df: pd.DataFrame, eval_df: pd.DataFrame, target_col: str) -> dict[str, dict]:
    y = eval_df[target_col].to_numpy(dtype=int)
    base_rate = float(train_df[target_col].mean())
    if target_col == "y_broken":
        prev_sig = ((eval_df["prev_failed"] == 1) | (eval_df["prev_errored"] == 1)).astype(float)
        prev_sig = prev_sig.where(eval_df["prev_failed"].notna(), base_rate).to_numpy()
        roll_sig = eval_df["proj_broken_rate_20"].fillna(base_rate).to_numpy()
    else:
        prev_sig = eval_df["prev_failed"].fillna(base_rate).to_numpy()
        roll_sig = eval_df["proj_fail_rate_20"].fillna(base_rate).to_numpy()

    return {
        "always_pass": classification_report(y, np.zeros_like(y, dtype=float), threshold=0.5),
        "same_as_previous_build": classification_report(y, prev_sig, threshold=0.5),
        "rolling_20_fail_rate": classification_report(y, roll_sig, threshold=0.5),
    }


def _subgroup_diagnostics(test_df: pd.DataFrame, y_test: np.ndarray, p_test: np.ndarray,
                          thresh: float) -> dict[str, Any]:
    out: dict[str, Any] = {"by_previous_build": {}, "by_event_type": {}, "by_language": {}}
    # Transition regime (first-failure vs consecutive-failure)
    for label, mask in [
        ("after_pass_first_failure", (test_df["prev_failed"] == 0).to_numpy()),
        ("after_fail_recovery", (test_df["prev_failed"] == 1).to_numpy()),
    ]:
        if mask.sum() > 50 and len(np.unique(y_test[mask])) > 1:
            out["by_previous_build"][label] = classification_report(y_test[mask], p_test[mask], thresh)

    # Pull Request vs Direct Push (verifies old repo's PR false-positive bug is gone)
    for label, mask in [
        ("pull_request", (test_df["gh_is_pr"] == 1.0).to_numpy()),
        ("branch_push", (test_df["gh_is_pr"] == 0.0).to_numpy()),
    ]:
        if mask.sum() > 50 and len(np.unique(y_test[mask])) > 1:
            out["by_event_type"][label] = classification_report(y_test[mask], p_test[mask], thresh)

    # Language breakdown
    for lang in ("python", "ruby", "java", "go"):
        mask = (test_df["gh_lang"].astype(str) == lang).to_numpy()
        if mask.sum() > 50 and len(np.unique(y_test[mask])) > 1:
            out["by_language"][lang] = classification_report(y_test[mask], p_test[mask], thresh)
    return out


def _leave_projects_out_check(df: pd.DataFrame, feature_names: list[str], target_col: str,
                              seed: int) -> dict[str, Any]:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tr_idx, te_idx = next(gss.split(df, df[target_col], groups=df["project"]))
    tr, te = df.iloc[tr_idx], df.iloc[te_idx]
    clf = _make_hgb(seed)
    clf.fit(tr[feature_names], tr[target_col].to_numpy(dtype=int))
    p = clf.predict_proba(te[feature_names])[:, 1]
    y = te[target_col].to_numpy(dtype=int)
    rep = classification_report(y, p, threshold=0.50)
    rep["train_projects"] = int(tr["project"].nunique())
    rep["test_projects"] = int(te["project"].nunique())
    return rep


def train_and_evaluate_classification(
    feat_df: pd.DataFrame,
    models_dir: Path,
    reports_dir: Path,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    high_recall_target: float = 0.90,
    bootstrap_resamples: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Run main (`passed` vs `failed`) and secondary (`passed` vs `failed+errored`) experiments."""
    results: dict[str, Any] = {}

    # 1. Main target: passed vs failed (errored dropped)
    sub = feat_df[feat_df["y_fail"].notna()].copy().reset_index(drop=True)
    split = time_split(sub, train=train_frac, val=val_frac)
    tr = sub[split == "train"].reset_index(drop=True)
    va = sub[split == "val"].reset_index(drop=True)
    te = sub[split == "test"].reset_index(drop=True)

    y_tr = tr["y_fail"].to_numpy(dtype=int)
    y_va = va["y_fail"].to_numpy(dtype=int)
    y_te = te["y_fail"].to_numpy(dtype=int)
    mid_va = len(y_va) // 2

    print(f"[classify] Main target (passed vs failed): total={len(sub):,} "
          f"train={len(tr):,} val={len(va):,} test={len(te):,}", flush=True)

    baselines_val = _heuristic_baselines(tr, va, "y_fail")
    baselines_test = _heuristic_baselines(tr, te, "y_fail")

    # Classical ML baselines on FULL features
    full_cols = FEATURE_SETS["full"]
    print("[classify] Fitting Logistic Regression baseline...", flush=True)
    lr = _make_logreg(full_cols, seed).fit(tr[full_cols], y_tr)
    lr_va_p = lr.predict_proba(va[full_cols])[:, 1]
    lr_te_p = lr.predict_proba(te[full_cols])[:, 1]
    lr_f1_th = best_f1_threshold(y_va, lr_va_p)

    print("[classify] Fitting Random Forest baseline...", flush=True)
    rf = _make_rf(full_cols, seed).fit(tr[full_cols], y_tr)
    rf_va_p = rf.predict_proba(va[full_cols])[:, 1]
    rf_te_p = rf.predict_proba(te[full_cols])[:, 1]
    rf_f1_th = best_f1_threshold(y_va, rf_va_p)

    # Primary HistGradientBoosting on both FULL and PORTABLE feature sets
    hgb_artifacts: dict[str, FailureModelArtifact] = {}
    hgb_reports: dict[str, Any] = {}
    test_curves: dict[str, Any] = {}

    for fset_name in ("full", "portable"):
        cols = FEATURE_SETS[fset_name]
        print(f"[classify] Fitting HistGradientBoosting ({fset_name}, {len(cols)} features)...", flush=True)
        clf = _make_hgb(seed)
        clf.fit(tr[cols], y_tr)
        raw_va = clf.predict_proba(va[cols])[:, 1]
        raw_te = clf.predict_proba(te[cols])[:, 1]

        cal_kind, cal_obj, p_va_sel = _fit_best_calibrator(raw_va, y_va, seed)
        thresholds = _select_thresholds(y_va[mid_va:], p_va_sel, high_recall=high_recall_target)
        art = FailureModelArtifact(
            estimator=clf,
            calibrator_kind=cal_kind,
            calibrator=cal_obj,
            feature_names=cols,
            categorical_cols=[c for c in cols if c in CATEGORICAL],
            target_name="y_fail",
            thresholds=thresholds,
        )
        p_va = art.predict_proba_pos(va)
        p_te = art.predict_proba_pos(te)

        joblib.dump(art, models_dir / f"failure_{fset_name}.joblib")
        hgb_artifacts[fset_name] = art
        hgb_reports[fset_name] = {
            "feature_count": len(cols),
            "calibrator": cal_kind,
            "n_iter": int(clf.n_iter_),
            "raw_test_ece": score_metrics(y_te, raw_te)["ece"],
            "calibrated_test_ece": score_metrics(y_te, p_te)["ece"],
            "thresholds": thresholds,
            "validation_at_f1_optimal": classification_report(y_va, p_va, thresholds["f1_optimal"]),
            "test_operating_points": {
                k: classification_report(y_te, p_te, th) for k, th in thresholds.items()
            },
        }
        test_curves[f"hgb_{fset_name}"] = p_te

    # Save out-of-sample test predictions for downstream replay & plotting
    p_full_te = test_curves["hgb_full"]
    p_port_te = test_curves["hgb_portable"]
    pred_table = te[["tr_build_id", "project", "branch", "started_at", "tr_status", "duration",
                     "y_fail", "gh_is_pr", "gh_lang", "prev_failed", "proj_fail_rate_5",
                     "proj_fail_rate_20"]].copy()
    pred_table["p_fail_full"] = p_full_te
    pred_table["p_fail_portable"] = p_port_te
    pred_table["p_fail_logreg"] = lr_te_p
    pred_table["p_fail_rf"] = rf_te_p
    pred_table.to_pickle(reports_dir / "test_predictions_main.pkl")

    # Also save validation predictions for threshold tuning in CI-time replay
    va_table = va[["tr_build_id", "project", "started_at", "duration", "y_fail",
                   "prev_failed", "proj_fail_rate_5", "proj_fail_rate_20"]].copy()
    va_table["p_fail_full"] = hgb_artifacts["full"].predict_proba_pos(va)
    va_table["p_fail_portable"] = hgb_artifacts["portable"].predict_proba_pos(va)
    va_table.to_pickle(reports_dir / "val_predictions_main.pkl")

    # Permutation importance on stratified 25k sample of test (full model)
    print("[classify] Computing permutation importance on holdout test sample...", flush=True)
    rng = np.random.default_rng(seed)
    samp_idx = rng.choice(len(te), size=min(25_000, len(te)), replace=False)
    perm = permutation_importance(
        hgb_artifacts["full"].estimator,
        te.iloc[samp_idx][full_cols],
        y_te[samp_idx],
        scoring="average_precision",
        n_repeats=5,
        random_state=seed,
        n_jobs=-1,
    )
    order = np.argsort(perm.importances_mean)[::-1]
    top_features = [
        {"feature": full_cols[i],
         "pr_auc_drop_mean": float(perm.importances_mean[i]),
         "pr_auc_drop_std": float(perm.importances_std[i])}
        for i in order[:20]
    ]

    print("[classify] Running bootstrap CIs and leave-projects-out check...", flush=True)
    ci_f1 = bootstrap_ci(
        y_te, p_full_te, hgb_artifacts["full"].thresholds["f1_optimal"],
        n=bootstrap_resamples, seed=seed,
    )
    lpo = _leave_projects_out_check(sub, full_cols, "y_fail", seed)
    subgroups = _subgroup_diagnostics(
        te, y_te, p_full_te, hgb_artifacts["full"].thresholds["f1_optimal"]
    )

    results["main_passed_vs_failed"] = {
        "split_boundaries": split_boundaries(sub, split),
        "class_balance": {
            "train_fail_rate": float(y_tr.mean()),
            "val_fail_rate": float(y_va.mean()),
            "test_fail_rate": float(y_te.mean()),
        },
        "baselines_validation": baselines_val,
        "baselines_test": {
            **baselines_test,
            "logistic_regression_050": classification_report(y_te, lr_te_p, 0.50),
            "logistic_regression_f1_opt": classification_report(y_te, lr_te_p, lr_f1_th),
            "random_forest_050": classification_report(y_te, rf_te_p, 0.50),
            "random_forest_f1_opt": classification_report(y_te, rf_te_p, rf_f1_th),
        },
        "models": hgb_reports,
        "bootstrap_95ci_hgb_full_f1_opt": ci_f1,
        "subgroups_hgb_full_f1_opt": subgroups,
        "leave_projects_out_hgb_full": lpo,
        "top_permutation_importances": top_features,
    }

    # 2. Secondary target: passed vs failed + errored
    print("[classify] Running secondary target (passed vs failed+errored)...", flush=True)
    sub_b = feat_df[feat_df["y_broken"].notna()].copy().reset_index(drop=True)
    split_b = time_split(sub_b, train=train_frac, val=val_frac)
    tr_b = sub_b[split_b == "train"].reset_index(drop=True)
    va_b = sub_b[split_b == "val"].reset_index(drop=True)
    te_b = sub_b[split_b == "test"].reset_index(drop=True)
    yb_tr = tr_b["y_broken"].to_numpy(dtype=int)
    yb_va = va_b["y_broken"].to_numpy(dtype=int)
    yb_te = te_b["y_broken"].to_numpy(dtype=int)

    clf_b = _make_hgb(seed).fit(tr_b[full_cols], yb_tr)
    raw_b_va = clf_b.predict_proba(va_b[full_cols])[:, 1]
    cal_b_kind, cal_b_obj, pb_va_sel = _fit_best_calibrator(raw_b_va, yb_va, seed)
    th_b = _select_thresholds(yb_va[len(yb_va) // 2:], pb_va_sel, high_recall=high_recall_target)
    art_b = FailureModelArtifact(
        estimator=clf_b, calibrator_kind=cal_b_kind, calibrator=cal_b_obj,
        feature_names=full_cols, categorical_cols=[c for c in full_cols if c in CATEGORICAL],
        target_name="y_broken", thresholds=th_b,
    )
    pb_te = art_b.predict_proba_pos(te_b)
    joblib.dump(art_b, models_dir / "broken_full.joblib")

    results["secondary_passed_vs_failed_or_errored"] = {
        "split_boundaries": split_boundaries(sub_b, split_b),
        "class_balance": {
            "train_broken_rate": float(yb_tr.mean()),
            "val_broken_rate": float(yb_va.mean()),
            "test_broken_rate": float(yb_te.mean()),
        },
        "baselines_test": _heuristic_baselines(tr_b, te_b, "y_broken"),
        "hgb_full_operating_points": {
            k: classification_report(yb_te, pb_te, th) for k, th in th_b.items()
        },
    }

    with open(reports_dir / "classification_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results
