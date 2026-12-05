"""Metric helpers (classification, calibration, regression, bootstrap CIs)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, matthews_corrcoef, mean_absolute_error, precision_score,
    r2_score, recall_score, roc_auc_score, root_mean_squared_error,
)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for k in range(bins):
        m = idx == k
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def label_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def score_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
        "ece": expected_calibration_error(y, np.clip(p, 0, 1)),
    }


def classification_report(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    out = score_metrics(y, p)
    out.update(label_metrics(y, (p >= threshold).astype(int)))
    out["threshold"] = float(threshold)
    out["n"] = int(len(y))
    out["positive_rate"] = float(np.mean(y))
    return out


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    qs = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))
    f1s = [f1_score(y, (p >= q).astype(int), zero_division=0) for q in qs]
    return float(qs[int(np.argmax(f1s))])


def recall_threshold(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Largest threshold whose recall is still >= target."""
    pos = np.sort(p[np.asarray(y) == 1])
    if len(pos) == 0:
        return 0.5
    k = int(np.floor((1 - target) * len(pos)))
    return float(pos[min(k, len(pos) - 1)])


def bootstrap_ci(y: np.ndarray, p: np.ndarray, threshold: float, n: int = 200,
                 seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    vals: dict[str, list[float]] = {"roc_auc": [], "pr_auc": [], "f1": [], "precision": [],
                                    "recall": [], "accuracy": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        yy, pp = y[i], p[i]
        if yy.min() == yy.max():
            continue
        pred = (pp >= threshold).astype(int)
        vals["roc_auc"].append(roc_auc_score(yy, pp))
        vals["pr_auc"].append(average_precision_score(yy, pp))
        vals["f1"].append(f1_score(yy, pred, zero_division=0))
        vals["precision"].append(precision_score(yy, pred, zero_division=0))
        vals["recall"].append(recall_score(yy, pred, zero_division=0))
        vals["accuracy"].append(accuracy_score(yy, pred))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}


def regression_report(y_sec: np.ndarray, pred_sec: np.ndarray) -> dict:
    y_sec = np.asarray(y_sec, dtype=float)
    pred_sec = np.clip(np.asarray(pred_sec, dtype=float), 1.0, None)
    ape = np.abs(pred_sec - y_sec) / y_sec
    return {
        "n": int(len(y_sec)),
        "mae_sec": float(mean_absolute_error(y_sec, pred_sec)),
        "median_ae_sec": float(np.median(np.abs(pred_sec - y_sec))),
        "rmse_sec": float(root_mean_squared_error(y_sec, pred_sec)),
        "r2": float(r2_score(y_sec, pred_sec)),
        "r2_log": float(r2_score(np.log1p(y_sec), np.log1p(pred_sec))),
        "mae_log": float(mean_absolute_error(np.log1p(y_sec), np.log1p(pred_sec))),
        "median_ape": float(np.median(ape)),
        "within_10pct": float(np.mean(ape <= 0.10)),
        "within_25pct": float(np.mean(ape <= 0.25)),
    }
