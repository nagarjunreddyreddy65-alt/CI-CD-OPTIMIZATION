"""Tests for chronological splitting, calibration & evaluation metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cicd_opt.metrics import (
    best_f1_threshold, classification_report, expected_calibration_error,
    recall_threshold, regression_report,
)
from cicd_opt.splits import time_split


def test_time_split_strictly_chronological() -> None:
    t0 = pd.Timestamp("2015-01-01T00:00:00Z")
    df = pd.DataFrame({
        "tr_build_id": np.arange(200),
        "started_at": [t0 + pd.Timedelta(minutes=int(i)) for i in np.random.default_rng(1).permutation(200)],
    })
    sp = time_split(df, train=0.70, val=0.15)
    assert (sp == "train").sum() == 140
    assert (sp == "val").sum() == 30
    assert (sp == "test").sum() == 30
    assert df.loc[sp == "train", "started_at"].max() <= df.loc[sp == "val", "started_at"].min()
    assert df.loc[sp == "val", "started_at"].max() <= df.loc[sp == "test", "started_at"].min()


def test_classification_and_regression_metrics() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.05, 0.10, 0.20, 0.35, 0.65, 0.80, 0.90, 0.95])
    th_f1 = best_f1_threshold(y, p)
    rep = classification_report(y, p, th_f1)
    assert rep["roc_auc"] == 1.0
    assert rep["f1"] == 1.0
    assert 0.0 <= expected_calibration_error(y, p) <= 0.25

    th_rec = recall_threshold(y, p, 0.75)
    assert (p[y == 1] >= th_rec).mean() >= 0.75

    reg = regression_report(np.array([100.0, 200.0, 400.0]), np.array([105.0, 190.0, 410.0]))
    assert reg["mae_sec"] < 10.0
    assert reg["r2"] > 0.99
    assert reg["within_10pct"] == 1.0
