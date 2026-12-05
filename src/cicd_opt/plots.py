"""Generate high-resolution evaluation figures from saved holdout test predictions."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def generate_all_plots(reports_dir: Path) -> list[Path]:
    _style()
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    pred = pd.read_pickle(reports_dir / "test_predictions_main.pkl")
    y = pred["y_fail"].to_numpy(dtype=int)
    p_full = pred["p_fail_full"].to_numpy(dtype=float)
    p_port = pred["p_fail_portable"].to_numpy(dtype=float)
    p_lr = pred["p_fail_logreg"].to_numpy(dtype=float)
    p_roll = pred["proj_fail_rate_20"].fillna(float(y.mean())).to_numpy(dtype=float)

    # 1. ROC & Precision-Recall curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    series = [
        ("HGB (Full, 57 feat)", p_full, "#1d4ed8", 2.2),
        ("HGB (Portable, 48 feat)", p_port, "#059669", 1.8),
        ("Logistic Regression", p_lr, "#d97706", 1.5),
        ("Project Rolling-20 Heuristic", p_roll, "#6b7280", 1.4),
    ]
    for label, s, color, lw in series:
        fpr, tpr, _ = roc_curve(y, s)
        auc = roc_auc_score(y, s)
        ax1.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})", color=color, lw=lw)

        pr_p, pr_r, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        ax2.plot(pr_r, pr_p, label=f"{label} (PR-AUC={ap:.3f})", color=color, lw=lw)

    ax1.plot([0, 1], [0, 1], "--", color="#9ca3af", lw=1, label="Random (0.500)")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Failure Recall)")
    ax1.set_title("ROC Curve — Untouched Holdout Test Split")
    ax1.legend(loc="lower right", fontsize=8.5)

    base = float(y.mean())
    ax2.axhline(base, ls="--", color="#9ca3af", lw=1, label=f"No-Skill Base Rate ({base:.3f})")
    ax2.set_xlabel("Recall (Fraction of Failures Detected)")
    ax2.set_ylabel("Precision (Fraction of Alarms That Fail)")
    ax2.set_title("Precision–Recall Curve — Untouched Holdout Test Split")
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    p1 = fig_dir / "01_roc_and_pr_curves.png"
    fig.savefig(p1)
    plt.close(fig)
    created.append(p1)

    # 2. Reliability / Probability Calibration Diagram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    bins = np.linspace(0.0, 1.0, 11)
    idx = np.clip(np.digitize(p_full, bins[1:-1]), 0, 9)
    mean_pred, frac_pos, counts = [], [], []
    for k in range(10):
        m = idx == k
        if m.any():
            mean_pred.append(float(p_full[m].mean()))
            frac_pos.append(float(y[m].mean()))
            counts.append(int(m.sum()))
    ax1.plot([0, 1], [0, 1], "--", color="#9ca3af", label="Perfect Calibration")
    ax1.plot(mean_pred, frac_pos, "o-", color="#1d4ed8", lw=2, label="Calibrated HGB (Full)")
    ax1.set_xlabel("Mean Predicted Failure Probability")
    ax1.set_ylabel("Observed Failure Frequency")
    ax1.set_title("Probability Calibration (Reliability Diagram)")
    ax1.legend(loc="upper left")

    ax2.hist(p_full[y == 0], bins=40, alpha=0.65, color="#10b981", label="Passed Builds", density=True)
    ax2.hist(p_full[y == 1], bins=40, alpha=0.65, color="#ef4444", label="Failed Builds", density=True)
    ax2.set_xlabel("Predicted Failure Probability")
    ax2.set_ylabel("Density")
    ax2.set_title("Predicted Risk Distribution by Actual Outcome")
    ax2.legend()
    fig.tight_layout()
    p2 = fig_dir / "02_calibration_and_risk_distribution.png"
    fig.savefig(p2)
    plt.close(fig)
    created.append(p2)

    # 3. Top Permutation Feature Importances
    with open(reports_dir / "classification_results.json", encoding="utf-8") as f:
        clf_res = json.load(f)
    top_imp = clf_res["main_passed_vs_failed"]["top_permutation_importances"][:15][::-1]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    names = [d["feature"] for d in top_imp]
    vals = [d["pr_auc_drop_mean"] for d in top_imp]
    errs = [d["pr_auc_drop_std"] for d in top_imp]
    ax.barh(names, vals, xerr=errs, color="#2563eb", alpha=0.88, capsize=2.5)
    ax.set_xlabel("Drop in Out-of-Sample PR-AUC When Feature Permuted")
    ax.set_title("Top 15 Pre-Build Features (Permutation Importance on Test Set)")
    fig.tight_layout()
    p3 = fig_dir / "03_feature_importance_pr_auc.png"
    fig.savefig(p3)
    plt.close(fig)
    created.append(p3)

    # 4. Duration Regression: Actual vs Predicted (log10 seconds) + Percentage Error CDF
    dur_df = pd.read_pickle(reports_dir / "test_predictions_duration.pkl")
    rng = np.random.default_rng(42)
    sub = dur_df.iloc[rng.choice(len(dur_df), size=min(8_000, len(dur_df)), replace=False)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    ya = np.log10(sub["duration"].to_numpy(dtype=float))
    yp = np.log10(sub["pred_sec_full"].to_numpy(dtype=float))
    ax1.scatter(ya, yp, s=5, alpha=0.22, color="#1d4ed8")
    lo, hi = float(min(ya.min(), yp.min())), float(max(ya.max(), yp.max()))
    ax1.plot([lo, hi], [lo, hi], "--", color="#ef4444", lw=1.4, label="Ideal y = x")
    ax1.set_xlabel("Actual Build Duration — log10(seconds)")
    ax1.set_ylabel("Predicted Build Duration — log10(seconds)")
    ax1.set_title("Build Duration Regression (8k Test Sample)")
    ax1.legend()

    ape_ml = np.abs(dur_df["pred_sec_full"] - dur_df["duration"]) / dur_df["duration"] * 100.0
    med5_sec = np.expm1(dur_df["dur_med5_log"]).fillna(dur_df["duration"].median())
    ape_b = np.abs(med5_sec - dur_df["duration"]) / dur_df["duration"] * 100.0
    grid = np.linspace(0, 100, 201)
    ax2.plot(grid, [(ape_ml <= g).mean() * 100 for g in grid], color="#1d4ed8", lw=2,
             label="HGB Log-Duration Model")
    ax2.plot(grid, [(ape_b <= g).mean() * 100 for g in grid], color="#6b7280", lw=1.6, ls="--",
             label="Project Rolling-5 Median Baseline")
    ax2.set_xlabel("Absolute Percentage Error Threshold (%)")
    ax2.set_ylabel("Percentage of Test Builds Within Error (%)")
    ax2.set_title("Cumulative Error Distribution (Duration)")
    ax2.legend(loc="lower right")
    fig.tight_layout()
    p4 = fig_dir / "04_duration_regression_diagnostics.png"
    fig.savefig(p4)
    plt.close(fig)
    created.append(p4)

    # 5. CI Compute-Time Optimization Pareto Frontier
    with open(reports_dir / "replay_results.json", encoding="utf-8") as f:
        rep = json.load(f)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    c_full = rep["pareto_curves_test"]["hgb_full"]
    c_port = rep["pareto_curves_test"]["hgb_portable"]
    ax.plot([d["ci_time_saved_pct"] for d in c_full], [d["failures_caught_pct"] for d in c_full],
            color="#1d4ed8", lw=2.4, label="ML Risk Gate — Full (57 feat)")
    ax.plot([d["ci_time_saved_pct"] for d in c_port], [d["failures_caught_pct"] for d in c_port],
            color="#059669", lw=1.9, ls="-.", label="ML Risk Gate — Portable (48 feat)")
    ax.plot([0, 95], [100, 5], "--", color="#9ca3af", lw=1.2, label="Random Skip Baseline")

    for hname, hlabel, marker in [
        ("last_20_builds_passed", "Heuristic: Last 20 Passed", "s"),
        ("last_20_fail_rate_le_5pct", "Heuristic: Roll-20 <= 5%", "^"),
        ("last_5_builds_passed", "Heuristic: Last 5 Passed", "D"),
        ("prev_build_passed", "Heuristic: Prev Passed", "v"),
    ]:
        hd = rep["heuristics_test"][hname]
        ax.scatter([hd["ci_time_saved_pct"]], [hd["failures_caught_pct"]],
                   s=65, marker=marker, zorder=5, label=hlabel)

    bal = rep["ml_policies"]["hgb_full"]["test_pure_skip_balanced_35"]
    ax.scatter([bal["ci_time_saved_pct"]], [bal["failures_caught_pct"]],
               s=120, color="#dc2626", zorder=6,
               label=(f"Validation-Locked >30% Target "
                      f"({bal['ci_time_saved_pct']:.1f}% saved, {bal['failures_caught_pct']:.1f}% caught)"))
    ax.axvline(30.0, color="#dc2626", ls=":", alpha=0.55)
    ax.set_xlim(0, 85)
    ax.set_ylim(50, 101)
    ax.set_xlabel("Wall-Clock CI Compute Time Saved (%)")
    ax.set_ylabel("Failing Builds Caught Immediately (%)")
    ax.set_title("CI Optimization Trade-Off Frontier (Untouched Test Builds)")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    p5 = fig_dir / "05_ci_time_savings_pareto_frontier.png"
    fig.savefig(p5)
    plt.close(fig)
    created.append(p5)

    return created
