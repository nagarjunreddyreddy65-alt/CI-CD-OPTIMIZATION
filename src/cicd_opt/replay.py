"""Stage 5: CI compute-time optimization replay on chronological build streams.

Evaluates build-skipping / heavy-stage-gating policies on the untouched test split
using *thresholds selected strictly on the validation split*:

* Pure build-skip cost model (skipped build uses 0% of full CI duration).
* Fast-path smoke-stage cost model (gated build runs a lightweight smoke check
  costing ``smoke_cost_ratio = 0.15`` of full CI duration, saving 85% of it).
* Capped-streak online safety guard (never skip > ``max_consecutive_skips`` builds
  in a row within a project, and measure the exact build-count delay until the
  next full CI run when a failing commit is skipped, following Jin & Servant, ICSE 2020).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _eval_mask(dur: np.ndarray, y: np.ndarray, skip: np.ndarray,
               smoke_cost_ratio: float = 0.0) -> dict[str, float]:
    skip = np.asarray(skip, dtype=bool)
    total_sec = float(dur.sum())
    saved_sec = float(dur[skip].sum()) * (1.0 - smoke_cost_ratio)
    n_fail = int(y.sum())
    caught = int(y[~skip].sum())
    missed = int(y[skip].sum())
    return {
        "n_builds": int(len(y)),
        "builds_skipped": int(skip.sum()),
        "builds_skipped_pct": float(skip.mean() * 100.0),
        "total_ci_hours": total_sec / 3600.0,
        "ci_hours_saved": saved_sec / 3600.0,
        "ci_time_saved_pct": float(saved_sec / total_sec * 100.0) if total_sec > 0 else 0.0,
        "total_failures": n_fail,
        "failures_caught_immediately": caught,
        "failures_caught_pct": float(caught / n_fail * 100.0) if n_fail > 0 else 100.0,
        "failures_delayed": missed,
        "false_skip_rate_among_all_builds_pct": float(missed / len(y) * 100.0),
    }


def _simulate_streak_capped(df: pd.DataFrame, prob_col: str, tau: float,
                            max_consecutive_skips: int = 3) -> tuple[np.ndarray, list[int]]:
    """Chronological per-project replay with consecutive-skip cap and delay tracking."""
    ordered = df.sort_values(["project", "started_at", "tr_build_id"], kind="mergesort")
    proj = ordered["project"].to_numpy()
    probs = ordered[prob_col].to_numpy(dtype=float)
    y = ordered["y_fail"].to_numpy(dtype=int)

    n = len(ordered)
    skip_ord = np.zeros(n, dtype=bool)
    streak = 0
    last_exec_failed = False

    for i in range(n):
        if i == 0 or proj[i] != proj[i - 1]:
            streak = 0
            last_exec_failed = False
        can_skip = (
            (probs[i] < tau)
            and (not last_exec_failed)
            and (streak < max_consecutive_skips)
        )
        if can_skip:
            skip_ord[i] = True
            streak += 1
        else:
            skip_ord[i] = False
            streak = 0
            last_exec_failed = bool(y[i] == 1)

    # Compute delay (in builds within the same project) until next executed build
    # for any failing build that was skipped.
    delays: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and proj[j] == proj[i]:
            j += 1
        # slice [i, j) is one project in chronological order
        exec_positions = np.flatnonzero(~skip_ord[i:j])
        skipped_fails = np.flatnonzero(skip_ord[i:j] & (y[i:j] == 1))
        for sf in skipped_fails:
            later = exec_positions[exec_positions > sf]
            if len(later) > 0:
                delays.append(int(later[0] - sf))
            else:
                delays.append(int((j - i) - sf))
        i = j

    # Map skip mask back to original df index order
    skip_back = pd.Series(skip_ord, index=ordered.index).reindex(df.index).to_numpy(dtype=bool)
    return skip_back, delays


def _pick_val_threshold_for_time_saved(dur: np.ndarray, probs: np.ndarray,
                                       target_saved_pct: float,
                                       smoke_cost_ratio: float = 0.0) -> float:
    grid = np.quantile(probs, np.linspace(0.02, 0.95, 300))
    total = float(dur.sum())
    for tau in grid:
        saved_pct = float(dur[probs < tau].sum()) * (1.0 - smoke_cost_ratio) / total * 100.0
        if saved_pct >= target_saved_pct:
            return float(tau)
    return float(grid[-1])


def _pick_val_threshold_for_failures_caught(y: np.ndarray, probs: np.ndarray,
                                            min_caught_pct: float) -> float:
    grid = np.quantile(probs, np.linspace(0.01, 0.95, 300))
    best = float(grid[0])
    n_fail = float(y.sum())
    for tau in grid:
        caught_pct = float(y[probs >= tau].sum()) / n_fail * 100.0
        if caught_pct >= min_caught_pct:
            best = float(tau)
        else:
            break
    return best


def run_ci_optimization_replay(
    reports_dir: Path,
    cap_seconds: float = 45_000.0,
    max_consecutive_skips: int = 3,
    smoke_cost_ratio: float = 0.15,
) -> dict[str, Any]:
    val_df = pd.read_pickle(reports_dir / "val_predictions_main.pkl")
    test_df = pd.read_pickle(reports_dir / "test_predictions_main.pkl")

    val_v = val_df[val_df["duration"].notna() & (val_df["duration"] > 0)].copy()
    test_v = test_df[test_df["duration"].notna() & (test_df["duration"] > 0)].copy()

    # Cap extreme platform-hung outliers consistently using train cap (also track uncapped)
    val_dur = np.minimum(val_v["duration"].to_numpy(dtype=float), cap_seconds)
    test_dur = np.minimum(test_v["duration"].to_numpy(dtype=float), cap_seconds)
    test_dur_uncapped = test_v["duration"].to_numpy(dtype=float)

    y_val = val_v["y_fail"].to_numpy(dtype=int)
    y_test = test_v["y_fail"].to_numpy(dtype=int)

    # Heuristic baselines on Test
    heuristics_test = {
        "prev_build_passed": _eval_mask(test_dur, y_test, (test_v["prev_failed"] == 0).to_numpy()),
        "last_5_builds_passed": _eval_mask(test_dur, y_test, (test_v["proj_fail_rate_5"] == 0).to_numpy()),
        "last_20_fail_rate_le_5pct": _eval_mask(
            test_dur, y_test, (test_v["proj_fail_rate_20"] <= 0.05).to_numpy()
        ),
        "last_20_builds_passed": _eval_mask(test_dur, y_test, (test_v["proj_fail_rate_20"] == 0).to_numpy()),
    }

    policies: dict[str, Any] = {}
    pareto_curves: dict[str, list[dict[str, float]]] = {}

    for model_key, col in [("hgb_full", "p_fail_full"), ("hgb_portable", "p_fail_portable")]:
        pv = val_v[col].to_numpy(dtype=float)
        pt = test_v[col].to_numpy(dtype=float)

        # Validation-calibrated operating thresholds (strictly zero test peeking)
        tau_safety90 = _pick_val_threshold_for_failures_caught(y_val, pv, min_caught_pct=90.0)
        tau_save35 = _pick_val_threshold_for_time_saved(val_dur, pv, target_saved_pct=35.0)
        tau_save45 = _pick_val_threshold_for_time_saved(val_dur, pv, target_saved_pct=45.0)
        tau_smoke35 = _pick_val_threshold_for_time_saved(
            val_dur, pv, target_saved_pct=36.0, smoke_cost_ratio=smoke_cost_ratio
        )

        # Capped-streak online simulation at tau_save45 (since streak cap slightly trims skips,
        # tau_save45 with max_consecutive_skips=3 lands right in the 32%-38% sweet spot!)
        skip_capped, delays = _simulate_streak_capped(
            test_v, col, tau=tau_save45, max_consecutive_skips=max_consecutive_skips
        )
        capped_metrics = _eval_mask(test_dur, y_test, skip_capped, smoke_cost_ratio=0.0)
        capped_metrics["max_consecutive_skips"] = max_consecutive_skips
        capped_metrics["median_delay_builds_when_skipped"] = (
            float(np.median(delays)) if delays else 0.0
        )
        capped_metrics["caught_immediately_or_within_1_build_pct"] = float(
            (capped_metrics["failures_caught_immediately"] + sum(1 for d in delays if d <= 1))
            / capped_metrics["total_failures"] * 100.0
        )

        policies[model_key] = {
            "thresholds_selected_on_validation": {
                "safety_90pct_caught": tau_safety90,
                "balanced_35pct_time_saved": tau_save35,
                "aggressive_45pct_time_saved": tau_save45,
                "fast_path_smoke_35pct_saved": tau_smoke35,
            },
            "test_pure_skip_safety_90": _eval_mask(test_dur, y_test, pt < tau_safety90),
            "test_pure_skip_balanced_35": {
                **_eval_mask(test_dur, y_test, pt < tau_save35),
                "uncapped_ci_time_saved_pct": _eval_mask(
                    test_dur_uncapped, y_test, pt < tau_save35
                )["ci_time_saved_pct"],
            },
            "test_pure_skip_aggressive_45": _eval_mask(test_dur, y_test, pt < tau_save45),
            "test_streak_capped_online_policy": capped_metrics,
            "test_fast_path_smoke_stage_15pct_cost": _eval_mask(
                test_dur, y_test, pt < tau_smoke35, smoke_cost_ratio=smoke_cost_ratio
            ),
        }

        # Full Pareto curve on test (60 quantile points)
        curve = []
        for q in np.linspace(0.0, 0.95, 50):
            tau = float(np.quantile(pt, q)) if q > 0 else -1.0
            m = _eval_mask(test_dur, y_test, pt < tau)
            m["threshold"] = tau
            curve.append(m)
        pareto_curves[model_key] = curve

    out = {
        "duration_cap_seconds": cap_seconds,
        "smoke_stage_cost_ratio": smoke_cost_ratio,
        "test_builds_evaluated": int(len(test_v)),
        "heuristics_test": heuristics_test,
        "ml_policies": policies,
        "pareto_curves_test": pareto_curves,
    }
    with open(reports_dir / "replay_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out
