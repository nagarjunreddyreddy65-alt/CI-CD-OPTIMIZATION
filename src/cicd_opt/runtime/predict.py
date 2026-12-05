"""Score a commit/repo at CI start and emit a gating decision + GitHub/Jenkins outputs."""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from cicd_opt.runtime.collect import collect_git_and_history_features

CRITICAL_PATH_TOKENS = (
    "migrations/", "alembic/", "auth", "security", "payment", "billing",
    ".github/workflows/", "jenkinsfile", "dockerfile", "k8s/", "helm/",
)


def _critical_files_touched(touched: list[str]) -> list[str]:
    flagged = []
    for f in touched:
        low = f.replace("\\", "/").lower()
        if any(tok in low for tok in CRITICAL_PATH_TOKENS):
            flagged.append(f)
    return flagged


def score_dataframe(
    features_df: pd.DataFrame,
    models_dir: Path,
    reports_dir: Path | None = None,
    mode: str = "balanced",
    touched_files: list[str] | None = None,
    consecutive_skips: int = 0,
    max_consecutive_skips: int = 3,
) -> dict[str, Any]:
    fail_model = joblib.load(models_dir / "failure_portable.joblib")
    dur_model = joblib.load(models_dir / "duration_portable.joblib")

    p_fail = float(fail_model.predict_proba_pos(features_df)[0])
    pred_sec = float(dur_model.predict_seconds(features_df)[0])

    # Load validation-calibrated replay threshold if available, else fall back to model threshold
    tau = float(fail_model.thresholds.get("high_recall_90", 0.10))
    if reports_dir and (reports_dir / "replay_results.json").exists():
        with open(reports_dir / "replay_results.json", encoding="utf-8") as f:
            rep = json.load(f)
        th_map = rep["ml_policies"]["hgb_portable"]["thresholds_selected_on_validation"]
        key_map = {
            "safety": "safety_90pct_caught",
            "balanced": "balanced_35pct_time_saved",
            "aggressive": "aggressive_45pct_time_saved",
            "fast_path": "fast_path_smoke_35pct_saved",
        }
        tau = float(th_map.get(key_map.get(mode, "balanced_35pct_time_saved"), tau))

    critical = _critical_files_touched(touched_files or [])
    prev_failed = bool(features_df["prev_failed"].iloc[0] == 1.0) if "prev_failed" in features_df else False

    reasons: list[str] = []
    safety_override = False
    if critical:
        safety_override = True
        reasons.append(f"critical_paths_modified:{','.join(critical[:3])}")
    if prev_failed:
        safety_override = True
        reasons.append("previous_build_failed")
    if consecutive_skips >= max_consecutive_skips:
        safety_override = True
        reasons.append(f"max_consecutive_skips_reached:{consecutive_skips}")

    if safety_override:
        decision = "RUN_FULL"
    elif p_fail >= tau:
        decision = "RUN_FULL"
        reasons.append(f"risk_above_threshold({p_fail:.4f}>={tau:.4f})")
    else:
        decision = "FAST_PATH_SKIP_HEAVY"
        reasons.append(f"low_risk({p_fail:.4f}<{tau:.4f})")

    return {
        "decision": decision,
        "skip_heavy_stages": decision == "FAST_PATH_SKIP_HEAVY",
        "failure_probability": round(p_fail, 5),
        "risk_threshold": round(tau, 5),
        "mode": mode,
        "predicted_full_duration_sec": round(pred_sec, 1),
        "estimated_time_saved_sec": round(pred_sec * 0.85, 1) if decision == "FAST_PATH_SKIP_HEAVY" else 0.0,
        "safety_override": safety_override,
        "reasons": reasons,
        "model_version": getattr(fail_model, "model_version", "2.0.0"),
        "evaluated_at": datetime.now(UTC).isoformat(),
    }


def predict_for_repo(
    repo: Path,
    models_dir: Path,
    reports_dir: Path | None = None,
    history_path: Path | None = None,
    output_json: Path | None = None,
    mode: str = "balanced",
    max_consecutive_skips: int = 3,
) -> dict[str, Any]:
    feats, touched, streak = collect_git_and_history_features(repo, history_path=history_path)
    result = score_dataframe(
        feats, models_dir=models_dir, reports_dir=reports_dir, mode=mode,
        touched_files=touched, consecutive_skips=streak,
        max_consecutive_skips=max_consecutive_skips,
    )
    result["touched_files_count"] = len(touched)

    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as f:
            f.write(f"decision={result['decision']}\n")
            f.write(f"skip_heavy={'true' if result['skip_heavy_stages'] else 'false'}\n")
            f.write(f"failure_probability={result['failure_probability']}\n")
            f.write(f"predicted_duration_sec={result['predicted_full_duration_sec']}\n")

    return result
