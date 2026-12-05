"""Stage 2: leakage-safe, pre-build feature engineering.

Rules enforced here (and checked in tests/test_features.py):

* Inputs are only facts known when a build *starts*: the change set, project
  context, and outcomes/durations of *earlier* builds of the same project,
  branch, parent commit or commit (strictly causal: earlier builds only).
* ``tr_status`` / ``tr_duration`` of the current build and every ``tr_log_*``
  column are never used as inputs.
* ``gh_num_commits_in_push`` is omitted after empirical audit showed it is
  100% null across all 925,897 builds in ``final-2017-01-25.csv``; commit count
  is captured by ``git_num_all_built_commits`` (0% null).
* No missing value is replaced with an invented number. Gradient boosting
  consumes NaN natively; linear baselines impute inside their own pipeline.

``add_history_features`` and ``add_change_ratios`` are shared with the runtime
collector (``cicd_opt.runtime.collect``) so training and serving compute
derived features identically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LANGS = ["go", "java", "python", "ruby"]
KNOWN_STATUSES = ["passed", "failed", "errored"]

CHANGE = [
    "git_diff_src_churn", "git_diff_test_churn", "gh_diff_files_added", "gh_diff_files_deleted",
    "gh_diff_files_modified", "gh_diff_tests_added", "gh_diff_tests_deleted", "gh_diff_src_files",
    "gh_diff_doc_files", "gh_diff_other_files",
    "git_num_all_built_commits", "gh_num_commits_on_files_touched",
]
CHANGE_RATIOS = [
    "total_churn_log", "test_churn_ratio", "total_files_changed",
    "churn_per_file_log", "src_without_tests",
]
PROJECT = [
    "gh_team_size", "gh_sloc", "gh_test_lines_per_kloc", "gh_test_cases_per_kloc",
    "gh_asserts_cases_per_kloc", "gh_repo_age", "gh_repo_num_commits",
]
CONTEXT = [
    "gh_is_pr", "is_default_branch", "gh_by_core_team_member",
    "gh_description_complexity", "hour_utc", "weekday",
]
HISTORY = [
    "proj_build_idx_log", "prev_failed", "prev_errored", "prev_canceled",
    "proj_fail_rate_5", "proj_fail_rate_20", "proj_fail_rate_all", "proj_broken_rate_20",
    "fail_rate_trend", "builds_since_fail", "builds_since_broken", "hours_since_prev_build",
    "br_prev_failed", "br_fail_rate_5", "br_build_idx_log",
    "parent_build_failed", "parent_build_broken",
    "commit_built_before", "commit_prev_failed",
]
DURATION_HISTORY = [
    "prev_dur_log", "dur_med5_log", "dur_med20_log",
    "br_prev_dur_log", "parent_dur_log", "prev_dur_delta_med20",
]
CATEGORICAL = ["gh_lang", "git_prev_commit_resolution_status"]

# Research feature set: every non-empty pre-build column TravisTorrent offers + derived features.
FULL = CHANGE + CHANGE_RATIOS + PROJECT + CONTEXT + HISTORY + DURATION_HISTORY + CATEGORICAL

# Deployable feature set: only what can be recomputed at CI start from `git`
# plus the CI server's own run history (GitHub Actions / Jenkins). TravisTorrent-
# specific static-analysis outputs (sloc/kloc metrics, core-team flags, resolution
# status, AST test-case diffs) are excluded.
PORTABLE = [
    "git_diff_src_churn", "git_diff_test_churn", "gh_diff_files_added", "gh_diff_files_deleted",
    "gh_diff_files_modified", "gh_diff_src_files", "gh_diff_doc_files", "gh_diff_other_files",
    "git_num_all_built_commits", "gh_num_commits_on_files_touched",
] + CHANGE_RATIOS + [
    "gh_team_size", "gh_repo_age", "gh_repo_num_commits",
    "gh_is_pr", "is_default_branch", "hour_utc", "weekday",
] + HISTORY + DURATION_HISTORY + ["gh_lang"]

FEATURE_SETS = {"full": FULL, "portable": PORTABLE}


def to_bool01(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(float)
    m = s.astype("string").str.strip().str.lower().map(
        {"true": 1.0, "t": 1.0, "1": 1.0, "1.0": 1.0, "false": 0.0, "f": 0.0, "0": 0.0, "0.0": 0.0})
    return m.astype(float)


def _gid(*cols: pd.Series) -> np.ndarray:
    if len(cols) == 1:
        return pd.factorize(cols[0].astype("string").fillna("<NA>"))[0]
    key = cols[0].astype("string").fillna("<NA>")
    for c in cols[1:]:
        key = key + "\x1f" + c.astype("string").fillna("<NA>")
    return pd.factorize(key)[0]


def _prev(values: pd.Series, gid: np.ndarray) -> pd.Series:
    return values.groupby(gid, sort=False).shift(1)


def _hist_rolling(values: pd.Series, gid: np.ndarray, window: int, how: str = "mean") -> pd.Series:
    """Statistic over the previous `window` builds of the group (current build excluded)."""
    sh = _prev(values, gid)
    r = sh.groupby(gid, sort=False).rolling(window, min_periods=1)
    r = r.mean() if how == "mean" else r.median()
    return r.reset_index(level=0, drop=True).reindex(values.index)


def _hist_expanding_mean(values: pd.Series, gid: np.ndarray) -> pd.Series:
    sh = _prev(values, gid)
    num = sh.fillna(0.0).groupby(gid, sort=False).cumsum()
    den = sh.notna().astype(float).groupby(gid, sort=False).cumsum()
    return num / den.where(den > 0)


def _builds_since(event: pd.Series, gid: np.ndarray) -> pd.Series:
    """Builds since the last earlier build where `event`==1 (pos+1 if never seen)."""
    pos = pd.Series(pd.Series(gid).groupby(gid).cumcount().to_numpy(), index=event.index, dtype=float)
    ev_pos = pos.where(event == 1)
    last = ev_pos.groupby(gid, sort=False).shift(1).groupby(gid, sort=False).ffill()
    return (pos - last).fillna(pos + 1)


def add_change_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Derive pre-build change ratios from git diff counts."""
    out = df
    src = pd.to_numeric(out["git_diff_src_churn"], errors="coerce").clip(lower=0)
    tst = pd.to_numeric(out["git_diff_test_churn"], errors="coerce").clip(lower=0)
    tot_churn = src + tst
    fa = pd.to_numeric(out["gh_diff_files_added"], errors="coerce").clip(lower=0)
    fd = pd.to_numeric(out["gh_diff_files_deleted"], errors="coerce").clip(lower=0)
    fm = pd.to_numeric(out["gh_diff_files_modified"], errors="coerce").clip(lower=0)
    tot_files = fa + fd + fm

    out["total_churn_log"] = np.log1p(tot_churn)
    out["test_churn_ratio"] = tst / (tot_churn + 1.0)
    out["total_files_changed"] = tot_files
    out["churn_per_file_log"] = np.log1p(tot_churn / (tot_files + 1.0))
    out["src_without_tests"] = np.where(
        src.isna() | tst.isna(), np.nan, ((src > 0) & (tst == 0)).astype(float)
    )
    return out


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly-causal history features.

    Expects columns: project, branch, commit, started_at (tz-aware), tr_status, duration.
    Optional columns: tr_build_id, tr_prev_build (git-DAG parent build lookup, guarded by
    parent_started_at < started_at so future rebuilds can never leak).
    Rows must be sorted by (project, started_at, tiebreak). The current build's own
    status/duration never contribute to its own features.
    """
    out = df.copy()
    status = out["tr_status"].astype("string").str.lower()
    known = status.isin(KNOWN_STATUSES)
    failed = (status == "failed").astype(float).where(known)
    broken = status.isin(["failed", "errored"]).astype(float).where(known)
    errored = (status == "errored").astype(float).where(status.notna())
    canceled = (status == "canceled").astype(float).where(status.notna())
    dur = pd.to_numeric(out["duration"], errors="coerce")
    dur_log = np.log1p(dur.where(known & (dur > 0)))

    gp = _gid(out["project"])
    gb = _gid(out["project"], out["branch"])
    gc = _gid(out["project"], out["commit"])

    pos = pd.Series(gp).groupby(gp).cumcount().to_numpy()
    out["proj_build_idx_log"] = np.log1p(pos.astype(float))
    out["prev_failed"] = _prev(failed, gp)
    out["prev_errored"] = _prev(errored, gp)
    out["prev_canceled"] = _prev(canceled, gp)
    out["proj_fail_rate_5"] = _hist_rolling(failed, gp, 5)
    out["proj_fail_rate_20"] = _hist_rolling(failed, gp, 20)
    out["proj_fail_rate_all"] = _hist_expanding_mean(failed, gp)
    out["proj_broken_rate_20"] = _hist_rolling(broken, gp, 20)
    out["fail_rate_trend"] = out["proj_fail_rate_5"] - out["proj_fail_rate_20"]
    out["builds_since_fail"] = _builds_since(failed, gp)
    out["builds_since_broken"] = _builds_since(broken, gp)
    t = out["started_at"]
    out["hours_since_prev_build"] = (t - _prev(t, gp)).dt.total_seconds() / 3600.0

    bpos = pd.Series(gb).groupby(gb).cumcount().to_numpy()
    out["br_build_idx_log"] = np.log1p(bpos.astype(float))
    out["br_prev_failed"] = _prev(failed, gb)
    out["br_fail_rate_5"] = _hist_rolling(failed, gb, 5)

    cpos = pd.Series(gc).groupby(gc).cumcount().to_numpy()
    has_commit = out["commit"].notna().to_numpy()
    out["commit_built_before"] = np.where(has_commit, (cpos > 0).astype(float), np.nan)
    out["commit_prev_failed"] = _prev(failed, gc).where(has_commit)

    out["prev_dur_log"] = _prev(dur_log, gp)
    out["dur_med5_log"] = _hist_rolling(dur_log, gp, 5, how="median")
    out["dur_med20_log"] = _hist_rolling(dur_log, gp, 20, how="median")
    out["br_prev_dur_log"] = _prev(dur_log, gb)
    out["prev_dur_delta_med20"] = out["prev_dur_log"] - out["dur_med20_log"]

    # Git-DAG parent build lookup (strictly causal: parent must have started earlier)
    if "tr_prev_build" in out.columns and "tr_build_id" in out.columns:
        bid = pd.to_numeric(out["tr_build_id"], errors="coerce")
        pid = pd.to_numeric(out["tr_prev_build"], errors="coerce")
        lookup = pd.DataFrame(
            {"p_time": t.to_numpy(), "p_fail": failed.to_numpy(),
             "p_broken": broken.to_numpy(), "p_dur": dur_log.to_numpy()},
            index=bid,
        )
        lookup = lookup[~lookup.index.isna() & ~lookup.index.duplicated(keep="first")]
        joined = lookup.reindex(pid.to_numpy())
        causal = (joined["p_time"].to_numpy() < t.to_numpy()) & pid.notna().to_numpy()
        out["parent_build_failed"] = np.where(causal, joined["p_fail"].to_numpy(), np.nan)
        out["parent_build_broken"] = np.where(causal, joined["p_broken"].to_numpy(), np.nan)
        out["parent_dur_log"] = np.where(causal, joined["p_dur"].to_numpy(), np.nan)
    else:
        out["parent_build_failed"] = np.nan
        out["parent_build_broken"] = np.nan
        out["parent_dur_log"] = np.nan

    return out


def build_features(builds: pd.DataFrame) -> pd.DataFrame:
    """Turn the build-level table into a model-ready table (features + labels + ids)."""
    b = builds.copy()
    b["project"] = b["gh_project_name"].astype("string")
    b["branch"] = b["git_branch"].astype("string")
    b["commit"] = b["git_trigger_commit"].astype("string")
    b["tr_status"] = b["tr_status"].astype("string").str.lower()
    b["duration"] = pd.to_numeric(b["tr_duration"], errors="coerce")
    b = b.sort_values(["project", "started_at", "tr_build_id"], kind="mergesort").reset_index(drop=True)

    for c in CHANGE + PROJECT + ["gh_description_complexity"]:
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b = add_change_ratios(b)
    b = add_history_features(b)

    b["gh_is_pr"] = to_bool01(b["gh_is_pr"])
    b["gh_by_core_team_member"] = to_bool01(b["gh_by_core_team_member"])
    b["is_default_branch"] = b["branch"].str.lower().isin(["master", "main"]).astype(float)
    b["hour_utc"] = b["started_at"].dt.hour.astype(float)
    b["weekday"] = b["started_at"].dt.weekday.astype(float)
    b["gh_lang"] = pd.Categorical(b["gh_lang"].astype("string").str.lower(), categories=LANGS)
    res = b["git_prev_commit_resolution_status"].astype("string").str.lower()
    b["git_prev_commit_resolution_status"] = pd.Categorical(res, categories=sorted(res.dropna().unique()))

    # labels
    b["y_fail"] = np.where(b["tr_status"] == "failed", 1.0,
                           np.where(b["tr_status"] == "passed", 0.0, np.nan))
    b["y_broken"] = np.where(b["tr_status"].isin(["failed", "errored"]), 1.0,
                             np.where(b["tr_status"] == "passed", 0.0, np.nan))
    keep = ["tr_build_id", "project", "branch", "commit", "started_at", "tr_status", "duration",
            "y_fail", "y_broken"] + list(dict.fromkeys(FULL))
    return b[keep]
