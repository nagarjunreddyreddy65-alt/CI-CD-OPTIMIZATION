"""Tests proving leakage-free pre-build feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cicd_opt.data import BUILD_COLS
from cicd_opt.features import FULL, PORTABLE, build_features


def _synthetic_builds(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    t0 = pd.Timestamp("2016-01-01T00:00:00Z")
    projects = ["org/alpha" if i % 2 == 0 else "org/beta" for i in range(n)]
    branches = ["master" if i % 3 else "feature-x" for i in range(n)]
    statuses = rng.choice(["passed", "failed", "errored"], size=n, p=[0.7, 0.2, 0.1])
    df = pd.DataFrame({
        "tr_build_id": np.arange(100, 100 + n),
        "tr_build_number": np.arange(1, n + 1),
        "tr_prev_build": [np.nan if i < 2 else float(100 + i - 2) for i in range(n)],
        "gh_project_name": projects,
        "gh_lang": ["python" if i % 2 == 0 else "java" for i in range(n)],
        "git_branch": branches,
        "git_trigger_commit": [f"sha_{i // 2}" for i in range(n)],
        "gh_is_pr": [i % 3 == 0 for i in range(n)],
        "gh_by_core_team_member": [True] * n,
        "gh_build_started_at": [(t0 + pd.Timedelta(hours=i)).isoformat() for i in range(n)],
        "started_at": [t0 + pd.Timedelta(hours=i) for i in range(n)],
        "git_prev_commit_resolution_status": ["merge_found"] * n,
        "git_diff_src_churn": rng.integers(0, 120, size=n),
        "git_diff_test_churn": rng.integers(0, 60, size=n),
        "gh_diff_files_added": rng.integers(0, 4, size=n),
        "gh_diff_files_deleted": rng.integers(0, 2, size=n),
        "gh_diff_files_modified": rng.integers(0, 8, size=n),
        "gh_diff_tests_added": rng.integers(0, 3, size=n),
        "gh_diff_tests_deleted": rng.integers(0, 2, size=n),
        "gh_diff_src_files": rng.integers(0, 6, size=n),
        "gh_diff_doc_files": rng.integers(0, 2, size=n),
        "gh_diff_other_files": rng.integers(0, 2, size=n),
        "git_num_all_built_commits": rng.integers(1, 5, size=n),
        "gh_num_commits_on_files_touched": rng.integers(0, 20, size=n),
        "gh_description_complexity": rng.integers(5, 50, size=n),
        "gh_team_size": rng.integers(1, 15, size=n),
        "gh_sloc": rng.integers(1000, 50000, size=n),
        "gh_test_lines_per_kloc": rng.uniform(10, 400, size=n),
        "gh_test_cases_per_kloc": rng.uniform(1, 50, size=n),
        "gh_asserts_cases_per_kloc": rng.uniform(2, 100, size=n),
        "gh_repo_age": rng.uniform(30, 900, size=n),
        "gh_repo_num_commits": rng.integers(50, 5000, size=n),
        "tr_status": statuses,
        "tr_duration": rng.integers(30, 1200, size=n).astype(float),
    })
    return df


def test_no_log_or_post_build_columns_in_features() -> None:
    forbidden_prefixes = ("tr_log_",)
    forbidden_exact = {"tr_status", "tr_duration", "tr_jobs", "y_fail", "y_broken", "gh_num_commits_in_push"}
    for col in set(FULL) | set(PORTABLE) | set(BUILD_COLS) - {"tr_status", "tr_duration"}:
        assert not col.startswith(forbidden_prefixes), f"Leaky log column found: {col}"
    for col in set(FULL) | set(PORTABLE):
        assert col not in forbidden_exact, f"Forbidden column in feature list: {col}"
    assert set(PORTABLE).issubset(set(FULL))


def test_strict_temporal_causality_no_future_leakage() -> None:
    """Mutating outcomes and durations after cutoff T must not alter any feature before T."""
    b1 = _synthetic_builds(40)
    b2 = b1.copy()
    cutoff = b1["started_at"].iloc[20]
    future = b2["started_at"] >= cutoff
    b2.loc[future, "tr_status"] = np.where(b2.loc[future, "tr_status"] == "passed", "failed", "passed")
    b2.loc[future, "tr_duration"] = b2.loc[future, "tr_duration"] * 9.5 + 777.0

    f1 = build_features(b1).sort_values("tr_build_id").reset_index(drop=True)
    f2 = build_features(b2).sort_values("tr_build_id").reset_index(drop=True)

    early1 = f1[f1["started_at"] < cutoff][FULL].reset_index(drop=True)
    early2 = f2[f2["started_at"] < cutoff][FULL].reset_index(drop=True)
    pd.testing.assert_frame_equal(early1, early2)


def test_future_parent_build_cannot_leak() -> None:
    """If tr_prev_build points to a build started AFTER the current build, it must be masked to NaN."""
    b = _synthetic_builds(10)
    # Point row 0's tr_prev_build to row 8 (a future build!)
    b.loc[0, "tr_prev_build"] = float(b.loc[8, "tr_build_id"])
    f = build_features(b).set_index("tr_build_id")
    first_id = int(b.loc[0, "tr_build_id"])
    assert np.isnan(f.loc[first_id, "parent_build_failed"])
    assert np.isnan(f.loc[first_id, "parent_dur_log"])
