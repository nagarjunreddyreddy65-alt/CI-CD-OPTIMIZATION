"""Stage 1: collapse the job-level TravisTorrent CSV to one row per build.

TravisTorrent rows are *jobs*. A build fans out into several jobs that share the
build's status and duration (verified: 0 conflicting builds in final-2017-01-25),
so we keep the first job row of every ``tr_build_id``.

Only columns needed downstream are read, in chunks, so the 3.3 GB file fits in memory.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

# Columns read from the raw CSV. Everything here is either an identifier, a label
# (tr_status / tr_duration) or a candidate *pre-build* feature. All tr_log_* columns
# are parsed from the build's own log and are deliberately never read.
BUILD_COLS = [
    "tr_build_id", "tr_build_number", "tr_prev_build", "gh_project_name", "gh_lang",
    "git_branch", "git_trigger_commit", "gh_is_pr", "gh_by_core_team_member",
    "gh_build_started_at", "git_prev_commit_resolution_status",
    # change size
    "git_diff_src_churn", "git_diff_test_churn", "gh_diff_files_added", "gh_diff_files_deleted",
    "gh_diff_files_modified", "gh_diff_tests_added", "gh_diff_tests_deleted", "gh_diff_src_files",
    "gh_diff_doc_files", "gh_diff_other_files", "gh_num_commits_in_push",
    "git_num_all_built_commits", "gh_num_commits_on_files_touched", "gh_description_complexity",
    # project context
    "gh_team_size", "gh_sloc", "gh_test_lines_per_kloc", "gh_test_cases_per_kloc",
    "gh_asserts_cases_per_kloc", "gh_repo_age", "gh_repo_num_commits",
    # labels (post-build; never used as inputs)
    "tr_status", "tr_duration",
]


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def prepare(raw_csv: Path, data_dir: Path, reports_dir: Path, chunksize: int = 500_000,
            hash_file: bool = True) -> pd.DataFrame:
    if not raw_csv.exists():
        raise FileNotFoundError(f"Raw TravisTorrent CSV not found: {raw_csv}")
    parts, n_rows = [], 0
    for ch in pd.read_csv(raw_csv, usecols=BUILD_COLS, chunksize=chunksize, low_memory=False):
        n_rows += len(ch)
        parts.append(ch.drop_duplicates("tr_build_id"))
        print(f"  ...read {n_rows:,} job rows", flush=True)

    b = pd.concat(parts, ignore_index=True).drop_duplicates("tr_build_id").reset_index(drop=True)
    b["started_at"] = pd.to_datetime(b["gh_build_started_at"], utc=True, errors="coerce")
    n_bad_time = int(b["started_at"].isna().sum())
    b = b.dropna(subset=["started_at"]).reset_index(drop=True)

    out = data_dir / "builds.pkl"
    b.to_pickle(out)

    dur = pd.to_numeric(b["tr_duration"], errors="coerce")
    manifest = {
        "source_file": raw_csv.name,
        "source_bytes": raw_csv.stat().st_size,
        "source_sha256": sha256_file(raw_csv) if hash_file else None,
        "job_rows": int(n_rows),
        "builds": int(len(b)),
        "builds_dropped_unparseable_start_time": n_bad_time,
        "projects": int(b["gh_project_name"].nunique()),
        "languages": {str(k): int(v) for k, v in b["gh_lang"].value_counts().items()},
        "status_counts": {str(k): int(v) for k, v in b["tr_status"].value_counts(dropna=False).items()},
        "start_min": str(b["started_at"].min()),
        "start_max": str(b["started_at"].max()),
        "duration_nonpositive_or_missing": int(((dur <= 0) | dur.isna()).sum()),
        "duplicate_trigger_commits_within_project": int(
            b.duplicated(["gh_project_name", "git_trigger_commit"]).sum()),
        "prepared_at": datetime.now(UTC).isoformat(),
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "scikit-learn": sklearn.__version__},
    }
    for d in (data_dir, reports_dir):
        with open(d / "dataset_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))
    return b
