"""Extract the 48-feature `portable` pre-build vector from a live Git repo + CI history."""
from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cicd_opt.features import LANGS, PORTABLE, add_change_ratios, add_history_features

SRC_EXTS = {
    ".py": "python", ".java": "java", ".rb": "ruby", ".go": "go",
    ".js": None, ".ts": None, ".tsx": None, ".jsx": None, ".c": None, ".cpp": None,
    ".h": None, ".cs": None, ".rs": None, ".kt": None, ".scala": None, ".php": None,
}
DOC_EXTS = {".md", ".rst", ".txt", ".adoc"}


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=False, encoding="utf-8", errors="replace",
    )
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _is_test_path(p: str) -> bool:
    low = p.replace("\\", "/").lower()
    name = low.rsplit("/", 1)[-1]
    return (
        "/test/" in f"/{low}" or "/tests/" in f"/{low}" or "/spec/" in f"/{low}"
        or name.startswith("test_") or "_test." in name or name.endswith("test.java")
        or name.endswith("_spec.rb")
    )


def _is_doc_path(p: str) -> bool:
    low = p.replace("\\", "/").lower()
    ext = Path(low).suffix
    return ext in DOC_EXTS or "/docs/" in f"/{low}" or "/doc/" in f"/{low}"


def _detect_language(repo: Path) -> str | None:
    files = _git(repo, "ls-files").splitlines()
    counts = {k: 0 for k in LANGS}
    for f in files:
        lang = SRC_EXTS.get(Path(f).suffix.lower())
        if lang in counts:
            counts[lang] += 1
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else None


def collect_git_and_history_features(
    repo: Path,
    base_ref: str | None = None,
    head_ref: str = "HEAD",
    history_path: Path | None = None,
    is_pr: bool | None = None,
    branch: str | None = None,
    project_name: str | None = None,
    now: datetime | None = None,
) -> tuple[pd.DataFrame, list[str], int]:
    """Return `(single_row_portable_df, touched_files, consecutive_prior_skips)`."""
    repo = repo.resolve()
    now = now or datetime.now(UTC)

    head_sha = _git(repo, "rev-parse", head_ref) or "HEAD"
    parent_sha = base_ref or _git(repo, "rev-parse", f"{head_ref}~1")

    if branch is None:
        branch = (
            os.environ.get("GITHUB_HEAD_REF")
            or os.environ.get("GITHUB_REF_NAME")
            or os.environ.get("CHANGE_BRANCH")
            or os.environ.get("BRANCH_NAME")
            or _git(repo, "rev-parse", "--abbrev-ref", head_ref)
            or "main"
        )
    if is_pr is None:
        ev = os.environ.get("GITHUB_EVENT_NAME", "").lower()
        is_pr = ev in {"pull_request", "pull_request_target"} or bool(os.environ.get("CHANGE_ID"))
    if project_name is None:
        project_name = os.environ.get("GITHUB_REPOSITORY") or repo.name

    # Diff stats against parent/base
    diff_range = [parent_sha, head_sha] if parent_sha else ["--root", head_sha]
    numstat_out = _git(repo, "diff", "--numstat", *diff_range)
    status_out = _git(repo, "diff", "--name-status", *diff_range)

    src_churn = test_churn = src_files = doc_files = other_files = 0
    touched: list[str] = []
    for line in numstat_out.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        ins = int(parts[0]) if parts[0].isdigit() else 0
        dels = int(parts[1]) if parts[1].isdigit() else 0
        path = parts[2]
        touched.append(path)
        if _is_test_path(path):
            test_churn += ins + dels
        elif _is_doc_path(path):
            doc_files += 1
        elif Path(path).suffix.lower() in SRC_EXTS:
            src_churn += ins + dels
            src_files += 1
        else:
            other_files += 1

    f_add = f_del = f_mod = 0
    for line in status_out.splitlines():
        if not line:
            continue
        code = line[0].upper()
        if code == "A":
            f_add += 1
        elif code == "D":
            f_del += 1
        else:
            f_mod += 1

    n_commits_built = 1
    if parent_sha:
        cnt = _git(repo, "rev-list", "--count", f"{parent_sha}..{head_sha}")
        if cnt.isdigit() and int(cnt) > 0:
            n_commits_built = int(cnt)

    commits_touched = 0
    if touched:
        ct = _git(repo, "rev-list", "--count", "--since=90.days", head_sha, "--", *touched[:50])
        if ct.isdigit():
            commits_touched = int(ct)

    authors_out = _git(repo, "log", "--since=90.days", "--format=%ae", head_sha)
    team_size = len({a for a in authors_out.splitlines() if a}) or 1

    total_commits_str = _git(repo, "rev-list", "--count", head_sha)
    repo_commits = int(total_commits_str) if total_commits_str.isdigit() else 1

    first_ts = _git(repo, "log", "--reverse", "--format=%ct", head_sha).splitlines()
    if first_ts and first_ts[0].isdigit():
        repo_age_days = max(0.0, (now.timestamp() - int(first_ts[0])) / 86400.0)
    else:
        repo_age_days = 0.0

    lang = _detect_language(repo)

    # Load prior CI build history if available
    hist_records: list[dict[str, Any]] = []
    consecutive_skips = 0
    if history_path and history_path.exists():
        with open(history_path, encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, list):
                hist_records = loaded
        for rec in reversed(hist_records):
            if rec.get("project", project_name) != project_name:
                continue
            if rec.get("decision") == "FAST_PATH_SKIP_HEAVY":
                consecutive_skips += 1
            else:
                break

    rows: list[dict[str, Any]] = []
    commit_to_bid: dict[str, int] = {}
    for idx, rec in enumerate(hist_records, start=1):
        st = rec.get("tr_status") or rec.get("status")
        if st and str(st).lower() in {"skipped", "fast_path"}:
            continue
        c_sha = str(rec.get("commit") or "")
        bid = int(rec.get("tr_build_id", idx))
        if c_sha:
            commit_to_bid[c_sha] = bid
        rows.append({
            "tr_build_id": bid,
            "tr_prev_build": np.nan,
            "project": str(rec.get("project", project_name)),
            "branch": str(rec.get("branch", "main")),
            "commit": c_sha or f"hist_{idx}",
            "started_at": pd.to_datetime(rec.get("started_at"), utc=True, errors="coerce"),
            "tr_status": str(st).lower() if st else pd.NA,
            "duration": float(rec["duration"]) if rec.get("duration") is not None else np.nan,
        })

    cur_bid = (max((r["tr_build_id"] for r in rows), default=0)) + 1
    parent_bid = commit_to_bid.get(parent_sha, np.nan) if parent_sha else np.nan
    rows.append({
        "tr_build_id": cur_bid,
        "tr_prev_build": parent_bid,
        "project": project_name,
        "branch": branch,
        "commit": head_sha,
        "started_at": pd.Timestamp(now),
        "tr_status": pd.NA,
        "duration": np.nan,
    })

    hdf = pd.DataFrame(rows)
    hdf["started_at"] = pd.to_datetime(hdf["started_at"], utc=True).fillna(pd.Timestamp(now))
    hdf = hdf.sort_values(["project", "started_at", "tr_build_id"], kind="mergesort").reset_index(drop=True)
    hdf = add_history_features(hdf)
    cur = hdf[hdf["tr_build_id"] == cur_bid].iloc[[-1]].copy().reset_index(drop=True)

    cur["git_diff_src_churn"] = float(src_churn)
    cur["git_diff_test_churn"] = float(test_churn)
    cur["gh_diff_files_added"] = float(f_add)
    cur["gh_diff_files_deleted"] = float(f_del)
    cur["gh_diff_files_modified"] = float(f_mod)
    cur["gh_diff_src_files"] = float(src_files)
    cur["gh_diff_doc_files"] = float(doc_files)
    cur["gh_diff_other_files"] = float(other_files)
    cur["git_num_all_built_commits"] = float(n_commits_built)
    cur["gh_num_commits_on_files_touched"] = float(commits_touched)
    cur = add_change_ratios(cur)

    cur["gh_team_size"] = float(team_size)
    cur["gh_repo_age"] = float(repo_age_days)
    cur["gh_repo_num_commits"] = float(repo_commits)
    cur["gh_is_pr"] = 1.0 if is_pr else 0.0
    cur["is_default_branch"] = 1.0 if branch.lower() in {"main", "master"} else 0.0
    cur["hour_utc"] = float(now.hour)
    cur["weekday"] = float(now.weekday())
    cur["gh_lang"] = pd.Categorical([lang if lang in LANGS else pd.NA], categories=LANGS)

    return cur[PORTABLE], touched, consecutive_skips
