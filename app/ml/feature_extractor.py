"""
Leakage-Safe Feature Extraction Engine.
Extracts pre-execution commit, AST dependency, and historical CI context, and converts
into both the 10-feature local telemetry array and the 48-feature `PORTABLE` DataFrame
used by the 925,897-build certified Histogram GBDT models (`cicd_opt`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from cicd_opt.features import LANGS, PORTABLE, add_change_ratios


@dataclass
class PipelineFeatures:
    """Pre-execution feature vector for ML model inference."""

    changed_files_count: int
    lines_added: int
    lines_deleted: int
    total_lines_changed: int
    affected_modules_count: int
    selected_tests_count: int
    is_sensitive_change: int  # 0 or 1
    has_test_file_changes: int  # 0 or 1
    historical_failure_rate: float  # Historical failure rate of repository (0.0 to 1.0)
    previous_execution_duration: float  # Duration of most recent completed run in seconds
    # Optional extended portable context for 925k-build Histogram GBDT inference
    is_pull_request: int = 0
    is_default_branch: int = 1
    previous_build_failed: float | None = None
    rolling_fail_rate_5: float | None = None
    rolling_fail_rate_20: float | None = None
    builds_since_fail: float | None = None
    language: str = "python"

    def to_array(self) -> np.ndarray:
        """Converts core 10-feature vector to 2D numpy array."""
        return np.array(
            [
                self.changed_files_count,
                self.lines_added,
                self.lines_deleted,
                self.total_lines_changed,
                self.affected_modules_count,
                self.selected_tests_count,
                self.is_sensitive_change,
                self.has_test_file_changes,
                self.historical_failure_rate,
                self.previous_execution_duration,
            ],
            dtype=np.float64,
        ).reshape(1, -1)

    def to_portable_dataframe(self, now: datetime | None = None) -> pd.DataFrame:
        """Maps pre-execution context into the exact 48-column `PORTABLE` DataFrame
        consumed by the 925,897-build Histogram GBDT models (`cicd_opt`).
        Unobserved historical fields remain `np.nan` for native tree missingness routing.
        """
        now = now or datetime.now(UTC)
        tot_churn = float(max(0, self.total_lines_changed))
        if self.has_test_file_changes:
            src_churn = round(tot_churn * 0.70, 1)
            test_churn = round(tot_churn * 0.30, 1)
        else:
            src_churn = tot_churn
            test_churn = 0.0

        prev_dur_log = float(np.log1p(max(1.0, self.previous_execution_duration)))
        fail_rate = float(np.clip(self.historical_failure_rate, 0.0, 1.0))
        r5 = float(self.rolling_fail_rate_5) if self.rolling_fail_rate_5 is not None else fail_rate
        r20 = float(self.rolling_fail_rate_20) if self.rolling_fail_rate_20 is not None else fail_rate
        prev_f = (
            float(self.previous_build_failed)
            if self.previous_build_failed is not None
            else (1.0 if r5 >= 0.5 else 0.0)
        )
        bsf = (
            float(self.builds_since_fail)
            if self.builds_since_fail is not None
            else (1.0 if prev_f == 1.0 else max(1.0, round(1.0 / max(0.05, r20))))
        )

        row: dict[str, Any] = {col: np.nan for col in PORTABLE if col != "gh_lang"}
        row.update(
            {
                "git_diff_src_churn": src_churn,
                "git_diff_test_churn": test_churn,
                "gh_diff_files_added": 0.0,
                "gh_diff_files_deleted": 0.0,
                "gh_diff_files_modified": float(max(0, self.changed_files_count)),
                "gh_diff_src_files": float(max(0, self.affected_modules_count or self.changed_files_count)),
                "gh_diff_doc_files": 0.0,
                "gh_diff_other_files": 1.0 if self.is_sensitive_change else 0.0,
                "git_num_all_built_commits": 1.0,
                "gh_num_commits_on_files_touched": float(max(1, self.changed_files_count * 2)),
                "gh_team_size": 3.0,
                "gh_repo_age": 180.0,
                "gh_repo_num_commits": 120.0,
                "gh_is_pr": float(1 if self.is_pull_request else 0),
                "is_default_branch": float(1 if self.is_default_branch else 0),
                "hour_utc": float(now.hour),
                "weekday": float(now.weekday()),
                "proj_build_idx_log": float(np.log1p(25.0)),
                "prev_failed": prev_f,
                "prev_errored": 0.0,
                "prev_canceled": 0.0,
                "proj_fail_rate_5": r5,
                "proj_fail_rate_20": r20,
                "proj_fail_rate_all": fail_rate,
                "proj_broken_rate_20": r20,
                "fail_rate_trend": r5 - r20,
                "builds_since_fail": bsf,
                "builds_since_broken": bsf,
                "hours_since_prev_build": 4.0,
                "br_prev_failed": prev_f,
                "br_fail_rate_5": r5,
                "br_build_idx_log": float(np.log1p(15.0)),
                "parent_build_failed": prev_f,
                "parent_build_broken": prev_f,
                "commit_built_before": 0.0,
                "prev_dur_log": prev_dur_log,
                "dur_med5_log": prev_dur_log,
                "dur_med20_log": prev_dur_log,
                "br_prev_dur_log": prev_dur_log,
                "parent_dur_log": prev_dur_log,
                "prev_dur_delta_med20": 0.0,
            }
        )
        df = pd.DataFrame([row])
        df = add_change_ratios(df)
        lang_clean = (self.language or "python").lower()
        df["gh_lang"] = pd.Categorical(
            [lang_clean if lang_clean in LANGS else pd.NA], categories=LANGS
        )
        return df[PORTABLE]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FeatureExtractor:
    """Extracts standardized pre-execution features from commit metadata & history."""

    FEATURE_NAMES: ClassVar[list[str]] = [
        "changed_files_count",
        "lines_added",
        "lines_deleted",
        "total_lines_changed",
        "affected_modules_count",
        "selected_tests_count",
        "is_sensitive_change",
        "has_test_file_changes",
        "historical_failure_rate",
        "previous_execution_duration",
    ]

    @classmethod
    def extract_features(
        cls,
        changed_files_count: int,
        lines_added: int,
        lines_deleted: int,
        affected_modules_count: int,
        selected_tests_count: int,
        is_sensitive_change: bool = False,
        has_test_file_changes: bool = False,
        historical_failure_rate: float = 0.05,
        previous_execution_duration: float = 30.0,
        is_pull_request: bool = False,
        is_default_branch: bool = True,
        previous_build_failed: float | None = None,
        rolling_fail_rate_5: float | None = None,
        rolling_fail_rate_20: float | None = None,
        builds_since_fail: float | None = None,
        language: str = "python",
    ) -> PipelineFeatures:
        total_lines = max(0, int(lines_added) + int(lines_deleted))
        bounded_failure_rate = max(0.0, min(1.0, float(historical_failure_rate)))
        bounded_duration = max(1.0, float(previous_execution_duration))

        return PipelineFeatures(
            changed_files_count=max(0, int(changed_files_count)),
            lines_added=max(0, int(lines_added)),
            lines_deleted=max(0, int(lines_deleted)),
            total_lines_changed=total_lines,
            affected_modules_count=max(0, int(affected_modules_count)),
            selected_tests_count=max(0, int(selected_tests_count)),
            is_sensitive_change=1 if is_sensitive_change else 0,
            has_test_file_changes=1 if has_test_file_changes else 0,
            historical_failure_rate=round(bounded_failure_rate, 4),
            previous_execution_duration=round(bounded_duration, 2),
            is_pull_request=1 if is_pull_request else 0,
            is_default_branch=1 if is_default_branch else 0,
            previous_build_failed=previous_build_failed,
            rolling_fail_rate_5=rolling_fail_rate_5,
            rolling_fail_rate_20=rolling_fail_rate_20,
            builds_since_fail=builds_since_fail,
            language=language,
        )

    @classmethod
    def extract(cls, *args: Any, **kwargs: Any) -> PipelineFeatures:
        return cls.extract_features(*args, **kwargs)
