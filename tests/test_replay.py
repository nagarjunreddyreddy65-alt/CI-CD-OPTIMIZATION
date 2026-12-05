"""Tests for streak-capped CI optimization replay & time-saving accounting."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cicd_opt.replay import _eval_mask, _simulate_streak_capped


def test_streak_cap_never_exceeds_max_consecutive_skips() -> None:
    t0 = pd.Timestamp("2016-05-01T00:00:00Z")
    df = pd.DataFrame({
        "tr_build_id": np.arange(1, 13),
        "project": ["org/repo"] * 12,
        "started_at": [t0 + pd.Timedelta(hours=i) for i in range(12)],
        "p_fail": [0.01] * 12,  # every build well below threshold
        "y_fail": [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    })
    skip, delays = _simulate_streak_capped(df, "p_fail", tau=0.10, max_consecutive_skips=3)
    # Build 0,1,2 skipped (streak=3) -> Build 3 MUST run!
    assert list(skip[:5]) == [True, True, True, False, True]
    # Failing build at index 2 was skipped, and build at index 3 executed -> delay == 1 build!
    assert delays == [1]

    dur = np.full(12, 100.0)
    m_pure = _eval_mask(dur, df["y_fail"].to_numpy(), skip, smoke_cost_ratio=0.0)
    m_smoke = _eval_mask(dur, df["y_fail"].to_numpy(), skip, smoke_cost_ratio=0.15)
    assert abs(m_smoke["ci_time_saved_pct"] - m_pure["ci_time_saved_pct"] * 0.85) < 1e-6
