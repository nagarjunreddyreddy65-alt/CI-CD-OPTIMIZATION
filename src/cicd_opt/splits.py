"""Chronological splitting."""
from __future__ import annotations

import pandas as pd


def time_split(df: pd.DataFrame, train: float = 0.70, val: float = 0.15,
               time_col: str = "started_at", tiebreak: str = "tr_build_id") -> pd.Series:
    """Label rows 'train' / 'val' / 'test' by global start time (oldest -> newest)."""
    order = df.sort_values([time_col, tiebreak], kind="mergesort").index
    n = len(order)
    a, b = int(n * train), int(n * (train + val))
    split = pd.Series("test", index=df.index, dtype="object")
    split.loc[order[:a]] = "train"
    split.loc[order[a:b]] = "val"
    return split


def split_boundaries(df: pd.DataFrame, split: pd.Series, time_col: str = "started_at") -> dict:
    out = {}
    for name in ("train", "val", "test"):
        t = df.loc[split == name, time_col]
        out[name] = {"n": int(len(t)), "start": str(t.min()), "end": str(t.max())}
    return out
