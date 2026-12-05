"""Command-line entrypoint: `python -m cicd_opt <command>`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from cicd_opt.classify import train_and_evaluate_classification
from cicd_opt.config import load_config
from cicd_opt.data import prepare
from cicd_opt.features import build_features
from cicd_opt.plots import generate_all_plots
from cicd_opt.regress import train_and_evaluate_regression
from cicd_opt.replay import run_ci_optimization_replay
from cicd_opt.runtime.predict import predict_for_repo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cicd_opt", description="ML-Driven CI/CD Optimization Pipeline")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Collapse job-level TravisTorrent CSV to one row per build")
    p_prep.add_argument("--raw-csv", type=str, default=None)

    sub.add_parser("featurize", help="Build leakage-safe pre-build feature table")
    sub.add_parser("classify", help="Train & evaluate failure classifiers + baselines")
    sub.add_parser("regress", help="Train & evaluate build-duration regressors + baselines")
    sub.add_parser("replay", help="Run CI compute-time optimization replay")
    sub.add_parser("plots", help="Generate evaluation figures in reports/figures/")
    sub.add_parser("all", help="Run full reproducible pipeline end-to-end")

    p_pred = sub.add_parser("predict-repo", help="Score a Git repo at CI start and emit risk gating JSON")
    p_pred.add_argument("repo", nargs="?", default=".", help="Path to Git repository")
    p_pred.add_argument("--mode", choices=["safety", "balanced", "aggressive", "fast_path"], default="balanced")
    p_pred.add_argument("--history", type=str, default=None, help="Optional JSON history ledger")
    p_pred.add_argument("--out", type=str, default="risk.json", help="Output JSON path")
    p_pred.add_argument("--max-skips", type=int, default=3, help="Max consecutive fast-path skips")

    args = parser.parse_args(argv)
    cfg = load_config(args.config, raw_csv=getattr(args, "raw_csv", None))

    if args.cmd in ("prepare", "all"):
        prepare(cfg.raw_csv, cfg.data_dir, cfg.reports_dir)

    if args.cmd in ("featurize", "all"):
        builds = pd.read_pickle(cfg.data_dir / "builds.pkl")
        feats = build_features(builds)
        feats.to_pickle(cfg.data_dir / "features.pkl")
        print(f"[featurize] Saved {len(feats):,} rows -> {cfg.data_dir / 'features.pkl'}")

    if args.cmd in ("classify", "all"):
        feats = pd.read_pickle(cfg.data_dir / "features.pkl")
        train_and_evaluate_classification(
            feats, cfg.models_dir, cfg.reports_dir,
            train_frac=float(cfg.get("split", "train", default=0.70)),
            val_frac=float(cfg.get("split", "val", default=0.15)),
            high_recall_target=float(cfg.get("evaluation", "high_recall_target", default=0.90)),
            bootstrap_resamples=int(cfg.get("evaluation", "bootstrap_resamples", default=200)),
            seed=cfg.seed,
        )

    if args.cmd in ("regress", "all"):
        feats = pd.read_pickle(cfg.data_dir / "features.pkl")
        train_and_evaluate_regression(
            feats, cfg.models_dir, cfg.reports_dir,
            train_frac=float(cfg.get("split", "train", default=0.70)),
            val_frac=float(cfg.get("split", "val", default=0.15)),
            seed=cfg.seed,
        )

    if args.cmd in ("replay", "all"):
        cap_sec = 45_000.0
        reg_file = cfg.reports_dir / "regression_results.json"
        if reg_file.exists():
            with open(reg_file, encoding="utf-8") as f:
                cap_sec = float(json.load(f).get("train_cap_seconds", cap_sec))
        run_ci_optimization_replay(cfg.reports_dir, cap_seconds=cap_sec)

    if args.cmd in ("plots", "all"):
        created = generate_all_plots(cfg.reports_dir)
        for p in created:
            print(f"[plots] Wrote {p}")

    if args.cmd == "predict-repo":
        res = predict_for_repo(
            repo=Path(args.repo),
            models_dir=cfg.models_dir,
            reports_dir=cfg.reports_dir,
            history_path=Path(args.history) if args.history else None,
            output_json=Path(args.out) if args.out else None,
            mode=args.mode,
            max_consecutive_skips=args.max_skips,
        )
        print(json.dumps(res, indent=2))

    return 0
