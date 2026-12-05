"""Optional FastAPI HTTP service for centralized CI/CD build-risk & duration scoring."""
from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from cicd_opt.config import load_config
from cicd_opt.features import LANGS, PORTABLE, add_change_ratios
from cicd_opt.runtime.predict import score_dataframe


class BuildRiskRequest(BaseModel):
    git_diff_src_churn: float = 0.0
    git_diff_test_churn: float = 0.0
    gh_diff_files_added: float = 0.0
    gh_diff_files_deleted: float = 0.0
    gh_diff_files_modified: float = 0.0
    gh_diff_src_files: float = 0.0
    gh_diff_doc_files: float = 0.0
    gh_diff_other_files: float = 0.0
    git_num_all_built_commits: float = 1.0
    gh_num_commits_on_files_touched: float = 1.0
    gh_team_size: float = 1.0
    gh_repo_age: float = 30.0
    gh_repo_num_commits: float = 50.0
    gh_is_pr: float = 0.0
    is_default_branch: float = 1.0
    hour_utc: float = 12.0
    weekday: float = 2.0
    gh_lang: str | None = "python"
    prev_failed: float | None = None
    proj_fail_rate_5: float | None = None
    proj_fail_rate_20: float | None = None
    dur_med5_log: float | None = None
    dur_med20_log: float | None = None
    mode: str = Field(default="balanced", pattern="^(safety|balanced|aggressive|fast_path)$")
    touched_files: list[str] = Field(default_factory=list)
    consecutive_skips: int = 0


def create_app() -> FastAPI:
    cfg = load_config()
    app = FastAPI(
        title="CI/CD Build Intelligence Service",
        version="2.0.0",
        description="Leakage-safe pre-build failure risk & duration prediction trained on 925k TravisTorrent builds",
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        ready = (cfg.models_dir / "failure_portable.joblib").exists()
        return {"status": "ok", "models_loaded": ready}

    @app.get("/model-info")
    async def model_info() -> dict[str, Any]:
        return {
            "portable_feature_count": len(PORTABLE),
            "portable_features": PORTABLE,
            "models_dir": str(cfg.models_dir),
        }

    @app.post("/predict")
    async def predict(req: BuildRiskRequest) -> dict[str, Any]:
        payload = req.model_dump()
        mode = payload.pop("mode")
        touched = payload.pop("touched_files")
        streak = payload.pop("consecutive_skips")
        lang = payload.pop("gh_lang")

        row = {col: payload.get(col, float("nan")) for col in PORTABLE if col != "gh_lang"}
        df = pd.DataFrame([row])
        df = add_change_ratios(df)
        if pd.notna(df["proj_fail_rate_5"].iloc[0]) and pd.notna(df["proj_fail_rate_20"].iloc[0]):
            df["fail_rate_trend"] = df["proj_fail_rate_5"] - df["proj_fail_rate_20"]
        df["gh_lang"] = pd.Categorical([lang if lang in LANGS else pd.NA], categories=LANGS)
        return score_dataframe(
            df[PORTABLE],
            models_dir=cfg.models_dir,
            reports_dir=cfg.reports_dir,
            mode=mode,
            touched_files=touched,
            consecutive_skips=streak,
        )

    return app


app = create_app()
