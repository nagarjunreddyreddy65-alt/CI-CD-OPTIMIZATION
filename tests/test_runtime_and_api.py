"""End-to-end tests for Git feature collection, safety overrides, CLI output & FastAPI."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from fastapi.routing import APIRoute

from cicd_opt.config import load_config
from cicd_opt.features import PORTABLE
from cicd_opt.runtime.api import BuildRiskRequest, create_app
from cicd_opt.runtime.collect import collect_git_and_history_features
from cicd_opt.runtime.predict import predict_for_repo


def _call_pure_async(coro: Any) -> Any:
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise RuntimeError("Coroutine unexpectedly yielded")


def _init_temp_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "demo_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=repo, check=True)

    (repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repo / "test_app.py").write_text("from app import add\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    (repo / "app.py").write_text("def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "test_app.py").write_text(
        "from app import add, sub\ndef test_ops():\n    assert add(1, 2) == 3 and sub(3, 1) == 2\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "add sub with tests"], cwd=repo, check=True, capture_output=True)
    return repo


def test_git_collector_produces_portable_schema(tmp_path: Path) -> None:
    repo = _init_temp_git_repo(tmp_path)
    hist = tmp_path / "history.json"
    hist.write_text(json.dumps([
        {"tr_build_id": 1, "project": repo.name, "branch": "master",
         "commit": "abc", "started_at": "2026-01-01T10:00:00Z",
         "tr_status": "passed", "duration": 180.0, "decision": "RUN_FULL"},
    ]), encoding="utf-8")

    feats, touched, streak = collect_git_and_history_features(repo, history_path=hist)
    assert list(feats.columns) == PORTABLE
    assert len(feats) == 1
    assert "app.py" in touched
    assert streak == 0
    assert float(feats["git_diff_src_churn"].iloc[0]) > 0
    assert float(feats["prev_failed"].iloc[0]) == 0.0


def test_predict_repo_healthy_fast_path_and_safety_override(tmp_path: Path, monkeypatch) -> None:
    cfg = load_config()
    assert (cfg.models_dir / "failure_portable.joblib").exists()
    repo = _init_temp_git_repo(tmp_path)
    parent_sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD~1"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    # Build a clean 20-build passing history so low-risk commits trigger FAST_PATH_SKIP_HEAVY
    hist = tmp_path / "history.json"
    records = [
        {"tr_build_id": i, "project": repo.name, "branch": "master",
         "commit": parent_sha if i == 20 else f"sha_{i}",
         "started_at": f"2026-01-{i:02d}T10:00:00Z",
         "tr_status": "passed", "duration": 300.0, "decision": "RUN_FULL"}
        for i in range(1, 21)
    ]
    hist.write_text(json.dumps(records), encoding="utf-8")

    gh_out = tmp_path / "gh_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    out_json = tmp_path / "risk.json"
    res = predict_for_repo(repo, cfg.models_dir, cfg.reports_dir, history_path=hist, output_json=out_json)
    assert out_json.exists()
    assert res["decision"] == "FAST_PATH_SKIP_HEAVY"
    assert res["failure_probability"] < res["risk_threshold"]
    assert "skip_heavy=true" in gh_out.read_text(encoding="utf-8")

    # Touching a critical security/auth path must force RUN_FULL despite clean history
    (repo / "auth_service.py").write_text("TOKEN_TTL = 300\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "touch auth"], cwd=repo, check=True, capture_output=True)
    res_crit = predict_for_repo(repo, cfg.models_dir, cfg.reports_dir, history_path=hist)
    assert res_crit["safety_override"] is True
    assert res_crit["decision"] == "RUN_FULL"


def test_fastapi_endpoints() -> None:
    app = create_app()
    routes = {r.path: r for r in app.routes if isinstance(r, APIRoute)}
    assert {"/health", "/model-info", "/predict"}.issubset(routes.keys())

    health = _call_pure_async(routes["/health"].endpoint())
    assert health["models_loaded"] is True

    info = _call_pure_async(routes["/model-info"].endpoint())
    assert info["portable_feature_count"] == len(PORTABLE)

    req = BuildRiskRequest(
        git_diff_src_churn=12, git_diff_test_churn=8,
        gh_diff_files_modified=2, gh_diff_src_files=1,
        prev_failed=0.0, proj_fail_rate_5=0.0, proj_fail_rate_20=0.0,
        dur_med5_log=5.5, dur_med20_log=5.5, gh_lang="python",
    )
    body = _call_pure_async(routes["/predict"].endpoint(req))
    assert 0.0 <= body["failure_probability"] <= 1.0
    assert body["predicted_full_duration_sec"] >= 1.0
