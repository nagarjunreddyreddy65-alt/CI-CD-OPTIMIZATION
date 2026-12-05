"""Integration tests for DecisionEngine, 21 Safety Rules, Certified 925k ML & Dashboard."""
from __future__ import annotations

from starlette.requests import Request

from app.api.routes.dashboard import (
    get_ai_insights_page,
    get_health_page,
    get_overview_page,
    get_simulator_page,
)
from app.api.routes.simulator import SimFileEntry, SimulationRequest, get_pareto_and_catalog, run_interactive_simulation
from app.core.config import BASE_DIR
from app.database.session import SessionLocal, init_db
from app.ml.model_manager import ModelManager
from app.optimization.decision_engine import DecisionEngine


def test_certified_925k_model_registry_and_decision_engine() -> None:
    mm = ModelManager()
    assert mm.load_models() is True
    can_pred, msg = mm.can_predict(genuine_historical_runs_count=20)
    assert can_pred is True, msg
    ver_ok, vmsg = mm.is_version_compatible()
    assert ver_ok is True, vmsg

    engine = DecisionEngine(root_dir=str(BASE_DIR), model_manager=mm)

    # 1. Non-sensitive leaf utility change -> OPTIMIZED subset (9 / 24 tests)
    plan_opt = engine.generate_plan(
        changed_file_entries=[
            {"file_path": "sample_app/utils/math_ops.py", "change_type": "MODIFIED", "lines_added": 10, "lines_deleted": 2},
            {"file_path": "tests_sample_app/test_math_ops.py", "change_type": "MODIFIED", "lines_added": 3, "lines_deleted": 1},
        ],
        historical_runs_count=20,
        historical_failure_rate=0.05,
        previous_execution_duration=25.0,
        risk_threshold=0.3655,
    )
    assert plan_opt.decision.value == "OPTIMIZED"
    assert plan_opt.is_optimized is True
    assert 0 < plan_opt.selected_tests_count < plan_opt.total_tests_count
    assert plan_opt.tests_reduction_pct > 50.0

    # 2. Sensitive auth change -> Deterministic Safety Rule 2 forces FULL_SUITE
    plan_sec = engine.generate_plan(
        changed_file_entries=[
            {"file_path": "sample_app/auth/security_service.py", "change_type": "MODIFIED", "lines_added": 12, "lines_deleted": 4},
        ],
        historical_runs_count=20,
        historical_failure_rate=0.05,
        previous_execution_duration=25.0,
        risk_threshold=0.3655,
    )
    assert plan_sec.decision.value == "FULL_SUITE"
    assert plan_sec.fallback_triggered is True
    assert "RULE_2_AUTH" in plan_sec.triggered_safety_rules


def test_dashboard_views_and_simulator_routes() -> None:
    init_db()
    pareto = get_pareto_and_catalog()
    assert len(pareto["pareto_curve"]) >= 40

    scope = {"type": "http", "method": "GET", "path": "/dashboard", "headers": [], "query_string": b""}
    req = Request(scope)
    with SessionLocal() as db:
        for view_fn in (get_overview_page, get_simulator_page, get_ai_insights_page, get_health_page):
            resp = view_fn(req, db)
            assert resp.status_code == 200
            assert len(resp.body) > 1500

        sim_res = run_interactive_simulation(
            SimulationRequest(
                changed_files=[SimFileEntry(file_path="sample_app/utils/string_ops.py", lines_added=6, lines_deleted=1)],
                execute_pytest=False,
            ),
            db,
        )
        assert sim_res["decision"] in {"OPTIMIZED", "FULL_SUITE"}
        assert sim_res["total_tests_count"] >= 24
        assert 0 < sim_res["selected_tests_count"] <= sim_res["total_tests_count"]
