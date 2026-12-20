"""Unit and integration tests for Plotly charts and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent.charts import build_chart, build_chart_json
from agent.db_client import DEFAULT_DUCKDB_PATH
from agent.graph import AnalystResponse
from api.main import app, get_agent

HAS_DUCKDB = Path(DEFAULT_DUCKDB_PATH).exists()


class _StubAnalystAgent:
    """Deterministic stub avoiding external LLM calls during automated API tests."""

    def ask(self, question: str) -> AnalystResponse:
        if "profit" in question.lower() or "margin" in question.lower():
            return AnalystResponse(
                question=question,
                status="refused",
                language="en",
                answer="No cost or profit margin data exists in this warehouse.",
            )
        return AnalystResponse(
            question=question,
            status="answered",
            language="en",
            answer="Champions lead buyer revenue at 68.15%.",
            sql="SELECT segment, total_revenue FROM v_rfm_segments ORDER BY total_revenue DESC LIMIT 200",
            sql_rationale="Query v_rfm_segments ordered by total_revenue.",
            columns=["segment", "total_revenue"],
            rows=[
                {"segment": "Champions", "total_revenue": 11669976.70},
                {"segment": "Loyal", "total_revenue": 2548420.71},
            ],
            row_count=2,
            limit_applied=True,
            retries=0,
            latency_ms=12.5,
        )


def test_build_chart_returns_line_for_monthly_series() -> None:
    rows = [
        {"order_month": "2011-09", "gross_sales_revenue": 950000.0},
        {"order_month": "2011-10", "gross_sales_revenue": 1030000.0},
        {"order_month": "2011-11", "gross_sales_revenue": 1150000.0},
    ]
    fig = build_chart(rows)
    assert fig is not None
    assert fig.data[0].type == "scatter"


def test_build_chart_returns_bar_for_categories() -> None:
    rows = [
        {"segment": "Champions", "total_revenue": 11669976.70},
        {"segment": "Loyal", "total_revenue": 2548420.71},
        {"segment": "At risk", "total_revenue": 1537468.01},
    ]
    spec = build_chart_json(rows)
    assert spec is not None
    assert spec["data"][0]["type"] == "bar"


def test_build_chart_returns_none_for_scalar_result() -> None:
    assert build_chart([{"at_risk_buyers": 713}]) is None
    assert build_chart([]) is None


def test_health_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in ("ok", "degraded")
    assert body["db_backend"] in ("duckdb", "postgres")
    assert isinstance(body["warehouse_ready"], bool)


def test_ask_endpoint_answered_with_chart() -> None:
    app.dependency_overrides[get_agent] = _StubAnalystAgent
    try:
        client = TestClient(app)
        resp = client.post("/ask", json={"question": "Revenue by RFM segment?", "include_chart": True})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "answered"
        assert body["row_count"] == 2
        assert body["chart_json"] is not None
        assert body["chart_json"]["data"][0]["type"] == "bar"
    finally:
        app.dependency_overrides.clear()


def test_ask_endpoint_respects_include_chart_false() -> None:
    app.dependency_overrides[get_agent] = _StubAnalystAgent
    try:
        client = TestClient(app)
        resp = client.post("/ask", json={"question": "Revenue by RFM segment?", "include_chart": False})
        assert resp.status_code == 200
        assert resp.json()["chart_json"] is None
    finally:
        app.dependency_overrides.clear()


def test_ask_endpoint_refused_unanswerable() -> None:
    app.dependency_overrides[get_agent] = _StubAnalystAgent
    try:
        client = TestClient(app)
        resp = client.post("/ask", json={"question": "What is our profit margin?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "refused"
        assert body["sql"] is None
        assert body["chart_json"] is None
    finally:
        app.dependency_overrides.clear()


def test_ask_endpoint_rejects_blank_question() -> None:
    app.dependency_overrides[get_agent] = _StubAnalystAgent
    try:
        client = TestClient(app)
        resp = client.post("/ask", json={"question": "   "})
        assert resp.status_code == 422
    finally:
        app.dependency_overrides.clear()


@pytest.mark.skipif(not HAS_DUCKDB, reason="Local DuckDB mirror not built")
def test_weekly_digest_endpoint_reconciles_benchmarks() -> None:
    client = TestClient(app)
    resp = client.get("/digest/weekly")
    assert resp.status_code == 200
    body = resp.json()
    assert body["latest_complete_month"] == "2011-11"
    assert body["prior_month"] == "2011-10"
    assert body["at_risk_buyers"] == 713
    assert body["champions_revenue_share_pct"] == pytest.approx(68.15, abs=0.05)
    assert body["cohort_90d_return_rate_pct"] == pytest.approx(40.72, abs=0.05)
    assert body["same_day_reversal_share_pct"] == pytest.approx(47.34, abs=0.05)
    assert "Weekly Retail KPI Digest" in body["markdown_summary"]
