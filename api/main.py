"""FastAPI service exposing /health, /ask, and /digest/weekly."""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent.charts import build_chart_json
from agent.config import Settings, get_settings
from agent.db_client import WarehouseClient
from agent.graph import AnalystAgent, AnalystResponse

app = FastAPI(
    title="AI Business Analyst Agent API",
    version="0.1.0",
    description="Read-only SQL analyst agent and weekly KPI digest service for Online Retail II.",
)


class HealthResponse(BaseModel):
    status: str
    db_backend: str
    llm_provider: str
    warehouse_ready: bool


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    include_chart: bool = True


class AskResponse(AnalystResponse):
    chart_json: dict[str, Any] | None = None


class WeeklyDigestResponse(BaseModel):
    generated_at: str
    latest_complete_month: str
    prior_month: str
    latest_month_revenue_gbp: float
    mom_revenue_change_pct: float
    latest_month_orders: int
    total_gross_revenue_gbp: float
    cohort_90d_return_rate_pct: float
    champions_revenue_share_pct: float
    at_risk_buyers: int
    same_day_reversal_share_pct: float
    caveats: list[str]
    markdown_summary: str


@lru_cache(maxsize=1)
def _cached_db_client() -> WarehouseClient:
    cfg = get_settings()
    return WarehouseClient(
        backend=cfg.db_backend,
        duckdb_path=cfg.duckdb_path,
        timeout_ms=cfg.query_timeout_ms,
        max_rows=cfg.max_rows,
    )


@lru_cache(maxsize=1)
def _cached_agent() -> AnalystAgent:
    return AnalystAgent(db_client=_cached_db_client())


def get_db_client() -> WarehouseClient:
    return _cached_db_client()


def get_agent() -> AnalystAgent:
    return _cached_agent()


@app.get("/health", response_model=HealthResponse)
def health(
    db_client: Annotated[WarehouseClient, Depends(get_db_client)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    """Return service and warehouse readiness status."""
    ready = db_client.health_check()
    return HealthResponse(
        status="ok" if ready else "degraded",
        db_backend=settings.db_backend,
        llm_provider=settings.llm_provider,
        warehouse_ready=ready,
    )


@app.post("/ask", response_model=AskResponse)
def ask(
    payload: AskRequest,
    agent: Annotated[AnalystAgent, Depends(get_agent)],
) -> AskResponse:
    """Run a natural-language business question (English or Bangla/Banglish) against the warehouse."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")

    result = agent.ask(question)
    chart_json = (
        build_chart_json(result.rows)
        if payload.include_chart and result.status == "answered" and result.rows
        else None
    )
    return AskResponse(**result.model_dump(), chart_json=chart_json)


@app.get("/digest/weekly", response_model=WeeklyDigestResponse)
def weekly_digest(
    db_client: Annotated[WarehouseClient, Depends(get_db_client)],
) -> WeeklyDigestResponse:
    """Compute a deterministic executive KPI digest for n8n weekly automation."""
    monthly_res = db_client.execute(
        """
        SELECT order_month, gross_sales_revenue, sale_orders
        FROM v_monthly_revenue
        WHERE NOT is_partial_month
        ORDER BY order_month DESC
        LIMIT 2
        """
    )
    totals_res = db_client.execute(
        "SELECT ROUND(CAST(SUM(gross_sales_revenue) AS NUMERIC), 2) AS total_rev FROM v_monthly_revenue"
    )
    cohort_res = db_client.execute(
        """
        SELECT ROUND(
            CAST(100.0 * SUM(returned_90d_buyers) / SUM(cohort_buyers) AS NUMERIC),
            2
        ) AS rate_pct
        FROM v_cohort_90d_retention
        WHERE eligible_90d_cohort
        """
    )
    rfm_res = db_client.execute(
        "SELECT segment, buyers, revenue_share_pct FROM v_rfm_segments"
    )
    cancel_res = db_client.execute(
        """
        SELECT ROUND(
            CAST(100.0 * SUM(same_day_reversal_value) / SUM(cancelled_value) AS NUMERIC),
            2
        ) AS rev_pct
        FROM v_cancellations_monthly
        """
    )

    for res in (monthly_res, totals_res, cohort_res, rfm_res, cancel_res):
        if not res.ok or not res.rows:
            raise HTTPException(
                status_code=503,
                detail=f"Warehouse digest query failed: {res.error_message or 'no rows returned'}",
            )

    if len(monthly_res.rows) < 2:
        raise HTTPException(status_code=503, detail="Insufficient complete months for MoM digest.")

    latest, prior = monthly_res.rows[0], monthly_res.rows[1]
    latest_rev = float(latest["gross_sales_revenue"])
    prior_rev = float(prior["gross_sales_revenue"])
    mom_pct = round(100.0 * (latest_rev - prior_rev) / prior_rev, 2) if prior_rev else 0.0

    rfm_map = {str(r["segment"]): r for r in rfm_res.rows}
    champions_share = float(rfm_map.get("Champions", {}).get("revenue_share_pct", 0.0))
    at_risk_buyers = int(rfm_map.get("At risk", {}).get("buyers", 0))

    total_rev = float(totals_res.rows[0]["total_rev"])
    cohort_rate = float(cohort_res.rows[0]["rate_pct"])
    reversal_pct = float(cancel_res.rows[0]["rev_pct"])

    caveats = [
        "December 2011 has only 9 days and is excluded from complete-month MoM comparisons.",
        "Figures are gross sales revenue in GBP (no cost/profit data in warehouse).",
        "13.1% of gross sales revenue has no buyer_id.",
    ]

    summary = (
        f"**Weekly Retail KPI Digest ({latest['order_month']} vs {prior['order_month']})**\n"
        f"- Latest Complete Month Revenue: GBP {latest_rev:,.2f} ({mom_pct:+.2f}% MoM)\n"
        f"- Latest Complete Month Orders: {int(latest['sale_orders']):,}\n"
        f"- Cumulative Gross Sales Revenue: GBP {total_rev:,.2f}\n"
        f"- 90-Day Cohort Return Rate (2010-01 to 2011-08): {cohort_rate:.2f}%\n"
        f"- Champions Revenue Share: {champions_share:.2f}%\n"
        f"- At-Risk Buyers to Win Back: {at_risk_buyers:,}\n"
        f"- Same-Day Reversal Share of Cancellations: {reversal_pct:.2f}%"
    )

    return WeeklyDigestResponse(
        generated_at=dt.datetime.now(dt.UTC).isoformat(),
        latest_complete_month=str(latest["order_month"]),
        prior_month=str(prior["order_month"]),
        latest_month_revenue_gbp=latest_rev,
        mom_revenue_change_pct=mom_pct,
        latest_month_orders=int(latest["sale_orders"]),
        total_gross_revenue_gbp=total_rev,
        cohort_90d_return_rate_pct=cohort_rate,
        champions_revenue_share_pct=champions_share,
        at_risk_buyers=at_risk_buyers,
        same_day_reversal_share_pct=reversal_pct,
        caveats=caveats,
        markdown_summary=summary,
    )
