"""Streamlit interface for the AI Business Analyst Agent.

Supports two execution modes seamlessly:
  1. API mode: calls FastAPI (/ask, /digest/weekly) when API_BASE_URL is reachable.
  2. Direct mode: invokes AnalystAgent directly over the read-only DuckDB mirror
     (used for zero-cost Streamlit Community Cloud deployment).

Run locally:
    streamlit run app/Home.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.charts import build_chart
from agent.config import get_settings
from agent.db_client import WarehouseClient
from agent.graph import AnalystAgent

logger = logging.getLogger(__name__)
RESULTS_MD_PATH = ROOT / "evals" / "results.md"

EXAMPLE_QUESTIONS: list[tuple[str, str]] = [
    ("EN — RFM Revenue Share", "Which RFM segment generates the highest share of buyer revenue?"),
    ("EN — Monthly Trend (2011)", "Show monthly gross sales revenue for 2011."),
    ("EN — 90-Day Return Rate", "What is the overall 90-day cohort return rate across eligible cohorts?"),
    ("BN — Top 5 Countries", "কোন ৫টি দেশের মোট গ্রস রেভিনিউ সবচেয়ে বেশি?"),
    ("Banglish — Peak Cancellations", "kon mashe cancellation rate sobcheye beshi chilo (partial month December 2011 bad diye)?"),
    ("Out-of-Scope Test (Profit)", "What was our net profit margin in 2011?"),
]


def _hydrate_secrets_to_env() -> None:
    """Copy Streamlit Cloud secrets into os.environ when present."""
    try:
        for key in ("LLM_PROVIDER", "GEMINI_API_KEY", "GEMINI_MODEL", "GITHUB_TOKEN", "GITHUB_MODEL", "DB_BACKEND", "DUCKDB_PATH", "API_BASE_URL"):
            if key in st.secrets and not os.getenv(key):
                os.environ[key] = str(st.secrets[key])
    except (FileNotFoundError, KeyError, RuntimeError, AttributeError) as exc:
        logger.debug("Streamlit secrets not loaded: %s", exc)


@st.cache_resource(show_spinner=False)
def _check_api_available(api_base_url: str) -> bool:
    try:
        resp = httpx.get(f"{api_base_url.rstrip('/')}/health", timeout=2.0)
        return resp.status_code == 200 and bool(resp.json().get("warehouse_ready"))
    except httpx.HTTPError:
        return False


@st.cache_resource(show_spinner=False)
def _get_direct_db_client() -> WarehouseClient:
    cfg = get_settings()
    return WarehouseClient(
        backend=cfg.db_backend,
        duckdb_path=cfg.duckdb_path,
        timeout_ms=cfg.query_timeout_ms,
        max_rows=cfg.max_rows,
    )


@st.cache_resource(show_spinner=False)
def _get_direct_agent() -> AnalystAgent:
    return AnalystAgent(db_client=_get_direct_db_client())


def _ask_question(question: str, api_base_url: str, use_api: bool) -> dict[str, Any]:
    """Run question via FastAPI if available, otherwise fall back to local AnalystAgent."""
    if use_api:
        resp = httpx.post(
            f"{api_base_url.rstrip('/')}/ask",
            json={"question": question, "include_chart": True},
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json()

    agent = _get_direct_agent()
    result = agent.ask(question)
    payload = result.model_dump()
    if result.status == "answered" and result.rows:
        fig = build_chart(result.rows)
        payload["chart_json"] = json.loads(fig.to_json()) if fig is not None else None
    else:
        payload["chart_json"] = None
    return payload


def _fetch_weekly_digest(api_base_url: str, use_api: bool) -> dict[str, Any] | None:
    """Fetch deterministic weekly KPI digest from FastAPI or direct DuckDB views."""
    if use_api:
        try:
            resp = httpx.get(f"{api_base_url.rstrip('/')}/digest/weekly", timeout=10.0)
            if resp.status_code == 200:
                return resp.json()
        except httpx.HTTPError:
            pass

    from api.main import weekly_digest  # local import avoids circular startup cost

    try:
        digest = weekly_digest(db_client=_get_direct_db_client())
        return digest.model_dump()
    except Exception:  # noqa: BLE001
        return None


def _render_turn(msg: dict[str, Any]) -> None:
    """Render one assistant response (answer, caveats, Plotly chart, SQL expander, data table)."""
    status = msg.get("status", "answered")
    if status == "refused":
        st.info(msg.get("answer", "Request refused because the data is out of scope or blocked."))
        st.caption("Refused by scope/safety router — zero SQL executed.")
        return
    if status == "error":
        st.error(msg.get("answer", "Query execution failed."))
        if msg.get("sql"):
            with st.expander("Last Attempted SQL"):
                st.code(msg["sql"], language="sql")
        return

    st.markdown(msg.get("answer", ""))

    caveats = msg.get("caveats") or []
    if caveats:
        st.caption("Data notes: " + " | ".join(caveats))

    chart_json = msg.get("chart_json")
    if chart_json:
        fig = pio.from_json(json.dumps(chart_json))
        st.plotly_chart(fig, use_container_width=True)

    if msg.get("sql"):
        meta = (
            f"{msg.get('row_count', 0)} rows · "
            f"{msg.get('retries', 0)} retries · "
            f"{msg.get('latency_ms', 0):.0f} ms"
        )
        with st.expander(f"Generated SQL ({meta})"):
            if msg.get("sql_rationale"):
                st.caption(msg["sql_rationale"])
            st.code(msg["sql"], language="sql")

    rows = msg.get("rows") or []
    if rows:
        with st.expander(f"Query Result Preview ({len(rows)} rows)"):
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)
            st.download_button(
                label="Download CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="analyst_query_result.csv",
                mime="text/csv",
                key=f"dl_{msg.get('turn_id', id(msg))}",
            )


def _render_ablation_chart() -> go.Figure:
    """Build grouped comparison chart for the 50-question 3-way ablation benchmark."""
    systems = [
        "Baseline A\n(Raw DDL)",
        "Baseline B\n(Semantic Layer)",
        "Full Agent\n(Semantic + Guardrails + Retry)",
    ]
    fig = go.Figure(
        data=[
            go.Bar(name="SQL Exec Success (%)", x=systems, y=[95.0, 97.5, 100.0]),
            go.Bar(name="Exact Result Match (%)", x=systems, y=[95.0, 97.5, 97.5]),
            go.Bar(name="Refusal Accuracy (%)", x=systems, y=[40.0, 100.0, 100.0]),
        ]
    )
    fig.update_layout(
        barmode="group",
        yaxis_title="Score (%)",
        yaxis_range=[0, 108],
        template="plotly_white",
        legend={"orientation": "h", "y": 1.12},
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="AI Business Analyst Agent",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _hydrate_secrets_to_env()
    settings = get_settings()
    api_url = os.getenv("API_BASE_URL", settings.api_base_url)
    use_api = _check_api_available(api_url)

    with st.sidebar:
        st.title("AI Business Analyst")
        st.caption(
            "Read-only SQL analyst over the cleaned UCI Online Retail II warehouse "
            "(1,015,088 sales lines, Dec 2009 - Dec 2011, GBP)."
        )

        mode_label = f"FastAPI ({api_url})" if use_api else f"Direct ({settings.db_backend})"
        st.markdown(f"**Mode:** `{mode_label}`  \n**LLM:** `{settings.llm_provider}`")

        st.divider()
        st.subheader("Data Scope & Limits")
        st.warning(
            "This warehouse covers **gross sales revenue (GBP)**, orders, cancellations, "
            "90-day cohort retention, and RFM segments.\n\n"
            "**Not in the data:** product cost, profit margin, customer PII (names/emails/phones), "
            "complaints, delivery times, or marketing spend. Out-of-scope requests are refused.\n\n"
            "**Caveats:** Dec 2011 has only 9 days (partial); Dec 2009 buyers are left-censored; "
            "13.1% of sales revenue has no `buyer_id`."
        )

        st.divider()
        st.subheader("Try an Example")
        for label, prompt in EXAMPLE_QUESTIONS:
            if st.button(label, use_container_width=True):
                st.session_state["pending_question"] = prompt

        if st.button("Clear Chat", type="secondary", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    st.header("AI Business Analyst Agent")
    st.caption(
        "Ask business questions in English, Bangla (বাংলা), or Banglish. "
        "Every SQL query is validated read-only with sqlglot and capped at 200 rows."
    )

    tab_chat, tab_eval, tab_digest = st.tabs(
        ["Analyst Chat", "Evaluation Benchmark (50 Qs)", "Weekly Executive Digest"]
    )

    with tab_chat:
        if "messages" not in st.session_state:
            st.session_state["messages"] = []

        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                if msg["role"] == "user":
                    st.markdown(msg["content"])
                else:
                    _render_turn(msg)

        user_prompt = st.chat_input(
            "Ask a question in English or বাংলা (e.g., 'Top 5 countries by revenue?' or 'কোন সেগমেন্টে রেভিনিউ বেশি?')"
        )
        if not user_prompt and st.session_state.get("pending_question"):
            user_prompt = st.session_state.pop("pending_question")

        if user_prompt:
            st.session_state["messages"].append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Validating scope, generating SQL, and querying warehouse..."):
                    try:
                        payload = _ask_question(user_prompt, api_url, use_api)
                    except Exception as exc:  # noqa: BLE001
                        payload = {
                            "status": "error",
                            "answer": f"Request failed: {exc}",
                        }
                payload["role"] = "assistant"
                payload["turn_id"] = len(st.session_state["messages"])
                _render_turn(payload)
                st.session_state["messages"].append(payload)

    with tab_eval:
        st.subheader("3-Way Ablation Study on 50 Golden Questions")
        st.plotly_chart(_render_ablation_chart(), use_container_width=True)
        if RESULTS_MD_PATH.exists():
            st.markdown(RESULTS_MD_PATH.read_text(encoding="utf-8"))
        else:
            st.info("Evaluation results file (`evals/results.md`) not found.")

    with tab_digest:
        st.subheader("Deterministic Weekly KPI Digest (`/digest/weekly`)")
        st.caption(
            "This payload powers the scheduled n8n weekly workflow (Google Sheets tracker + Email/Telegram digest)."
        )
        digest = _fetch_weekly_digest(api_url, use_api)
        if not digest:
            st.error("Warehouse unavailable for weekly digest preview.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                f"Latest Complete Month ({digest['latest_complete_month']})",
                f"GBP {digest['latest_month_revenue_gbp']:,.0f}",
                f"{digest['mom_revenue_change_pct']:+.2f}% MoM",
            )
            c2.metric("90-Day Return Rate", f"{digest['cohort_90d_return_rate_pct']:.2f}%")
            c3.metric("Champions Revenue Share", f"{digest['champions_revenue_share_pct']:.2f}%")
            c4.metric("At-Risk Buyers", f"{digest['at_risk_buyers']:,}")

            st.markdown(digest["markdown_summary"])
            with st.expander("Raw JSON Payload (for n8n)"):
                st.json(digest)


if __name__ == "__main__":
    main()
