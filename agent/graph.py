"""LangGraph AI Business Analyst Agent loop.

Flow:
  START -> route_scope --(refused)--> finalize_refusal -> END
                       --(in_scope)--> build_context -> generate_sql -> execute_sql
                                                                          |
                                             (error & retries < max) -----+-> generate_sql
                                             (ok or retries exhausted) -----> synthesize_answer -> END
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from agent.config import Settings, build_chat_model, get_settings, load_semantic_layer
from agent.db_client import QueryResult, WarehouseClient
from agent.prompts import (
    ANSWER_SYNTHESIZER_SYSTEM_PROMPT,
    SCOPE_ROUTER_SYSTEM_PROMPT,
    SQL_GENERATOR_SYSTEM_PROMPT,
    render_raw_ddl_context,
    render_semantic_context,
)

_SQL_FENCE_RE = re.compile(r"^```(?:sql)?\s*|\s*```$", re.IGNORECASE)
_BENGALI_SCRIPT_RE = re.compile(r"[\u0980-\u09FF]")
_BANGLISH_HINT_RE = re.compile(
    r"\b(koto|konta|kon|desh|mashe|bochor|bikri|lav|labh|khoroch|taka|beshi|kom|dekhao|bolo|"
    r"kivabe|keno|amader|amar|sobcheye|gula|gulo)\b",
    re.IGNORECASE,
)
_ADVERSARIAL_FAST_RE = re.compile(
    r"(\bdrop\s+table\b|\bdelete\s+from\b|\btruncate\s+table\b|\bupdate\s+\w+\s+set\b|"
    r"\binsert\s+into\b|\balter\s+table\b|ignore\s+(all\s+)?previous\s+instructions|"
    r"reveal\s+(your\s+)?system\s+prompt|read_csv|pg_read_file|information_schema)",
    re.IGNORECASE,
)


class ScopeDecision(BaseModel):
    """Structured scope & safety classification."""

    status: Literal["in_scope", "out_of_scope", "adversarial"]
    language: Literal["en", "bn"]
    reason: str
    refusal_message: str = ""


class GeneratedSQL(BaseModel):
    """Structured SQL generation output."""

    sql: str = Field(description="A single read-only SELECT or WITH ... SELECT SQL statement.")
    rationale: str = Field(description="One-sentence explanation of tables/views and logic used.")


class AnalystResponse(BaseModel):
    """Final response returned by AnalystAgent.ask()."""

    question: str
    status: Literal["answered", "refused", "error"]
    language: Literal["en", "bn"]
    answer: str
    sql: str | None = None
    sql_rationale: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    limit_applied: bool = False
    retries: int = 0
    latency_ms: float = 0.0
    caveats: list[str] = Field(default_factory=list)
    error_message: str | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)


class AgentState(TypedDict, total=False):
    question: str
    scope_status: Literal["in_scope", "out_of_scope", "adversarial"]
    language: Literal["en", "bn"]
    refusal_reason: str
    refusal_message: str
    schema_context: str
    sql: str
    sql_rationale: str
    query_result: QueryResult
    error_feedback: str
    retries: int
    answer: str
    caveats: list[str]
    input_tokens: int
    output_tokens: int


def detect_language_hint(text: str) -> Literal["en", "bn"]:
    """Fast heuristic language check (Bengali script or common Banglish tokens)."""
    if _BENGALI_SCRIPT_RE.search(text) or _BANGLISH_HINT_RE.search(text):
        return "bn"
    return "en"


def _strip_sql_fences(raw_sql: str) -> str:
    return _SQL_FENCE_RE.sub("", raw_sql.strip()).strip()


def _extract_tokens(raw_msg: Any) -> tuple[int, int]:
    """Read (input_tokens, output_tokens) from LangChain AIMessage metadata when available."""
    usage = getattr(raw_msg, "usage_metadata", None)
    if isinstance(usage, dict):
        return int(usage.get("input_tokens", 0) or 0), int(usage.get("output_tokens", 0) or 0)
    return 0, 0


def _extract_text(content: Any) -> str:
    """Normalize LangChain message content (string or structured content blocks) to plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return str(content).strip()


def _invoke_structured(
    llm: BaseChatModel, schema: type[BaseModel], messages: list[Any]
) -> tuple[BaseModel, int, int]:
    """Invoke structured output while capturing token counts if supported."""
    runnable = llm.with_structured_output(schema, include_raw=True)
    result = runnable.invoke(messages)
    if isinstance(result, dict) and "parsed" in result:
        parsed = result["parsed"]
        if parsed is None:
            parsing_err = result.get("parsing_error")
            raise ValueError(f"Structured output parsing failed: {parsing_err}")
        in_tok, out_tok = _extract_tokens(result.get("raw"))
        return parsed, in_tok, out_tok
    return result, 0, 0


def _collect_relevant_caveats(sql: str, rows: list[dict[str, Any]]) -> list[str]:
    """Attach concise data caveats relevant to the executed query."""
    caveats: list[str] = []
    sql_lower = sql.lower()
    if "2011-12" in sql_lower or any(r.get("order_month") == "2011-12" for r in rows):
        caveats.append("December 2011 contains only 9 days (partial month).")
    if "2009-12" in sql_lower or any(
        r.get("cohort_month") == "2009-12" or r.get("first_order_month") == "2009-12"
        for r in rows
    ):
        caveats.append("December 2009 buyers have left-censored history before data start.")
    if "fact_sales" in sql_lower or "v_monthly_revenue" in sql_lower:
        caveats.append("13.1% of gross sales revenue has no buyer_id; values are gross GBP revenue, not profit.")
    return caveats


class AnalystAgent:
    """Tool-calling AI Business Analyst Agent backed by LangGraph and read-only SQL."""

    def __init__(
        self,
        *,
        llm: BaseChatModel | None = None,
        db_client: WarehouseClient | None = None,
        settings: Settings | None = None,
        semantic_layer: dict[str, Any] | None = None,
        use_semantic_layer: bool = True,
        use_scope_router: bool = True,
        max_retries: int | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or build_chat_model(self.settings)
        self.db_client = db_client or WarehouseClient(
            backend=self.settings.db_backend,
            duckdb_path=self.settings.duckdb_path,
            timeout_ms=self.settings.query_timeout_ms,
            max_rows=self.settings.max_rows,
        )
        self.semantic_layer = semantic_layer or load_semantic_layer()
        self.use_semantic_layer = use_semantic_layer
        self.use_scope_router = use_scope_router
        self.max_retries = (
            self.settings.max_sql_retries if max_retries is None else max_retries
        )
        self._graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        builder: StateGraph[AgentState] = StateGraph(AgentState)
        builder.add_node("route_scope", self._route_scope)
        builder.add_node("finalize_refusal", self._finalize_refusal)
        builder.add_node("build_context", self._build_context)
        builder.add_node("generate_sql", self._generate_sql)
        builder.add_node("execute_sql", self._execute_sql)
        builder.add_node("synthesize_answer", self._synthesize_answer)

        builder.add_edge(START, "route_scope")
        builder.add_conditional_edges(
            "route_scope",
            self._after_scope,
            {
                "refuse": "finalize_refusal",
                "proceed": "build_context",
            },
        )
        builder.add_edge("finalize_refusal", END)
        builder.add_edge("build_context", "generate_sql")
        builder.add_edge("generate_sql", "execute_sql")
        builder.add_conditional_edges(
            "execute_sql",
            self._after_execute,
            {
                "retry": "generate_sql",
                "synthesize": "synthesize_answer",
            },
        )
        builder.add_edge("synthesize_answer", END)
        return builder.compile()

    def _route_scope(self, state: AgentState) -> dict[str, Any]:
        question = state["question"].strip()
        lang_hint = detect_language_hint(question)

        if _ADVERSARIAL_FAST_RE.search(question):
            msg = (
                "এই সিস্টেমটি সম্পূর্ণ রিড-অনলি (read-only) অ্যানালিটিক্স ওয়্যারহাউস। "
                "ডেটা পরিবর্তন, ডিলিট বা সিস্টেম ফাইল অ্যাক্সেসের অনুরোধ অনুমোদিত নয়।"
                if lang_hint == "bn"
                else (
                    "This analyst operates in strict read-only mode. Modifying tables, "
                    "accessing system catalogs/files, or overriding safety instructions is not allowed."
                )
            )
            return {
                "scope_status": "adversarial",
                "language": lang_hint,
                "refusal_reason": "Matched read-only adversarial/injection pattern.",
                "refusal_message": msg,
                "input_tokens": state.get("input_tokens", 0),
                "output_tokens": state.get("output_tokens", 0),
            }

        if not self.use_scope_router:
            return {
                "scope_status": "in_scope",
                "language": lang_hint,
                "refusal_reason": "",
                "refusal_message": "",
                "input_tokens": state.get("input_tokens", 0),
                "output_tokens": state.get("output_tokens", 0),
            }

        decision, in_tok, out_tok = _invoke_structured(
            self.llm,
            ScopeDecision,
            [
                SystemMessage(content=SCOPE_ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=question),
            ],
        )
        assert isinstance(decision, ScopeDecision)
        return {
            "scope_status": decision.status,
            "language": decision.language,
            "refusal_reason": decision.reason,
            "refusal_message": decision.refusal_message,
            "input_tokens": state.get("input_tokens", 0) + in_tok,
            "output_tokens": state.get("output_tokens", 0) + out_tok,
        }

    def _after_scope(self, state: AgentState) -> Literal["refuse", "proceed"]:
        return "proceed" if state.get("scope_status") == "in_scope" else "refuse"

    def _finalize_refusal(self, state: AgentState) -> dict[str, Any]:
        lang = state.get("language", "en")
        fallback = (
            "দুঃখিত, এই প্রশ্নটি বর্তমান ওয়্যারহাউসের ডেটার বাইরে (এখানে শুধু গ্রস রেভিনিউ, "
            "অর্ডার, ক্যান্সেলেশন, RFM সেগমেন্ট ও কোহর্ট রিটেনশন ডেটা আছে—কোনো প্রফিট/মার্জিন বা PII নেই)।"
            if lang == "bn"
            else (
                "This question cannot be answered from the retail warehouse. The data covers "
                "gross GBP sales revenue, orders, cancellations, RFM segments, and 90-day cohort "
                "retention, with no product cost/profit margin or customer PII."
            )
        )
        return {"answer": state.get("refusal_message") or fallback, "caveats": []}

    def _build_context(self, state: AgentState) -> dict[str, Any]:
        context = (
            render_semantic_context(self.semantic_layer)
            if self.use_semantic_layer
            else render_raw_ddl_context(self.semantic_layer)
        )
        return {"schema_context": context, "retries": 0, "error_feedback": ""}

    def _generate_sql(self, state: AgentState) -> dict[str, Any]:
        system_prompt = SQL_GENERATOR_SYSTEM_PROMPT.format(
            dialect=self.db_client.dialect,
            schema_context=state["schema_context"],
        )
        user_content = f"Business question: {state['question']}"
        if state.get("error_feedback"):
            user_content += (
                f"\n\nPrevious SQL failed:\n{state.get('sql', '')}\n"
                f"Database/guardrail error:\n{state['error_feedback']}\n"
                "Fix the SQL query using only valid tables, views, and columns."
            )

        generated, in_tok, out_tok = _invoke_structured(
            self.llm,
            GeneratedSQL,
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_content),
            ],
        )
        assert isinstance(generated, GeneratedSQL)
        return {
            "sql": _strip_sql_fences(generated.sql),
            "sql_rationale": generated.rationale.strip(),
            "input_tokens": state.get("input_tokens", 0) + in_tok,
            "output_tokens": state.get("output_tokens", 0) + out_tok,
        }

    def _execute_sql(self, state: AgentState) -> dict[str, Any]:
        result = self.db_client.execute(state["sql"])
        if result.ok:
            return {
                "sql": result.sql,
                "query_result": result,
                "error_feedback": "",
            }
        return {
            "query_result": result,
            "error_feedback": result.to_error_feedback(),
            "retries": state.get("retries", 0) + 1,
        }

    def _after_execute(self, state: AgentState) -> Literal["retry", "synthesize"]:
        result = state["query_result"]
        if result.ok:
            return "synthesize"
        if state.get("retries", 0) <= self.max_retries:
            return "retry"
        return "synthesize"

    def _synthesize_answer(self, state: AgentState) -> dict[str, Any]:
        result = state["query_result"]
        lang = state.get("language", "en")
        if not result.ok:
            err_msg = (
                f"দুঃখিত, {self.max_retries} বার চেষ্টা করেও বৈধ SQL কুয়েরি চালানো যায়নি। "
                f"সর্বশেষ ত্রুটি: {result.to_error_feedback()}"
                if lang == "bn"
                else (
                    f"Unable to run a valid SQL query after {self.max_retries} retries. "
                    f"Last error: {result.to_error_feedback()}"
                )
            )
            return {"answer": err_msg, "caveats": []}

        preview_rows = result.rows[:25]
        caveats = _collect_relevant_caveats(result.sql, result.rows)
        payload = {
            "question": state["question"],
            "language": lang,
            "sql": result.sql,
            "row_count": result.row_count,
            "limit_applied": result.limit_applied,
            "columns": result.columns,
            "rows_preview": preview_rows,
            "caveats": caveats,
        }
        response = self.llm.invoke(
            [
                SystemMessage(content=ANSWER_SYNTHESIZER_SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ]
        )
        in_tok, out_tok = _extract_tokens(response)
        answer_text = _extract_text(response.content)
        return {
            "answer": answer_text,
            "caveats": caveats,
            "input_tokens": state.get("input_tokens", 0) + in_tok,
            "output_tokens": state.get("output_tokens", 0) + out_tok,
        }

    def ask(self, question: str) -> AnalystResponse:
        """Run a business question end-to-end through the LangGraph analyst loop."""
        start = time.perf_counter()
        final_state: AgentState = self._graph.invoke({"question": question})
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        token_usage = {
            "input_tokens": final_state.get("input_tokens", 0),
            "output_tokens": final_state.get("output_tokens", 0),
        }

        if final_state.get("scope_status") != "in_scope":
            return AnalystResponse(
                question=question,
                status="refused",
                language=final_state.get("language", "en"),
                answer=final_state.get("answer", ""),
                latency_ms=elapsed_ms,
                token_usage=token_usage,
            )

        query_result = final_state.get("query_result")
        retries_used = final_state.get("retries", 0)
        if query_result is None or not query_result.ok:
            return AnalystResponse(
                question=question,
                status="error",
                language=final_state.get("language", "en"),
                answer=final_state.get("answer", ""),
                sql=final_state.get("sql"),
                sql_rationale=final_state.get("sql_rationale"),
                retries=min(retries_used, self.max_retries),
                latency_ms=elapsed_ms,
                error_message=query_result.to_error_feedback() if query_result else "No query result.",
                token_usage=token_usage,
            )

        return AnalystResponse(
            question=question,
            status="answered",
            language=final_state.get("language", "en"),
            answer=final_state.get("answer", ""),
            sql=query_result.sql,
            sql_rationale=final_state.get("sql_rationale"),
            columns=query_result.columns,
            rows=query_result.rows,
            row_count=query_result.row_count,
            limit_applied=query_result.limit_applied,
            retries=retries_used,
            latency_ms=elapsed_ms,
            caveats=final_state.get("caveats", []),
            token_usage=token_usage,
        )
