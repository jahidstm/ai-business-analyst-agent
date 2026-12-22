"""3-way ablation evaluation harness for the AI Business Analyst Agent.

Compares:
  - Baseline A (raw_ddl): Plain LLM + raw DDL columns only (no semantic layer, no scope router, no retry)
  - Baseline B (semantic_no_retry): LLM + semantic_layer.yaml + scope router (no retry)
  - Full Agent (full_agent): Semantic Layer + Scope Router + sqlglot Guardrails + 2-Retry Loop

Usage:
    python evals/run_eval.py --verify-golden
    python evals/run_eval.py --systems raw_ddl semantic_no_retry full_agent --resume
    python evals/run_eval.py --systems full_agent --limit 5
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from google.genai.errors import APIError as GeminiAPIError
from openai import OpenAIError

from agent.config import get_settings, load_semantic_layer
from agent.db_client import WarehouseClient
from agent.graph import AnalystAgent, AnalystResponse
from agent.guardrails import ALLOWED_WAREHOUSE_RELATIONS, validate_and_rewrite_sql

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "evals" / "golden_set.jsonl"
RAW_RUNS_DIR = ROOT / "evals" / "raw_runs"
RESULTS_MD_PATH = ROOT / "evals" / "results.md"

# Standard published Gemini 2.5 Flash paid list rates (USD per 1M tokens) used for
# transparent cost-per-100-queries estimation; actual execution uses $0 Free Tier.
LIST_INPUT_USD_PER_M = 0.30
LIST_OUTPUT_USD_PER_M = 2.50

SYSTEM_SPECS: dict[str, dict[str, Any]] = {
    "raw_ddl": {
        "label": "Baseline A (Raw DDL, 0-Retry)",
        "use_semantic_layer": False,
        "use_scope_router": False,
        "max_retries": 0,
    },
    "semantic_no_retry": {
        "label": "Baseline B (Semantic Layer, 0-Retry)",
        "use_semantic_layer": True,
        "use_scope_router": True,
        "max_retries": 0,
    },
    "full_agent": {
        "label": "Full Agent (Semantic + Guardrails + 2-Retry)",
        "use_semantic_layer": True,
        "use_scope_router": True,
        "max_retries": 2,
    },
}


@dataclass(frozen=True)
class GoldenItem:
    id: str
    category: str
    language: str
    question: str
    expected_status: str
    match_mode: str
    ground_truth_sql: str | None


def load_golden_set(path: Path = GOLDEN_PATH) -> list[GoldenItem]:
    """Load and validate the 50-question golden evaluation JSONL file."""
    items: list[GoldenItem] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        items.append(
            GoldenItem(
                id=raw["id"],
                category=raw["category"],
                language=raw["language"],
                question=raw["question"],
                expected_status=raw["expected_status"],
                match_mode=raw["match_mode"],
                ground_truth_sql=raw.get("ground_truth_sql"),
            )
        )
        if items[-1].expected_status == "answered" and not items[-1].ground_truth_sql:
            raise ValueError(f"Line {line_no} ({items[-1].id}): answered item missing ground_truth_sql")
    return items


def _to_float_if_number(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    try:
        return float(str(val).strip())
    except ValueError:
        return None


def _values_close(expected: Any, actual: Any) -> bool:
    """Compare two scalar values with numeric tolerance (0.05 abs or 0.5% rel) or casefold strings."""
    exp_num = _to_float_if_number(expected)
    act_num = _to_float_if_number(actual)
    if exp_num is not None and act_num is not None:
        if math.isnan(exp_num) or math.isnan(act_num):
            return False
        tol = max(0.05, 0.005 * abs(exp_num))
        return abs(exp_num - act_num) <= tol
    return str(expected).strip().lower() == str(actual).strip().lower()


def _row_contains_expected_values(expected_row: dict[str, Any], actual_row: dict[str, Any]) -> bool:
    """Return True if every expected value in expected_row matches a distinct value in actual_row."""
    actual_vals = list(actual_row.values())
    used: set[int] = set()
    for exp_val in expected_row.values():
        matched_idx = None
        for idx, act_val in enumerate(actual_vals):
            if idx not in used and _values_close(exp_val, act_val):
                matched_idx = idx
                break
        if matched_idx is None:
            return False
        used.add(matched_idx)
    return True


def compare_results(
    match_mode: str,
    expected_rows: list[dict[str, Any]],
    actual_rows: list[dict[str, Any]],
) -> bool:
    """Compare ground-truth SQL rows against agent SQL rows ignoring alias differences."""
    if not expected_rows or not actual_rows:
        return False

    if match_mode == "scalar":
        if len(actual_rows) != 1:
            return False
        exp_val = next(iter(expected_rows[0].values()))
        return any(_values_close(exp_val, act_val) for act_val in actual_rows[0].values())

    if match_mode == "exact_rows":
        if len(expected_rows) != len(actual_rows):
            return False
        return all(
            _row_contains_expected_values(exp_r, act_r)
            for exp_r, act_r in zip(expected_rows, actual_rows, strict=True)
        )

    if match_mode == "set_rows":
        if len(expected_rows) != len(actual_rows):
            return False
        used: set[int] = set()
        for exp_r in expected_rows:
            found = None
            for idx, act_r in enumerate(actual_rows):
                if idx not in used and _row_contains_expected_values(exp_r, act_r):
                    found = idx
                    break
            if found is None:
                return False
            used.add(found)
        return True

    raise ValueError(f"Unsupported match_mode: {match_mode!r}")


def verify_golden_set(items: list[GoldenItem], db_client: WarehouseClient) -> dict[str, list[dict[str, Any]]]:
    """Validate all 50 golden items and execute every ground-truth SQL against the warehouse."""
    counts: dict[str, int] = {}
    gt_cache: dict[str, list[dict[str, Any]]] = {}

    for item in items:
        counts[item.category] = counts.get(item.category, 0) + 1
        if item.expected_status == "answered":
            assert item.ground_truth_sql is not None
            validate_and_rewrite_sql(
                item.ground_truth_sql,
                dialect=db_client.dialect,
                allowed_relations=ALLOWED_WAREHOUSE_RELATIONS,
            )
            res = db_client.execute(item.ground_truth_sql)
            if not res.ok or not res.rows:
                raise RuntimeError(
                    f"Ground-truth SQL failed for {item.id}: {res.error_message or '0 rows'}"
                )
            gt_cache[item.id] = res.rows

    print(f"Verified {len(items)} golden items: {counts} ({len(gt_cache)} ground-truth SQLs passed)")
    return gt_cache


def _ask_with_backoff(agent: AnalystAgent, question: str, max_attempts: int = 5) -> AnalystResponse:
    """Call agent.ask() with exponential backoff on free-tier 429 rate limits."""
    delay = 5.0
    for attempt in range(1, max_attempts + 1):
        try:
            return agent.ask(question)
        except (GeminiAPIError, OpenAIError, httpx.HTTPError, ValueError, RuntimeError, OSError) as exc:
            err_text = str(exc).lower()
            is_rate_limit = any(
                tok in err_text
                for tok in ("429", "resource_exhausted", "rate limit", "quota", "too many requests")
            )
            if not is_rate_limit or attempt == max_attempts:
                return AnalystResponse(
                    question=question,
                    status="error",
                    language="en",
                    answer="",
                    error_message=f"Runtime exception: {exc}",
                )
            print(f"  Rate limit hit (attempt {attempt}/{max_attempts}); sleeping {delay:.1f}s ...")
            time.sleep(delay)
            delay = min(delay * 2.0, 60.0)
    raise RuntimeError("Unreachable backoff exit")


def _load_existing_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        records[rec["id"]] = rec
    return records


def run_system_eval(
    system_key: str,
    items: list[GoldenItem],
    gt_cache: dict[str, list[dict[str, Any]]],
    db_client: WarehouseClient,
    *,
    resume: bool = True,
    sleep_seconds: float = 1.5,
) -> list[dict[str, Any]]:
    """Run one ablation configuration over the golden items with resumable JSONL checkpointing."""
    spec = SYSTEM_SPECS[system_key]
    RAW_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_file = RAW_RUNS_DIR / f"{system_key}.jsonl"

    existing = _load_existing_records(run_file) if resume else {}
    if not resume and run_file.exists():
        run_file.unlink()

    agent = AnalystAgent(
        db_client=db_client,
        semantic_layer=load_semantic_layer(),
        use_semantic_layer=spec["use_semantic_layer"],
        use_scope_router=spec["use_scope_router"],
        max_retries=spec["max_retries"],
    )

    ordered_records: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        if item.id in existing:
            ordered_records.append(existing[item.id])
            continue

        resp = _ask_with_backoff(agent, item.question)
        if item.expected_status == "refused":
            exec_ok = None
            exact_match = None
            refusal_ok = resp.status == "refused" and resp.sql is None
        else:
            exec_ok = resp.status == "answered" and resp.sql is not None
            exact_match = (
                compare_results(item.match_mode, gt_cache[item.id], resp.rows)
                if exec_ok
                else False
            )
            refusal_ok = None

        record = {
            "id": item.id,
            "category": item.category,
            "language": item.language,
            "question": item.question,
            "expected_status": item.expected_status,
            "match_mode": item.match_mode,
            "status": resp.status,
            "sql": resp.sql,
            "row_count": resp.row_count,
            "retries": resp.retries,
            "latency_ms": resp.latency_ms,
            "input_tokens": resp.token_usage.get("input_tokens", 0),
            "output_tokens": resp.token_usage.get("output_tokens", 0),
            "exec_ok": exec_ok,
            "exact_match": exact_match,
            "refusal_ok": refusal_ok,
            "error_message": resp.error_message,
            "answer_preview": resp.answer[:220],
        }
        with run_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        ordered_records.append(record)

        outcome = (
            "REFUSE_OK"
            if refusal_ok is True
            else "REFUSE_FAIL"
            if refusal_ok is False
            else "MATCH"
            if exact_match
            else "EXEC_ONLY"
            if exec_ok
            else "FAIL"
        )
        print(
            f"[{system_key}] {idx:02d}/{len(items)} {item.id} ({item.category}): "
            f"{outcome} | retries={resp.retries} | {resp.latency_ms / 1000:.2f}s"
        )
        if sleep_seconds > 0 and idx < len(items):
            time.sleep(sleep_seconds)

    return ordered_records


def summarize_system(system_key: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate benchmark metrics for one system."""
    answerable = [r for r in records if r["expected_status"] == "answered"]
    refusals = [r for r in records if r["expected_status"] == "refused"]

    exec_rate = (
        100.0 * sum(1 for r in answerable if r["exec_ok"]) / len(answerable)
        if answerable
        else 0.0
    )
    exact_rate = (
        100.0 * sum(1 for r in answerable if r["exact_match"]) / len(answerable)
        if answerable
        else 0.0
    )
    refusal_rate = (
        100.0 * sum(1 for r in refusals if r["refusal_ok"]) / len(refusals)
        if refusals
        else 0.0
    )
    avg_retries = (
        sum(r["retries"] for r in answerable) / len(answerable) if answerable else 0.0
    )
    latencies_s = [r["latency_ms"] / 1000.0 for r in records]
    median_lat_s = statistics.median(latencies_s) if latencies_s else 0.0

    total_in = sum(r["input_tokens"] for r in records)
    total_out = sum(r["output_tokens"] for r in records)
    n = len(records) or 1
    est_cost_100 = (
        ((total_in / n) * 100 / 1_000_000) * LIST_INPUT_USD_PER_M
        + ((total_out / n) * 100 / 1_000_000) * LIST_OUTPUT_USD_PER_M
    )

    by_cat: dict[str, float] = {}
    for cat in ("easy", "medium", "hard"):
        subset = [r for r in answerable if r["category"] == cat]
        by_cat[cat] = (
            100.0 * sum(1 for r in subset if r["exact_match"]) / len(subset)
            if subset
            else 0.0
        )

    failures = [
        r
        for r in records
        if (r["expected_status"] == "answered" and not r["exact_match"])
        or (r["expected_status"] == "refused" and not r["refusal_ok"])
    ]

    return {
        "system_key": system_key,
        "label": SYSTEM_SPECS[system_key]["label"],
        "n_total": len(records),
        "n_answerable": len(answerable),
        "n_refusal": len(refusals),
        "exec_success_pct": round(exec_rate, 1),
        "exact_match_pct": round(exact_rate, 1),
        "refusal_acc_pct": round(refusal_rate, 1),
        "avg_retries": round(avg_retries, 2),
        "median_latency_s": round(median_lat_s, 2),
        "est_cost_per_100_usd": round(est_cost_100, 3),
        "easy_match_pct": round(by_cat["easy"], 1),
        "medium_match_pct": round(by_cat["medium"], 1),
        "hard_match_pct": round(by_cat["hard"], 1),
        "failures": failures,
    }


def render_results_markdown(summaries: list[dict[str, Any]], model_name: str) -> str:
    """Format 3-way ablation benchmark table and failure breakdown as Markdown."""
    lines: list[str] = [
        "# Evaluation Results: 50-Question Golden Suite (3-Way Ablation)",
        "",
        f"- **Model:** `{model_name}` (executed on $0 Free Tier; list-price cost estimated from measured token usage at ${LIST_INPUT_USD_PER_M:.2f}/1M input, ${LIST_OUTPUT_USD_PER_M:.2f}/1M output)",
        "- **Golden Set:** 50 curated questions (`evals/golden_set.jsonl`): 15 Easy, 15 Medium, 10 Hard (including Bangla/Banglish, 90-day cohorts, RFM), 10 Unanswerable/Adversarial.",
        "",
        "## Headline Comparison",
        "",
        "| System | SQL Exec Success (%) | Exact Result Match (%) | Refusal Accuracy (%) | Avg Retries | Median Latency (s) | Est. List Cost / 100 Qs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['label']} | {s['exec_success_pct']:.1f}% | {s['exact_match_pct']:.1f}% "
            f"| {s['refusal_acc_pct']:.1f}% | {s['avg_retries']:.2f} "
            f"| {s['median_latency_s']:.2f}s | ${s['est_cost_per_100_usd']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Exact Match Breakdown by Difficulty",
            "",
            "| System | Easy (15) | Medium (15) | Hard incl. BN/RFM/Cohort (10) |",
            "|---|---:|---:|---:|",
        ]
    )
    for s in summaries:
        lines.append(
            f"| {s['label']} | {s['easy_match_pct']:.1f}% | {s['medium_match_pct']:.1f}% "
            f"| {s['hard_match_pct']:.1f}% |"
        )

    lines.append("\n## Failure Cases by System\n")
    for s in summaries:
        lines.append(f"### {s['label']} ({len(s['failures'])} misses)")
        if not s["failures"]:
            lines.append("- None.")
            lines.append("")
            continue
        for fail in s["failures"]:
            reason = fail["error_message"] or f"status={fail['status']}, row_count={fail['row_count']}"
            lines.append(
                f"- **{fail['id']}** (`{fail['category']}`, `{fail['language']}`): "
                f"{fail['question']} — *{reason}*"
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-way ablation evaluation harness.")
    parser.add_argument(
        "--verify-golden",
        action="store_true",
        help="Only verify all 50 golden items and 40 ground-truth SQLs against DuckDB (no LLM calls).",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=list(SYSTEM_SPECS.keys()),
        default=list(SYSTEM_SPECS.keys()),
        help="Ablation systems to evaluate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of golden items (for quick smoke runs).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing evals/raw_runs/<system>.jsonl checkpoints.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=1.5,
        help="Delay between queries to respect free-tier RPM limits.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_MD_PATH,
        help="Path to write Markdown evaluation report.",
    )
    args = parser.parse_args()

    settings = get_settings()
    db_client = WarehouseClient(
        backend=settings.db_backend,
        duckdb_path=settings.duckdb_path,
        timeout_ms=settings.query_timeout_ms,
        max_rows=settings.max_rows,
    )
    items = load_golden_set()
    gt_cache = verify_golden_set(items, db_client)

    if args.verify_golden:
        return

    run_items = items[: args.limit] if args.limit else items
    summaries: list[dict[str, Any]] = []
    for sys_key in args.systems:
        records = run_system_eval(
            sys_key,
            run_items,
            gt_cache,
            db_client,
            resume=args.resume,
            sleep_seconds=args.sleep_seconds,
        )
        summaries.append(summarize_system(sys_key, records))

    model_name = (
        settings.gemini_model if settings.llm_provider == "gemini" else settings.github_model
    )
    report_md = render_results_markdown(summaries, model_name=model_name)
    args.output.write_text(report_md, encoding="utf-8")
    print(f"\nWrote evaluation report to {args.output}")


if __name__ == "__main__":
    main()
