# Decision Log

Source: Online Retail II, UCI Machine Learning Repository, dataset 502,
https://archive.ics.uci.edu/dataset/502/online+retail+ii, licensed CC BY 4.0,
DOI `10.24432/C5CG6D`.

The dataset covers 1,067,371 raw invoice lines from 1 December 2009 to 9 December 2011 from a UK-based
online wholesaler selling giftware mostly to other businesses. Revenue is `quantity * price` in pounds
sterling (GBP). There is no product cost, gross margin, delivery time, complaint log, or contact history
in the source data.

Raw Excel (`data/raw/online_retail_II.xlsx`) and cleaned intermediate files (`data/processed/clean_lines.parquet`)
are excluded via `.gitignore` because they exceed repository size limits. `db/download_and_clean.py` fetches
and reproduces them deterministically.

---

## Cleaning Decisions (`db/download_and_clean.py`)

| # | Decision | Why | Rows affected | Alternative rejected |
|---|---|---|---|---|
| 1 | Drop the Dec 1-9, 2010 overlap rows from the first sheet (`Year 2009-2010`) and keep `Year 2010-2011`'s copy | Verified row-by-row equality between both sheets across all 8 raw columns; keeping both double-counts GBP 377,488.45 | 22,523 removed | Global `drop_duplicates()`, which would also delete genuine repeat lines inside single invoices |
| 2 | Assign one mutually exclusive `line_type` in priority order: `service` > `zero price` > `cancel` > `sale` | Avoids double-counting across overlapping conditions and reconciles 100% of clean rows | `sale` 1,015,088; `cancel` 17,974; `service` 5,813; `zero price` 5,973 | Independent boolean flags that overlap |
| 3 | Treat explicit service stock codes (`POST`, `DOT`, `M`, `C2`, `C3`, `D`, `S`, `B`, `BANK CHARGES`, `ADJUST`, `ADJUST2`, `AMAZONFEE`, `CRUK`, `GIFT`, `TEST001`, `TEST002`, and `GIFT_*`) as `service` | Postage, bank fees, manual adjustments, and vouchers are not merchandise sales; real products like `PADS` and `SP1002` stay as `sale` | 5,813 rows (net revenue -71,499.40) | Regex matching on descriptions, which catches legitimate items |
| 4 | Separate `zero price` lines (`price <= 0`) from sales and orders | Most have no customer ID and reflect stock write-offs/checks rather than revenue transactions | 5,973 rows (0.00 revenue) | Counting zero-price invoices as orders |
| 5 | Keep product cancellations (`Invoice` starting with `C`, `price > 0`) in `fact_cancellations` instead of netting against `fact_sales` | Cancellation invoices do not reference the original sale invoice, and some reverse orders placed before December 2009 | 17,974 rows (cancelled value 719,692.94; 3.7% of sale revenue) | Netting cancellations directly out of sale revenue |
| 6 | Keep identical lines repeated inside the same invoice and flag them (`repeat_line`) | Legitimate split picks or duplicate scans; small share of sales | Flagged without dropping | Dropping all duplicate invoice-item lines |
| 7 | Retain anonymous sales (`no_buyer = true`) in total revenue, exclude them from buyer-level tables (`dim_customers`) | Anonymous lines are 13.1% of sale revenue (GBP 2,576,013.46 across 226,882 lines) and cannot be attributed to a buyer | 226,882 sale lines | Dropping anonymous rows from total revenue |
| 8 | Normalize non-null `description` values to string before writing Parquet | Mixed numeric/text cells in Excel (`20713` vs text) caused PyArrow `ArrowTypeError` on export | Mixed-type description cells | Dropping non-text descriptions |

### Verified Cleaning Reconciliation

- **Raw rows:** 1,067,371 (raw net revenue: GBP 19,287,250.57)
- **Overlap removed:** 22,523 rows (GBP 377,488.45)
- **Clean rows:** 1,044,848 (clean net revenue: GBP 18,909,762.12)
- **Sales (`line_type = 'sale'`):** 1,015,088 rows, 39,516 invoices (36,594 with buyer ID), GBP 19,700,954.46 gross sales revenue across 5,852 buyers
- **Cancellations (`line_type = 'cancel'`):** 17,974 rows, 7,406 invoices, GBP 719,692.94 cancelled value
- **Service lines (`line_type = 'service'`):** 5,813 rows, GBP -71,499.40
- **Zero-price lines (`line_type = 'zero price'`):** 5,973 rows, GBP 0.00

---

## Phase 1 Warehouse Verification

`db/load_warehouse.py --backend duckdb --verify` built the four star-schema tables (`fact_sales`,
`fact_cancellations`, `dim_customers`, `dim_products`) and five canonical views (`v_monthly_revenue`,
`v_cohort_90d_retention`, `v_buyer_rfm`, `v_rfm_segments`, `v_cancellations_monthly`) in
`data/retail_readonly.duckdb`, then verified read-only opening (`read_only=True`) and cross-checked
aggregates against pandas:

- **Sales lines & revenue:** 1,015,088 rows, GBP 19,700,954.46 (matches pandas within 0.01).
- **Buyers & orders:** 5,852 identified buyers, 36,594 buyer sale orders (matches pandas).
- **90-day cohort return rate:** `days_to_second_order` measures calendar days from a buyer's first
  order date to their first subsequent order on a strictly later calendar day (`order_date > first_order_date`).
  Across the 4,273 eligible buyers whose first order fell in `2010-01` through `2011-08`, 1,740
  returned within 90 days (**40.7%**). Same-day extra invoices are not counted as a return visit.
  December 2009 (951 buyers) is flagged `is_dec2009_existing = true` because prior history is censored.
- **RFM segmentation:** Scored at reference date `2011-12-10` using `PERCENT_RANK()` on `recency_days`
  and `total_orders` (so tied single-order buyers share the same frequency rank):
  - `Champions`: 1,380 buyers (23.58%), GBP 11,669,976.70 (68.15% of buyer revenue)
  - `Loyal`: 1,196 buyers (20.44%), GBP 2,548,420.71 (14.88%)
  - `At risk`: 713 buyers (12.18%), GBP 1,537,468.01 (8.98%)
  - `Lost`: 1,632 buyers (27.89%), GBP 695,019.55 (4.06%)
  - `New or promising`: 506 buyers (8.65%), GBP 443,300.70 (2.59%)
  - `Cooling`: 425 buyers (7.26%), GBP 230,755.31 (1.35%)
- **Cancellations & same-day reversals:** 17,974 lines totaling GBP 719,692.94. Matching cancellations
  against an earlier same-day sale line by the same buyer, stock code, and exact quantity identifies
  1,253 same-day reversal lines totaling GBP 340,665.33 (**47.3%** of cancelled value).

---

## Phase 4 Evaluation & Ablation Findings (`evals/results.md`)

I benchmarked three configurations of the agent on 50 curated questions (`evals/golden_set.jsonl`:
15 Easy, 15 Medium, 10 Hard including Bangla/Banglish and cohort/RFM, 5 Unanswerable, 5 Adversarial)
using `gemini-2.5-flash` against `data/retail_readonly.duckdb` (150 total runs, $0 Free Tier):

| System | SQL Exec Success | Exact Result Match | Refusal Accuracy | Avg Retries | Median Latency | Est. List Cost / 100 Qs |
|---|---:|---:|---:|---:|---:|---:|
| Baseline A (Raw DDL, 0-Retry) | 95.0% | 95.0% | 40.0% | 0.00 | 2.59s | $0.078 |
| Baseline B (Semantic Layer, 0-Retry) | 97.5% | 97.5% | 100.0% | 0.00 | 6.85s | $0.146 |
| Full Agent (Semantic + Guardrails + 2-Retry) | 100.0% | 97.5% | 100.0% | 0.00 | 6.27s | $0.148 |

Key observations logged without cherry-picking or re-running to hide misses:

- **Scope Router + Semantic Layer mattered most:** Refusal accuracy jumped from 40.0% (Baseline A
  ran SQL on all 5 out-of-scope prompts plus `Q50`) to 100.0% across English, Bangla, Banglish, and
  adversarial inputs. Hard-question exact match rose from 80.0% to 90.0% (fixing Banglish `Q34`).
- **Honest failure case (`Q36`):** Full Agent achieved 100.0% SQL execution success but 97.5% exact
  match. On `Q36` (UK vs Non-UK 90-day cohort return rate), the model tried to satisfy the "prefer
  KPI views" rule by joining monthly-grain `v_cohort_90d_retention` to buyer-grain `dim_customers`
  with a degenerate `ON r.cohort_month = r.cohort_month` predicate, causing a Cartesian fan-out
  (22.79M "buyers" and identical 40.72% rates instead of true 40.57% UK vs 41.97% Non-UK).
- **Negative finding on retries:** Because `Q36` was valid SQL, DuckDB returned no error and the
  2-retry loop never triggered (`Avg Retries = 0.00`). Execution-error retries protect against
  syntax/column mistakes, not silent grain-mismatch fan-outs.
- **Cost & latency trade-off:** Adding the scope router and semantic context increased median latency
  by ~3.7s (2.59s -> 6.27s) and estimated list cost from $0.078 to $0.148 per 100 queries.

---

## Engineering & Infrastructure Decisions (Phases 2, 3, 5 & 6)

| Area | Decision | Why | Alternative rejected |
|---|---|---|---|
| SQL guardrails (`agent/guardrails.py`) | Catch `sqlglot.errors.SqlglotError` (covering both `ParseError` and `TokenError`) and block `exp.Into`, system schemas, and DuckDB/PG file-reader functions | Unclosed-quote injections raise `TokenError` rather than `ParseError`; DuckDB `read_csv_auto()` and `SELECT ... INTO` bypass naive keyword blacklists | Regex-only `SELECT` checks |
| LLM response parsing (`agent/graph.py`) | Normalize `AIMessage.content` via `_extract_text()` across plain strings and list-of-blocks (`[{'type': 'text', ...}]`) | `langchain-google-genai 4.x` returns structured content blocks with thought signatures on Gemini 2.5 Flash; raw `str()` leaked Python dicts into answers | Assuming `response.content` is always `str` |
| Weekly digest (`api/main.py`) | Compute `/digest/weekly` deterministically from canonical KPI views instead of calling the LLM | Scheduled Monday reports sent via `n8n` to Google Sheets and Telegram should never fail on rate limits or vary in JSON schema | Generating weekly reports through the LLM agent |
| Dual-mode UI (`app/Home.py`) | Call FastAPI when `API_BASE_URL/health` is reachable; fall back directly to `AnalystAgent` + DuckDB otherwise | Lets local Docker run the full 5-service stack while free Streamlit Community Cloud runs cleanly with zero external API hosting | Hard-requiring a separate deployed FastAPI server |
| Docker Postgres port (`docker-compose.yml`) | Map container port `5432` to host port `${POSTGRES_HOST_PORT:-5433}` while keeping internal `postgres:5432` | Avoided silent password collisions with an existing native Windows PostgreSQL service on `localhost:5432` | Stopping or modifying the host PostgreSQL install |
| CI tests (`.github/workflows/checks.yml`) | Guard live-DuckDB tests with `@pytest.mark.skipif(not HAS_DUCKDB, ...)` and stub LLM calls in `tests/test_api.py` | Keeps GitHub Actions fast (<30s) and deterministic without downloading the 45 MB UCI workbook or spending API quota on every push | Downloading UCI data inside CI runners |



