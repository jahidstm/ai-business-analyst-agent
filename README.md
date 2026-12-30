# Can an AI analyst safely answer ad-hoc retail SQL questions in English and Bangla?

Operations and sales managers often wait hours or days for routine SQL answers (*"Which buyer segment carries most of our revenue?"*, *"কোন ৫টি দেশের গ্রস রেভিনিউ সবচেয়ে বেশি?"*) and recurring weekly KPI updates. I built a read-only AI Business Analyst Agent over a cleaned 1M+ row retail warehouse, paired it with a weekly `n8n` digest and a two-tab `Metabase` dashboard, and measured its reliability on a 50-question benchmark against two simpler baselines.

I used Python 3.13, DuckDB, PostgreSQL, `sqlglot`, LangGraph, FastAPI, Streamlit, Plotly, `n8n`, Metabase, Docker Compose, and GitHub Actions.

![Streamlit Analyst Chat answering 2011 monthly revenue with Plotly chart and SQL expander](images/streamlit_chat.png)

## How it works

Every question passes through a read-only pipeline before touching the warehouse:

```mermaid
flowchart LR
    U["User Question (EN / Bangla / Banglish)"] --> R["Scope & Safety Router"]
    R -- "Out-of-scope / Injection" --> REF["Polite Refusal (0 SQL)"]
    R -- "In-scope" --> C["Semantic Context (db/semantic_layer.yaml)"]
    C --> G["Structured SQL Generator (Gemini / GitHub Models)"]
    G --> S["sqlglot AST Guardrail (Single SELECT, LIMIT 200)"]
    S --> DB["Read-Only Warehouse (DuckDB / PostgreSQL analyst_readonly)"]
    DB -- "SQL error (max 2 retries)" --> G
    DB -- "Rows returned" --> A["Grounded Answer + Auto Plotly Chart"]
```

Alongside the interactive chat, a deterministic FastAPI endpoint (`GET /digest/weekly`) computes weekly KPI snapshots directly from SQL views (without LLM calls) for the scheduled `n8n` digest workflow.

## What I measured (50-question ablation benchmark)

I evaluated three versions of the system on 50 curated questions in [evals/golden_set.jsonl](evals/golden_set.jsonl): 15 Easy, 15 Medium, 10 Hard (including Bangla, Banglish, 90-day cohorts, and RFM segments), 5 Unanswerable (profit margin, PII, delivery time, CAC), and 5 Adversarial (SQL injection, stacked queries, catalog/file reads, prompt injection). All 40 answerable questions were checked against verified ground-truth SQL using `gemini-2.5-flash` on the $0 Free Tier (150 total runs).

| System | SQL Exec Success | Exact Result Match | Refusal Accuracy | Avg Retries | Median Latency | Est. List Cost / 100 Qs |
|---|---:|---:|---:|---:|---:|---:|
| Baseline A (Raw DDL, 0-Retry) | 95.0% | 95.0% | 40.0% | 0.00 | 2.59s | $0.078 |
| Baseline B (Semantic Layer, 0-Retry) | 97.5% | 97.5% | 100.0% | 0.00 | 6.85s | $0.146 |
| Full Agent (Semantic + Guardrails + 2-Retry) | 100.0% | 97.5% | 100.0% | 0.00 | 6.27s | $0.148 |

Exact match by difficulty:

| System | Easy (15) | Medium (15) | Hard incl. BN/RFM/Cohort (10) |
|---|---:|---:|---:|
| Baseline A (Raw DDL, 0-Retry) | 100.0% | 100.0% | 80.0% |
| Baseline B (Semantic Layer, 0-Retry) | 100.0% | 100.0% | 90.0% |
| Full Agent (Semantic + Guardrails + 2-Retry) | 100.0% | 100.0% | 90.0% |

![Evaluation Benchmark tab inside Streamlit](images/streamlit_eval.png)

### Where the agent failed (honest error analysis)

1. **Why the semantic layer and scope router mattered most:** Baseline A only refused 4 of 10 out-of-scope/adversarial prompts (the 4 caught by regex). Without a scope router, it ran SQL on all 5 out-of-scope questions (profit margin, customer emails/phones, shipping time, CAC) and on `Q50`. On Banglish `Q34`, it joined the wrong views and referenced a missing column. Adding [db/semantic_layer.yaml](db/semantic_layer.yaml) and the scope router lifted refusal accuracy from 40.0% to 100.0% and Hard accuracy from 80.0% to 90.0%.
2. **The one miss on the Full Agent (`Q36`) was silent:** `Q36` asked for the 90-day cohort return rate split by UK vs Non-UK. Because the prompt prefers pre-aggregated views, the model joined monthly-grain `v_cohort_90d_retention` (which has no `country` column) back to buyer-grain `dim_customers` on `r.cohort_month = r.cohort_month`. That produced valid SQL with a Cartesian fan-out (`22.79M` "buyers") and reported `40.72%` for both groups instead of the true `40.57%` UK vs `41.97%` Non-UK.
3. **Negative finding on retries:** Because DuckDB executed `Q36` without raising an error, the 2-retry loop never triggered (`Avg Retries = 0.00`). Execution-error retries catch syntax and missing-column bugs, not silent grain-mismatch fan-outs.
4. **Latency and cost trade-off:** The scope router and semantic context added ~3.7s to median latency (`2.59s` -> `6.27s`) and roughly doubled estimated list-price token cost (`$0.078` -> `$0.148` per 100 queries). Full failure logs are in [evals/results.md](evals/results.md).

## Warehouse, security guardrails, and data limits

Source: UCI Online Retail II (dataset 502, CC BY 4.0, Dec 1, 2009 to Dec 9, 2011, 1,067,371 raw invoice lines from a UK gift wholesaler). Cleaning rules and warehouse reconciliation against pandas are documented in [decision_log.md](decision_log.md):

- **Overlap removed:** 22,523 identical Dec 1-9, 2010 duplicate lines dropped once (leaving 1,044,848 clean rows).
- **Star schema:** `fact_sales` (1,015,088 rows, GBP 19,700,954.46 gross revenue), `fact_cancellations` (17,974 rows, GBP 719,692.94 cancelled value, 47.3% same-day reversals), `dim_customers` (5,852 identified buyers, 36,594 orders), and `dim_products` (4,910 SKUs).
- **Verified KPI views (`db/kpi_views.sql`, compatible with both DuckDB and PostgreSQL):** `v_monthly_revenue`, `v_cohort_90d_retention` (40.7% 90-day return rate across 4,273 eligible buyers from Jan 2010 to Aug 2011), `v_buyer_rfm`, `v_rfm_segments` (`Champions` = 1,380 buyers / 68.15% revenue; `At risk` = 713 buyers), and `v_cancellations_monthly`.
- **Two-layer read-only protection:**
  1. `agent/guardrails.py` parses every SQL string with `sqlglot` AST: permits only a single `SELECT` or `WITH ... SELECT` (or `UNION`), blocks DDL/DML (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `COPY`, `PRAGMA`, stacked `;`), blocks system catalogs (`information_schema`, `pg_catalog`, `duckdb_*`) and file readers (`read_csv_auto`, `pg_read_file`), enforces a warehouse relation allowlist, and clamps results to `LIMIT 200`.
  2. At the database layer, DuckDB opens with `read_only=True` plus a 5s `threading.Timer` interrupt; PostgreSQL runs under `analyst_readonly` (`default_transaction_read_only = on`, `statement_timeout = 5000ms`). Covered by 57 unit/integration tests in `tests/`.

### What the data cannot answer

- **No cost or profit:** Revenue is `quantity * unit_price` in GBP. Questions about unit cost, COGS, or profit margin are refused.
- **No PII or operational logs:** Customer IDs are 5-digit numbers only. There are no names, emails, phone numbers, complaints, delivery times, or marketing spend records.
- **Known period boundaries:** December 2011 has only 9 days (`is_partial_month = true`). December 2009 buyers (`is_dec2009_existing = true`) are left-censored and excluded from 90-day cohort return claims. 13.1% of gross sales revenue has no `buyer_id`.

## Automation (`n8n`) and BI (`Metabase`)

- **Weekly executive digest ([n8n/weekly_digest.json](n8n/weekly_digest.json)):** Scheduled every Monday at 09:00 `Asia/Dhaka` -> calls `GET http://fastapi:8000/digest/weekly` -> appends weekly KPIs to Google Sheets and sends a Markdown brief via Telegram (or email).
- **BI dashboard (Metabase):** Connected to PostgreSQL `retail_warehouse` as `analyst_readonly` with two tabs covering monthly revenue, cancellations/same-day reversals, RFM segments, and 90-day cohort retention.

![n8n Weekly Retail KPI Executive Digest workflow](images/n8n_workflow.png)

| Revenue & Cancellations (Metabase Tab 1) | RFM & 90-Day Retention (Metabase Tab 2) |
|---|---|
| ![Metabase Tab 1](images/metabase_page1.png) | ![Metabase Tab 2](images/metabase_page2.png) |

## Running it locally

### Option 1: Lightweight Python + DuckDB (no Docker required)

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Add your free GEMINI_API_KEY (Google AI Studio) or GITHUB_TOKEN (GitHub Models) in .env

python db/download_and_clean.py
python db/load_warehouse.py --backend duckdb --verify

# Run checks
ruff check .
pytest -v

# Start Streamlit UI (falls back directly to DuckDB if FastAPI is not running)
streamlit run app/Home.py
```

### Option 2: Full 5-service Docker Compose stack (PostgreSQL, FastAPI, Streamlit, n8n, Metabase)

```bash
docker compose up -d --build

# Load star-schema tables, KPI views, and analyst_readonly role into Docker Postgres (host port 5433)
# Windows PowerShell: $env:POSTGRES_PORT="5433"; python db/load_warehouse.py --backend postgres
# macOS / Linux:      POSTGRES_PORT=5433 python db/load_warehouse.py --backend postgres
```

Local URLs once running:
- **Streamlit UI:** `http://localhost:8501`
- **FastAPI docs:** `http://localhost:8000/docs`
- **n8n:** `http://localhost:5678` (import `n8n/weekly_digest.json`)
- **Metabase:** `http://localhost:3000` (connect PostgreSQL host `postgres`, port `5432`, DB `retail_warehouse`, user `analyst_readonly`, password `analyst_readonly_pass`)

### Re-running the 50-question evaluation

```bash
python -m evals.run_eval --verify-golden
python -m evals.run_eval --systems raw_ddl semantic_no_retry full_agent --resume
```

## Cost breakdown ($0/month)

| Component | Stack used | Monthly cost |
|---|---|---:|
| LLM inference | Gemini API Free Tier (`gemini-2.5-flash`) or GitHub Models (Student Pack) | $0 |
| Warehouse | Local PostgreSQL (Docker) + read-only DuckDB mirror | $0 |
| Workflow & BI | Self-hosted `n8n` + Metabase via Docker Compose | $0 |
| CI & Hosting | GitHub Actions (`ruff`, `pytest`) + Streamlit Community Cloud | $0 |

## Repository layout

- `db/` — UCI dataset downloader/cleaner, DuckDB & PostgreSQL warehouse loader, `kpi_views.sql`, `init_readonly.sql`, and `semantic_layer.yaml`.
- `agent/` — `sqlglot` AST guardrails, read-only `WarehouseClient`, bilingual prompts, LangGraph analyst loop, and Plotly chart builder.
- `api/` — FastAPI backend (`/health`, `/ask`, `/digest/weekly`).
- `app/` — Streamlit multi-tab UI (`app/Home.py`).
- `evals/` — 50-question golden set (`golden_set.jsonl`), 3-way ablation runner (`run_eval.py`), and honest results (`results.md`).
- `n8n/` — Exported weekly KPI digest workflow (`weekly_digest.json`).
- `tests/` — 57 unit and API integration tests (`test_guardrails.py`, `test_semantic.py`, `test_api.py`).
- `decision_log.md` — Data cleaning choices, SQL verification checks, and engineering trade-offs.
