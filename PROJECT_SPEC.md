# Project Specification: AI Business Analyst Agent

> **Workspace Path:** `C:\Users\user\Documents\Projects\ai-business-analyst-agent`  
> **GitHub Repository:** `https://github.com/jahidstm/ai-business-analyst-agent`  
> **Owner / Sole Author:** Jahid Hasan (`jahidhasanstm@gmail.com`)  
> **Target Audience:** Data Analyst, Analytics Engineer, Business Intelligence & AI Engineer recruiters (Bangladesh & Germany/remote).

---

## 1. Operating Rules for the AI Assistant (READ FIRST)

1. **Language & Token Efficiency:**
   - Do **all** execution, code, filenames, SQL, tests, commit messages, `README.md`, and `decision_log.md` strictly in **English** to minimize token usage and follow international engineering standards.
   - Write **all user-facing chat replies in concise Bengali (Bangla)** so Jahid can follow every step easily.
2. **Phase-by-Phase Execution & Checkbox Tracking:**
   - Follow **Phase 0 → Phase 6** (with numbered sub-phases `0.1`, `1.1`, etc.) strictly in order, or execute the exact phase/sub-phase Jahid specifies.
   - Immediately after completing and verifying any task or sub-phase, **update its checkbox from `- [ ]` to `- [x]` directly inside `PROJECT_SPEC.md`** (single source of truth, so incomplete vs. completed circles are always clear).
3. **Human vs. Agent Responsibility Split:**
   - Perform all coding, data scripting, unit testing, linting, and git operations yourself.
   - Whenever a step requires **manual user action** (creating the GitHub repo, installing Docker Desktop, creating a free Gemini API key or GitHub Models PAT via GitHub Education Pack, connecting Google Sheets/Telegram credentials in `n8n`, deploying on Streamlit Community Cloud), **pause and give Jahid clear numbered step-by-step instructions in Bengali**, then wait for confirmation.
4. **Strict Git Identity & Contribution Rules:**
   - Verify `git config user.name` is `Jahid Hasan` and `git config user.email` is `jahidhasanstm@gmail.com` before the first commit.
   - **NEVER** add `Co-authored-by:`, AI tool signatures, or bot attribution trailers to commits, PRs, or code comments. Contribution history must belong **solely to Jahid Hasan**.
   - After each completed phase passes `pytest` and `ruff`, make clean atomic commits, merge feature branches cleanly into `main` (never rewrite/force-push published history), and push to `origin main`.
   - Never commit `.env`, API keys, credentials, or large raw CSV/XLSX data files.
5. **Authentic Human-Authored Style (Anti-AI-Slop Rules):**
   - Match the voice and rigor of Jahid's existing portfolio repositories (`bd-food-price-monitor`, `bd-district-network-quality`, `b2b-customer-retention`):
     - Direct, plain, first-person technical writing (*"I built this to answer..."*, *"What the data cannot answer"*, *"Decisions"*, *"What I would do with it"*).
     - **Ban** generic AI marketing fluff (*revolutionary, cutting-edge, seamless, delve, leverage, empower, unleash, unlock, robust synergy*) and emoji clutter in code/README.
     - Keep Python 3.13 code clean, idiomatic, and minimal—avoid over-engineered factory abstractions or redundant comments explaining obvious syntax.
     - Maintain an honest `decision_log.md` recording concrete choices, rejected alternatives, edge cases discovered, and pandas reconciliation checks.
     - Publish **honest failure cases and negative results** in the evaluation report.
6. **Zero-Cost & GitHub Student Developer Pack Stack:**
   - Keep monthly running cost at **$0/month**:
     - **LLM API:** Gemini API Free Tier (Google AI Studio) or **GitHub Models** (available via Jahid's GitHub Student Developer Pack).
     - **Local Infra:** `Docker Compose` (`PostgreSQL`, `n8n`, `Metabase`) + a lightweight read-only `DuckDB` mirror (`data/retail_readonly.duckdb` or generated via setup script) so Phases 1–4 and free cloud deployment run without paid database hosting.
     - **CI & Hosting:** GitHub Actions (`ruff`, `pytest`) and Streamlit Community Cloud (free tier using the read-only DuckDB mirror).
7. **Environment Notes:**
   - OS: Windows; Shell: PowerShell 5.1 (do not use `&&` or `||`; use `;` and check `$LASTEXITCODE`).
   - Verified pre-installed: `Python 3.13.9`, `git` (`Jahid Hasan <jahidhasanstm@gmail.com>`).
   - Not yet installed: `Docker Desktop` (handled manually in Phase 0; Phases 1–4 can still proceed immediately using DuckDB if Docker is deferred).

---

## 2. System Architecture & Scope

### Business Question
Operations and sales managers frequently wait hours or days for ad-hoc SQL answers (*"Which customer segment dropped most in Q3?"*, *"গত কোয়ার্টারে কোন দেশের রেভিনিউ সবচেয়ে বেশি?"*) and recurring weekly KPI reports. Can a safe, read-only AI Business Analyst Agent answer English and Bangla/Banglish business questions directly from a 1M+ row retail warehouse, automate weekly executive digests, and prove its reliability on a measured benchmark?

### Dataset
- **UCI Online Retail II** (CC BY 4.0, 1,067,371 raw invoice lines from a UK online gift wholesaler, Dec 2009 – Dec 2011; fetched programmatically by script, raw source gitignored).
- Cleaned into a star-schema warehouse (`fact_sales`, `fact_cancellations`, `dim_customers`, `dim_products`, plus KPI views for monthly revenue, 90-day cohort return rate, RFM segments, and same-day reversals)—reconciled against Jahid's verified benchmarks in `b2b-customer-retention` (22,523 duplicate overlap rows removed, 40.7% 90-day return rate, Champions = 23.6% buyers / 68.1% revenue, 713 At-risk buyers, 47.3% same-day reversals, **no cost/profit data**).

### Core Components
1. **Warehouse & Semantic Layer (`db/`):**
   - `PostgreSQL` (via Docker) + read-only `DuckDB` mirror for zero-cost Streamlit Community Cloud hosting.
   - Dedicated `analyst_readonly` PostgreSQL role (`SELECT` only, `statement_timeout = 5000ms`).
   - `db/semantic_layer.yaml`: table/column meanings, canonical KPI formulas, and explicit out-of-scope data limits (no cost/margin, no contact/complaint history).
2. **SQL Guardrail Layer (`agent/guardrails.py`):**
   - `sqlglot` AST validation: permits strictly a single `SELECT` or `WITH ... SELECT` statement; blocks DDL/DML (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `COPY`, stacked `;` queries), blocks system catalog access, and injects `LIMIT 200` if omitted.
3. **Tool-Calling AI Analyst Agent (`agent/`):**
   - Built with `LangGraph` (or `PydanticAI`) + Gemini API Free Tier / GitHub Models (configurable via `.env`).
   - Flow: `Scope & Safety Router` (English + Bangla/Banglish; refuses profit-margin / PII / prompt-injection queries) → `Semantic Context Builder` → `Structured SQL Generator` → `Guardrail + Read-Only Executor` (up to 2 self-correction retries on SQL error) → `Grounded Answer + Plotly Chart Synthesizer` (displays SQL, preview table, chart, and caveats).
4. **API & Interactive UI (`api/`, `app/`):**
   - `FastAPI` backend: `/health`, `/ask`, `/digest/weekly`.
   - `Streamlit` multi-page UI: Analyst Chat (EN + Bangla/Banglish, transparent SQL expander, auto Plotly charts, honest data-limits banner) + Evaluation Benchmark results view.
5. **Measured Evaluation Harness (`evals/`):**
   - **50-question Golden Set (`evals/golden_set.jsonl`):** 15 Easy, 15 Medium, 10 Hard (including Bangla/Banglish & 90-day cohort/RFM), and 10 Unanswerable/Adversarial (profit margin, PII, SQL injection).
   - **3-Way Ablation Study:**
     - *Baseline A:* Plain LLM + raw DDL only (no semantic layer, no retry).
     - *Baseline B:* LLM + `semantic_layer.yaml` (no retry).
     - *Full Agent:* Semantic Layer + `sqlglot` Guardrail + 2-Retry Self-Correction Loop.
   - **Metrics:** SQL Execution Success (%), Exact Result Match vs. Ground-Truth SQL (%), Unanswerable/Adversarial Refusal Accuracy (%), Average Retries, Median Latency (s), and Estimated Cost per 100 Queries.
6. **Workflow Automation & BI (`n8n/`, `metabase/`):**
   - `n8n` weekly cron workflow (`n8n/weekly_digest.json`): calls `/digest/weekly` → appends weekly KPIs to Google Sheets → sends formatted executive digest via Email/Telegram.
   - `Metabase` (via Docker) connected to the warehouse KPI views for a clean 2-page BI dashboard.

---

## 3. Target Repository Layout

```text
ai-business-analyst-agent/
├── PROJECT_SPEC.md
├── README.md
├── decision_log.md
├── docker-compose.yml
├── .env.example
├── .gitignore
├── requirements.txt
├── .github/workflows/checks.yml
├── db/
│   ├── download_and_clean.py
│   ├── load_warehouse.py
│   ├── init_readonly.sql
│   ├── kpi_views.sql
│   └── semantic_layer.yaml
├── agent/
│   ├── config.py
│   ├── guardrails.py
│   ├── db_client.py
│   ├── prompts.py
│   ├── graph.py
│   └── charts.py
├── api/
│   └── main.py
├── app/
│   └── Home.py
├── evals/
│   ├── golden_set.jsonl
│   ├── run_eval.py
│   └── results.md
├── n8n/
│   └── weekly_digest.json
├── tests/
│   ├── test_guardrails.py
│   ├── test_semantic.py
│   └── test_api.py
└── images/
```

---

## 4. Phased Task Tracker (Update `- [ ]` to `- [x]` Upon Completion)

### Phase 0: Workspace, Repo & Environment Setup
- [x] **0.1** *(Manual — User)* Create public GitHub repository `ai-business-analyst-agent` under `jahidstm` (empty, no README/license/.gitignore) and confirm creation.
- [x] **0.2** *(Agent)* Initialize git repo, verify `user.name` (`Jahid Hasan`) and `user.email` (`jahidhasanstm@gmail.com`), add `origin`, scaffold `.gitignore`, `.env.example`, `requirements.txt`, and create Python 3.13 `.venv`.
- [x] **0.3** *(Manual — User)* Create a free **Gemini API key** (Google AI Studio) or **GitHub Models PAT** (GitHub Student Developer Pack) and save it in local `.env` (never committed).
- [x] **0.4** *(Manual — User, optional until Phase 5)* Install **Docker Desktop** on Windows (required for local PostgreSQL, `n8n`, and `Metabase`; Phases 1–4 can also run immediately via the DuckDB mirror).
- [x] **0.5** *(Agent)* Commit Phase 0 scaffold (`main` branch, sole author Jahid Hasan) and push to `origin main`.

### Phase 1: Data Warehouse, KPI Views & Semantic Layer
- [x] **1.1** *(Agent)* Write `db/download_and_clean.py` to fetch UCI Online Retail II, drop 22,523 overlap rows, classify sales/cancellations/service/zero-price lines, and document cleaning rules in `decision_log.md`.
- [x] **1.2** *(Agent)* Build `db/load_warehouse.py`, `db/init_readonly.sql`, and `db/kpi_views.sql` supporting both **PostgreSQL** (`analyst_readonly` + 5s timeout) and **DuckDB** (read-only mirror).
- [x] **1.3** *(Agent)* Cross-check warehouse totals against pandas (clean sales revenue, 40.7% 90-day return rate, 68.1% Champions revenue share, 47.3% same-day reversals) and log verification in `decision_log.md`.
- [x] **1.4** *(Agent)* Author `db/semantic_layer.yaml` with table/column definitions, KPI SQL logic, and explicit out-of-scope boundaries (no cost/margin, no PII).
- [x] **1.5** *(Agent)* Run `ruff` & verification checks, commit Phase 1, merge cleanly into `main`, and push.

### Phase 2: SQL Guardrails & Security Testing
- [x] **2.1** *(Agent)* Implement `agent/guardrails.py` using `sqlglot`: single-statement `SELECT`/`WITH` validation, DDL/DML/system-schema blocklist, and automatic `LIMIT 200` enforcement.
- [x] **2.2** *(Agent)* Implement `agent/db_client.py` with read-only execution, timeout protection, and structured error capture for agent self-correction.
- [x] **2.3** *(Agent)* Write `tests/test_guardrails.py` (15+ unit tests covering SQL injection, stacked queries, `DROP`/`UPDATE`/`COPY`, CTE reads, and auto-limit) and `tests/test_semantic.py`; pass `pytest` + `ruff`.
- [x] **2.4** *(Agent)* Commit Phase 2, merge cleanly into `main`, and push.

### Phase 3: Tool-Calling AI Analyst Agent & FastAPI Backend
- [x] **3.1** *(Agent)* Implement `agent/config.py` and `agent/prompts.py` supporting English and Bangla/Banglish queries with grounded response rules.
- [x] **3.2** *(Agent)* Build `agent/graph.py` (`LangGraph` / `PydanticAI` loop): Scope & Refusal Router → Semantic Context Builder → Structured SQL Generator → Guardrail & Executor (max 2 retries) → Grounded Insight Synthesizer.
- [x] **3.3** *(Agent)* Implement `agent/charts.py` to generate clean Plotly visualizations directly from returned query rows.
- [x] **3.4** *(Agent)* Build `api/main.py` (`FastAPI`: `/health`, `/ask`, `/digest/weekly`) and API tests in `tests/test_api.py`.
- [x] **3.5** *(Agent)* Smoke-test English, Bangla/Banglish, and unanswerable ("profit margin?") queries end-to-end, commit Phase 3, merge cleanly into `main`, and push.

### Phase 4: 50-Question Golden Evaluation Suite & Ablation Study
- [ ] **4.1** *(Agent)* Create `evals/golden_set.jsonl` with 50 curated questions (15 Easy, 15 Medium, 10 Hard incl. Bangla/Banglish & cohort/RFM, 10 Unanswerable/Adversarial) and verified ground-truth SQL.
- [ ] **4.2** *(Agent)* Write `evals/run_eval.py` to benchmark Baseline A (Raw DDL), Baseline B (Semantic Layer), and Full Agent (Semantic + Guardrails + 2-Retry Loop) across Execution Success, Exact Match, Refusal Accuracy, Retries, Latency, and Cost.
- [ ] **4.3** *(Agent)* Execute the evaluation suite, inspect failure cases honestly, and publish benchmark tables & error analysis in `evals/results.md` and `decision_log.md`.
- [ ] **4.4** *(Agent)* Commit Phase 4, merge cleanly into `main`, and push.

### Phase 5: Streamlit UI, Docker Stack, n8n Automation & Metabase
- [ ] **5.1** *(Agent)* Build `app/Home.py` (Streamlit multi-page app: interactive EN/BN chat, SQL expander, data table preview, Plotly chart, caveats notice, and Evaluation Benchmark tab).
- [ ] **5.2** *(Agent)* Create `docker-compose.yml` orchestrating `postgres`, `fastapi`, `streamlit`, `n8n`, and `metabase`.
- [ ] **5.3** *(Agent + Manual User)* Build and test the `n8n` weekly KPI digest workflow (Cron → `/digest/weekly` → Google Sheets tracker → Email/Telegram brief) and export `n8n/weekly_digest.json`. *(Agent provides step-by-step Bengali instructions for OAuth/bot setup.)*
- [ ] **5.4** *(Agent + Manual User)* Connect `Metabase` to warehouse KPI views, build a clean 2-page BI dashboard, and save screenshots to `images/`.
- [ ] **5.5** *(Agent)* Commit Phase 5, merge cleanly into `main`, and push.

### Phase 6: CI/CD, Documentation, Free Deployment & Portfolio Integration
- [ ] **6.1** *(Agent)* Add `.github/workflows/checks.yml` running `ruff` and `pytest` on every push and PR.
- [ ] **6.2** *(Agent)* Write an authentic, concise `README.md` (business question, Mermaid architecture, 3-way eval benchmark table, screenshots, run instructions, $0 cost breakdown, honest limitations) and finalize `decision_log.md`.
- [ ] **6.3** *(Manual — User, guided by Agent)* Deploy the free read-only DuckDB demo on **Streamlit Community Cloud** and verify the public live URL.
- [ ] **6.4** *(Agent)* Run final `ruff` + `pytest` pass, commit Phase 6, merge cleanly into `main`, and push.
- [ ] **6.5** *(Optional — in `portfolio` workspace)* Add `ai-business-analyst-agent` project card, Case Study, screenshot, and CV bullet to `jahidstm.vercel.app`.
