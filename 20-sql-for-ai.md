# Module 20 — SQL for AI

## 1. Learning Objectives
Write SQL confidently for data retrieval and AI pipelines · understand schema design for AI applications · build a text-to-SQL pipeline · combine SQL with semantic search (hybrid retrieval) · ship a natural-language AI data analyst.

## 2. Estimated Study Time
4–6 days (~12 h).

## 3. Prerequisites
Module 09 (RAG fundamentals), Module 13 (MCP/tool calling basics).

---

## 4. Theory

### 4.1 Why SQL for AI engineers
AI apps almost always touch a database: user sessions, document metadata, usage logs, feedback, cost tracking, evaluation results. And the highest-value AI use case in most enterprises is **text-to-SQL** — letting non-technical users query their own data with natural language. If you can't read and write SQL, you can't build or debug either.

### 4.2 SQL foundations for AI work
```sql
-- The SELECT anatomy: what, from where, filtered how, grouped how, sorted, capped
SELECT customer_id, COUNT(*) as orders, SUM(total) as revenue
FROM   orders
WHERE  created_at >= '2026-01-01'
  AND  status = 'completed'
GROUP  BY customer_id
HAVING revenue > 1000
ORDER  BY revenue DESC
LIMIT  20;

-- JOINs: combine tables on a shared key
SELECT c.name, c.email, COUNT(o.id) as order_count
FROM   customers c
LEFT JOIN orders o ON c.id = o.customer_id  -- all customers, even those with no orders
GROUP BY c.id, c.name, c.email;

-- Subquery / CTE (Common Table Expressions) — break complex queries into named steps
WITH monthly_revenue AS (
    SELECT DATE_TRUNC('month', created_at) as month,
           SUM(total) as revenue
    FROM   orders WHERE status = 'completed'
    GROUP  BY 1
)
SELECT month, revenue,
       revenue - LAG(revenue) OVER (ORDER BY month) as mom_change
FROM   monthly_revenue;
```
For AI metadata stores: always index on `source_id`, `user_id`, `created_at`, `session_id`.

### 4.3 Schema design for AI applications
```sql
-- Minimal schema for a RAG system's audit layer
CREATE TABLE queries (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id  TEXT NOT NULL,
    user_id     TEXT NOT NULL,
    query       TEXT NOT NULL,
    rewritten   TEXT,
    answer      TEXT,
    latency_ms  INTEGER,
    input_tok   INTEGER,
    output_tok  INTEGER,
    cost_usd    NUMERIC(10,6),
    feedback    SMALLINT,  -- -1 / 0 / 1
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE retrieved_chunks (
    id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_id   UUID REFERENCES queries(id),
    chunk_id   TEXT,            -- vector DB ID
    source     TEXT,
    score      NUMERIC(5,4),
    rank       SMALLINT
);
```

### 4.4 Text-to-SQL pipeline
How it works: you provide the schema (table names, columns, data types, row counts, samples) in the prompt; the model generates SQL; you execute it read-only and return results.
```
Natural language query
    → Schema context builder (inject DDL + sample data)
    → LLM → SQL string
    → SQL validator (parse, SELECT-only check)
    → Execute (read-only connection, LIMIT enforced)
    → Results → LLM → natural-language explanation
```
Key detail: **schema context is everything** — models write far better SQL when they've seen `DESCRIBE table` output and 3 sample rows. The richer the context, the fewer LLM retries.

### 4.5 Self-correction loop for SQL
SQL fails syntactically or semantically. Build a retry loop:
```python
def text_to_sql(question, retries=2):
    ctx = build_schema_context()
    sql = llm_generate_sql(question, ctx)
    for attempt in range(retries + 1):
        try:
            validate_sql(sql)          # reject non-SELECT; parse for syntax
            results = db.execute(sql)
            return sql, results
        except Exception as e:
            if attempt == retries: raise
            sql = llm_fix_sql(question, sql, str(e), ctx)
```

### 4.6 Hybrid retrieval: SQL + vector search
Best of both worlds: structured filters from SQL + semantic similarity from vectors. Pattern:
1. Extract structured constraints from the query (date range, category, user).
2. Run the SQL filter to get a candidate `chunk_ids` list.
3. Run the vector query with a `where chunk_id IN (...)` filter.
4. Optionally: re-rank fused results.
This is the production pattern for "find the most relevant support docs from Q3 2026 for enterprise customers".

---

## 5. Examples

### Example 1 — Dynamic schema context builder
```python
import sqlite3, json

def build_schema_context(db_path: str) -> str:
    with sqlite3.connect(db_path) as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        parts = []
        for (name,) in tables:
            cols = conn.execute(f"PRAGMA table_info({name})").fetchall()
            sample = conn.execute(f"SELECT * FROM {name} LIMIT 3").fetchall()
            count  = conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            parts.append(
                f"Table: {name} ({count} rows)\n"
                f"Columns: {', '.join(c[1]+':'+c[2] for c in cols)}\n"
                f"Sample: {json.dumps(list(map(list, sample[:2])))}")
    return "\n\n".join(parts)
```

### Example 2 — Text-to-SQL with self-correction
```python
TEXT_TO_SQL_PROMPT = """You are a SQL expert using SQLite.
Schema:
{schema}

Generate a SELECT query to answer: {question}
Rules: SELECT only, LIMIT 100, use COALESCE for nulls.
Return ONLY the SQL, no markdown, no commentary."""

FIX_SQL_PROMPT = """Fix this SQLite query.
Error: {error}
Original query: {sql}
Schema: {schema}
Return ONLY the corrected SQL."""

def generate_sql(question: str, schema: str) -> str:
    return llm_invoke(TEXT_TO_SQL_PROMPT.format(schema=schema, question=question))

def fix_sql(sql: str, error: str, schema: str, question: str) -> str:
    return llm_invoke(FIX_SQL_PROMPT.format(sql=sql, error=error, schema=schema))
```

### Example 3 — SQL query result → natural language explanation
```python
EXPLAIN_PROMPT = """The user asked: {question}
We ran this SQL: {sql}
Results (first 20 rows): {results}
Explain the results in plain language. Be specific with numbers."""

def explain_results(question, sql, results):
    return llm_invoke(EXPLAIN_PROMPT.format(
        question=question, sql=sql, results=json.dumps(results[:20])))
```

---

## 6. Exercises
1. Write SQL to find the top 5 customers by total spend and the date of their last order.
2. Build the schema context builder (Example 1) on your Module 13 demo DB; read it — how would you improve it?
3. Run text_to_sql on 5 questions; identify which question types fail most; analyze the prompts.
4. Write the hybrid retrieval function: SQL candidate filter → vector search with ID filter.
5. Benchmark: schema context with vs without sample rows — measure SQL correctness on 10 queries.

## 7. Quiz
1. Why is schema context critical for text-to-SQL?
2. What does the self-correction loop use as the error signal?
3. Why only allow SELECT queries?
4. What does a CTE improve vs a nested subquery?
5. When should you choose SQL retrieval vs vector retrieval?

<details><summary>Answers</summary>
1. Models infer column semantics from names/types/samples; without it they guess and generate syntactically valid but semantically wrong SQL. 2. The exception/error message from the DB engine — real feedback, not vague. 3. Safety — prevents data modification through injection or model error. 4. Readability, debuggability, and reuse within the same query; optimizers treat them similarly. 5. SQL for structured/aggregate/filter queries (metrics, counts, date ranges); vector for semantic/conceptual search on unstructured text.
</details>

## 8. Interview Questions
1. Design a text-to-SQL system for a 50-table enterprise DW — handling ambiguous column names, cross-schema queries, and access control.
2. The model generates SQL that returns wrong results (but runs without error) — debugging approach.
3. Hybrid retrieval: SQL + semantic search — design the full pipeline.
4. How do you prevent SQL injection from model-generated queries?

## 9. Hands-On Lab (60 min)
Build Example 2 on the Module 13 demo DB (seed if needed). Run 8 natural-language questions; inspect the SQL; run the 3-question self-correction test by deliberately giving a bad schema description and observing failure + retry.

---

## 10. Project 1 — Concept Demo: Query Database with Natural Language (15–30 min)
CLI tool: input a natural language question → show generated SQL → show results → show natural language explanation. Hard-coded schema for the Module 13 demo DB. **Expected:** "who are the top 3 customers?" → clean SQL → result → explanation. **Enhancement:** stream the explanation; show SQL syntax-highlighted in the terminal.

## 11. Project 2 — Mini Project: Text-to-SQL App (1–3 h)
**Objective:** FastAPI text-to-SQL endpoint with schema awareness, correction loop, and a minimal query UI.
**Scenario:** give analysts a plain-English interface to the sales database.
```
text-to-sql-app/
├── api/ (main.py: /ask, /schema, /history; sql_engine.py; schema_builder.py)
├── db/ (sales.db seeded with customers/orders/products)
├── web/index.html   (question box, SQL panel, results table)
└── README.md        (example Q&A + known limitations)
```
Features:
- `/ask {question}` → `{sql, results, explanation, corrected: bool}` with logging to `queries` table.
- `/schema` → rendered schema for power users.
- `/history` → last 20 successful queries with their SQL (learns from what worked).
**Expected output:** 10 test questions answered; ≥7 correct first-try; 2+ caught by self-correction; ≤1 failure.
**Common errors:** model hallucinating column names (fix: include column list verbatim in prompt); LIMIT missing from aggregation queries (always inject `LIMIT 100`).
**Enhancements:** favorite/save queries; SQL syntax highlighting in UI; export results to CSV.

## 12. Project 3 — Portfolio Project: AI Data Analyst (1–2 days)
**Objective:** an autonomous analyst agent that answers complex multi-step data questions, generates charts, and writes narrative summaries — connecting natural language to real databases at production quality.
**Scenario:** BI team needs a self-serve analyst bot that works on their actual SQLite/Postgres data.

**Architecture**
```
User → FastAPI /analyze → LangGraph analyst agent
    → tools: { run_sql (read-only), plot_chart (returns image path),
               search_docs (vector KB for context), calculate }
    → planner: decompose question into steps
    → per-step: generate SQL / chart / text
    → synthesizer: narrative report with embedded charts
    → ReportStore: {question, plan, steps, charts, summary, cost}
    [React UI: chat + report viewer + chart display + query history]
```
```
ai-data-analyst/
├── docker-compose.yml  (api, qdrant, sqlite)
├── api/ (agent/, tools/, report_store.py, main.py)
├── web/ (chat + report panel + chart viewer)
└── README.md           (5 example complex queries with outputs)
```
**Build guide:**
1. Tools: `run_sql` (read-only, row+size capped, self-correcting, audit-logged), `plot_chart(sql, chart_type)` (execute SQL, matplotlib/plotly chart → save to `charts/` → return path), `search_docs` (vector KB over your business glossary and data dictionary).
2. Planner node decomposes complex queries ("how has MoM revenue trended and which products drive it?") into ordered steps.
3. Each step: an executor node selecting the right tool; results accumulate in state.
4. Synthesizer writes a 300-word narrative with `![chart](path)` references; saves full report.
5. API: `POST /analyze {question}` → starts analysis, returns report_id; `GET /report/{id}` streams the report; `GET /charts/{filename}`.
6. README: 5 complex example Q&A with screenshots of the report output.
**Expected output:** "Analyze our Q1 2026 sales performance vs Q1 2025 with product breakdown" → multi-step execution → narrative report with 2 charts, cited SQL, and a summary paragraph.
**Common errors:** charts with empty data (validate SQL results before plotting); agent looping on failed SQL (cap retries per step); context window overflow from long result sets (summarize large results before passing to synthesizer).
**Enhancements:** Postgres support via config; scheduled weekly report generation; export to PDF; user-specific data-access control (Module 18 pattern).

## 13. Assignment
Push all three. README of the data analyst must include the 5 example queries + output images and a table of SQL accuracy by question complexity level.

## 14. Best Practices
Schema context is the biggest quality lever · include sample rows · retry with DB error messages · always SELECT-only read-only · cap rows returned · hybrid SQL+vector for mixed queries · log every generated SQL for debugging.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Minimal schema context | Tables + columns + types + samples + counts |
| No self-correction loop | Retry with error message |
| Raw SQL execution without SELECT check | Validate before execute |
| Returning full result sets to LLM | Cap + summarize large results |
| No query history | Log to queries table; it's your debugging lifeline |

## 16. Summary
SQL is non-negotiable for AI engineers. Text-to-SQL — schema context + generation + self-correction + explanation — unlocks natural-language analytics. Hybrid SQL+vector retrieval is the production pattern for mixed structured/unstructured knowledge bases.

## 17. Next Module Preparation → `21-deployment.md`
Your AI system works locally. Tomorrow: make it run in production for real users. `docker compose up` is dev; you need health checks, environment configs, and a deploy pipeline. Review your Module 05 Dockerfiles.
