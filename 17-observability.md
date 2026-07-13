# Module 17 — Observability

## 1. Learning Objectives
Trace LLM applications end-to-end with LangSmith · monitor latency, cost, errors · log structured events for debugging and alerting · build a cost dashboard · understand what "production-ready" AI observability looks like.

## 2. Estimated Study Time
4–5 days (~10 h).

## 3. Prerequisites
Modules 10–14 (you trace what you've built).

---

## 4. Theory

### 4.1 Why AI observability is different
Traditional observability: `requests/sec, error rate, p99 latency`. AI adds:
- **What prompt was sent?** (you need to debug model behavior)
- **What did the model return?** (was it correct, faithful, safe?)
- **How many tokens?** (cost is a primary metric)
- **Which tools were called?** (agent path reconstruction)
- **Which retrieval chunks?** (RAG debugging)
- **End-to-end latency per stage** (which node is slow?)

The standard trio: **Traces** (full request tree) + **Metrics** (aggregated KPIs over time) + **Logs** (structured events).

### 4.2 LangSmith — the default AI tracing layer
Free to start; traces every LangChain/LangGraph call automatically with one env-var:
```bash
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY=...
export LANGCHAIN_PROJECT=my-ai-app
```
Every `chain.invoke()` / `agent.invoke()` / `llm.invoke()` now generates a trace visible at smith.langchain.com: prompt, response, latency per node, token usage, metadata tags, feedback scores. Zero code changes needed — you already get it for every Module 10–15 project.

### 4.3 Adding custom spans and metadata
```python
from langsmith import traceable, Client

@traceable(name="retrieve_and_rank", metadata={"version": "v2"})
def retrieve(query, dept=None):
    docs = vector_store.similarity_search(query, filter={"dept": dept})
    return docs

# Attach run-time metadata
from langsmith.run_helpers import get_current_run_tree
rt = get_current_run_tree()
if rt:
    rt.metadata["doc_count"] = len(docs)
    rt.metadata["user_id"] = user_id
```
Tag traces by: user_id, session_id, query_type, feature_flag — enables slicing dashboards by segment.

### 4.4 Structured logging (your own layer)
Even without LangSmith, structured logging is the baseline:
```python
import logging, json
logger = logging.getLogger("ai.ops")

def log_llm_call(model, prompt_tokens, completion_tokens, latency_ms, endpoint):
    logger.info(json.dumps({
        "event": "llm_call",
        "model": model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": round(latency_ms),
        "cost_usd": (prompt_tokens * 3 + completion_tokens * 15) / 1e6,
        "endpoint": endpoint,
    }))
```
JSONL is queryable with `jq`, importable into any analytics tool, and the cheapest long-term store.

### 4.5 Key metrics to track
| Metric | Why |
|---|---|
| p50/p95/p99 latency per stage | "Where is it slow?" |
| Cost per request, per day | Budget and anomaly detection |
| Error rate by type | Systematic vs transient failures |
| Token usage distribution | Catching runaway prompts |
| Cache hit rate (if caching) | Efficiency |
| Eval scores over time | Quality regression (Module 16) |
| Tool call distribution (agents) | Which tools dominate |
| Retrieval score distribution | RAG health |

### 4.6 Alerting
Trigger on: cost spike (>2× daily avg), error rate spike (>5%), latency p99 breaching SLO (>5s), eval score drop (>10%). Alert to Slack/PagerDuty via webhook. Build alerts *before* you need them.

### 4.7 Cost management
```python
# Cost guard in every LLM wrapper
MAX_INPUT = 8000  # tokens
def safe_complete(prompt, max_tokens=800):
    estimated_in = len(prompt) // 4
    if estimated_in > MAX_INPUT:
        raise ValueError(f"Prompt too large: ~{estimated_in} tokens")
    r = client.messages.create(...)
    log_llm_call(...)
    return r
```
Caching: exact-match semantic caching via a vector store (same query ≈ same embedding) can cut 20–60% of repeat LLM calls in production. Redis + an embedding lookup is the standard pattern.

---

## 5. Examples

### Example 1 — SDK-level logging without LangSmith
```python
import time, anthropic
client = anthropic.Anthropic()

def create_with_observability(model, messages, max_tokens, **kwargs):
    start = time.monotonic()
    try:
        resp = client.messages.create(model=model, messages=messages,
                                      max_tokens=max_tokens, **kwargs)
        log_llm_call(model=model,
                     prompt_tokens=resp.usage.input_tokens,
                     completion_tokens=resp.usage.output_tokens,
                     latency_ms=(time.monotonic()-start)*1000,
                     endpoint=kwargs.get("endpoint","unknown"))
        return resp
    except Exception as e:
        logger.error(json.dumps({"event":"llm_error","error":str(e),"model":model}))
        raise
```

### Example 2 — Attaching feedback (thumbs up/down) to LangSmith runs
```python
from langsmith import Client
ls_client = Client()

# After showing the user a response:
def record_feedback(run_id: str, helpful: bool):
    ls_client.create_feedback(run_id, key="helpful",
                              score=1.0 if helpful else 0.0)
```
This feeds your Module 16 eval loop with real user signals.

### Example 3 — Cost aggregation from JSONL logs
```python
import json, datetime
today = datetime.date.today().isoformat()
costs = [json.loads(l)["cost_usd"] for l in open("app.jsonl")
         if json.loads(l).get("event")=="llm_call"
         and json.loads(l).get("ts","").startswith(today)]
print(f"Today's LLM spend: ${sum(costs):.4f}  Calls: {len(costs)}")
```

---

## 6. Exercises
1. Set `LANGCHAIN_TRACING_V2=true`; run your Module 14 agent on 3 queries; explore the traces in LangSmith (find the longest step, the most expensive, one that failed).
2. Add `@traceable` to your Module 09 RAG pipeline; compare the trace depth.
3. Implement the JSONL logger in Example 1; run 20 calls; query the log for total cost and max latency.
4. Write a daily cost report function: total spend, costliest endpoint, most-called model.
5. Deliberately send a 12,000-token prompt past your guard; verify it raises before the API call.

## 7. Quiz
1. Three things AI observability captures that APM tools miss?
2. Zero-code tracing in LangChain — how?
3. What is semantic caching?
4. Name two metrics that alert on cost problems.
5. Why attach user_id to traces?

<details><summary>Answers</summary>
1. Exact prompt+response, token cost per call, tool-call path / retrieval chunks. 2. LANGCHAIN_TRACING_V2=true + LANGCHAIN_API_KEY — all invokes auto-traced. 3. Caching LLM responses by embedding-similarity of the query so near-duplicate questions hit the cache. 4. Cost per request (per-call anomaly) and daily total vs avg (budget drift). 5. Enables per-user cost analysis, debugging user-specific failures, and GDPR right-to-erasure.
</details>

## 8. Interview Questions
1. Design the observability stack for a production RAG chatbot (traces, metrics, alerts, costs, quality).
2. Your LLM spend tripled overnight — debugging process.
3. How would you implement semantic caching for a high-traffic Q&A endpoint?
4. A customer complains an answer was wrong last Tuesday. How do you reconstruct what happened?

## 9. Hands-On Lab (45 min)
Enable LangSmith, run the Module 14 agent, inspect traces. Then add the JSONL logger from Example 1 to your Module 03 FastAPI service and run 10 calls; print the cost report from Example 3.

---

## 10. Project 1 — Concept Demo: Trace LLM Calls (15–30 min)
Add LangSmith tracing (one env-var) to your Module 10 multi-tool assistant; run 5 queries. Go to smith.langchain.com and find: (a) which query cost most, (b) which tool was called most, (c) one trace with an error. Screenshot these for the README. **Enhancement:** add `@traceable` to the raw retriever so it appears as a separate span.

## 11. Project 2 — Mini Project: LangSmith Monitoring Dashboard (1–3 h)
**Objective:** pull LangSmith data via its SDK and display a daily summary — bridging external tracing with your own reporting.
```
langsmith-monitor/
├── report.py         # fetch last 24h runs via Client.list_runs, aggregate
├── metrics.py        # latency percentiles, token totals, error rate, cost
├── alert.py          # Slack webhook if cost >$X or error_rate >Y%
└── README.md
```
```python
from langsmith import Client
runs = list(Client().list_runs(project_name="my-ai-app",
    start_time=datetime.now()-timedelta(days=1)))
# aggregate: total_cost, median_latency, p95_latency, error_rate, top_endpoints
```
Schedule with cron or a GitHub Actions daily workflow.
**Expected output:** `python report.py` prints a clean daily ops summary and fires a Slack message if thresholds exceeded.
**Common errors:** LangSmith API rate limits when fetching thousands of runs (page with limit+offset); cost computation differences (use your logged tokens × price, not LangSmith's display).
**Enhancements:** compare today vs 7-day avg; per-model breakdown; weekly trend graph via matplotlib.

## 12. Project 3 — Portfolio Project: AI Monitoring Platform (1–2 days)
**Objective:** self-contained monitoring stack: LangSmith traces + your own JSONL logs + a live dashboard with alerting.
**Scenario:** ops team needs a single pane of glass for their AI system's health.

**Architecture**
```
AI App (traces → LangSmith, logs → JSONL)
    → FastAPI poller (pulls LangSmith API + reads JSONL every 60s)
    → metrics store (in-memory time-series or SQLite)
    → React dashboard: {cost/day, latency p95, error%, eval score, top tools, active alerts}
    → alert engine → Slack webhook
```
```
ai-monitoring-platform/
├── docker-compose.yml
├── monitor-api/ (poller.py, metrics.py, alert_engine.py, main.py)
├── web/ (dashboard: metric cards, trend charts, alert badge, run explorer)
└── README.md
```
**Build guide:**
1. Poller runs every 60s: fetch LangSmith runs → aggregate → update SQLite `metrics` table; also parse `app.jsonl`.
2. API endpoints: `/metrics/current`, `/metrics/history?hours=24`, `/runs/recent?limit=20`, `/runs/{id}` (proxy to LangSmith detail), `/alerts/active`.
3. Alert engine: compare current window to 24h baseline; fire if thresholds breached; deduplicate (don't re-fire same alert within 1h); POST to Slack.
4. Dashboard: live poll every 30s; sparklines (recharts/chart.js); alert badge with dismissal; run table with click-to-expand trace (fetch from LangSmith).
5. README: alert threshold config table, screenshot, architecture diagram.
**Expected output:** run any project from Modules 10–15; the dashboard shows real traces within 60s; generate an error → alert fires.
**Common errors:** LangSmith API key rate limit (60s polling interval, cache results); CORS blocking dashboard fetch (add FastAPI CORS middleware).
**Enhancements:** user-feedback correlation (thumbs from Example 2 → quality trend); anomaly detection on cost (z-score); mobile-responsive layout.

## 13. Assignment
Push all three. README must include: one real production insight the dashboard revealed (latency hotspot, unexpected cost, error pattern) during your own testing.

## 14. Best Practices
Trace every LLM call · log tokens and cost everywhere · tag with user_id and session_id · alert before the bill arrives · semantic cache high-volume repeated queries · store enough to replay/debug any call.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Print-debugging LLM apps | Structured JSON logging + tracing |
| No cost tracking until the bill | Log tokens per call from day 1 |
| Manual prod debugging | Trace IDs linkable to user reports |
| Alerting only on errors | Cost and quality metrics too |

## 16. Summary
Full-stack AI observability = LangSmith traces (what happened) + structured logs (what it cost) + metrics (aggregated KPIs) + alerts (catch it before users do). Your apps now tell you everything when they misbehave.

## 17. Next Module Preparation → `18-ai-security.md`
You've been building with trust. Next module assumes adversaries. Read the OWASP LLM Top 10 (owasp.org/www-project-top-10-for-large-language-model-applications) as pre-reading.
