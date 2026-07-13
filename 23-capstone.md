# Module 23 — Capstone: Enterprise Knowledge Assistant

## 1. Overview

**Duration:** 2–3 weeks · **Milestone 5** · **Difficulty:** Advanced

The capstone assembles every skill from this program into one production system: a multi-source RAG chatbot with an agentic reasoning layer, MCP tools, per-user access control, streaming UI, observability, CI/CD, and cloud deployment. Every project you've shipped is a building block here.

---

## 2. Business Scenario

**TechCorp AI Assistant** — an internal knowledge platform for a 500-person SaaS company. Employees ask about HR policies, engineering runbooks, product specs, and sales data. The system must:
- Answer grounded, cited questions about internal documentation.
- Query live databases for metrics and customer data.
- Use an agent layer for multi-step reasoning (cross-source questions, calculations, reports).
- Enforce per-department document access.
- Stream responses with citations.
- Be monitored, secured, evaluated, and deployed on cloud.

---

## 3. Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        TECHCORP AI ASSISTANT                        │
│                                                                     │
│  Browser (React SPA)                                                │
│    │                                                                │
│  ──┼── HTTPS ──────────────────────────────────────────────────── │
│    │                                                                │
│  nginx (TLS · rate limit · auth proxy)                              │
│    │                                                                │
│  Node.js BFF (session · streaming SSE · auth)                       │
│    │                                                                │
│  ──┼── REST / gRPC ────────────────────────────────────────────── │
│    │                                                                │
│  FastAPI AI Service                                                  │
│    ├─ SecurityGateway (Module 18)                                   │
│    ├─ LangGraph Agent Layer                                         │
│    │    ├─ Intent Classifier → { chat | search | data | report }   │
│    │    ├─ RAG Tool (Module 15 Agentic RAG)                         │
│    │    ├─ SQL Tool (Module 20 Text-to-SQL)                         │
│    │    ├─ MCP Bridge (Module 13 tools)                             │
│    │    └─ Reflection + Budget Guard                               │
│    ├─ Retrieval Layer                                               │
│    │    ├─ Qdrant (per-dept vector collections)                     │
│    │    └─ Postgres (structured data, audit logs, sessions)        │
│    └─ Observability (Module 17 tracing + cost tracking)            │
│                                                                     │
│  Ingestion Worker                                                   │
│    └─ Multi-format pipeline (Module 19) → Qdrant                   │
│                                                                     │
│  Monitoring Dashboard (Module 17) ← LangSmith traces               │
│  Eval Pipeline (Module 16) → quality reports                       │
│                                                                     │
│  CI/CD: GitHub Actions → GHCR → Cloud Deploy (Module 21–22)        │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 4. Folder Structure

```
enterprise-knowledge-assistant/
├── .github/
│   └── workflows/
│       ├── ci.yml           (test, lint, build on PR)
│       ├── cd.yml           (build+push+deploy on main)
│       ├── eval.yml         (nightly eval run)
│       └── rollback.yml     (manual)
│
├── infra/
│   ├── docker-compose.prod.yml
│   ├── nginx/nginx.conf
│   └── azure_setup.sh       (or terraform/)
│
├── ai-service/              (Python FastAPI)
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py        (pydantic-settings, all from env)
│   │   ├── security/        (Module 18: gateway, guards, audit)
│   │   ├── agent/
│   │   │   ├── graph.py     (LangGraph StateGraph)
│   │   │   ├── state.py     (TypedDict, reducers)
│   │   │   ├── nodes/       (classifier, rag_node, sql_node, reflect_node)
│   │   │   └── budget.py    (iter/token/time limits)
│   │   ├── retrieval/
│   │   │   ├── ingest.py    (Module 19 pipeline)
│   │   │   ├── retrieve.py  (Module 15 agentic retrieve)
│   │   │   └── access.py    (per-dept RBAC)
│   │   ├── sql/
│   │   │   └── text_to_sql.py  (Module 20)
│   │   ├── mcp/
│   │   │   └── bridge.py    (Module 13: connect MCP server tools)
│   │   ├── observability/
│   │   │   ├── tracing.py   (LangSmith + custom spans)
│   │   │   └── cost.py      (per-call cost logging)
│   │   └── eval/
│   │       ├── harness.py   (Module 16)
│   │       └── questions.jsonl
│
├── bff/                     (Node.js BFF)
│   ├── Dockerfile
│   ├── package.json
│   └── src/
│       ├── server.js        (Express + SSE streaming)
│       ├── auth.js          (API key + role injection)
│       └── session.js       (Redis or in-memory)
│
├── web/                     (React SPA)
│   ├── index.html
│   └── src/
│       ├── App.jsx
│       ├── Chat.jsx         (SSE-streaming chat with citation chips)
│       ├── Upload.jsx       (drag-drop ingest with progress)
│       ├── Admin.jsx        (ingest stats, eval dashboard link)
│       └── api.js
│
├── mcp-server/              (Module 13 calendar/tasks MCP server)
│   └── server.py
│
├── monitoring/              (Module 17 dashboard — reuse)
│   └── ...
│
├── eval/                    (standalone eval runner)
│   └── run_eval.py
│
├── seed/
│   ├── create_db.sql
│   ├── seed_docs/           (30+ docs across HR/Engineering/Sales)
│   └── seed.py
│
└── README.md                (the ops runbook)
```

---

## 5. Technology Stack

| Layer | Technology |
|---|---|
| LLM | Anthropic Claude (claude-sonnet-4-5 / claude-haiku-4-5-20251001 for fast ops) |
| Agent framework | LangGraph |
| Vector DB | Qdrant (Docker) |
| Relational DB | PostgreSQL 16 |
| Embeddings | sentence-transformers all-MiniLM-L6-v2 (local) |
| AI service | FastAPI + Python 3.12 |
| BFF | Node.js 20 + Express |
| Frontend | React (SPA, served by nginx) |
| MCP | FastMCP (Python) |
| Tracing | LangSmith + custom JSONL |
| Security | Module 18 SecurityGateway |
| CI/CD | GitHub Actions → GHCR |
| Deploy | Docker Compose + VPS or Azure Container Apps |

---

## 6. Step-by-Step Build Guide

### Phase 1 — Foundation (Days 1–3)
**Goal:** repo skeleton + database + seed data + basic health check.

1. Initialize monorepo; copy Dockerfiles from Modules 05, 21.
2. `seed/create_db.sql`: create `users` (id, name, email, role, departments[]), `documents` (source, type, dept, ingested_at), `queries` (Module 16 schema), `tool_calls`.
3. `seed/seed_docs/`: generate 30+ docs with an LLM: 10 HR, 10 Engineering, 10 Sales. Each file tagged with department.
4. `seed.py`: run ingestion pipeline (Module 19) + insert users.
5. `ai-service/app/main.py`: `/health`, `/ready` (check Qdrant + Postgres), `/docs`.
6. `docker-compose.prod.yml`: api, bff, qdrant, postgres, nginx. Run it; all green.

### Phase 2 — RAG Core (Days 4–6)
**Goal:** working conversational RAG with access control and citations.

1. `retrieval/ingest.py`: Module 19 multi-format pipeline → Qdrant per-department collection; hash-based incremental.
2. `retrieval/access.py`: `can_access(user, chunk_metadata) → bool`; filter at retrieval time.
3. `retrieval/retrieve.py`: Module 15 agentic pattern — query rewriting + iterative retrieve + sufficiency judge.
4. RAG prompt: grounded, cite `[source, dept, page]`, refuse off-context, temperature 0.2.
5. `/chat` endpoint: `{session_id, message, user_id}` → conversational RAG → streaming SSE.
6. `bff/src/server.js`: proxy `/chat` with SSE streaming; inject auth role from session.
7. React `Chat.jsx`: input box, message stream, citation chips.
8. Test: 15 questions from `eval/questions.jsonl`; hit rate ≥75% (Module 16 harness).

### Phase 3 — Agent Layer (Days 7–9)
**Goal:** agent handles multi-step, cross-source, and data questions.

1. `agent/state.py`:
```python
class AssistantState(TypedDict):
    messages: Annotated[list, add_messages]
    user:     dict        # {user_id, role, departments}
    plan:     list[str]   # for complex queries
    sources:  Annotated[list, operator.add]
    iterations: int
    total_tokens: int
```
2. `agent/nodes/classifier.py`: categorize intent: `{simple_rag | multi_step | data_query | report | off_topic}`.
3. `agent/nodes/rag_node.py`: wraps retrieval/retrieve.py as a LangGraph node; returns found docs + citations.
4. `agent/nodes/sql_node.py`: Module 20 text-to-sql on the seed Postgres DB; returns results + SQL.
5. `agent/nodes/reflect_node.py`: judges answer completeness against a rubric; triggers one revision if needed.
6. `agent/budget.py`: `iterations ≤ 10, tokens ≤ 8000, wall_time ≤ 60s`; enforced in conditional edge.
7. Wire the graph: `START → classify → (rag | sql | plan→fan-out | off-topic) → reflect → END`.
8. Update `/chat` to route through the agent graph.
9. Test: 5 multi-step questions ("compare our Q1 revenue to HR budget" touches both SQL + docs).

### Phase 4 — MCP + Security (Days 10–11)
**Goal:** MCP tools connected; Module 18 security layer active.

1. `mcp-server/server.py`: two tools — `list_company_events(dept)` + `get_dept_headcount(dept)` (read from Postgres; read-only connection).
2. `mcp/bridge.py`: load MCP tools via `langchain-mcp-adapters`; bind to the agent's tool list.
3. `security/`: port Module 18 SecurityGateway as middleware in FastAPI.
   - Input validator (injection patterns).
   - PII detector (pre-LLM + post-response).
   - Audit log: every query → `queries` table.
   - Rate limiter: 60 req/min per user.
4. Test injection: 10 attack cases from Module 18 tests — all must fail.
5. Test access control: user with `departments=['hr']` cannot retrieve engineering docs.

### Phase 5 — Observability + Eval (Days 12–13)
**Goal:** full visibility + automated quality measurement.

1. `observability/tracing.py`: `@traceable` on every agent node; tag with user_id, session_id, intent.
2. `observability/cost.py`: log `{ts, node, model, input_tok, output_tok, cost_usd}` per node.
3. `monitoring/`: wire Module 17 dashboard to read LangSmith + local JSONL.
4. `eval/harness.py` (Module 16): 30-question eval set covering all intent types; report:
   - Retrieval hit@5: target ≥80%.
   - Faithfulness (RAGAS or DIY judge): target ≥0.82.
   - SQL accuracy (manual): target ≥70%.
   - Security pass rate: 100% on 10 attack cases.
5. Nightly GitHub Actions eval job → report to `eval/reports/`.

### Phase 6 — Frontend Polish + UX (Day 14)
**Goal:** demo-ready UI.

1. `web/Chat.jsx`: streaming citations (click-to-expand source), thinking indicator during agent runs, "from [dept]" source badges, copy-answer button.
2. `web/Upload.jsx`: drag-drop → POST `/ingest` → progress bar → "added N chunks" confirmation.
3. `web/Admin.jsx`: chunk counts by dept, last ingest time, eval score cards, cost/day widget.
4. Mobile-responsive layout (Tailwind or plain CSS).

### Phase 7 — CI/CD + Deployment (Days 15–18)
**Goal:** automated pipeline; running in the cloud.

1. `ci.yml`: pytest + ruff + `docker build --check` on every PR; block merge on failure.
2. `cd.yml`: push to main → build all images → push to GHCR with SHA tag → SSH/CLI deploy to VPS or Azure Container Apps.
3. `eval.yml`: nightly at 02:00 UTC → run eval harness → post Slack summary → fail the run if faithfulness drops >0.05.
4. `rollback.yml`: manual trigger with `prev_sha` input.
5. `infra/nginx.conf`: rate limiting 60/min, TLS, `/api` proxy, `/` static React.
6. Cloud deploy: Azure Container Apps (or VPS with compose) with Key Vault secrets.
7. Smoke test in CI: after deploy, `curl /health /ready` + one `/chat` call → must pass.

### Phase 8 — Documentation (Days 19–21)
**Goal:** a portfolio artifact that earns an interview.

1. `README.md` as a real ops runbook:
   - Architecture diagram (ASCII or Mermaid).
   - Quick start (3 commands).
   - Environment variables table.
   - Deploy + rollback procedure.
   - Eval results table (with actual numbers).
   - Security posture (threats → mitigations table from Module 18).
   - Known limitations and roadmap.
2. `docs/architecture.md`: deep-dive per layer with design decisions.
3. `docs/eval_report.md`: auto-generated by `eval/harness.py`.
4. Demo video / GIF: record a 2-min walk-through hitting all four intent types.

---

## 7. Source Code Samples

### 7.1 LangGraph agent graph (core of the system)
```python
# ai-service/app/agent/graph.py
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from .state import AssistantState
from .nodes import classifier, rag_node, sql_node, reflect_node, off_topic_node
from .budget import budget_guard

def build_agent():
    g = StateGraph(AssistantState)
    g.add_node("classify",  classifier.run)
    g.add_node("rag",       rag_node.run)
    g.add_node("sql",       sql_node.run)
    g.add_node("reflect",   reflect_node.run)
    g.add_node("off_topic", off_topic_node.run)

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", _route_intent, {
        "rag":       "rag",
        "data":      "sql",
        "off_topic": "off_topic",
    })
    g.add_edge("rag",  "reflect")
    g.add_edge("sql",  "reflect")
    g.add_conditional_edges("reflect", budget_guard, {
        "done": END,
        "rag":  "rag",    # retry with refined query
    })
    g.add_edge("off_topic", END)

    return g.compile(checkpointer=MemorySaver())

def _route_intent(state: AssistantState) -> str:
    return state.get("intent", "rag")
```

### 7.2 Streaming chat endpoint
```python
# ai-service/app/main.py (excerpt)
from fastapi.responses import StreamingResponse
import json, asyncio

@app.post("/chat")
async def chat(req: ChatRequest, user: User = Depends(get_current_user)):
    agent = get_agent()
    config = {"configurable": {"thread_id": req.session_id},
              "metadata": {"user_id": user.id}}

    async def event_stream():
        async for event in agent.astream_events(
            {"messages": [("user", req.message)], "user": user.dict()},
            config=config, version="v2"):
            if event["event"] == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
                yield f"data: {json.dumps({'type':'token','text':chunk.content})}\n\n"
            elif event["event"] == "on_chain_end" and event["name"] == "reflect":
                sources = event["data"]["output"].get("sources", [])
                yield f"data: {json.dumps({'type':'sources','items':sources})}\n\n"
        yield f"data: {json.dumps({'type':'done'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
```

### 7.3 Multi-format ingest endpoint
```python
@app.post("/ingest")
async def ingest(file: UploadFile, dept: str = Form(...),
                 user: User = Depends(require_role("admin","hr_admin"))):
    if dept not in user.departments and "admin" not in user.roles:
        raise HTTPException(403, "Cannot ingest to a department you don't belong to")
    content = await file.read()
    path = f"/tmp/{file.filename}"
    open(path, "wb").write(content)
    docs = load_document(path)                   # Module 19
    chunks_added = ingest_pipeline(docs, dept)   # clean→chunk→embed→upsert
    return {"filename": file.filename, "dept": dept, "chunks": chunks_added}
```

---

## 8. Testing

### Unit tests
- `test_security.py`: 10 injection cases, 5 PII cases — all must pass.
- `test_access_control.py`: cross-dept retrieval blocked.
- `test_loaders.py`: one test per document format (Module 19).
- `test_sql.py`: 5 text-to-SQL queries with known correct SQL.
- `test_chunker.py`: chunk size bounds, overlap, boundary preservation.

### Integration tests
- `test_chat_rag.py`: `/chat` with 5 questions; assert answer contains expected citation.
- `test_chat_sql.py`: `/chat` with data question; assert answer contains a number from the DB.
- `test_ingest.py`: upload PDF → query for content within 30s.

### Eval harness (Module 16)
Run: `python eval/run_eval.py --set eval/questions.jsonl --output eval/reports/`
Output: `{hit_at_5, faithfulness, answer_relevancy, sql_accuracy, security_pass_rate, avg_cost_per_query}`.

---

## 9. Security Checklist (from Module 18)
- [x] Input validator on all user inputs.
- [x] Structural isolation (XML delimiters) in RAG prompts.
- [x] PII scan before LLM and after response.
- [x] Per-dept access control on every retrieval call.
- [x] Tool allowlist in agent executor.
- [x] Read-only DB connections for SQL tool.
- [x] Rate limiting (60 req/min/user).
- [x] Audit log: every query with user, ts, input_hash.
- [x] Secrets in Key Vault / env injection, not files.
- [x] MCP server: read-only tools, param validation, sandboxed to allowed tables.

---

## 10. Observability Checklist (from Module 17)
- [x] LangSmith tracing on all agent nodes.
- [x] Cost logged per node and per session.
- [x] p95 latency tracked per intent type.
- [x] Nightly eval with Slack report.
- [x] Alert on faithfulness drop >0.05 or cost spike >2×.
- [x] Error rate tracked; alert >5%.
- [x] Monitoring dashboard (Module 17, reused).

---

## 11. Expected Outputs

**Functional:**
- HR policy questions answered from HR docs (not accessible by Sales users).
- "What is our Q1 revenue vs headcount?" → SQL + RAG cross-source answer with citations.
- "Search our engineering runbooks for Kubernetes" → agentic retrieval with rewriting.
- Off-topic ("what's the weather?") → graceful refusal.
- Streaming response with live citation chips.

**Eval targets:**
| Metric | Target |
|---|---|
| Retrieval hit@5 | ≥ 80% |
| Faithfulness (RAGAS) | ≥ 0.82 |
| Answer relevancy | ≥ 0.80 |
| SQL accuracy | ≥ 70% |
| Security pass rate | 100% |
| Avg cost/query | < $0.02 |

**Portfolio:**
- Public GitHub repo with green CI badge.
- Demo GIF/video in README.
- Eval report with actual numbers.
- Ops runbook in README.

---

## 12. Common Errors & Fixes

| Error | Fix |
|---|---|
| Agent iterates on failing SQL tool | per-step retry cap (2); return error as string |
| Citation page numbers wrong | metadata bug — add `page` to every chunk's metadata |
| Cross-dept retrieval not blocked | access.py must filter BEFORE embedding similarity, not after |
| SSE stream drops mid-response | nginx `proxy_buffering off` + `proxy_read_timeout 120s` |
| Qdrant data lost on redeploy | named volume in compose; backup before any data migration |
| LangSmith rate limit on eval | batch requests; add 0.5s sleep between eval items |
| MCP server not reachable from api container | use container name, not localhost; verify compose network |

---

## 13. Enhancements (post-milestone)
- User feedback loop: 👍/👎 on every answer → feeds Module 16 eval dataset.
- Fine-tuning experiment: use query+answer logs to fine-tune a faster model for the classifier node.
- Multi-language: detect language, embed + retrieve language-tagged chunks, answer in user's language.
- SharePoint / Confluence connector (Module 19 extension).
- Azure deployment variant (Module 22 provider abstraction).
- Mobile app wrapper (React Native).
- A/B model testing: 10% of traffic to claude-haiku-4-5-20251001, measure quality vs cost.

---

## 14. Milestone 5 ✅ — You Have Built an Enterprise AI System

Tag the repo `milestone-5`. Add this to your portfolio:
- GitHub repo link (with the green CI badge).
- Demo video / GIF.
- Eval report (real numbers).
- Architecture diagram.

**What you can now do:**
- Design and ship production RAG systems with agentic retrieval.
- Build LangGraph agents with tools, memory, reflection, and guardrails.
- Apply security, observability, evaluation, and CI/CD to AI systems.
- Work across Python/Node/React for full-stack AI engineering.
- Deploy on cloud platforms (Azure, AWS, self-hosted).
- Speak the language of AI engineering in interviews: metrics, failure modes, trade-offs.

---

## 15. Suggested Study Resources (to go deeper)
- Anthropic documentation: docs.anthropic.com
- LangGraph documentation: python.langchain.com/docs/langgraph
- RAGAS: docs.ragas.io
- OWASP LLM Top 10: owasp.org/www-project-top-10-for-large-language-model-applications
- Qdrant documentation: qdrant.tech/documentation
- Azure AI documentation: learn.microsoft.com/azure/ai-services
- The Building Blocks of AI Agents (Anthropic blog)

---

**Congratulations. You are now an AI Engineer.**
