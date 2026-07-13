# Module 15 — Agentic RAG

## 1. Learning Objectives
Identify the failure modes of naive RAG that agentic patterns fix · implement query planning and multi-step retrieval · add iterative self-correction over retrieval · understand CRAG and adaptive retrieval · build a multi-source agentic RAG system.

## 2. Estimated Study Time
5–7 days (~13 h).

## 3. Prerequisites
Modules 09 (RAG), 11 (LangGraph), 12 (tools), 14 (agents).

---

## 4. Theory

### 4.1 Why naive RAG fails
Naive RAG: embed query → top-k → stuff → answer. It fails when:
- The query is **multi-part** ("compare policy A and policy B for contractors") — one retrieval step can't span both.
- The query is **ambiguous** ("what about the exception?" in conversation) — raw embedding retrieves garbage.
- The **first retrieval misses** — the system answers anyway instead of trying harder.
- Information **lives across sources** (internal docs + live API + database).
- The answer requires **reasoning over multiple retrieved facts**, not one passage.
Agentic RAG fixes these by letting the LLM decide *how* to retrieve, *whether* it got enough, and *what to do next*.

### 4.2 Patterns overview
```
Naive RAG:       question → embed → retrieve → answer
Query planning:  question → plan sub-questions → parallel retrieves → merge → answer
Iterative:       question → retrieve → judge sufficiency → (rephrase+retrieve)* → answer
Corrective RAG:  retrieve → judge quality → if poor: reformulate / fall back to web → answer
Agentic RAG:     question → LLM loop: (decide to retrieve / query web / read DB / compute) → answer
```

### 4.3 Query planning (decomposition + fan-out)
```python
class QueryPlan(BaseModel):
    sub_queries: list[str]   # 2-5 focused, self-contained sub-questions
    sources: list[str]       # for each: "docs" | "web" | "database"

planner = llm.with_structured_output(QueryPlan)
plan = planner.invoke(f"Break this question into sub-queries: {user_question}")
# fan out in parallel via LangGraph Send API
```
Each sub-query retrieves from the right source; answers merge in a synthesis step. Works dramatically better on comparison/multi-entity questions.

### 4.4 Iterative retrieval with sufficiency judge
```python
JUDGE_PROMPT = """Given the question and retrieved passages, answer:
1. Are the passages sufficient to answer the question? (yes/no)
2. If no: what information is still missing?
3. If no: rephrase the search query to find it."""

def retrieve_and_judge(state):
    docs = retriever.invoke(state["current_query"])
    verdict = judge_chain.invoke({"question": state["question"], "docs": docs})
    return {"docs": state["docs"] + docs,
            "sufficient": verdict.sufficient,
            "next_query": verdict.next_query,
            "attempts": state["attempts"] + 1}

def route_after_judge(state):
    if state["sufficient"] or state["attempts"] >= 3: return "generate"
    return "retrieve"
```
Bounded loop ensures it terminates; each iteration the model rephrases — dramatically better on precision-needed queries.

### 4.5 Corrective RAG (CRAG)
After first retrieval, score each document's relevance (a quick LLM or classifier call); if average score < threshold → discard and fall back to web search or a broader index. The model corrects its own retrieval path.

### 4.6 Tool-calling RAG (full agentic)
Turn retrieval into a tool alongside others:
```python
@tool
def search_docs(query: str, k: int = 4) -> str:
    """Search internal documentation. Use for policy, procedure, and product questions."""
    ...

@tool
def search_web(query: str) -> str:
    """Search the web for current information not in internal docs."""
    ...

@tool
def query_db(sql: str) -> str:
    """Query the sales database. Use for metrics and customer data questions."""
    ...
```
Now the agent decides *which* source, *when*, and *how many times*. Complex questions route to multiple sources automatically.

### 4.7 Metadata-guided retrieval
Before embedding-search, extract metadata signals from the query: date range, department, source type, author — and filter the index first. "What did we decide in Q2 2025?" → extract `{date_gte: 2025-04-01, date_lte: 2025-06-30}` → filtered search. Far more precise than unfiltered semantic similarity.

---

## 5. Examples

### Example 1 — LangGraph agentic RAG graph
```python
class RAGState(TypedDict):
    question: str
    sub_queries: list[str]
    docs: Annotated[list, operator.add]   # accumulates across iterations
    answer: str
    attempts: int

g = StateGraph(RAGState)
g.add_node("plan", plan_node)         # generates sub_queries
g.add_node("retrieve", retrieve_node) # embeds each sub_query, adds to docs
g.add_node("judge", judge_node)       # sufficient? yes→generate, no→re-retrieve
g.add_node("generate", generate_node) # grounded answer from all docs
g.add_edge(START, "plan")
g.add_edge("plan", "retrieve")
g.add_edge("retrieve", "judge")
g.add_conditional_edges("judge", route_after_judge, {"retrieve": "retrieve", "generate": "generate"})
g.add_edge("generate", END)
```

### Example 2 — Metadata extraction from query
```python
class Filter(BaseModel):
    department: str | None
    date_gte: str | None
    date_lte: str | None

def extract_filters(question: str) -> Filter:
    return llm.with_structured_output(Filter).invoke(
        f"Extract search filters from: {question}. Use null if not specified.")

f = extract_filters("What HR policies changed in the last 6 months?")
# Filter(department='HR', date_gte='2025-12-01', date_lte=None)
```

### Example 3 — Multi-source answer with provenance
```python
def generate(state: RAGState) -> dict:
    sources = "\n\n".join(
        f"[{d.metadata['source']}] {d.page_content}" for d in state["docs"])
    answer = rag_chain.invoke({"context": sources, "question": state["question"]})
    cited = [d.metadata["source"] for d in state["docs"]]
    return {"answer": answer, "sources": list(set(cited))}
```

---

## 6. Exercises
1. Take 5 questions from your Module 09 failure gallery; run them through agentic RAG; compare hit rate.
2. Write a question requiring 3 sub-queries; verify plan quality; adjust the planner's system prompt.
3. Force a sufficiency failure (ask about content NOT in your corpus); confirm the loop tries 3 rephrased versions before gracefully failing.
4. Add a web-search fallback (real or mocked) triggered when all iterations fail.
5. Build a 10-question eval comparing naive vs agentic RAG on retrieval hit rate and answer faithfulness (manual grading).

## 7. Quiz
1. Which naive-RAG failure does query planning fix?
2. What breaks if the sufficiency loop has no cap?
3. What extra step does CRAG add vs iterative RAG?
4. Why can metadata filtering outperform pure semantic search on scoped queries?
5. The LLM in agentic RAG acts as what, relative to retrieval tools?

<details><summary>Answers</summary>
1. Multi-part questions that span multiple topics/sources (one retrieve can't cover all). 2. Infinite loop → cost bomb. 3. A quality judge on retrieved docs that may discard them entirely and switch sources. 4. Structured filters eliminate entire irrelevant date/dept ranges before semantic comparison. 5. The tool-selecting orchestrator (decides when, what, and how many times to retrieve).
</details>

## 8. Interview Questions
1. A RAG system has 70% answer quality. Systematic diagnosis (not "add more data").
2. Compare flat naive RAG vs query planning vs CRAG — when would you choose each?
3. Design the retrieval strategy for a Q&A system over docs from 2018–2026 where recency matters.
4. How do you evaluate that agentic RAG outperforms naive? (eval harness, not vibes)

## 9. Hands-On Lab (60 min)
Build Example 1 end-to-end over your Module 09 corpus; stream the node transitions. Run a 2-part comparison question; observe the planning step and multi-retrieve.

---

## 10. Project 1 — Concept Demo: Multi-Step Retriever (15–30 min)
Iterative retrieve+judge loop (Example 1 minus planning): ask one query, observe rephrased re-retrieval, cap at 3. Print retrieved chunks each round. **Expected:** visible retrieval evolution. **Enhancement:** compare final doc set (all rounds) vs first-round only.

## 11. Project 2 — Mini Project: Multi-Source RAG Agent (1–3 h)
**Objective:** agent choosing between two vector collections (internal docs + a "public knowledge" collection) plus a calculator tool.
**Scenario:** analyst asking about internal metrics vs industry benchmarks.
```
multi-source-rag/
├── agent.py     # agentic loop with tools: search_internal, search_public, calculate
├── ingest.py    # two Chroma collections
├── data/        # internal_docs/ + public_facts.txt
└── README.md
```
System prompt: "Prefer internal docs for company-specific facts. Use public knowledge for industry context. Show your source selection reasoning."
**Expected:** "How does our churn rate compare to industry average?" → two searches, one calculation, cited answer.
**Common errors:** agent choosing the wrong source (fix: better tool descriptions with explicit scoping); no source attribution in final answer.
**Enhancements:** source-confidence display; CRAG quality scoring before combining.

## 12. Project 3 — Portfolio Project: Enterprise RAG with Adaptive Retrieval (1–2 days)
**Objective:** production multi-source agentic RAG: internal docs + structured DB + web fallback, with full observability and evaluation.
**Scenario:** enterprise assistant serving sales, HR, and engineering questions from different sources.

**Architecture**
```
Query → intent classifier → query planner
      → parallel fan-out to: { doc_search(dept filter) | db_query | web_search }
      → per-source quality judge → CRAG correction if needed
      → synthesizer (all sources, citations) → answer with provenance
      [LangSmith trace | eval harness | docker-compose]
```
```
enterprise-rag/
├── docker-compose.yml  (api, qdrant, postgres seed)
├── api/ (graph.py, nodes/, tools/, eval/)
├── data/ (dept_docs/, seed_db.sql)
├── eval/questions.jsonl  (20 questions, expected-source labels)
└── README.md
```
**Build guide:**
1. Three collections in Qdrant: HR, engineering, sales — each with dept metadata.
2. Query planner decomposes + assigns sources per sub-question.
3. Per-source judge: score 1–5; below 3 → rephrase once; still below → web fallback.
4. Synthesis prompt: all sources labeled, cite as [dept/source]; confidence qualifier if mixed quality.
5. Eval harness runs `eval/questions.jsonl`; reports: sub-query precision, source selection accuracy, answer faithfulness (manual 1–5), avg cost.
**Expected output:** multi-part cross-dept questions answered with accurate source attribution; eval table in README showing ≥75% source-selection accuracy.
**Common errors:** planner assigning all sub-questions to one source (fix: emphasize source diversity in planner prompt); synthesis ignoring low-quality sources (instruction: "note low-confidence sections").
**Enhancements:** user-permission metadata filter (Module 18 preview); caching identical sub-query results; streaming per-source progress to UI.

## 13. Assignment
Push all. README eval table comparing naive vs agentic RAG on your 20-question set (source accuracy + answer quality). At least 10% improvement justification.

## 14. Best Practices
Decompose multi-part queries · judge sufficiency, don't assume · filter by metadata first · tag every document with its source in the answer · cap all loops · eval before declaring "better".

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| One embed→retrieve per complex query | Query planning fan-out |
| No sufficiency check | Judge node before generate |
| Mixing sources without attribution | Per-source labeled context |
| Measuring on vibe not numbers | Eval harness with 20+ questions |

## 16. Summary
Agentic RAG wraps retrieval in planning, judgment, and correction loops — turning a brittle pipeline into a reasoning system that can adapt its information-gathering strategy. Combined with your Modules 09–14 toolkit, you can build retrieval systems that handle real-world question complexity.

## 17. Next Module Preparation → `16-evaluation.md`
You've been eyeballing quality. Next: measure it properly. Gather 20–30 question-answer pairs from your best RAG system — they become your first real eval set.
