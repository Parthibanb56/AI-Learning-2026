# Module 11 — LangGraph

## 1. Learning Objectives
Model LLM workflows as state graphs · define state, nodes, edges · route conditionally · build cycles (the agent loop) · add persistence/checkpoints and human-in-the-loop · build a multi-step support workflow.

## 2. Estimated Study Time
5–7 days (~13 h).

## 3. Prerequisites
Module 10.

---

## 4. Theory

### 4.1 Why graphs?
Chains are linear: A→B→C. Real systems need branching (route by intent), **loops** (try → check → retry), parallel steps, pausing for human approval, and resumable state. LangGraph models your app as a **StateGraph**: nodes are functions that read/update shared state; edges (plain or conditional) decide what runs next. Every serious agent framework converges on this shape.

### 4.2 The three primitives
```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. STATE — the shared, typed memory flowing through the graph
class State(TypedDict):
    question: str
    category: str
    answer: str

# 2. NODES — functions: State -> partial State update
def classify(state: State) -> dict:
    cat = llm_classify(state["question"])
    return {"category": cat}

def answer_billing(state: State) -> dict:
    return {"answer": billing_chain.invoke(state["question"])}

def answer_general(state: State) -> dict:
    return {"answer": general_chain.invoke(state["question"])}

# 3. EDGES — wiring, incl. conditional routing
def route(state: State) -> str:
    return "billing" if state["category"] == "billing" else "general"

g = StateGraph(State)
g.add_node("classify", classify)
g.add_node("billing", answer_billing)
g.add_node("general", answer_general)
g.add_edge(START, "classify")
g.add_conditional_edges("classify", route, {"billing": "billing", "general": "general"})
g.add_edge("billing", END)
g.add_edge("general", END)

app = g.compile()
print(app.invoke({"question": "I was double charged"}))
```

### 4.3 State reducers — accumulating instead of overwriting
By default a node's return **overwrites** keys. Reducers merge instead — essential for message histories:
```python
from typing import Annotated
from langgraph.graph.message import add_messages

class ChatState(TypedDict):
    messages: Annotated[list, add_messages]   # appends, never clobbers
```

### 4.4 Cycles — the heart of agents
```python
def generate(state): ...
def critique(state):
    ok = llm_check(state["draft"])
    return {"approved": ok, "attempts": state["attempts"] + 1}

def should_retry(state) -> str:
    if state["approved"] or state["attempts"] >= 3:
        return "done"
    return "generate"           # ← loop back!

g.add_conditional_edges("critique", should_retry, {"generate": "generate", "done": END})
```
generate → critique → (loop or exit). Cap attempts — **always bound your loops**.

### 4.5 Checkpointing & human-in-the-loop
```python
from langgraph.checkpoint.memory import MemorySaver

app = g.compile(checkpointer=MemorySaver(),
                interrupt_before=["send_refund"])       # pause for approval

cfg = {"configurable": {"thread_id": "user-42"}}
app.invoke({"question": "..."}, cfg)      # runs until the interrupt
# inspect state, get human approval, then:
app.invoke(None, cfg)                      # resume from checkpoint
```
Checkpointers persist state per `thread_id` → durable multi-turn sessions, resumability, and approval gates before dangerous actions. In prod use a SQLite/Postgres checkpointer.

### 4.6 The prebuilt ReAct agent (bridge to Modules 12/14)
```python
from langgraph.prebuilt import create_react_agent
agent = create_react_agent(llm, tools=[calculator, get_weather])
agent.invoke({"messages": [("user", "What's 15% of the temperature in Dubai?")]})
```
Under the hood it is exactly: llm-node → conditional edge (tool calls? → tool-node → back to llm : END). You will build this loop by hand in Module 12.

### 4.7 Visualizing
`app.get_graph().draw_mermaid()` → paste into any mermaid renderer. Diagrams-as-code for free; put them in every README.

---

## 5. Examples

### Example 1 — Parallel fan-out, join node
```python
# analyze a document three ways at once, then synthesize
g.add_edge(START, "summary"); g.add_edge(START, "risks"); g.add_edge(START, "actions")
g.add_edge("summary", "synthesize"); g.add_edge("risks", "synthesize"); g.add_edge("actions", "synthesize")
g.add_edge("synthesize", END)
# synthesize runs once all three parents complete; state carries their outputs
```

### Example 2 — Streaming node-by-node progress
```python
for event in app.stream({"question": q}, stream_mode="updates"):
    for node, update in event.items():
        print(f"[{node}] → {update}")
# perfect for UIs: show "classifying… retrieving… drafting…"
```

### Example 3 — Retry-with-feedback loop (self-correction)
```python
def critique(state):
    verdict = judge_chain.invoke({"draft": state["draft"], "rubric": RUBRIC})
    return {"feedback": verdict.feedback, "approved": verdict.approved,
            "attempts": state["attempts"] + 1}

def generate(state):
    prompt = state["question"] if not state.get("feedback") else \
             f"{state['question']}\n\nPrevious draft issues: {state['feedback']}\nRewrite."
    return {"draft": writer_chain.invoke(prompt)}
```

---

## 6. Exercises
1. Build 4.2 verbatim, then add a third route ("technical") with its own node.
2. Convert Example 3 into a working essay-improver; log drafts per attempt; verify the loop caps at 3.
3. Add `add_messages` state and make the 4.2 graph conversational across invokes with a MemorySaver + thread_id.
4. Render your graph with mermaid; include it in a README.
5. Add `interrupt_before` a fake "send_email" node; resume after manual approval.

## 7. Quiz
1. State, node, edge — one-line definitions.
2. What do conditional edges return and what maps it to nodes?
3. Why do message lists need a reducer?
4. What makes LangGraph agents resumable?
5. What must every loop have?

<details><summary>Answers</summary>
1. Shared typed data / functions returning state updates / wiring between nodes. 2. A string key; the dict passed to add_conditional_edges maps keys→target nodes. 3. Default behavior overwrites keys; add_messages appends so history accumulates. 4. Checkpointers persisting state per thread_id. 5. A bounded exit condition (max attempts / approval).
</details>

## 8. Interview Questions
1. When do you need a graph instead of a chain? Concrete examples.
2. Design a refund-processing workflow with a human approval gate — sketch nodes/edges.
3. How does LangGraph implement "memory" and how would you productionize it?
4. How do you prevent runaway agent loops (cost bombs)?

## 9. Hands-On Lab (60 min)
Type and run 4.2, then extend with a cycle (Example 3), then compile with MemorySaver and hold a two-turn conversation on one thread_id. Stream updates the whole time.

---

## 10. Project 1 — Concept Demo: Workflow Graph (15–30 min)
Three-node linear graph: extract_keywords → draft_reply → polish, over a customer email, streaming node progress. **Expected output:** visible stage-by-stage execution + mermaid diagram. **Enhancement:** parallelize extract_keywords with detect_sentiment (Example 1 pattern).

## 11. Project 2 — Mini Project: Customer Support Workflow (1–3 h)
**Objective:** the classic triage graph: classify → route → (billing RAG | technical RAG | escalate) → quality check loop → respond.
**Scenario:** automate tier-1 support with a safety loop and human escalation path.
```
support-workflow/
├── graph.py       # state, nodes, edges, compile
├── chains.py      # classifier, two RAG chains (reuse Module 10), judge
├── data/          # billing_docs/, technical_docs/
└── run.py         # CLI loop with thread_id sessions
```
State: `{messages(add_messages), category, draft, approved, attempts, escalate}`.
Flow: classify → conditional route → answer node → judge node → loop (≤2) or END; judge failure twice → escalate node sets a human-handoff message.
**Expected output:** billing questions answered from billing docs; nonsense input escalates; judge loop visibly retries in the stream.
**Common errors:** conditional function returning node names not in the mapping; forgetting attempts in state (infinite loop).
**Enhancements:** MemorySaver sessions; interrupt_before the escalate node; mermaid diagram in README.

## 12. Project 3 — Portfolio Project: Research Agent Workflow (1–2 days)
**Objective:** plan → parallel research → synthesize → critique-loop → report, with checkpoints.
**Scenario:** analyst tool: give a topic, get a sourced research brief.

**Architecture**
```
topic → planner (LLM → 3-5 sub-questions, structured output)
      → fan-out: research node per sub-question (web_search tool or RAG corpus)
      → synthesizer (merge findings → draft brief with sections)
      → critic (rubric judge) ↺ reviser (≤2 loops)
      → formatter → report.md            [checkpointer: resumable by thread_id]
```
```
research-agent-workflow/
├── app/ (state.py, nodes/, graph.py, tools.py, main.py)
├── output/
└── README.md   # mermaid diagram mandatory
```
**Build guide:**
1. Planner with `with_structured_output(Plan)` → `list[str]` sub-questions into state.
2. Research node mapped over sub-questions (use `Send` API for dynamic fan-out, or loop node); each returns `{findings: [...]}` with an accumulating reducer (`operator.add`).
3. Synthesizer builds a structured draft; critic scores vs rubric (coverage, citations, clarity) with structured verdict; reviser consumes feedback.
4. Compile with MemorySaver; CLI supports `--resume thread_id`.
5. Write final `output/report.md` with sources per section.
**Expected output:** a coherent 1–2 page brief; stream shows plan → parallel research → 1–2 revision cycles.
**Common errors:** findings overwriting each other (missing reducer); unbounded revision loop; synthesizer context overflow (summarize findings first).
**Enhancements:** interrupt after planning for human plan-editing; cost tracking per node; swap research tool between web and local RAG via config.

## 13. Assignment
Push all three with mermaid diagrams. LEARNINGS.md: describe one bug that state typing caught for you, and one it didn't.

## 14. Best Practices
Type your state · reducers for accumulation · bound every loop · checkpoint anything multi-turn · interrupt before irreversible actions · stream progress to users · diagram in every README.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Unbounded cycles | attempts counter + cap |
| Overwritten message history | add_messages reducer |
| God-node doing everything | small single-purpose nodes |
| No thread_id strategy | one per user/session, persisted checkpointer |

## 16. Summary
StateGraph = typed state + function nodes + (conditional) edges; cycles give self-correction; checkpoints give memory, resumability, and human gates. This is the orchestration backbone for agents and the capstone.

## 17. Next Module Preparation → `12-tool-calling.md`
Next you build the tool-execution loop yourself — the mechanism inside create_react_agent — and connect models to real APIs.
