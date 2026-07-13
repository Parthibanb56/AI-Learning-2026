# Module 14 — AI Agents

## 1. Learning Objectives
Define agents precisely (LLM + tools + loop + goal) · implement ReAct from scratch · add planning, reflection, and memory · design guardrails: budgets, bounds, approvals · build a research agent and an autonomous task agent (Milestone 3).

## 2. Estimated Study Time
6–8 days (~16 h).

## 3. Prerequisites
Modules 11–13.

---

## 4. Theory

### 4.1 What is an agent?
**A workflow** executes a path *you* designed (Module 11's support graph). **An agent** decides its own path: given a goal and tools, an LLM loops — observe → think → act — until done. The spectrum matters:
```
prompt → chain → workflow (fixed graph) → agent (model-directed loop)
```
Engineering rule: **use the least agency that solves the problem.** Agents buy flexibility and pay in unpredictability, cost, and latency.

### 4.2 ReAct — Reason + Act
The foundational pattern: interleave explicit reasoning with tool actions.
```
Thought:  I need current population figures; my training data may be stale.
Action:   web_search("Tokyo population 2026")
Observation: ~37.1M metro area...
Thought:  Now I can compute density; I need land area too.
Action:   web_search("Tokyo metro land area km2")
Observation: ...
Thought:  37.1M / 13,452 km² ≈ 2,758/km². I can answer.
Final Answer: ...
```
With native tool calling, the "Action" is a tool_use block and the loop is exactly Module 12's — ReAct adds the discipline of *reasoning before each action* (system prompt: "Before each tool call, state briefly why"). Benefits: better tool choices, debuggable traces.

### 4.3 Planning
For multi-part goals, plan first, then execute:
- **Plan-and-execute:** planner LLM → step list (structured output) → executor loops steps → replanner adjusts on failures. Cheaper (executor can be a small model), auditable, interruptible.
- **Dynamic replanning:** after each step, ask "does the plan still hold?" — plans meet reality and lose.
You built this shape in Module 11's research workflow; agents make the plan itself model-generated and mutable.

### 4.4 Reflection / self-critique
A critic pass reviewing the agent's own output against a rubric, feeding revisions (Module 11's critique loop, generalized):
```
draft → critic("check: correctness, completeness, sources; list defects") 
      → defects? → reviser → critic … (≤N)
```
Reflection reliably buys quality for 2–3× tokens. Use a rubric, not "make it better". Variant: **reflection on failures** — after a failed tool call or wrong path, ask the model to diagnose before retrying (dramatically reduces repeated mistakes).

### 4.5 Memory
| Type | Lives | Mechanism |
|---|---|---|
| Working | one run | the message list / graph state |
| Episodic (sessions) | across runs | checkpointer per thread_id (Module 11) |
| Long-term semantic | across everything | vector store of facts/preferences; retrieve-on-relevance (Module 07 tech) |
| Procedural | the prompt | learned rules distilled into system prompt ("user prefers metric") |
Pattern: end-of-session summarizer extracts durable facts → embed & store → future sessions retrieve top-k memories into the system prompt. Beware memory poisoning (Module 18).

### 4.6 Guardrails — non-negotiable engineering
- **Budgets:** max iterations, max tokens/$ per run, wall-clock timeout.
- **Action tiers:** read-only free · reversible writes logged · irreversible behind human approval (interrupts).
- **Sandboxing:** code-executing agents run in containers (Module 05 pays off).
- **Full tracing:** every thought/action/observation logged (Module 17).
- **Kill switch:** a way to stop a running agent.

### 4.7 Multi-agent (orientation)
Orchestrator-workers (a lead agent delegates to specialists), or handoffs between peers. Powerful for parallelizable research; costs coordination complexity and token multiplication. Rule of thumb: don't go multi-agent until a single agent with good tools demonstrably fails.

---

## 5. Examples

### Example 1 — ReAct from scratch (LangGraph, explicit)
```python
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode

llm_with_tools = llm.bind_tools(tools)

def agent_node(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(
        [("system", "Reason briefly before each tool call. Cite observations.")]
        + state["messages"])]}

def should_continue(state):
    return "tools" if state["messages"][-1].tool_calls else END

g = StateGraph(MessagesState)
g.add_node("agent", agent_node)
g.add_node("tools", ToolNode(tools))
g.add_edge(START, "agent")
g.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
g.add_edge("tools", "agent")                    # the loop
agent = g.compile()
```
This is create_react_agent, hand-built — now extend it (budgets, reflection) at will.

### Example 2 — Budget guard node
```python
class AgentState(MessagesState):
    iterations: int

def should_continue(state):
    if state["iterations"] >= MAX_ITER:
        return "give_up"          # node that summarizes progress honestly
    return "tools" if state["messages"][-1].tool_calls else END
```

### Example 3 — Long-term memory read/write
```python
def load_memories(state):
    q = state["messages"][-1].content
    mems = memory_store.query(query_texts=[q], n_results=3)
    return {"messages": [("system", "Relevant memories:\n" +
                          "\n".join(mems["documents"][0]))]}

def save_memories(state):     # runs at session end
    facts = extractor_chain.invoke({"conversation": state["messages"]})
    for f in facts.facts:
        memory_store.upsert(ids=[hash_id(f)], documents=[f])
```

---

## 6. Exercises
1. Build Example 1 with web_search + calculator; run a question requiring 3+ tool calls; read the full trace.
2. Add Example 2's budget; set MAX_ITER=2 and confirm graceful give-up.
3. Add a reflection pass to the final answer with a 3-item rubric; measure quality on 5 questions vs no-reflection.
4. Implement Example 3; teach the agent a preference in session 1; verify recall in session 2.
5. Log cost per run (input+output tokens × price); compare plain vs reflective agent.

## 7. Quiz
1. Workflow vs agent — the precise distinction?
2. What does ReAct add over a bare tool loop?
3. Why plan-then-execute instead of pure reactive stepping?
4. Name the four memory types and their storage.
5. Three guardrails every production agent needs?

<details><summary>Answers</summary>
1. Fixed developer-designed path vs model-decided path/tools/termination. 2. Explicit reasoning before actions → better tool choice + debuggable traces. 3. Auditable structure, cheaper executors, replanning points, interruptibility. 4. Working=message list; episodic=checkpoints per thread; semantic=vector store; procedural=system-prompt rules. 5. Iteration/token budgets; approval gates for irreversible actions; full tracing (plus sandboxing, kill switch).
</details>

## 8. Interview Questions
1. When would you NOT build an agent? (most of the time — argue it)
2. Design an agent that files expense reports — action tiers, approvals, failure handling.
3. Your agent loops calling the same failing tool — diagnose and fix at three levels (prompt, loop logic, tool design).
4. How do you evaluate an agent? (task success rate on a scenario suite, cost, steps — preview of Module 16)
5. Single powerful agent vs multi-agent — decision criteria.

## 9. Hands-On Lab (60 min)
Assemble Example 1+2 with tools from Modules 12–13 (weather, calculator, your MCP db server via adapters). Run 5 goals of increasing difficulty; save traces; annotate one bad decision and one good one.

---

## 10. Project 1 — Concept Demo: Simple ReAct Agent (15–30 min)
Example 1 with calculator + a mock `search(query)` returning canned snippets. Goal: "How much would 3 years of Netflix cost in hours of minimum wage work?" **Expected output:** visible thought→act→observe chain; correct math via tool. **Enhancement:** print a step-numbered trace summary at the end.

## 11. Project 2 — Mini Project: Research Agent (1–3 h)
**Objective:** goal-driven researcher with planning + reflection producing a sourced brief.
**Scenario:** "Research X and give me a 1-page brief with sources."
```
research-agent/
├── agent.py       # plan → react-execute per sub-question → synthesize → reflect
├── tools.py       # web_search (real API or your RAG corpus), fetch_page (trimmed)
└── main.py        # python main.py "topic" → brief.md
```
Flow: planner (structured 3–5 sub-questions) → ReAct loop per sub-question with per-question budget (≤4 tool calls) → synthesizer → one reflection pass (rubric: every claim sourced? contradictions? gaps?) → brief.md with a "confidence & gaps" section.
**Expected output:** coherent sourced brief; trace shows planning and at least one reflective fix.
**Common errors:** context flooding from full pages (fetch tool must extract+trim); budget-less spirals; synthesizer hallucinating sources (require inline source ids from findings).
**Enhancements:** parallel sub-question execution; contradiction-detection step; cost report footer.

## 12. Project 3 — Portfolio Project: Autonomous Task Agent (1–2 days) — MILESTONE 3 ✅
**Objective:** an agent that takes a high-level goal and autonomously executes multi-step work against real capabilities — with production guardrails. This is Milestone 3.
**Scenario:** "ops intern" agent: given "prepare the weekly metrics update", it queries the database (your Module 13 MCP server), computes summaries, drafts the update, and files it — pausing for approval before anything irreversible.

**Architecture**
```
goal → planner → plan[] (editable via human interrupt)
     → executor loop (ReAct; tools: mcp_db.run_select, calculator, read/write_file, send_update[gated])
        ├ per-step reflection on failure
        ├ budgets: 15 iterations, $0.50, 3 min
     → verifier (did outputs satisfy the goal checklist?)
     → final report + full trace.json
   [MemorySaver checkpoints; interrupt_before: write_file(out of sandbox), send_update]
```
```
autonomous-task-agent/
├── app/ (graph.py, nodes/, tools/, budgets.py, trace.py, main.py)
├── sandbox/            # only writable dir
├── scenarios/          # 5 goal definitions + success checklists (your eval suite)
└── README.md
```
**Build guide:**
1. Wire MCP db tools via langchain-mcp-adapters; add file tools (sandbox-rooted) and a mock `send_update`.
2. Planner with human plan-edit interrupt; executor = Example 1 loop + failure-reflection node; budgets enforced in the conditional edge.
3. Verifier: checklist judge (structured output) → unmet items trigger one replan cycle.
4. trace.py writes every node I/O + tool call + tokens to `trace.json`; `make report` renders it to markdown.
5. Run the 5 scenarios; record success rate, avg steps, avg cost in README (your first agent eval table).
**Expected output:** ≥4/5 scenarios pass autonomously with approvals only at gates; trace tells the full story of each run.
**Common errors:** verifier rubber-stamping (give it the checklist, not vibes); agent editing outside sandbox (root-check in tool, not prompt); budget checked after the expensive call (check before).
**Enhancements:** resume interrupted runs by thread_id; scenario-suite CI run; small-model executor + big-model planner cost optimization.

## 13. Assignment
Push all three, tag `milestone-3`. README must include the scenario eval table and one full annotated trace.

## 14. Best Practices
Least agency that works · reason-before-act prompts · budgets on iterations/tokens/time · tiered actions with approval gates · rubric-driven reflection · trace everything · evaluate with a scenario suite.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Agent where a workflow suffices | Ladder: prompt→chain→workflow→agent |
| Unbounded autonomy | Budgets + kill switch |
| "Make it better" reflection | Explicit rubrics |
| Prompt-enforced safety | Capability-enforced (sandbox, read-only, gates) |
| No eval suite | Scenarios with success checklists |

## 16. Summary
Agents = LLM + tools + a bounded, observable loop, upgraded with planning, reflection, and layered memory — and made shippable by guardrails. You've built and *measured* one. Next: agents whose primary tool is retrieval.

## 17. Next Module Preparation → `15-agentic-rag.md`
Revisit your Module 09 failure gallery — several failures were retrieval decisions a smarter loop could fix. That's agentic RAG.
