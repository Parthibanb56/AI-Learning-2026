# Module 12 — Tool Calling

## 1. Learning Objectives
Explain how function calling actually works (schemas in, structured intents out) · write good tool definitions · implement the tool-execution loop raw and in LangGraph · integrate real APIs safely · handle tool errors and parallel calls.

## 2. Estimated Study Time
3–5 days (~10 h).

## 3. Prerequisites
Modules 02, 11.

---

## 4. Theory

### 4.1 The crucial mental model
**The model never executes anything.** You send tool *schemas* with your request; the model may respond with a structured *intent*: "call `get_weather` with `{city: 'Tokyo'}`". **Your code** executes the function, sends the result back, and the model continues. The LLM is the decider; you are the executor. All safety lives in your executor.

### 4.2 The loop (raw Anthropic SDK)
```python
import anthropic, json
client = anthropic.Anthropic()

TOOLS = [{
    "name": "get_weather",
    "description": "Get current weather for a city. Use for any question about "
                   "current temperature or conditions.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name, e.g. 'Tokyo'"}},
        "required": ["city"],
    },
}]

def get_weather(city: str) -> str:
    return json.dumps({"city": city, "temp_c": 31, "conditions": "sunny"})  # mock

def run_agent(user_msg: str) -> str:
    messages = [{"role": "user", "content": user_msg}]
    for _ in range(5):                                   # bounded loop!
        resp = client.messages.create(model="claude-sonnet-4-5",
                                      max_tokens=1000, tools=TOOLS, messages=messages)
        if resp.stop_reason != "tool_use":
            return next(b.text for b in resp.content if b.type == "text")
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for block in resp.content:
            if block.type == "tool_use":
                try:
                    out = get_weather(**block.input)     # dispatch (map name→fn in real code)
                except Exception as e:
                    out, is_err = f"Error: {e}", True
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": out})
        messages.append({"role": "user", "content": results})
    return "Loop limit reached."

print(run_agent("Should I wear a jacket in Tokyo today?"))
```
Memorize this loop — it *is* an agent's inner mechanism. Notes: multiple tool_use blocks can arrive in one turn (**parallel calls** — execute all, return all results); errors go back as tool results so the model can recover.

### 4.3 What makes a good tool
- **Description sells the when**: models choose tools from descriptions. "Get current weather. Use for any question about temperature or conditions" beats "weather function".
- **Tight schemas**: types, enums, required fields, param descriptions with examples.
- **Small surface**: 5–15 focused tools beat 50 vague ones; selection accuracy degrades with tool-count and ambiguity.
- **Return machine-friendly results**: compact JSON strings; include error semantics ("NOT_FOUND") rather than raising to the user.

### 4.4 Tool selection & routing
The model decides *whether* to call anything (it can just answer), *which* tool, and *what arguments*. You influence via descriptions, system-prompt policy ("prefer the database tool for order questions; never call refund without confirmation"), and few-shot examples of good tool use.

### 4.5 Safety in the executor
Validate arguments (Pydantic) before executing · allowlist tools per user/role · destructive tools require confirmation (LangGraph interrupt!) · timeouts + retries on flaky APIs · log every call: name, args, result, latency (Module 17) · treat tool *outputs* as untrusted data (a fetched webpage can contain injection — Module 18).

### 4.6 In LangChain/LangGraph
```python
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

@tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    ...

agent = create_react_agent(llm, [get_weather],
    prompt="You are a helpful assistant. Use tools when they help.")
agent.invoke({"messages": [("user", "weather in Oslo?")]})
```
`@tool` builds the schema from signature + docstring; create_react_agent runs 4.2's loop as a graph. You now know exactly what it does.

---

## 5. Examples

### Example 1 — Multi-tool dispatch table
```python
REGISTRY = {"get_weather": get_weather, "search_orders": search_orders,
            "calculate": calculate}
out = REGISTRY[block.name](**block.input)
```

### Example 2 — Real API tool with hygiene
```python
import requests

def search_orders(customer_email: str) -> str:
    """Look up a customer's recent orders by email."""
    try:
        r = requests.get(f"{ORDERS_API}/orders",
                         params={"email": customer_email}, timeout=10)
        r.raise_for_status()
        orders = r.json()[:5]                       # cap payload into context!
        return json.dumps([{"id": o["id"], "status": o["status"],
                            "total": o["total"]} for o in orders])
    except requests.Timeout:
        return json.dumps({"error": "ORDERS_API_TIMEOUT", "retryable": True})
```
Trim fields — dumping raw API responses floods the context window.

### Example 3 — Confirmation gate for destructive tools
```python
@tool
def issue_refund(order_id: str, amount: float) -> str:
    """Issue a refund. REQUIRES prior user confirmation."""
    ...
# graph: interrupt_before=["tools"] when pending call is issue_refund;
# surface "Refund $X for order Y — approve?" to the human, then resume.
```

---

## 6. Exercises
1. Run 4.2; then ask "what's the capital of France?" — verify no tool call happens. Why?
2. Add a `calculate(expression)` tool; ask a question needing both tools in sequence; trace the message list growth.
3. Make the weather tool raise; confirm the model apologizes/retries gracefully via the error tool_result.
4. Write a deliberately vague tool description; measure selection failures over 5 prompts; fix the description.
5. Trigger a parallel call ("weather in Tokyo AND Paris") and handle both blocks.

## 7. Quiz
1. Who executes tools?
2. What does the model actually return when it "calls" a tool?
3. Why do descriptions matter more than function names?
4. How do errors flow back to the model?
5. Why cap the loop iterations?

<details><summary>Answers</summary>
1. Your code — the model only emits intents. 2. A structured tool_use block: name + JSON args + id. 3. Selection is semantic — the model matches user intent to described purpose. 4. As tool_result content, letting the model adapt/retry. 5. Prevent infinite tool-call cycles burning money.
</details>

## 8. Interview Questions
1. Walk through one complete tool-calling round trip at the message level.
2. Your agent picks the wrong tool 20% of the time — full remediation list.
3. Design the safety layer for an agent with database-write tools.
4. Parallel tool calls: when do they occur and what must your executor handle?

## 9. Hands-On Lab (45 min)
Implement 4.2 with three tools + dispatch table; add per-call logging `{tool, args, ms, ok}` to JSONL; run 5 varied queries and review the log.

---

## 10. Project 1 — Concept Demo: Calculator Tool (15–30 min)
One safe calculator tool (ast-based eval, no `eval()`), raw loop, questions like "if I save $340/month for 3.5 years at 0% interest, how much?". **Expected output:** model decomposes, calls, composes an answer. **Enhancement:** log whether the model computed anything itself without the tool (it shouldn't — add policy to system prompt).

## 11. Project 2 — Mini Project: Weather Assistant (1–3 h)
**Objective:** real API integration + multi-step tool reasoning.
**Scenario:** travel assistant answering weather-dependent questions.
Tools: `geocode(city) -> lat/lon` and `get_forecast(lat, lon, days)` using the free Open-Meteo API (no key). Two-step dependency forces sequential tool use.
```
weather-assistant/
├── assistant.py   # loop from 4.2 + dispatch
├── tools.py       # geocode, get_forecast (requests, timeouts, trimmed JSON)
└── README.md
```
**Expected output:** "Do I need an umbrella in Lisbon this weekend?" → geocode → forecast → reasoned answer with actual precipitation numbers.
**Common errors:** dumping full API JSON into results (trim!); model skipping geocode (state the dependency in tool descriptions); no timeout.
**Enhancements:** compare-two-cities queries (parallel calls); unit preference in system prompt; cache geocoding.

## 12. Project 3 — Portfolio Project: Personal Productivity Assistant (1–2 days)
**Objective:** multi-tool agent over your own data files with a confirmation gate — a genuinely daily-usable tool.
**Scenario:** natural-language front-end to tasks, notes, and calendar.

**Architecture:** `CLI/REPL → LangGraph react agent → tools: {list_tasks, add_task, complete_task, search_notes(RAG-lite), get_events, add_event} → JSON file stores; destructive ops behind interrupt`

```
productivity-assistant/
├── app/ (main.py, agent.py, tools/, stores/)
├── data/ (tasks.json, notes/, calendar.json)
├── tests/test_tools.py
└── README.md
```
**Build guide:**
1. Tools as pure, unit-tested functions over JSON stores; `@tool` wrappers with excellent descriptions.
2. `search_notes` = mini semantic search (Module 07) over `notes/`.
3. create_react_agent with a policy system prompt (date handling: inject today's date!, confirmation policy, formatting rules).
4. `interrupt_before` tool node when the pending call is `add_event` or `complete_task`; y/n confirmation in the REPL, resume.
5. Session memory via MemorySaver + thread per day.
6. Log all tool calls; `stats` command summarizing usage.
**Expected output:** "what's on my plate today and did I write anything about the Kim proposal?" → list_tasks + search_notes, synthesized; "add lunch with Ana Friday 1pm" → confirmation → written.
**Common errors:** relative dates wrong (no current date in prompt); tools mutating state without confirmation; over-chatty tool outputs.
**Enhancements:** natural-language recurring tasks; export day summary; swap JSON stores for SQLite (prep for Module 20).

## 13. Assignment
Push all three. README: your tool-description style guide (before/after examples of a description you improved and its measured effect).

## 14. Best Practices
Descriptions sell the when · tight schemas + validation · bounded loops · trimmed machine-readable results · errors as data · confirm destructive actions · log everything.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Thinking the model executes | You are the executor |
| Vague descriptions | Purpose + when-to-use + arg examples |
| Raw API dumps in results | Trim to needed fields |
| No loop cap / no timeouts | Bound everything |
| Trusting tool outputs | They're untrusted input (Module 18) |

## 16. Summary
Tool calling = schemas → intent → your execution → results → continuation, in a bounded loop. Good descriptions and a safe executor are the craft. You've now hand-built the mechanism every agent runs on.

## 17. Next Module Preparation → `13-mcp.md`
Your tools live inside one app. MCP makes them a portable, shareable protocol — write once, use from Claude Desktop, IDEs, and your own agents.
