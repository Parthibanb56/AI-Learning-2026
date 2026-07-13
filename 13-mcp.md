# Module 13 — MCP (Model Context Protocol)

## 1. Learning Objectives
Explain MCP's architecture and why it exists · build MCP servers exposing tools/resources · connect servers to Claude Desktop and to your own client code · design safe, well-described MCP tools · ship a database MCP server.

## 2. Estimated Study Time
4–6 days (~11 h).

## 3. Prerequisites
Module 12 (tool calling is the foundation MCP standardizes).

---

## 4. Theory

### 4.1 The problem
In Module 12 your tools were **welded into one app**. Want the same tools in Claude Desktop, your IDE, and three internal agents? You'd re-implement the glue N times, per provider. **MCP (Model Context Protocol, open-sourced by Anthropic)** is the "USB-C of AI tools": a standard protocol so any MCP **client** (host app) can use any MCP **server** (capability provider). M×N integrations become M+N.

### 4.2 Architecture
```
┌──────── HOST (Claude Desktop / your agent app) ────────┐
│   LLM  ⇄  MCP CLIENT ══ JSON-RPC ══► MCP SERVER #1 (files)
│                       ══ JSON-RPC ══► MCP SERVER #2 (postgres)
│                       ══ JSON-RPC ══► MCP SERVER #3 (github)
└─────────────────────────────────────────────────────────┘
Transports: stdio (local child process — dev default) · Streamable HTTP (remote)
```
A server exposes three primitive types:
- **Tools** — model-invoked actions (query_db, create_ticket). Exactly Module 12's tools, standardized.
- **Resources** — application-read data (file contents, schemas) addressed by URI.
- **Prompts** — reusable prompt templates the host can offer users.

Flow: client starts → capability handshake → `tools/list` → host injects schemas into the LLM call → model emits tool_use → client sends `tools/call` to the server → result returns to the model. The Module 12 loop, over a protocol boundary.

### 4.3 A complete server in ~20 lines (Python, FastMCP)
```python
# pip install "mcp[cli]"
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("notes-server")

@mcp.tool()
def search_notes(query: str) -> str:
    """Search the user's notes by keyword. Returns matching lines with filenames."""
    hits = []
    for p in Path("notes").glob("*.md"):
        for line in p.read_text().splitlines():
            if query.lower() in line.lower():
                hits.append(f"{p.name}: {line.strip()}")
    return "\n".join(hits[:20]) or "No matches."

@mcp.resource("notes://{filename}")
def read_note(filename: str) -> str:
    """Read a full note file."""
    return (Path("notes") / filename).read_text()

if __name__ == "__main__":
    mcp.run()          # stdio transport
```
Type hints + docstrings become the schema — the same craft rules from Module 12 apply verbatim.

### 4.4 Connecting to Claude Desktop
`claude_desktop_config.json`:
```json
{ "mcpServers": {
    "notes": { "command": "python", "args": ["/abs/path/notes_server.py"] }
}}
```
Restart Claude Desktop → the tools appear; ask "search my notes for 'roadmap'". Dev/debug: `mcp dev notes_server.py` launches the **MCP Inspector** — a UI to call tools directly. Use it before blaming the model.

### 4.5 Writing an MCP client (your own agent as host)
```python
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

params = StdioServerParameters(command="python", args=["notes_server.py"])
async with stdio_client(params) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()          # → convert to LLM tool schemas
        result = await session.call_tool("search_notes", {"query": "roadmap"})
```
Bridge pattern: list MCP tools → map to Anthropic tool schemas → run the Module 12 loop, dispatching tool_use to `session.call_tool`. (LangChain adapters exist — `langchain-mcp-adapters` — to load MCP tools straight into LangGraph agents.)

### 4.6 Security posture
An MCP server is code running with real permissions on someone's machine or infra:
- Scope narrowly (read-only where possible; explicit allowlisted roots for filesystem access).
- Validate every argument; parameterize every query (SQL injection is back on the menu).
- Never expose secrets through tool results; env-var configuration.
- Destructive tools: clear descriptions + rely on host-side confirmation; consider a read-only mode flag.
- Treat tool outputs as untrusted when they contain third-party content (Module 18).

---

## 5. Examples

### Example 1 — Tool + typed structured result
```python
from pydantic import BaseModel

class Weather(BaseModel):
    city: str; temp_c: float; conditions: str

@mcp.tool()
def get_weather(city: str) -> Weather:
    """Current weather for a city."""
    return Weather(city=city, temp_c=31.0, conditions="sunny")
```

### Example 2 — Read-only SQLite tools (the safe pattern)
```python
import sqlite3

@mcp.tool()
def list_tables() -> str:
    """List all tables in the database."""
    with sqlite3.connect(DB) as c:
        rows = c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return ", ".join(r[0] for r in rows)

@mcp.tool()
def run_query(sql: str) -> str:
    """Run a read-only SELECT query. Only SELECT is permitted."""
    if not sql.strip().lower().startswith("select"):
        return "ERROR: only SELECT queries are allowed."
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as c:   # read-only connection
        rows = c.execute(sql).fetchmany(50)
    return json.dumps(rows, default=str)
```

### Example 3 — Inspector-driven debugging
```bash
mcp dev db_server.py
# opens Inspector: list tools, call run_query with test SQL, see raw JSON-RPC
```

---

## 6. Exercises
1. Build 4.3, connect to Claude Desktop, and use it in a real chat.
2. Add a `create_note(filename, content)` tool; observe the host asking permission before writes.
3. Open your server in Inspector; call each tool with bad arguments; harden validation.
4. Write the 4.5 client bridging to your Module 12 loop — same tools, now over MCP.
5. Break the SELECT-only guard creatively (comments? CTE? `;drop`?) and patch it (proper answer: read-only connection, not string checks — notice Example 2 does both).

## 7. Quiz
1. What M×N problem does MCP solve?
2. Tools vs resources vs prompts?
3. stdio vs HTTP transport — when each?
4. Where does tool execution happen in MCP?
5. Why is a read-only DB connection better than validating SQL strings?

<details><summary>Answers</summary>
1. Every app re-integrating every capability per provider; protocol makes it M+N. 2. Model-invoked actions / app-read URI-addressed data / reusable prompt templates. 3. stdio for local child-process servers (dev, desktop); HTTP for remote/shared/multi-client servers. 4. In the server process — the host/model only routes intents. 5. Enforcement at the capability layer can't be prompt-tricked or string-bypassed.
</details>

## 8. Interview Questions
1. Explain MCP's architecture and its analogy to LSP/USB-C.
2. Design an MCP server for your company's internal ticketing system — tools, resources, auth, safety.
3. How would a prompt-injected document lead to MCP tool misuse, and what mitigations exist?
4. When would you expose functionality as an MCP server vs a plain REST API?

## 9. Hands-On Lab (60 min)
Build the notes server, verify in Inspector, wire into Claude Desktop, then write the Python client and call the same tool programmatically. One capability, three consumers — that's the point of the module.

---

## 10. Project 1 — Concept Demo: Expose Local File Tool (15–30 min)
FastMCP server with `list_files(dir)` and `read_file(path)` restricted to one allowlisted root (reject `..` traversal!). Test in Inspector, then in Claude Desktop: "what's in my project folder and summarize README". **Enhancement:** add a `file://{path}` resource variant.

## 11. Project 2 — Mini Project: File System MCP Server (1–3 h)
**Objective:** production-quality filesystem server: search, read, write with safety rails.
```
fs-mcp-server/
├── server.py      # tools: search_files(glob+content), read_file, write_file, stat
├── security.py    # root allowlist, path normalization, size caps, denylist (.env, keys)
├── tests/test_security.py
└── README.md      # config snippet for Claude Desktop
```
Safety spec: resolve+verify paths under ROOT; refuse >1MB reads (truncate with notice); denylist secret-looking files; write_file refuses overwrite unless `overwrite=true` arg.
**Expected output:** Claude Desktop can navigate, search, and (with confirmation) edit files in the sandbox root only; traversal attempts return errors.
**Common errors:** symlink escape (resolve before check); returning entire huge files into context.
**Enhancements:** diff-preview tool before writes; audit log of every call.

## 12. Project 3 — Portfolio Project: Database MCP Server (1–2 days)
**Objective:** the flagship: an MCP server giving safe natural-language access to a real database — instantly demo-able in Claude Desktop.
**Scenario:** analysts ask questions of the sales DB without writing SQL.

**Architecture**
```
Claude Desktop / your agent  ⇄  MCP  ⇄  db-server
   tools: list_tables, describe_table, run_select(sql, limit), sample_rows
   resources: schema://{table}
   guards: read-only connection, row/size caps, timeout, audit log
        ⇄ SQLite demo DB (or Postgres via env config)
```
```
db-mcp-server/
├── server.py  guards.py  audit.py
├── seed/create_demo_db.py        # customers/orders/products with 1k rows
├── tests/
└── README.md                     # setup, config, demo transcript, security section
```
**Build guide:**
1. Seed script builds a realistic SQLite sales DB.
2. Tools per the architecture; `describe_table` returns columns+types+row count (models write far better SQL with schema in hand — say so in descriptions: "call describe_table before run_select").
3. Guards: read-only URI connection, LIMIT injection if absent, 5s timeout, 50-row/8KB result caps, audit JSONL.
4. Config-switchable Postgres backend (psycopg, `default_transaction_read_only`).
5. README with a screenshot/demo transcript: "What were our top 5 products by revenue last quarter?" answered end-to-end.
**Expected output:** natural-language analytics in Claude Desktop with visible tool calls; injections and writes blocked; audit trail populated.
**Common errors:** model writing dialect-wrong SQL (state the dialect in tool descriptions); huge result sets flooding context (caps).
**Enhancements:** `explain_query` tool; per-table allowlist; Streamable HTTP transport + auth token for remote use.

## 13. Assignment
Push all three with Claude Desktop config snippets. LEARNINGS.md: contrast Module 12's in-app tools with MCP — what did the protocol buy you, what did it cost?

## 14. Best Practices
Docstrings/type hints are the API contract · least privilege by construction (read-only conns, allowlisted roots) · cap result sizes · Inspector before integration · audit every call.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| String-validating instead of capability-restricting | Read-only connections, sandboxed roots |
| Giant results into context | Caps + truncation notices |
| Vague tool descriptions | Same craft as Module 12 |
| Testing only via the LLM | MCP Inspector first |

## 16. Summary
MCP standardizes the tool layer: servers expose tools/resources/prompts over JSON-RPC; any host can consume them. You shipped filesystem and database servers with real security postures — portable capabilities for every agent you build next.

## 17. Next Module Preparation → `14-ai-agents.md`
You now have: graphs (11), the tool loop (12), portable tools (13). Time to assemble genuine agents — ReAct, planning, reflection, memory.
