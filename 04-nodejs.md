# Module 04 — Node.js

## 1. Learning Objectives
Understand the Node runtime and event loop · use npm and modules · build REST APIs with Express · call LLM APIs from JavaScript · know when to choose Node vs Python for AI backends.

## 2. Estimated Study Time
4–6 days (~12 h). Faster if you know JS.

## 3. Prerequisites
JavaScript basics · Module 03 (compare patterns across languages).

---

## 4. Theory

### 4.1 Runtime & Event Loop
Node runs JS on V8 with a **single-threaded event loop**: I/O (network, disk) is delegated to the OS; callbacks/promises resume when ready. Result: one process handles thousands of concurrent slow requests — ideal for AI backends, which are mostly *waiting on LLM APIs*.
```
Call stack ──► async I/O handed off ──► event loop picks up completions ──► callbacks run
Rule: never block the loop (no heavy sync CPU work in handlers).
```

### 4.2 Modern async JS
```js
// Promises + async/await
async function getUser(id) {
  const res = await fetch(`https://api.example.com/users/${id}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}
// Parallel I/O — a superpower for AI (fan out multiple LLM calls)
const [a, b] = await Promise.all([callLLM(p1), callLLM(p2)]);
```

### 4.3 npm & project anatomy
```bash
npm init -y
npm install express @anthropic-ai/sdk dotenv
npm install -D nodemon
```
`package.json` = manifest + scripts (`"dev": "nodemon server.js"`); `package-lock.json` pins versions (commit it); `node_modules/` in `.gitignore`. Use ES modules: `"type": "module"`.

### 4.4 Express essentials
```js
import express from "express";
const app = express();
app.use(express.json());                       // body parsing middleware

app.get("/health", (req, res) => res.json({ status: "ok" }));

app.post("/echo", (req, res) => {
  const { text } = req.body;
  if (!text) return res.status(400).json({ error: "text required" });
  res.json({ echoed: text });
});

// central error handler — last middleware
app.use((err, req, res, next) => {
  console.error(err);
  res.status(500).json({ error: "internal error" });
});

app.listen(3000, () => console.log("http://localhost:3000"));
```
Middleware = functions in a pipeline (`req → mw → mw → handler → res`): logging, auth, validation all live there.

### 4.5 REST design quick rules
Nouns not verbs (`/tasks`, not `/getTasks`) · HTTP methods carry meaning (GET read, POST create, PUT/PATCH update, DELETE) · status codes matter (200/201/400/401/404/422/500) · version your API (`/v1/...`).

### 4.6 Node vs Python for AI
- Python: ML ecosystem, LangChain-first, data science.
- Node: existing JS teams, web backends, streaming UIs, serverless.
Real orgs run both; this program uses Python for AI logic and Node where a JS backend is natural. The *patterns* (validation, retries, logging) are identical.

---

## 5. Examples

### Example 1 — Calling Claude from Node
```js
import Anthropic from "@anthropic-ai/sdk";
const client = new Anthropic(); // reads ANTHROPIC_API_KEY

const msg = await client.messages.create({
  model: "claude-sonnet-4-5",
  max_tokens: 300,
  messages: [{ role: "user", content: "Explain the event loop in one paragraph." }],
});
console.log(msg.content[0].text);
```

### Example 2 — Streaming SSE endpoint (chat UIs love this)
```js
app.post("/chat/stream", async (req, res) => {
  res.setHeader("Content-Type", "text/event-stream");
  const stream = client.messages.stream({
    model: "claude-sonnet-4-5", max_tokens: 500,
    messages: [{ role: "user", content: req.body.message }],
  });
  stream.on("text", (t) => res.write(`data: ${JSON.stringify(t)}\n\n`));
  stream.on("end", () => res.end());
  stream.on("error", () => res.status(502).end());
});
```

### Example 3 — Validation middleware
```js
const requireFields = (...fields) => (req, res, next) => {
  const missing = fields.filter((f) => !req.body?.[f]);
  if (missing.length) return res.status(422).json({ error: `missing: ${missing}` });
  next();
};
app.post("/tasks", requireFields("title"), createTask);
```

---

## 6. Exercises
1. Prove non-blocking: add a route with `await new Promise(r => setTimeout(r, 5000))`; hit it and `/health` simultaneously — health responds instantly.
2. Break it: put a synchronous busy-loop (`while` for 5 s) in a route; observe everything freeze. Explain.
3. Fan out 3 parallel LLM calls with `Promise.all` and time vs sequential.
4. Add request-logging middleware printing method, path, ms.

## 7. Quiz
1. How does single-threaded Node handle 1,000 concurrent requests?
2. What must you never do in a request handler?
3. `Promise.all` vs sequential awaits — when does it matter?
4. What does middleware ordering affect?
5. Which status code for a validation failure?

<details><summary>Answers</summary>
1. Event loop + async I/O delegated to OS; handlers only run when work is ready. 2. Long synchronous/CPU-bound work — it blocks all requests. 3. Independent I/O calls: parallel latency = max, not sum. 4. Which middleware sees the request first (auth before handlers, error handler last). 5. 400 or 422.
</details>

## 8. Interview Questions
1. Explain the event loop to a Python developer.
2. How would you stream LLM output to a browser? (SSE vs WebSockets)
3. Where do you put auth, validation, and error handling in Express?
4. How do you keep secrets out of a Node repo?

## 9. Hands-On Lab (45 min)
Scaffold a project with npm, run the Express skeleton from 4.4 with nodemon, add Example 3's middleware, test with curl and a REST client.

---

## 10. Project 1 — Concept Demo: Hello World API (15–30 min)
`server.js` = the 4.4 skeleton + a `GET /time` route returning `{ now: new Date().toISOString() }`. Run it, curl it, done. **Enhancement:** read port from `process.env.PORT`.

## 11. Project 2 — Mini Project: Student CRUD API (1–3 h)
**Objective:** full REST resource with in-memory store — the canonical backend kata.
**Scenario:** a tutoring startup needs a student registry API.
```
student-api/
├── server.js
├── routes/students.js
└── package.json
```
```js
// routes/students.js
import { Router } from "express";
const r = Router();
let students = []; let nextId = 1;

r.get("/", (req, res) => res.json(students));
r.get("/:id", (req, res) => {
  const s = students.find((s) => s.id === +req.params.id);
  s ? res.json(s) : res.status(404).json({ error: "not found" });
});
r.post("/", (req, res) => {
  const { name, email } = req.body;
  if (!name || !email) return res.status(422).json({ error: "name+email required" });
  const s = { id: nextId++, name, email };
  students.push(s); res.status(201).json(s);
});
r.put("/:id", (req, res) => {
  const s = students.find((s) => s.id === +req.params.id);
  if (!s) return res.status(404).json({ error: "not found" });
  Object.assign(s, req.body); res.json(s);
});
r.delete("/:id", (req, res) => {
  students = students.filter((s) => s.id !== +req.params.id);
  res.status(204).end();
});
export default r;
```
Mount with `app.use("/v1/students", studentsRouter)`.
**Expected output:** all five operations working with correct status codes.
**Common errors:** `req.params.id` is a string — coerce; missing `express.json()`.
**Enhancements:** pagination `?limit=&offset=`; persist to a JSON file; add tests with supertest.

## 12. Project 3 — Portfolio Project: Task Management API with AI (1–2 days)
**Objective:** CRUD + LLM-powered features — your first real AI backend in Node.
**Scenario:** a productivity app where AI auto-prioritizes and summarizes tasks.

**Architecture:** `Client → Express (auth-key mw, validation, logging) → routes → { tasks store | Anthropic SDK }`

```
task-ai-api/
├── README.md
├── .env.example
├── server.js
├── src/
│   ├── middleware/ (auth.js, logger.js, errors.js)
│   ├── routes/tasks.js
│   ├── routes/ai.js         # /v1/ai/prioritize, /v1/ai/daily-summary
│   ├── services/llm.js      # wrapper: retries + usage logging
│   └── store.js             # JSON-file persistence
└── tests/
```
**Build guide:**
1. Tasks CRUD (extend the mini project; persist to `data/tasks.json`).
2. `services/llm.js`: `complete(system, user)` with retry on 429; append usage to `usage.jsonl`.
3. `POST /v1/ai/prioritize`: send all open tasks; system prompt: "Return JSON array of task ids ordered by urgency with a one-line reason each. JSON only." Parse defensively; apply priorities.
4. `GET /v1/ai/daily-summary`: summarize today's tasks in 3 bullets (streamed via SSE as an option).
5. API-key middleware (`x-api-key` vs env value), request logger, central error handler.
6. README with endpoint table + curl examples + example AI response.
**Expected output:** creating 5 tasks then calling prioritize reorders them with reasons.
**Common errors:** JSON fences in model output; forgetting to await streams; storing secrets in code.
**Enhancements:** SQLite via better-sqlite3; natural-language task creation ("remind me to file taxes Friday" → structured task via LLM).

## 13. Assignment
Push all projects. In LEARNINGS.md compare your FastAPI and Express services: what was identical, what differed?

## 14. Best Practices
Never block the loop · central error middleware · `Promise.all` for independent I/O · commit lockfile · env-based config.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Sync CPU work in handlers | Offload or avoid |
| Unhandled promise rejections | try/catch + error middleware |
| String vs number ids | Coerce params |
| No input validation | Middleware at the boundary |

## 16. Summary
You can build validated, authenticated Express APIs that call and stream LLMs — the JS mirror of Module 03. Backend patterns are now language-independent knowledge.

## 17. Next Module Preparation → `05-docker.md`
Install Docker Desktop; verify `docker run hello-world`. Think: how would a teammate run your two services without installing Python *and* Node?
