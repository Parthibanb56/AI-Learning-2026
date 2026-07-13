# Tutorial T3 — React for AI Frontends

**Use from: Module 16 onward** (dashboards) — and required for capstone Phase 6. Earlier modules use plain HTML on purpose; learn React when your UIs get stateful. ~10–12 h total.

## 1. Learning Objectives
Build React apps with components, props, and hooks · manage state for chat and dashboard UIs · fetch and stream from your FastAPI backends · render AI-specific UI: streaming tokens, citation chips, upload progress, metric charts.

---

## 2. Theory & Patterns

### 2.1 Setup (Vite — the standard)
```bash
npm create vite@latest ai-frontend -- --template react
cd ai-frontend && npm install && npm run dev     # http://localhost:5173
```
Files that matter: `src/App.jsx` (root component), `src/main.jsx` (mounting), one component per file in `src/components/`.

### 2.2 Components & JSX — UI as functions
```jsx
function CitationChip({ source, page }) {
  return (
    <span className="chip">
      📄 {source}{page && `, p.${page}`}
    </span>
  );
}

// Use it:
<CitationChip source="handbook.pdf" page={12} />
```
A component = a function returning JSX (HTML-like syntax). **Props** are its inputs, read-only. Compose small components into screens. `className` not `class`; `{expr}` embeds JavaScript.

### 2.3 State — useState
```jsx
import { useState } from "react";

function Chat() {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState([]);   // [{role, text}]

  function send() {
    setMessages(prev => [...prev, { role: "user", text: input }]);
    setInput("");
  }

  return (
    <div>
      {messages.map((m, i) => <p key={i} className={m.role}>{m.text}</p>)}
      <input value={input} onChange={e => setInput(e.target.value)}
             onKeyDown={e => e.key === "Enter" && send()} />
      <button onClick={send}>Send</button>
    </div>
  );
}
```
Rules that prevent 90% of bugs: state is immutable — always create new arrays/objects (`[...prev, item]`, `{...obj, k: v}`); updates are async — use the functional form `setX(prev => ...)` when the new value depends on the old; every list item needs a stable `key`.

### 2.4 Effects — useEffect for data loading
```jsx
import { useState, useEffect } from "react";

function MetricsDashboard() {
  const [metrics, setMetrics] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch("http://localhost:8000/metrics/latest")
      .then(r => { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then(setMetrics)
      .catch(e => setError(String(e)));
  }, []);            // [] = run once on mount

  if (error) return <p className="error">Failed: {error}</p>;
  if (!metrics) return <p>Loading…</p>;
  return <MetricCards data={metrics} />;
}
```
The dependency array controls re-runs: `[]` once; `[id]` whenever id changes. Polling dashboards (Module 17): `useEffect(() => { const t = setInterval(load, 30000); return () => clearInterval(t); }, [])` — the returned function is cleanup.

### 2.5 Calling your FastAPI backend
```jsx
async function askQuestion(message, sessionId) {
  const r = await fetch("http://localhost:8000/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json",
               "x-api-key": import.meta.env.VITE_API_KEY },
    body: JSON.stringify({ message, session_id: sessionId }),
  });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}
```
Remember CORS on the FastAPI side (Tutorial T2 §2.7) — the #1 "why doesn't my frontend work" issue. Env vars: `VITE_`-prefixed in `.env`, accessed via `import.meta.env` (never put real secrets in frontend env — they ship to the browser; the API key here is a low-privilege public one, real auth belongs server-side).

### 2.6 Streaming chat — the AI-specific pattern
Consume your SSE endpoint (T2 §2.6) and render tokens live:
```jsx
function useStreamingChat(apiUrl) {
  const [messages, setMessages] = useState([]);
  const [streaming, setStreaming] = useState(false);

  async function send(text, sessionId) {
    setMessages(prev => [...prev, { role: "user", text },
                                  { role: "assistant", text: "", sources: [] }]);
    setStreaming(true);
    const r = await fetch(`${apiUrl}/chat/stream`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, session_id: sessionId }),
    });
    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n\n"); buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const evt = JSON.parse(line.slice(6));
        if (evt.token) setMessages(prev => {
          const copy = [...prev];
          copy[copy.length-1] = { ...copy[copy.length-1],
                                  text: copy[copy.length-1].text + evt.token };
          return copy;
        });
        if (evt.sources) setMessages(prev => {
          const copy = [...prev];
          copy[copy.length-1] = { ...copy[copy.length-1], sources: evt.sources };
          return copy;
        });
      }
    }
    setStreaming(false);
  }
  return { messages, send, streaming };
}
```
This custom **hook** (a function using hooks, named `useX`) is reusable across every chat UI you build. The immutable-update dance on the last message is the key trick.

### 2.7 Forms & file upload (ingest UI)
```jsx
function Upload({ onDone }) {
  const [progress, setProgress] = useState(null);

  async function handleFile(e) {
    const file = e.target.files[0];
    const form = new FormData();
    form.append("file", file);
    form.append("dept", "hr");
    setProgress("uploading…");
    const r = await fetch("http://localhost:8000/ingest",
                          { method: "POST", body: form });
    const data = await r.json();
    setProgress(`✅ ${data.chunks} chunks added`);
    onDone?.();
  }
  return <div><input type="file" onChange={handleFile} accept=".pdf,.docx,.md"/>
              {progress && <p>{progress}</p>}</div>;
}
```

### 2.8 Charts (dashboards — Modules 16–17)
```bash
npm install recharts
```
```jsx
import { LineChart, Line, XAxis, YAxis, Tooltip } from "recharts";

function CostTrend({ runs }) {   // runs: [{date, cost_usd}]
  return (
    <LineChart width={500} height={200} data={runs}>
      <XAxis dataKey="date" /> <YAxis /> <Tooltip />
      <Line type="monotone" dataKey="cost_usd" stroke="#e07a3f" dot={false}/>
    </LineChart>
  );
}
```

### 2.9 Sharing state — lift up, or context
Sibling components needing the same state → move it to the parent and pass down (lifting state). App-wide values (current user, theme) → `createContext` + `useContext`. For this course's UIs that's all you need; reach for Redux/Zustand only when prop chains hurt.

### 2.10 Production build & serving
```bash
npm run build          # → dist/ static files
```
Serve `dist/` from nginx (Module 21 pattern) with `/api` proxied to FastAPI — exactly the capstone topology. Never run `npm run dev` in production.

---

## 3. Exercises
1. Build the 2.3 chat against your Module 09 `/chat` (non-streaming first).
2. Convert it to streaming with the 2.6 hook; add a blinking cursor while `streaming`.
3. Render `sources` as CitationChips under each assistant message; click expands the chunk text (another useState).
4. Build the 2.4 dashboard against your Module 16 eval API with 30s polling + a recharts trend line.
5. Break CORS on purpose (remove the middleware) and read the browser console error — recognize it forever.

## 4. Quiz
1. Why must state updates create new objects/arrays?
2. What does the useEffect dependency array control, and what does `[]` mean?
3. Why does every list item need a key?
4. Where do real secrets belong in a React app?
5. What is a custom hook?

<details><summary>Answers</summary>
1. React detects changes by reference; mutation goes unnoticed → no re-render. 2. When the effect re-runs; [] = once on mount. 3. Stable identity so React can efficiently reconcile list changes. 4. On the server — anything in frontend code/env ships to the browser. 5. A reusable function that composes hooks (useState/useEffect), named useX.
</details>

## 5. Mini Project — RAG Chat UI (2–3 h)
A polished chat frontend for your Module 09 Company Knowledge Assistant:
```
rag-chat-ui/
└── src/
    ├── App.jsx            # layout: header, chat, upload sidebar
    ├── hooks/useStreamingChat.js
    └── components/ (Chat.jsx, Message.jsx, CitationChip.jsx, Upload.jsx)
```
Features: streaming tokens, citation chips with expandable sources, upload with chunk-count feedback, "thinking…" indicator, auto-scroll to newest message, Enter-to-send. **This UI is reused nearly verbatim in capstone Phase 6.**
**Common errors:** state mutation making tokens not render (2.3 rules); double message on Enter+click (disable button while streaming); CORS (T2 §2.7).
**Enhancements:** dark mode via context; markdown rendering (`react-markdown`) for answers; session switcher.

## 6. When to use during the program
| When | What you'll use |
|---|---|
| Modules 01–15 | Plain HTML is fine — skip React |
| **Module 16** (Quality Dashboard) | 2.4 polling, 2.8 charts |
| **Module 17** (Monitoring Platform) | Dashboard patterns + alert badge state |
| **Module 19–20** (upload UIs, analyst) | 2.7 uploads, 2.8 charts |
| **Capstone Phase 6** | Everything — Chat.jsx, Upload.jsx, Admin.jsx |

## 7. Common Mistakes
| Mistake | Fix |
|---|---|
| Mutating state (`arr.push`) | Spread into new arrays/objects |
| Missing effect cleanup (intervals) | Return cleanup function |
| Fetch in render body | useEffect |
| Secrets in VITE_ env vars | Server-side only |
| index as key on reordering lists | Stable ids |
