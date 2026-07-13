# Tutorial T2 — FastAPI Deep Dive

**Use from: Module 03 onward.** Module 03 introduces FastAPI in one section; this tutorial is the complete reference you'll return to through Modules 09, 16–22 and the capstone. ~8–10 h total.

## 1. Learning Objectives
Build production FastAPI services: routing, Pydantic validation, dependency injection, async, streaming (SSE), middleware, error handling, background tasks, testing, and project structure — the backend chassis of every AI project in this program.

---

## 2. Theory & Patterns

### 2.1 Minimal app → real app
```python
from fastapi import FastAPI
app = FastAPI(title="AI Service", version="1.0")

@app.get("/health")
def health():
    return {"status": "ok"}
```
Run: `uvicorn main:app --reload` → automatic interactive docs at `/docs` (Swagger) and `/redoc`. The docs come from your type hints — that's FastAPI's core idea.

### 2.2 Routing & parameters
```python
@app.get("/documents/{doc_id}")                    # path param
def get_doc(doc_id: int): ...

@app.get("/search")                                # query params
def search(q: str, k: int = 5, dept: str | None = None): ...
# /search?q=vacation&k=3&dept=hr  → validated + coerced automatically
```

### 2.3 Pydantic — validation at the boundary
```python
from pydantic import BaseModel, Field, field_validator

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    session_id: str
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)

    @field_validator("message")
    @classmethod
    def no_null_bytes(cls, v):
        if "\x00" in v: raise ValueError("invalid characters")
        return v.strip()

class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = []
    tokens_used: int

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse: ...
```
Bad input → automatic 422 with field-level details, zero code written. `response_model` also *filters* the output — extra fields never leak.

### 2.4 Dependency injection — the pattern that scales
```python
from fastapi import Depends, HTTPException, Header

def get_settings():                      # config once
    return Settings()

def get_current_user(x_api_key: str = Header(...)) -> User:
    user = lookup_key(x_api_key)
    if not user: raise HTTPException(401, "invalid key")
    return user

def get_retriever(settings=Depends(get_settings)):
    return Retriever(settings.qdrant_url)

@app.post("/chat")
def chat(req: ChatRequest,
         user: User = Depends(get_current_user),
         retriever=Depends(get_retriever)):
    ...
```
Dependencies are declared, cached per-request, and swappable in tests. Auth, DB sessions, retrievers, LLM clients — everything enters through `Depends`. This is how the capstone stays testable.

### 2.5 Async — when and why
LLM and DB calls are slow I/O. `async def` lets one worker serve many concurrent requests:
```python
@app.post("/chat")
async def chat(req: ChatRequest):
    answer = await llm_client.acomplete(req.message)   # non-blocking
    return {"answer": answer}
```
Rules: use `async def` + async clients (`anthropic.AsyncAnthropic`, `httpx.AsyncClient`) together. A **sync** call inside an `async def` blocks the whole event loop — if a library is sync-only, use a plain `def` endpoint (FastAPI runs it in a threadpool) or `await asyncio.to_thread(fn)`.

### 2.6 Streaming — SSE for AI chat
```python
from fastapi.responses import StreamingResponse
import anthropic, json

client = anthropic.AsyncAnthropic()

@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    async def gen():
        async with client.messages.stream(
            model="claude-sonnet-4-5", max_tokens=800,
            messages=[{"role": "user", "content": req.message}]) as s:
            async for text in s.text_stream:
                yield f"data: {json.dumps({'token': text})}\n\n"
        yield "data: {\"done\": true}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
```
Consume from JS with `EventSource` or `fetch` + ReadableStream (see Tutorial T3). This is the exact pattern in the capstone's chat.

### 2.7 Middleware & CORS
```python
from fastapi.middleware.cors import CORSMiddleware
import time

app.add_middleware(CORSMiddleware,
    allow_origins=["http://localhost:5173"],       # your React dev server
    allow_methods=["*"], allow_headers=["*"])

@app.middleware("http")
async def timing(request, call_next):
    start = time.monotonic()
    response = await call_next(request)
    response.headers["X-Process-Ms"] = str(round((time.monotonic()-start)*1000))
    return response
```
Module 18's SecurityGateway is exactly this middleware pattern, stacked.

### 2.8 Error handling done right
```python
from fastapi import HTTPException
from fastapi.responses import JSONResponse

class LLMUnavailable(Exception): ...

@app.exception_handler(LLMUnavailable)
async def llm_error(request, exc):
    return JSONResponse(status_code=502,
        content={"error": "AI service temporarily unavailable"})
# In endpoints: raise domain exceptions; map them centrally.
# Never leak stack traces or provider errors to clients.
```

### 2.9 Background tasks & lifespan
```python
from fastapi import BackgroundTasks
from contextlib import asynccontextmanager

@app.post("/ingest")
async def ingest(file: UploadFile, bg: BackgroundTasks):
    path = save_upload(file)
    bg.add_task(run_ingestion, path)     # returns immediately
    return {"status": "queued"}

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.embedder = load_model()    # load ONCE at startup (Module 07 lesson!)
    yield
    # cleanup on shutdown

app = FastAPI(lifespan=lifespan)
```

### 2.10 Testing
```python
from fastapi.testclient import TestClient
from app.main import app, get_current_user

app.dependency_overrides[get_current_user] = lambda: User(id="test", role="admin")
client = TestClient(app)

def test_chat_validates():
    assert client.post("/chat", json={"message": ""}).status_code == 422

def test_chat_answers(monkeypatch):
    monkeypatch.setattr("app.llm.complete", lambda *a, **k: "mocked answer")
    r = client.post("/chat", json={"message": "hi", "session_id": "s1"})
    assert r.status_code == 200
```
`dependency_overrides` is why DI matters — swap auth, LLMs, and DBs for fakes in one line.

### 2.11 Project structure (the standard used across this course)
```
app/
├── main.py          # app creation, router mounting, lifespan
├── config.py        # pydantic-settings from env
├── schemas.py       # Pydantic request/response models
├── deps.py          # shared dependencies
├── routers/         # one file per resource (chat.py, ingest.py, admin.py)
├── services/        # business logic (llm.py, retrieval.py) — no FastAPI imports!
└── middleware/
tests/
```
Routers thin, services thick, schemas at the boundary. Services having no FastAPI imports means your RAG logic runs in scripts, notebooks, and tests unchanged.

---

## 3. Exercises
1. Convert Module 03's service to the 2.11 layout with routers + services.
2. Add `get_current_user` API-key auth as a dependency; override it in a test.
3. Build the SSE endpoint (2.6) and consume it with `curl -N`.
4. Add the timing middleware; verify the header appears.
5. Write 5 tests: validation failure, auth failure, happy path (mocked LLM), streaming, and health.

## 4. Quiz
1. Where do FastAPI's automatic docs come from?
2. What breaks if you make a sync LLM call inside `async def`?
3. Two things `response_model` does?
4. Why should services/ never import FastAPI?
5. What makes dependencies test-friendly?

<details><summary>Answers</summary>
1. Type hints + Pydantic models — the schema is the code. 2. It blocks the event loop; ALL concurrent requests stall. 3. Validates/serializes output AND filters extra fields from leaking. 4. Keeps business logic reusable and testable outside HTTP. 5. dependency_overrides swaps any dependency for a fake in tests.
</details>

## 5. Mini Project — Production-Pattern AI Endpoint (2 h)
Rebuild your Module 03 `/summarize` with: 2.11 structure, API-key dependency, SSE streaming variant, timing middleware, central error handler, lifespan model loading, and 6 passing tests. This becomes your **template repo** — clone it at the start of Modules 09, 16, 17, 19, 20, and the capstone.

## 6. When to use during the program
| When | What you'll use |
|---|---|
| **Module 03** | Sections 2.1–2.3 (basics land here) |
| **Module 09** (RAG API) | 2.4 DI, 2.9 lifespan for model loading |
| **Modules 16–17** (dashboards) | 2.6 SSE, 2.7 CORS for React frontends |
| **Module 18** (security) | 2.7 middleware stacking, 2.8 error hygiene |
| **Module 21** (deploy) | 2.10 tests feed CI; health/ready endpoints |
| **Capstone Phase 2–3** | Everything, especially streaming + DI |

## 7. Common Mistakes
| Mistake | Fix |
|---|---|
| Sync calls in async endpoints | Async clients or `to_thread` |
| Logic in route handlers | Thin routers, thick services |
| Loading models per request | lifespan / startup once |
| Provider errors leaked to clients | Central exception handlers |
| No dependency injection | Everything via Depends → testable |
