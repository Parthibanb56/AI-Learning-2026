# Module 03 — Python for AI

## 1. Learning Objectives
Write clean Python for AI work · manage virtual environments · call APIs with `requests` · process data with `pandas` · build and serve AI endpoints with FastAPI.

## 2. Estimated Study Time
5–7 days (~14 h). Skim faster if you already know Python — but do the FastAPI portfolio project regardless; it's the backbone of later modules.

## 3. Prerequisites
Module 02 (you'll wrap LLM calls in an API here).

---

## 4. Theory

### 4.1 Python essentials for AI work
```python
# Type hints — use them everywhere; they document and catch bugs
def score(text: str, threshold: float = 0.5) -> bool: ...

# Dataclasses / dicts for structured data
from dataclasses import dataclass
@dataclass
class Doc:
    id: str
    text: str
    score: float = 0.0

# Comprehensions
clean = [t.strip().lower() for t in texts if t]

# Context managers for resources
with open("data.txt") as f:
    content = f.read()

# Exceptions: catch narrowly
try:
    resp = call_llm(prompt)
except anthropic.RateLimitError:
    time.sleep(5)
```

### 4.2 Virtual environments (non-negotiable)
Every project gets its own env so dependency versions never collide:
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip freeze > requirements.txt  # pin what you actually use
```
Add `.venv/` to `.gitignore`.

### 4.3 requests — talking to any API
```python
import requests
r = requests.get("https://api.github.com/repos/anthropics/anthropic-sdk-python",
                 timeout=10)
r.raise_for_status()          # ALWAYS — silent failures are worse than crashes
data = r.json()
print(data["stargazers_count"])

r = requests.post(url, json={"q": "hello"}, headers={"Authorization": f"Bearer {key}"},
                  timeout=30)
```
Rules: always set `timeout`, always `raise_for_status()`, retry on 429/5xx with backoff.

### 4.4 pandas — tabular data in 10 patterns
```python
import pandas as pd
df = pd.read_csv("feedback.csv")
df.head(); df.info(); df.describe()          # look before you touch
df = df.dropna(subset=["text"])              # missing values
df["text"] = df["text"].str.strip().str.lower()
df["length"] = df["text"].str.len()          # derived column
long_ones = df[df.length > 100]              # filtering
df.groupby("channel")["score"].mean()        # aggregation
df.sort_values("score", ascending=False).head(10)
df["label"] = df["text"].apply(classify)     # apply a function
df.to_csv("out.csv", index=False)
merged = df.merge(users, on="user_id")       # joins
```

### 4.5 FastAPI — serving AI over HTTP
FastAPI = modern Python web framework: type-hint driven, auto-validating, auto-documenting (`/docs`), async-native — the de facto standard for AI services.

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="AI Service")

class AskRequest(BaseModel):     # request validated automatically
    question: str
    temperature: float = 0.2

class AskResponse(BaseModel):
    answer: str
    tokens: int

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    ...  # call LLM
    return AskResponse(answer=answer, tokens=used)
```
Run: `uvicorn main:app --reload` → interactive docs at `http://localhost:8000/docs`.

Async matters for AI: LLM calls are slow I/O; `async def` endpoints let one worker serve many concurrent requests.

---

## 5. Examples

### Example 1 — Robust API client with retry
```python
import time, requests

def get_json(url: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=10)
            if r.status_code == 429:
                time.sleep(2 ** attempt); continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            if attempt == retries - 1: raise
            time.sleep(2 ** attempt)
```

### Example 2 — pandas + LLM batch labeling
```python
import pandas as pd, anthropic
client = anthropic.Anthropic()

def sentiment(text: str) -> str:
    r = client.messages.create(model="claude-haiku-4-5-20251001", max_tokens=5,
        temperature=0,
        messages=[{"role":"user","content":
            f"Sentiment of this review, reply ONLY positive/negative/neutral:\n{text}"}])
    return r.content[0].text.strip().lower()

df = pd.read_csv("reviews.csv").head(20)   # small batch first — cost!
df["sentiment"] = df["review"].apply(sentiment)
print(df.sentiment.value_counts())
```

### Example 3 — Minimal FastAPI LLM endpoint (full file)
```python
# main.py
import anthropic
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI()
client = anthropic.Anthropic()

class Req(BaseModel):
    text: str = Field(min_length=1, max_length=8000)

@app.post("/summarize")
async def summarize(req: Req):
    try:
        r = client.messages.create(model="claude-sonnet-4-5", max_tokens=300,
            messages=[{"role":"user","content":f"Summarize in 2 sentences:\n{req.text}"}])
        return {"summary": r.content[0].text}
    except anthropic.APIError as e:
        raise HTTPException(502, f"LLM error: {e}")
```

---

## 6. Exercises
1. Create a venv, install pandas, freeze requirements, delete the venv, recreate it from the file.
2. Fetch any public JSON API with retries; deliberately use a bad URL and verify your error handling.
3. Load Module 01's feedback CSV in pandas; compute average text length per channel.
4. Add a `GET /health` endpoint to Example 3 returning `{"status":"ok"}` — every service needs one.
5. Send invalid JSON to `/summarize` and read FastAPI's 422 response — notice you wrote zero validation code.

## 7. Quiz
1. Why virtual environments per project?
2. What two things must every `requests` call include?
3. What does Pydantic do in FastAPI?
4. Why prefer `async def` for LLM endpoints?
5. `df.apply` vs a for-loop — tradeoffs?

<details><summary>Answers</summary>
1. Isolated, reproducible dependencies. 2. `timeout` and status checking (`raise_for_status`). 3. Validates/parses request+response bodies from type hints; generates docs. 4. LLM calls are slow I/O; async allows concurrency without threads. 5. apply is cleaner and idiomatic; both are row-wise Python speed — vectorized ops are faster when available.
</details>

## 8. Interview Questions
1. How do you structure a Python project for production (layout, deps, config)?
2. Explain async/await and when it helps (and when it doesn't).
3. How would you handle secrets like API keys? (env vars, never in code/git)
4. A pandas job on 10M rows is slow — first three things you'd try?

## 9. Hands-On Lab (45 min)
Build Example 3 from scratch, run with uvicorn, exercise it via `/docs`, then via `curl -X POST localhost:8000/summarize -H 'Content-Type: application/json' -d '{"text":"..."}'`.

---

## 10. Project 1 — Concept Demo: CSV Reader (15–30 min)
**Objective:** command-line CSV inspector. **Scenario:** analysts hand you unknown CSVs daily.
```python
# csv_inspect.py
import sys, pandas as pd
df = pd.read_csv(sys.argv[1])
print(f"Rows: {len(df)}  Columns: {list(df.columns)}")
print("\nDtypes:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())
print("\nSample:\n", df.head(3).to_string())
```
**Expected output:** instant profile of any CSV. **Enhancement:** flag columns >20% missing.

## 11. Project 2 — Mini Project: Data Cleaner (1–3 h)
**Objective:** reusable cleaning pipeline: dedupe, strip, normalize, validate, report.
**Scenario:** raw exported feedback data is messy; downstream AI needs clean text.
```
data-cleaner/
├── cleaner.py
└── requirements.txt   # pandas
```
```python
# cleaner.py
import argparse, pandas as pd

def clean(df: pd.DataFrame, text_col: str) -> tuple[pd.DataFrame, dict]:
    report = {"rows_in": len(df)}
    df = df.drop_duplicates()
    report["dupes_removed"] = report["rows_in"] - len(df)
    df = df.dropna(subset=[text_col])
    df[text_col] = (df[text_col].str.strip()
                                 .str.replace(r"\s+", " ", regex=True))
    df = df[df[text_col].str.len() >= 5]         # drop junk
    report["rows_out"] = len(df)
    return df, report

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input"); p.add_argument("--col", default="text")
    p.add_argument("--out", default="clean.csv")
    a = p.parse_args()
    df, rep = clean(pd.read_csv(a.input), a.col)
    df.to_csv(a.out, index=False)
    print(rep)
```
**Expected output:** `{'rows_in': 500, 'dupes_removed': 23, 'rows_out': 461}`
**Common errors:** cleaning before inspecting dtypes; chained-assignment warnings (operate on a copy).
**Enhancements:** language detection; export a JSON cleaning report; unit tests for `clean()`.

## 12. Project 3 — Portfolio Project: FastAPI AI Service (1–2 days)
**Objective:** production-style AI microservice — the template you'll reuse for the rest of the program.
**Scenario:** your company wants a single internal HTTP service for summarize / classify / extract.

**Architecture:** `Client → FastAPI (validation, auth key, rate awareness) → LLM wrapper (retry, usage log) → Anthropic API`

```
fastapi-ai-service/
├── README.md
├── requirements.txt        # fastapi uvicorn anthropic pydantic-settings
├── .env.example            # ANTHROPIC_API_KEY=...
├── app/
│   ├── main.py             # app + routers
│   ├── config.py           # pydantic-settings from .env
│   ├── llm.py              # retry wrapper + usage logging
│   ├── schemas.py          # request/response models
│   └── routes/
│       ├── summarize.py
│       ├── classify.py
│       └── extract.py      # structured JSON extraction
└── tests/test_api.py       # fastapi TestClient
```

**Build guide:**
1. `config.py`: load model name + key with `pydantic-settings`; never hardcode secrets.
2. `llm.py`: one `complete(system, user, temperature, max_tokens)` with 3-retry backoff on rate limits; log `{endpoint, input_tokens, output_tokens, ms}` per call to a JSONL file.
3. Endpoints: `/summarize` (n sentences), `/classify` (labels supplied in request), `/extract` (prompt the model to return JSON only; `json.loads` with a repair fallback).
4. Add `GET /health` and `GET /usage` (aggregate the JSONL).
5. Tests with `TestClient` mocking `llm.complete`.
6. README: endpoints table, curl examples, cost notes.

**Expected output:** three working endpoints visible in `/docs`; a usage log you can total.
**Common errors:** LLM returns JSON wrapped in ``` fences (strip them); blocking sync calls starving the event loop (fine for now; note it).
**Enhancements:** API-key header auth; streaming endpoint with `StreamingResponse`; Dockerfile (preview of Module 05).

## 13. Assignment
Push all three. In README of the service, document one failure mode you handled and how.

## 14. Best Practices
Venv + pinned requirements always · secrets in env vars · timeouts and retries on every network call · validate at the boundary (Pydantic) · log usage from day one.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Global pip installs | venv per project |
| No timeout on requests | `timeout=` always |
| Secrets committed to git | `.env` + `.gitignore` + `.env.example` |
| Trusting LLM JSON blindly | parse defensively, repair/retry |

## 16. Summary
You can now build the standard AI-service skeleton: validated FastAPI endpoints wrapping a retrying, usage-logged LLM client, with pandas for data prep. This skeleton recurs in nearly every later module.

## 17. Next Module Preparation → `04-nodejs.md`
Install Node 20+ (`node -v`). Think: which parts of your FastAPI service are language-agnostic patterns?
