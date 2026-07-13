# Module 10 — LangChain

## 1. Learning Objectives
Compose LLM apps with LCEL (chains) · use prompt templates and output parsers · plug in retrievers · define tools · understand LangChain's agent story · judge when a framework helps vs hurts.

## 2. Estimated Study Time
5–7 days (~13 h).

## 3. Prerequisites
Module 09 (you must know what the abstractions abstract).

---

## 4. Theory

### 4.1 What LangChain is
A framework of standard interfaces for LLM apps: models, prompts, retrievers, tools, memory — plus **LCEL** (LangChain Expression Language) for composing them with `|`. Value: swap providers/DBs without rewrites, huge integration catalog, built-in streaming/batching/async, LangSmith tracing (Module 17). Cost: abstraction layers to debug through. You've built RAG raw, so you'll always know what's under the hood.

### 4.2 Core objects
```python
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatAnthropic(model="claude-sonnet-4-5", temperature=0.2)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a concise assistant."),
    ("human", "Explain {topic} in {n} sentences."),
])
chain = prompt | llm | StrOutputParser()          # LCEL: a Runnable pipeline
print(chain.invoke({"topic": "embeddings", "n": 2}))
```
Every piece is a **Runnable**: `.invoke()`, `.stream()`, `.batch()`, `.ainvoke()` all come free.

### 4.3 LCEL composition patterns
```python
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda

# Parallel fan-out
combo = RunnableParallel(summary=sum_chain, keywords=kw_chain)
# result = {"summary": ..., "keywords": ...}

# Sequential with data shaping
pipeline = ({"text": RunnablePassthrough()} | prompt | llm | StrOutputParser())

# Arbitrary python steps
clean = RunnableLambda(lambda x: x.strip().lower())
```

### 4.4 Structured output, the framework way
```python
from pydantic import BaseModel
class Ticket(BaseModel):
    category: str
    urgency: int
    summary: str

structured = llm.with_structured_output(Ticket)
t = structured.invoke("My server is down and customers are furious!")
print(t.category, t.urgency)      # validated Pydantic object — no manual parsing
```

### 4.5 Retrievers — RAG in LCEL
```python
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

docs = PyPDFLoader("handbook.pdf").load()
chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120).split_documents(docs)
vs = Chroma.from_documents(chunks, HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"),
                           persist_directory="./db")
retriever = vs.as_retriever(search_kwargs={"k": 4})

rag = ({"context": retriever | RunnableLambda(lambda ds: "\n\n".join(d.page_content for d in ds)),
        "question": RunnablePassthrough()}
       | ChatPromptTemplate.from_template(
           "Answer only from context.\n<context>{context}</context>\nQ: {question}")
       | llm | StrOutputParser())
print(rag.invoke("How many vacation days?"))
```
Recognize every piece from Module 09 — that's the point.

### 4.6 Tools & agents (preview)
```python
from langchain_core.tools import tool

@tool
def get_stock_price(ticker: str) -> str:
    """Get the current stock price for a ticker symbol."""
    return lookup(ticker)
```
The decorator turns a typed, docstringed function into an LLM-callable tool schema. LangChain's modern agent runtime is **LangGraph** — Modules 11–12 go deep; here you just bind tools: `llm.bind_tools([get_stock_price])` and inspect `.tool_calls` on the response.

### 4.7 Framework judgment
Use LangChain when: standard patterns, provider flexibility, tracing, team conventions. Go raw when: one provider, hot paths needing control, debugging pain exceeds glue-code savings. Senior answer: "we use the framework at the edges and own our core prompt+retrieval logic."

---

## 5. Examples

### Example 1 — Provider swap in one line
```python
llm = ChatAnthropic(model="claude-sonnet-4-5")
# llm = ChatOpenAI(model="gpt-4o")        # rest of the app unchanged
```

### Example 2 — Streaming + batch for free
```python
for chunk in chain.stream({"topic": "docker", "n": 3}):
    print(chunk, end="", flush=True)

results = chain.batch([{"topic": t, "n": 1} for t in ["RAG", "HNSW", "LCEL"]])
```

### Example 3 — Branching with RunnableBranch
```python
from langchain_core.runnables import RunnableBranch
classify = (ChatPromptTemplate.from_template(
    "Classify as 'technical' or 'billing'. One word only: {q}") | llm | StrOutputParser())

router = RunnableBranch(
    (lambda x: "billing" in x["category"], billing_chain),
    technical_chain,
)
full = ({"category": classify, "q": RunnablePassthrough()}) | router
```

---

## 6. Exercises
1. Rebuild your Module 06 resume analyzer with `with_structured_output` — compare code size and reliability.
2. Convert your Module 09 demo to LCEL (Example in 4.5); verify identical answers.
3. Fan out summary + sentiment + keywords in parallel over one review; time vs sequential.
4. Break the RAG chain (empty retriever) and practice reading a LangChain stack trace.
5. `.batch()` sentiment over 20 reviews.

## 7. Quiz
1. What is a Runnable and what four methods come free?
2. What does `with_structured_output` replace from Module 06?
3. Where does the retriever fit in an LCEL RAG chain?
4. Name one genuine cost of the framework.
5. What runtime do modern LangChain agents use?

<details><summary>Answers</summary>
1. The universal composable unit; invoke/stream/batch/ainvoke. 2. Manual JSON-demand prompts + prefill + repair loops (schema-validated Pydantic instead). 3. Producing the `context` value inside the input map, before the prompt. 4. Debugging through abstraction layers / version churn. 5. LangGraph.
</details>

## 8. Interview Questions
1. LangChain: when would you adopt it and when avoid it? Defend both.
2. Explain LCEL's design — why is "everything a Runnable" powerful?
3. How does `with_structured_output` work under the hood? (tool-calling/JSON mode + Pydantic validation)
4. Migrate a raw-SDK RAG app to LangChain — plan and risks.

## 9. Hands-On Lab (45 min)
Sections 4.2 → 4.5 typed out and run (not pasted). Deliberately misspell a prompt variable and read the error — template validation is a feature.

---

## 10. Project 1 — Concept Demo: LLM Chain (15–30 min)
Three-step chain: outline (topic → 3 bullets) → expand (bullets → paragraph) → title (paragraph → punchy title), composed with LCEL, returning `{title, paragraph}` via RunnableParallel at the last stage. **Expected output:** one `invoke` runs the whole pipeline; `.stream()` the middle stage.

## 11. Project 2 — Mini Project: Document Q&A Assistant (1–3 h)
**Objective:** LangChain-native version of your Module 09 PDF chatbot with history-aware retrieval.
```
doc-qa-langchain/
├── app.py
└── requirements.txt  # langchain langchain-anthropic langchain-chroma langchain-huggingface pypdf
```
Structure: 4.5's RAG chain + a rewrite chain (`history + question → standalone question`) composed in front of the retriever; chat loop maintaining history list.
**Expected output:** feature parity with Module 09 mini project in ~½ the code.
**Common errors:** passing Message objects where strings are expected (use StrOutputParser between stages); forgetting `persist_directory`.
**Enhancements:** source-document return (`retriever` output kept in a parallel branch and printed as citations); swap Chroma→FAISS in two lines to prove the abstraction.

## 12. Project 3 — Portfolio Project: Multi-Tool AI Assistant (1–2 days)
**Objective:** an assistant that routes between three capabilities — RAG over docs, a calculator tool, and a (mock or real) web/API tool — with structured tool definitions.
**Scenario:** internal assistant answering policy questions, doing quick math, and checking live data.

**Architecture**
```
User → classify/route chain → { rag_chain | tool-calling llm (calculator, api_tool) | plain chat }
                                    → unified response formatter (with source/tool attribution)
```
```
multi-tool-assistant/
├── app/ (main.py CLI or FastAPI, chains.py, tools.py, rag.py, router.py)
├── data/docs/
└── README.md
```
**Build guide:**
1. `tools.py`: `@tool calculator(expression:str)` (safe eval via `numexpr` or ast), `@tool get_weather(city:str)` (mock dict or real API).
2. `rag.py`: 4.5's chain over `data/docs/`.
3. `router.py`: classification chain → RunnableBranch to the right sub-chain.
4. Tool path: `llm.bind_tools([...])` → execute `.tool_calls` → feed results back for the final answer (manual loop; you'll appreciate LangGraph next module).
5. Response formatter prefixes provenance: `📄 from docs` / `🔧 calculator` / `💬 general`.
6. README: routing decision table + 6 example transcripts.
**Expected output:** "what's our refund policy?" → RAG with citation; "what's 12.5% of 84,300?" → calculator; "weather in Berlin?" → tool.
**Common errors:** router misclassifying ambiguous inputs (add few-shot examples to the classifier); executing tool calls without returning results to the model.
**Enhancements:** confidence-based fallback ("unsure → ask user"); streaming; a `/trace` mode printing each stage's I/O (Module 17 preview).

## 13. Assignment
Push all three. README compares LangChain vs raw implementation honestly (lines of code, debuggability, flexibility).

## 14. Best Practices
Know the raw layer first · pin langchain versions · StrOutputParser at chain boundaries · keep prompts in code review, not buried in framework calls · structured output over string parsing.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Framework as magic | You built Module 09; peek under the hood |
| Version drift breakage | Pin + read changelogs |
| Message/str type confusion | Parsers between stages |
| Mega-chains impossible to debug | Compose small named chains |

## 16. Summary
LCEL composes prompts, models, retrievers, and tools into streaming, batchable pipelines; `with_structured_output` industrializes Module 06; retrievers industrialize Module 09. For stateful, cyclic, multi-step agent logic — LangGraph, next.

## 17. Next Module Preparation → `11-langgraph.md`
Notice how awkward the manual tool-execution loop felt. Graphs fix that. `pip install langgraph`.
