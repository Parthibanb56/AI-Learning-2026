# Module 09 — RAG Fundamentals

## 1. Learning Objectives
Explain why RAG exists and its full pipeline · chunk documents well · build retrieval + context injection + grounded generation · handle "answer not in context" · build a complete RAG chatbot (Milestone 2).

## 2. Estimated Study Time
6–8 days (~16 h). The most important module in the program.

## 3. Prerequisites
Modules 06 (prompting), 07 (embeddings), 08 (vector DBs).

---

## 4. Theory

### 4.1 The problem RAG solves
LLMs: knowledge frozen at training cutoff · zero access to your private data · hallucinate when unsure · context windows can't hold your whole corpus. **Retrieval-Augmented Generation:** at question time, *retrieve* the relevant slices of your data and *inject* them into the prompt, instructing the model to answer only from them.

### 4.2 The pipeline
```
INGESTION (offline, once per document)
  Documents → Load → Chunk → Embed → Store in vector DB

QUERY (online, per question)
  Question → Embed → Retrieve top-k chunks → Build prompt
           → LLM answers FROM the chunks → Answer + citations
```

### 4.3 Chunking — where RAG quality is won or lost
One vector can't represent a 50-page document; chunks are the retrieval unit.
- **Fixed-size** (e.g. 800 chars): simple baseline; can split mid-sentence.
- **Recursive character splitting** (the standard default): try to split on `\n\n`, then `\n`, then `. `, then chars — respects structure when possible.
- **Overlap** (10–20%): repeats chunk edges so ideas spanning a boundary survive.
- **Structure-aware:** split on markdown headings / PDF sections; attach the heading to each chunk.
Size trade-off: small chunks = precise retrieval, fragmented context; large chunks = full context, diluted embeddings + wasted window. **Start at ~500–1000 characters with 100–150 overlap, then tune on real questions.**
Always store metadata per chunk: `source, page, section, chunk_index` — for citations and debugging.

### 4.4 Retrieval
Top-k similarity (k=3–5 to start). Levers when quality disappoints:
- **k and thresholds:** low best-score → "I don't know" path rather than forcing an answer.
- **Metadata filters:** scope to the right source/date/user permissions.
- **Reranking (know the concept):** over-retrieve k=20, rescore with a cross-encoder or LLM, keep top-3 — big precision boost, extra latency.
- **Query rewriting:** "what about pricing?" is context-dependent; rewrite with chat history before embedding.

### 4.5 Context injection — the RAG prompt
```
System:
You answer questions using ONLY the provided context.
If the context doesn't contain the answer, say
"I don't have that information in the knowledge base."
Cite sources as [source, page].

User:
<context>
[1] (handbook.pdf, p.12) "...vacation policy allows 20 days..."
[2] (handbook.pdf, p.13) "...carry over up to 5 unused days..."
</context>

Question: How many vacation days can I carry over?
```
Rules: delimiters around context (injection defense too) · number chunks for citations · explicit refusal instruction · question after the context · temperature ≤0.3.

### 4.6 Failure modes → diagnosis
| Symptom | Likely cause | Fix |
|---|---|---|
| Right answer exists but wrong chunks retrieved | chunking or embedding issue | resize chunks, structure-aware split, better model |
| Chunks right, answer wrong | prompt/generation | tighten instructions, lower temp, fewer chunks |
| Answers from model memory, not docs | weak grounding instruction | strict "ONLY from context" + refusal path |
| "I don't know" too often | k too low, threshold too strict, missing docs | raise k, re-check ingestion |
Debugging mantra: **always log and inspect the retrieved chunks before blaming the LLM.**

---

## 5. Examples

### Example 1 — Recursive chunker from scratch (understand it before using libraries)
```python
def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    seps = ["\n\n", "\n", ". ", " "]
    def split(t, si):
        if len(t) <= size: return [t]
        if si >= len(seps):                       # hard cut
            return [t[i:i+size] for i in range(0, len(t), size - overlap)]
        parts, out, buf = t.split(seps[si]), [], ""
        for p in parts:
            cand = (buf + seps[si] + p) if buf else p
            if len(cand) <= size: buf = cand
            else:
                if buf: out.append(buf)
                buf = p if len(p) <= size else (out.extend(split(p, si+1)) or "")
        if buf: out.append(buf)
        return out
    chunks = split(text, 0)
    # add overlap by prefixing tail of previous chunk
    return [chunks[0]] + [chunks[i-1][-overlap:] + chunks[i] for i in range(1, len(chunks))]
```

### Example 2 — Minimal complete RAG (one file, ~50 lines)
```python
# pip install chromadb anthropic pypdf
import chromadb, anthropic
from pypdf import PdfReader

client = anthropic.Anthropic()
db = chromadb.PersistentClient("./rag_db")
col = db.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})

def ingest(pdf_path):
    pages = [(i+1, p.extract_text() or "") for i, p in enumerate(PdfReader(pdf_path).pages)]
    ids, docs, metas = [], [], []
    for page_no, text in pages:
        for j, ch in enumerate(chunk_text(text)):
            ids.append(f"{pdf_path}-p{page_no}-c{j}")
            docs.append(ch)
            metas.append({"source": pdf_path, "page": page_no})
    col.upsert(ids=ids, documents=docs, metadatas=metas)
    print(f"Ingested {len(ids)} chunks")

RAG_PROMPT = """Answer ONLY from the context. If not answerable from it, say
"I don't have that information in the knowledge base." Cite as [page N].

<context>
{context}
</context>

Question: {q}"""

def ask(q, k=4):
    res = col.query(query_texts=[q], n_results=k)
    ctx = "\n\n".join(f"[page {m['page']}] {d}"
                      for d, m in zip(res["documents"][0], res["metadatas"][0]))
    r = client.messages.create(model="claude-sonnet-4-5", max_tokens=600,
        temperature=0.2,
        messages=[{"role": "user", "content": RAG_PROMPT.format(context=ctx, q=q)}])
    return r.content[0].text

ingest("handbook.pdf")
print(ask("How many vacation days do employees get?"))
```

### Example 3 — Refusal threshold
```python
res = col.query(query_texts=[q], n_results=k)
best = res["distances"][0][0]          # cosine distance: lower = closer
if best > 0.55:                        # tune on YOUR data
    return "I don't have information about that in the knowledge base."
```

---

## 6. Exercises
1. Ingest one PDF with chunk sizes 300 / 800 / 2000; ask the same 5 questions; record which size wins per question and why.
2. Log retrieved chunks for 10 questions; label each retrieval good/bad — compute your retrieval hit rate.
3. Ask something NOT in the document; verify refusal; then weaken the prompt and watch it hallucinate.
4. Add overlap 0 vs 150; find a question that only works with overlap (answer straddles a boundary).
5. Add page-number citations end-to-end and manually verify 3 of them.

## 7. Quiz
1. Two problems RAG solves that prompting alone can't?
2. Why does chunk size trade precision vs context?
3. What is overlap for?
4. First debugging step when RAG answers wrongly?
5. Why put the question after the context in the prompt?
6. Why temperature ≤0.3 for RAG?

<details><summary>Answers</summary>
1. Private/fresh knowledge beyond training data; grounding to reduce hallucination (also: corpora too big for context windows). 2. Small chunks embed sharply but fragment ideas; large chunks keep context but blur embeddings and waste tokens. 3. Preserving ideas that span chunk boundaries. 4. Inspect the retrieved chunks — retrieval bug vs generation bug. 5. Recency effect: models attend strongly to the end; the task stays in focus. 6. Faithful extraction, not creative writing.
</details>

## 8. Interview Questions
1. Draw the full RAG pipeline and name the failure mode at each stage.
2. How do you evaluate a RAG system? (retrieval hit rate, faithfulness, answer relevance — full rigor in Module 16)
3. Chunking strategy for: legal contracts vs Slack logs vs API docs?
4. A user asks a follow-up ("and what about managers?") — why does naive RAG fail and how do you fix it?
5. RAG vs fine-tuning vs long-context stuffing — decision framework.

## 9. Hands-On Lab (60 min)
Build Example 2 against a real PDF (an employee handbook, a manual, a thesis). Ask 10 questions: 6 answerable, 2 partially, 2 not at all. Log chunks for every question. Grade yourself.

---

## 10. Project 1 — Concept Demo: Ask Questions from One PDF (15–30 min)
Exactly Example 2, run against your own PDF, with a question loop. **Expected output:** grounded answers with page citations; refusal on out-of-scope. **Enhancement:** print the retrieved chunks above each answer with `--debug`.

## 11. Project 2 — Mini Project: PDF Chatbot (1–3 h)
**Objective:** conversational RAG — history + query rewriting.
**Scenario:** chat naturally with a policy manual, follow-ups included.
```
pdf-chatbot/
├── chatbot.py
├── rag.py         # ingest + retrieve (from demo)
└── prompts.py
```
The key addition — **rewrite before retrieve**:
```python
REWRITE = """Given the chat history and a follow-up question, rewrite the question
to be fully self-contained. Return only the rewritten question.

History:
{history}

Follow-up: {q}"""

def answer(q, history):
    standalone = llm(REWRITE.format(history=fmt(history), q=q)) if history else q
    chunks = retrieve(standalone, k=4)
    return llm(RAG_PROMPT.format(context=chunks, q=standalone)), standalone
```
Keep chat history for conversation flow, but retrieval always uses the standalone query.
**Expected output:** "What's the vacation policy?" → answer → "and for part-timers?" retrieves part-time chunks correctly.
**Common errors:** embedding the raw follow-up ("and for part-timers?" retrieves garbage); letting history balloon (trim to last 6 turns).
**Enhancements:** streaming answers; `sources` command showing last retrieval; multi-PDF with source filter.

## 12. Project 3 — Portfolio Project: Company Knowledge Assistant (1–2 days) — MILESTONE 2 ✅
**Objective:** full dockerized RAG service: upload → ingest → chat with citations. This is Milestone 2: a Complete RAG Chatbot.
**Scenario:** employees ask HR/IT/policy questions against uploaded internal docs.

**Architecture**
```
Web UI (upload + chat) → FastAPI → Rewriter → Retriever (Qdrant/Chroma, threshold) 
                                          → RAG prompt → Claude → answer + citations
                             │
                     Ingestion worker (pypdf → chunk → embed → upsert)
                     Query log (JSONL: q, rewritten q, chunks, scores, answer)
```
```
company-knowledge-assistant/
├── docker-compose.yml            # api + qdrant
├── api/
│   ├── main.py                   # /upload /chat /sources /health
│   ├── ingest.py  chunking.py  retrieve.py  prompts.py  llm.py
│   └── Dockerfile
├── web/index.html                # upload box + chat window + citation chips
├── eval/questions.jsonl          # 15 Q + expected-source labels
└── README.md
```
**Build guide:**
1. `/upload` (PDF/txt/md) → background ingestion; return chunk count.
2. `/chat` `{message, session_id}` → rewrite → retrieve (k=5, threshold refusal) → grounded answer with `[source, page]` citations → log everything.
3. Session store (in-memory dict) for history per session_id.
4. Mini evaluation script: run `eval/questions.jsonl`, report retrieval hit rate (expected source in top-5?) and manual answer grades. Put the table in the README.
5. Compose it; UI polished enough to demo.
**Expected output:** upload a handbook, hold a cited multi-turn conversation, refuse gracefully off-topic; eval hit rate reported (aim ≥80%).
**Common errors:** PDF text extraction garbage (scanned PDFs need OCR — note as limitation); citations pointing to wrong pages (metadata bug); answering from model memory (tighten grounding).
**Enhancements:** chunk-size config + eval comparison; delete-document endpoint; simple reranking (retrieve 15, ask a cheap LLM to pick best 4).

## 13. Assignment
Push everything, tag `milestone-2`. README must include: architecture diagram, eval table, and a "failure gallery" — 2 real failures with root-cause analysis.

## 14. Best Practices
Chunk with structure + overlap · store rich metadata · log retrievals always · explicit refusal path · rewrite queries in conversations · evaluate with a fixed question set.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Blaming the LLM before checking retrieval | Inspect chunks first |
| No refusal path | Threshold + instruction |
| Embedding raw follow-ups | Query rewriting |
| Chunk size by superstition | Tune on your eval set |
| No citations | Metadata → [source, page] |

## 16. Summary
RAG = ingestion (load→chunk→embed→store) + query (retrieve→inject→generate). Chunking and retrieval quality dominate; grounding prompts and refusal paths keep it honest. You shipped a complete evaluated RAG system — the core artifact of the AI engineering job market.

## 17. Next Module Preparation → `10-langchain.md`
You hand-rolled every piece — perfect. Next, see what frameworks abstract (and what they hide). `pip install langchain langchain-anthropic langchain-chroma` ready.
