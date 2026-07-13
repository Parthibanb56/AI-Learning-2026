# Module 19 — Knowledge Bases

## 1. Learning Objectives
Load and process PDFs, Word docs, Excel, CSV, web pages, and databases · handle real-world document quality (scanned PDFs, mixed encoding) · build a multi-source ingestion pipeline · design incremental updates · ship an enterprise knowledge repository.

## 2. Estimated Study Time
4–6 days (~11 h).

## 3. Prerequisites
Modules 08–09 (vector DBs, RAG).

---

## 4. Theory

### 4.1 The document diversity problem
In practice, knowledge lives across: PDFs (text + scanned + forms), Word/Excel files, Markdown, websites, email archives, Slack exports, databases, Confluence, SharePoint. Each requires a different loader; each has quality landmines (garbled characters, empty pages, header/footer noise, tables as whitespace). The ingestion layer is where AI projects quietly fail — dirty source data guarantees dirty retrieval.

### 4.2 Source types and tools
| Format | Tool | Key Issue |
|---|---|---|
| PDF (text) | `pypdf`, `pdfminer.six`, LangChain `PyPDFLoader` | Header/footer noise, column merge |
| PDF (scanned) | `pytesseract` + OpenCV, `pdfplumber`, AWS Textract | OCR errors; layout destruction |
| Word (.docx) | `python-docx`, LangChain `Docx2txtLoader` | Inline styles, tables, comments |
| Excel/CSV | `pandas`, `openpyxl` | Flattening table structure meaningfully |
| Markdown | Split on headings, pass through | Usually the easiest |
| Web pages | `trafilatura`, `BeautifulSoup`, `playwright` (dynamic) | Boilerplate, scripts, paywalls |
| Databases | SQL query → stringify rows | Schema awareness, PII (Module 18) |
| Email | `mailparser`, IMAP, `email` stdlib | Threading, quoting, attachments |

### 4.3 Text cleaning pipeline
```python
import re

def clean_doc_text(text: str) -> str:
    text = re.sub(r'\f', '\n', text)               # form feeds → newlines
    text = re.sub(r'[ \t]+', ' ', text)            # normalize whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)         # collapse blank lines
    text = re.sub(r'\.{3,}', '…', text)            # ellipsis noise
    # Remove running headers/footers (heuristic: short line repeated 3+ times)
    lines = text.split('\n')
    from collections import Counter
    freq = Counter(l.strip() for l in lines if 2 < len(l.strip()) < 80)
    boilerplate = {l for l, c in freq.items() if c > 5}
    text = '\n'.join(l for l in lines if l.strip() not in boilerplate)
    return text.strip()
```

### 4.4 Table handling — the hard case
Tables flatten catastrophically in naive extraction. Strategies:
- **Small tables (≤10 rows):** convert to Markdown or "key: value" prose — LLMs read it well.
- **Large tables:** chunk by row-group, always prepend the header to every chunk.
- **Analytical tables:** consider storing in the DB and using a SQL/text-to-SQL retrieval path (Module 20).
```python
def table_to_markdown(table) -> str:
    """Convert python-docx table to Markdown."""
    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
    if not rows: return ""
    header = "| " + " | ".join(rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in rows[0]) + " |"
    body = "\n".join("| " + " | ".join(r) + " |" for r in rows[1:])
    return "\n".join([header, sep, body])
```

### 4.5 Metadata enrichment (as important as the text)
Every chunk should carry: `source_path`, `source_type`, `page_or_section`, `title`, `last_modified`, `author`, `department/topic_tag`, `language`. Rich metadata enables filtered retrieval, citations, freshness ranking, and access control. Invest here.

### 4.6 Incremental ingestion
Brute-force re-ingest everything on every run is slow and expensive. Use content hashing for idempotency:
```python
import hashlib
def doc_hash(path: str) -> str:
    return hashlib.sha256(open(path,"rb").read()).hexdigest()

def needs_update(path, stored_hash):
    return doc_hash(path) != stored_hash
```
Store `{path: hash, last_ingested: ts}` in a sidecar JSON; only re-ingest changed files. On delete, remove chunks by source_path filter.

### 4.7 Ingestion pipeline design
```
Source files (any type)
    → FileWatcher / scheduled crawl
    → Loader (per-type)
    → Cleaner
    → Splitter (recursive, structure-aware)
    → Metadata enricher
    → Hash check (skip unchanged)
    → Embedder (batch)
    → Upsert to vector DB (deterministic IDs)
    → Update hash store
    → Emit ingest event (for observability)
```

---

## 5. Examples

### Example 1 — Multi-format loader dispatcher
```python
from pathlib import Path
from pypdf import PdfReader
import docx, pandas as pd

def load_document(path: str) -> list[dict]:
    """Returns list of {text, metadata} dicts."""
    p = Path(path)
    meta = {"source": str(p), "source_type": p.suffix, "title": p.stem}
    if p.suffix == ".pdf":
        reader = PdfReader(path)
        return [{"text": clean_doc_text(page.extract_text() or ""),
                 "metadata": {**meta, "page": i+1}}
                for i, page in enumerate(reader.pages) if page.extract_text()]
    elif p.suffix in (".docx",):
        doc = docx.Document(path)
        texts = []
        for elem in doc.element.body:
            tag = elem.tag.split('}')[-1]
            if tag == 'p':
                texts.append(elem.text)
            elif tag == 'tbl':
                pass  # convert to markdown (see 4.4)
        return [{"text": clean_doc_text("\n".join(texts)), "metadata": meta}]
    elif p.suffix in (".csv", ".xlsx"):
        df = pd.read_csv(path) if p.suffix == ".csv" else pd.read_excel(path)
        text = f"Table: {p.stem}\n" + df.head(200).to_markdown(index=False)
        return [{"text": text, "metadata": meta}]
    else:
        return [{"text": clean_doc_text(p.read_text(errors="ignore")), "metadata": meta}]
```

### Example 2 — Web page loader with boilerplate removal
```python
# pip install trafilatura
import trafilatura

def load_url(url: str) -> str:
    html = trafilatura.fetch_url(url)
    text = trafilatura.extract(html, include_tables=True, include_links=False)
    return clean_doc_text(text or "")
```

### Example 3 — Incremental ingest pipeline
```python
import json, hashlib
HASH_STORE = "ingest_hashes.json"

def run_ingest(doc_dir: str, collection):
    hashes = json.load(open(HASH_STORE)) if Path(HASH_STORE).exists() else {}
    changed = updated = skipped = 0
    for path in Path(doc_dir).rglob("*"):
        if not path.is_file() or path.suffix not in SUPPORTED: continue
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes.get(str(path)) == h: skipped += 1; continue
        docs = load_document(str(path))
        for i, doc in enumerate(docs):
            chunks = chunk_text(doc["text"])
            ids = [f"{path}-s{i}-c{j}" for j in range(len(chunks))]
            collection.upsert(ids=ids, documents=chunks,
                              metadatas=[doc["metadata"]] * len(chunks))
        hashes[str(path)] = h; changed += 1
    json.dump(hashes, open(HASH_STORE, "w"))
    print(f"Changed: {changed}  Skipped: {skipped}")
```

---

## 6. Exercises
1. Load a PDF with both text and a table page; compare extracted text quality across `pypdf` vs `pdfminer.six`.
2. Extract a Word doc's tables with `table_to_markdown`; verify an LLM can answer a question from it.
3. Load three web pages with `trafilatura`; ask a factual question from each — where does boilerplate sneak into answers?
4. Add an Excel sheet to your knowledge base; ask a question about a cell value.
5. Run `run_ingest` twice; confirm only changed files re-ingest on the second run.

## 7. Quiz
1. Why can't you just `page.extract_text()` a scanned PDF?
2. Table handling: when to convert to Markdown vs store in DB?
3. What does content hashing enable in an ingest pipeline?
4. Name three metadata fields that enable filtered retrieval.
5. Why should every chunk repeat the table header?

<details><summary>Answers</summary>
1. Scanned PDFs are images; extract_text returns empty. Requires OCR. 2. Small display tables → Markdown; large/analytical tables → DB + text-to-SQL. 3. Idempotent ingest — skip unchanged documents, update only changed ones. 4. source_path, department, last_modified (date filters), author, access_role. 5. Without headers, row chunks have orphaned column data that retrieval and the LLM can't interpret.
</details>

## 8. Interview Questions
1. Design an ingestion pipeline for a SharePoint with 200K docs and daily updates.
2. Table extraction from PDFs — approaches and tradeoffs at scale.
3. How do you handle language detection and multilingual content in a knowledge base?
4. A stakeholder wants "all company data" in the knowledge base — what do you do first? (Audit, classify, PII-scan, set retention rules)

## 9. Hands-On Lab (60 min)
Load a mixed-format folder (2 PDFs, 1 docx, 1 CSV, 1 website) using the dispatcher (Example 1 + 2); run Example 3's incremental pipeline; count chunks per source; query the resulting collection with 5 questions.

---

## 10. Project 1 — Concept Demo: Import a PDF (15–30 min)
Load, clean, chunk, and display a PDF showing: pages loaded, chunks generated, character distribution, top-5 most frequent non-stopword terms per page. **Expected:** clear visibility into what the RAG system actually sees. **Enhancement:** compare clean() before/after on a page with headers.

## 11. Project 2 — Mini Project: Multi-Document Search (1–3 h)
**Objective:** load 4 document types (PDF, DOCX, CSV, MD) into a unified Chroma collection with rich metadata, and expose a FastAPI search endpoint with source-type filtering.
```
multi-doc-search/
├── ingest/ (loader.py, cleaner.py, chunker.py, pipeline.py)
├── api/ (main.py: /ingest, /search?q=&type=&dept=, /sources)
├── data/ (mixed_docs/)
└── tests/test_loaders.py    # one test per format
```
`/ingest` processes an uploaded file: detect type → load → clean → chunk → embed → upsert with type metadata.
`/search` returns top-5 with source_type icons for the UI.
**Expected output:** one search API handles all types; filtering by source_type shows format-specific results.
**Common errors:** empty PDF pages crashing the chunker (filter len < 100); DOCX images not extracted (note limitation); CSV without headers (require or auto-detect).
**Enhancements:** drag-and-drop UI; async background ingest with status polling; per-source chunk count stats page.

## 12. Project 3 — Portfolio Project: Enterprise Knowledge Repository (1–2 days)
**Objective:** production knowledge platform: multi-source ingest, incremental updates, access control, and a conversational search API — ready to be the retrieval layer in your capstone.

**Architecture**
```
File Watcher / Upload API / Web Crawler
    → Ingestion Pipeline (all formats, hash-based, PII scan)
    → Qdrant (dept-tagged, role-tagged, hash-tracked)
    ← Search API (semantic + metadata filter + access control)
    ← RAG Chat API (reuses Module 09 pipeline, sources cited)
    → Ingest Log + Health Dashboard
```
```
enterprise-knowledge-repo/
├── docker-compose.yml           # api, qdrant
├── api/
│   ├── ingest/ (pipeline.py, loaders/, cleaner.py, chunker.py)
│   ├── search/ (retrieve.py, access_control.py)
│   ├── chat/ (rag.py, rewrite.py — Module 09 patterns)
│   ├── admin/ (stats.py, rehash.py, delete_source.py)
│   └── main.py
├── data/seed/                   # 20+ docs across 3 depts and 3 formats
├── web/index.html               # upload + chat + admin panel
└── README.md
```
**Build guide:**
1. Ingestion: loader dispatcher (all 5 types) → cleaner → recursive chunker → PII scan (Module 18) → metadata enrichment → hash-skip → Qdrant upsert.
2. Access control: user object carries `role` and `departments`; retrieval always filters by `allowed_roles` metadata.
3. Chat: Module 09 conversational RAG with rewriting; citations include `{source, type, page, dept}`.
4. Admin: `/admin/stats` (chunks per source, last ingest time), `/admin/delete` (remove all chunks for a source), `/admin/rehash` (rebuild hashes).
5. Web: upload (with type badge), chat panel (with citation chips), admin stats table.
**Expected output:** upload a PDF → appears in search within 30s → conversational queries answered with multi-format citations; access control verified by switching user roles.
**Common errors:** Qdrant payload key names differing between ingest and query filter (use constants); deleting chunks when a source is re-ingested (delete-then-upsert pattern, not append).
**Enhancements:** web crawler integration; Confluence/Notion API connector; full-text keyword fallback for exact-match queries; multilingual support.

## 13. Assignment
Push all three. README must include: a table of source types vs. quality issues encountered and how you resolved each.

## 14. Best Practices
Clean before embed (garbage in = garbage out) · rich metadata is the retrieval multiplier · incremental by content hash · tables as Markdown for small, SQL for large · PII scan before ingestion · version collection names by model.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| extract_text on scanned PDFs | OCR first (Tesseract/Textract) |
| Headers/footers in every chunk | Clean before chunk |
| Re-ingesting unchanged files | Content-hash gate |
| Tables as flat text | Markdown conversion for retrieval |
| No deletion path | delete-by-source before re-ingest |

## 16. Summary
Real-world knowledge bases ingest messy mixed-format documents. The ingestion pipeline — load, clean, chunk, enrich metadata, hash-check, upsert — is where RAG quality is mostly decided. You now have a production-grade repository that your capstone builds on.

## 17. Next Module Preparation → `20-sql-for-ai.md`
Your knowledge base now handles unstructured text. But the best answer to "what's the total revenue last quarter?" is a SQL query, not a retrieved chunk. Next: bridging natural language and databases.
