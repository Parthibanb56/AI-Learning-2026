# Module 08 — Vector Databases

## 1. Learning Objectives
Explain why vector DBs exist (ANN indexes) · use Chroma end-to-end · understand FAISS, Pinecone, Weaviate, Qdrant and when to choose each · use metadata filtering · run a vector DB in Docker.

## 2. Estimated Study Time
4–6 days (~12 h).

## 3. Prerequisites
Module 07 · Docker (Module 05).

---

## 4. Theory

### 4.1 Why not numpy forever?
Brute force compares the query to *every* vector: O(N). At 10M × 1536-d that's ~60 GB and seconds per query. Vector DBs use **Approximate Nearest Neighbor (ANN)** indexes — trade a sliver of recall for 100–1000× speed:
- **HNSW** (hierarchical graphs) — the dominant index: fast, high recall, RAM-hungry.
- **IVF** (cluster then search nearest clusters) — memory-friendlier.
- **PQ/quantization** — compress vectors to fit RAM.

Plus database features numpy lacks: persistence, CRUD, **metadata filtering** ("only docs where dept=HR and year≥2024"), replication, auth.

### 4.2 The landscape
| DB | Type | Sweet spot |
|---|---|---|
| **Chroma** | Embedded/local, dead simple | Learning, prototypes, small prod (our default) |
| **FAISS** | Library (Meta), not a DB | Max-performance in-process search; you build persistence |
| **Qdrant** | Server (Rust), Docker-friendly | Serious self-hosted prod; great filtering |
| **Weaviate** | Server, batteries incl. (hybrid search, modules) | Teams wanting built-in vectorization |
| **Pinecone** | Managed SaaS | Zero-ops, pay-as-you-go, scale |
| **pgvector** | Postgres extension | You already run Postgres; moderate scale |

Decision path: prototype → Chroma; self-host prod → Qdrant/pgvector; no-ops → Pinecone.

### 4.3 Core operations (universal across DBs)
```
create collection (dimension, distance metric)
upsert (id, vector, metadata, document)
query (vector, top_k, metadata filter)
delete / update
```

### 4.4 Metadata filtering — the underrated killer feature
Pure similarity isn't enough in real apps: "similar AND from the 2026 policy AND department=legal". Pre-filtering + ANN is what production retrieval actually looks like, and it's central to secure RAG (per-user document permissions, Module 18).

### 4.5 Operational notes
- Distance metric must match your embedding norm (cosine for normalized text embeddings).
- Index build time vs query time trade-offs (HNSW `ef`, `M` parameters).
- Re-embedding = re-ingestion: version your collections (`docs_minilm_v1`).

---

## 5. Examples

### Example 1 — Chroma in 15 lines (persistent, local)
```python
# pip install chromadb
import chromadb
client = chromadb.PersistentClient(path="./chroma_db")
col = client.get_or_create_collection("support", metadata={"hnsw:space": "cosine"})

col.upsert(
    ids=["1", "2", "3"],
    documents=["Refunds take 5 business days.",
               "Enable 2FA under Security settings.",
               "API rate limit is 100 req/min."],
    metadatas=[{"topic": "billing"}, {"topic": "security"}, {"topic": "api"}],
)
res = col.query(query_texts=["how do I get my money back"], n_results=2)
print(res["documents"][0], res["distances"][0])
```
Note: Chroma embeds for you (default MiniLM) — or pass your own `embeddings=`.

### Example 2 — Metadata filtering
```python
res = col.query(query_texts=["limits"], n_results=3,
                where={"topic": "api"})                   # equality
res = col.query(query_texts=["limits"], n_results=3,
                where={"$and": [{"topic": {"$in": ["api","security"]}},
                                 {"year": {"$gte": 2024}}]})
```

### Example 3 — FAISS raw speed
```python
# pip install faiss-cpu
import faiss, numpy as np
vecs = np.random.rand(100_000, 384).astype("float32")
faiss.normalize_L2(vecs)
index = faiss.IndexHNSWFlat(384, 32)   # HNSW, M=32
index.add(vecs)
D, I = index.search(vecs[:1], k=5)     # ms-level query over 100K
```

### Example 4 — Qdrant via Docker (server mode)
```bash
docker run -d -p 6333:6333 -v qdrant_data:/qdrant/storage qdrant/qdrant
```
```python
# pip install qdrant-client
from qdrant_client import QdrantClient, models
q = QdrantClient("localhost", port=6333)
q.recreate_collection("docs",
    vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
q.upsert("docs", points=[models.PointStruct(id=1, vector=v.tolist(),
         payload={"dept": "HR", "text": "..."})])
hits = q.search("docs", query_vector=qv.tolist(), limit=3,
    query_filter=models.Filter(must=[models.FieldCondition(
        key="dept", match=models.MatchValue(value="HR"))]))
```

---

## 6. Exercises
1. Load your Module 07 notes corpus into Chroma; compare results with your numpy search — identical top-3?
2. Add `source` and `date` metadata; run 3 filtered queries.
3. Benchmark: 50K random vectors — numpy brute force vs FAISS HNSW query latency.
4. Kill and restart the Qdrant container — verify data persisted via the volume.
5. Read back a stored document by id from Chroma (`col.get(ids=["1"])`).

## 7. Quiz
1. What does "approximate" in ANN trade away, for what?
2. HNSW's main resource cost?
3. Why is metadata filtering essential in production retrieval?
4. Chroma vs Qdrant vs Pinecone — one-line positioning each.
5. You switch embedding models. What happens to the collection?

<details><summary>Answers</summary>
1. A little recall (may miss a true neighbor) for orders-of-magnitude speed. 2. RAM (graph lives in memory). 3. Real queries combine similarity with structured constraints: permissions, recency, source. 4. Chroma: simplest local; Qdrant: self-hosted prod server; Pinecone: managed SaaS. 5. Incompatible vectors — create a new versioned collection and re-ingest.
</details>

## 8. Interview Questions
1. Design the retrieval layer for 50M documents with per-user access control.
2. HNSW vs IVF — how do they work and when to pick which?
3. Your vector search returns irrelevant results — systematic debugging steps? (embedding model? chunking? metric mismatch? filter bug?)
4. pgvector vs a dedicated vector DB — decision factors?

## 9. Hands-On Lab (45 min)
Run Examples 1, 2, 4. Add Qdrant to your Module 05 compose stack and query it from the API container by service name.

---

## 10. Project 1 — Concept Demo: Store and Search Vectors (15–30 min)
Chroma script: upsert 10 documents about two topics with topic metadata → query with and without a filter → print documents + distances. **Expected output:** filter visibly constrains results. **Enhancement:** update one document and re-query.

## 11. Project 2 — Mini Project: Chroma Search System (1–3 h)
**Objective:** CLI knowledge search over markdown files with incremental ingestion.
**Scenario:** search your growing personal notes vault.
```
chroma-search/
├── ingest.py    # walk folder → split by heading → upsert (id=path#section, metadata: path, heading, mtime)
├── search.py    # query loop: top-5 with source path + heading + score
└── notes/
```
Key detail — **deterministic ids** enable re-runs to upsert instead of duplicate:
```python
doc_id = f"{path}#{i}"
col.upsert(ids=[doc_id], documents=[chunk],
           metadatas=[{"path": str(path), "heading": h, "mtime": mtime}])
```
**Expected output:** re-running ingest after editing a file updates only that file's chunks.
**Common errors:** duplicate ids across files; forgetting persistence path (data vanishes).
**Enhancements:** `--since` incremental ingest by mtime; `--path-filter` metadata query.

## 12. Project 3 — Portfolio Project: Knowledge Search Portal (1–2 days)
**Objective:** dockerized web search portal: FastAPI + Qdrant + minimal UI — the retrieval half of Module 09's RAG.
**Scenario:** a company portal to semantically search internal docs with department filters.

**Architecture**
```
Browser (search UI) → FastAPI (/ingest /search /stats) → sentence-transformers
                                        │
                                     Qdrant (Docker, volume)
```
```
knowledge-search-portal/
├── docker-compose.yml        # api + qdrant
├── api/ (main.py, embedder.py, qdrant_store.py, Dockerfile)
├── web/index.html            # search box, dept filter dropdown, results w/ scores
├── data/seed_docs.json       # 60+ docs across 4 departments (LLM-generate)
└── README.md
```
**Build guide:**
1. `POST /ingest` accepts `{text, title, dept}`; embeds; upserts with payload.
2. `GET /search?q=&dept=&k=` → embedded query + optional Qdrant filter → results with title, snippet, dept, score.
3. Seed script loads `seed_docs.json` on first boot.
4. `GET /stats` → collection count per dept.
5. UI: fetch + render; highlight scores <0.4 as "weak match".
6. Compose with volumes; README with architecture diagram + screenshots.
**Expected output:** filterable semantic search in the browser; data survives restarts.
**Common errors:** api container connecting to `localhost:6333` instead of `qdrant:6333`; dimension mismatch after switching models (recreate collection).
**Enhancements:** batch file upload; pagination; a second collection with a bigger model and a toggle to compare quality live.

## 13. Assignment
Push all three. README of the portal must include a filtering example showing why "similarity alone" would have returned a wrong-department doc.

## 14. Best Practices
Version collections by embedding model · deterministic ids for idempotent ingest · cosine metric for normalized text vectors · volumes for persistence · filter early, search after.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| localhost between containers | Service-name hostnames |
| Duplicate ingestion | Deterministic ids + upsert |
| Metric/normalization mismatch | Cosine + normalized, consistently |
| One giant unfiltered collection | Metadata design up front |

## 16. Summary
ANN indexes make similarity search scale; metadata filters make it useful. You can run Chroma locally, FAISS in-process, and Qdrant in Docker — and you've built the retrieval layer RAG sits on.

## 17. Next Module Preparation → `09-rag-fundamentals.md`
Your portal *finds* documents. Next: making an LLM *answer from them* — and the surprisingly deep art of chunking. Have a 10+ page PDF ready.
