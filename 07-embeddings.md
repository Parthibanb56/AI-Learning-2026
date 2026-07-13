# Module 07 — Embeddings

## 1. Learning Objectives
Explain what an embedding is · compute semantic similarity with cosine similarity · choose and use embedding models · build semantic search from scratch (before any vector DB).

## 2. Estimated Study Time
3–5 days (~10 h).

## 3. Prerequisites
Modules 02–03.

---

## 4. Theory

### 4.1 Vector representation
An **embedding** is a list of numbers (typically 384–3072 floats) representing the *meaning* of text. An embedding model maps text → a point in high-dimensional space where **semantically similar texts land close together**:
```
"How do I reset my password?"     → [0.12, -0.83, 0.44, ...]
"I forgot my login credentials"   → [0.11, -0.79, 0.48, ...]   ← close!
"Best pizza in Naples"            → [-0.67, 0.21, -0.05, ...]  ← far
```
This is the mathematical foundation of semantic search, RAG, recommendations, clustering, and deduplication. Crucially: similarity is by **meaning, not keywords** — "password reset" matches "forgot my login" with zero shared words.

### 4.2 Cosine similarity
Measures the angle between two vectors, ignoring length:
```
cos_sim(A, B) = (A · B) / (|A| × |B|)
  1.0 → identical direction (same meaning)
  0.0 → unrelated
 -1.0 → opposite
```
```python
import numpy as np
def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
```
If vectors are **normalized** (unit length), cosine similarity = dot product — which is why libraries normalize by default. Alternatives: Euclidean distance, dot product; cosine is the sane default for text.

### 4.3 Embedding models
| Option | Examples | Trade-off |
|---|---|---|
| Local open-source (sentence-transformers) | `all-MiniLM-L6-v2` (384-d, fast), `bge-large`, `e5` | Free, private, runs on CPU; slightly lower quality |
| API | Voyage AI (Anthropic-recommended), OpenAI `text-embedding-3-*`, Cohere | Best quality, cost per token, network dependency |

Key properties: **dimensions** (bigger ≈ more expressive, more storage), **max input tokens**, **language coverage**. Golden rule: **query and documents must use the SAME model** — vectors from different models live in incompatible spaces.

### 4.4 What embeddings enable
- **Semantic search:** embed all docs once; embed the query; return top-k most similar.
- **Clustering/dedup:** near-identical vectors = near-duplicate texts.
- **Classification:** nearest-neighbor voting over labeled embeddings (no training!).
- **RAG (Module 09):** semantic search feeding retrieved context into an LLM.

### 4.5 Practical realities
- Long documents must be **chunked** before embedding (full treatment in Module 09) — one vector can't represent a 50-page PDF faithfully.
- Embeddings are computed **once and stored**; only queries are embedded at request time.
- Brute-force similarity over ~100K vectors is fine with numpy; beyond that you need indexes → Module 08.

---

## 5. Examples

### Example 1 — First embeddings + similarity (local, free)
```python
# pip install sentence-transformers
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

sents = ["How do I reset my password?",
         "I forgot my login credentials",
         "Best pizza in Naples"]
vecs = model.encode(sents, normalize_embeddings=True)
print(vecs.shape)                       # (3, 384)

sim = vecs @ vecs.T                     # normalized → dot = cosine
print(np.round(sim, 2))
# [[1.00 0.71 0.05]
#  [0.71 1.00 0.03]
#  [0.05 0.03 1.00]]   ← password sentences cluster, pizza doesn't
```

### Example 2 — Semantic search in 20 lines
```python
docs = ["Refunds are processed within 5 business days.",
        "To change your plan, visit Settings > Billing.",
        "Two-factor authentication can be enabled in Security settings.",
        "Our API rate limit is 100 requests per minute.",
        "Contact support via chat 9am-5pm EST."]

doc_vecs = model.encode(docs, normalize_embeddings=True)

def search(query, k=2):
    qv = model.encode([query], normalize_embeddings=True)[0]
    scores = doc_vecs @ qv
    top = np.argsort(scores)[::-1][:k]
    return [(docs[i], float(scores[i])) for i in top]

print(search("how do I get my money back"))
# [('Refunds are processed within 5 business days.', 0.62), ...]
# zero keyword overlap — pure semantics
```

### Example 3 — Zero-training classifier via embeddings
```python
labeled = {"billing": ["I was charged twice", "refund my payment"],
           "technical": ["app crashes on start", "error 500 on upload"]}
proto = {lbl: model.encode(txts, normalize_embeddings=True).mean(0)
         for lbl, txts in labeled.items()}

def classify(text):
    v = model.encode([text], normalize_embeddings=True)[0]
    return max(proto, key=lambda l: v @ proto[l])

print(classify("my invoice is wrong"))   # billing
```

---

## 6. Exercises
1. Embed 10 sentences from two topics; print the full similarity matrix; verify block structure.
2. Find the similarity threshold that separates "same topic" from "different topic" in your data.
3. Compare `all-MiniLM-L6-v2` vs a larger model on 5 tricky query/doc pairs (negation, paraphrase).
4. Embed "The bank raised interest rates" and "I sat by the river bank" — does the model disambiguate "bank"? Discuss.
5. Time embedding 1,000 sentences; estimate throughput for 1M docs.

## 7. Quiz
1. Why does semantic search find matches with zero shared keywords?
2. Cosine similarity vs dot product — when identical?
3. Why must query and corpus share one embedding model?
4. Why chunk long documents before embedding?
5. What's precomputed vs computed per request in semantic search?

<details><summary>Answers</summary>
1. Embeddings encode meaning; similar meanings → nearby vectors regardless of wording. 2. When vectors are normalized to unit length. 3. Different models produce incompatible vector spaces; similarities become meaningless. 4. A single vector averages away details of long text; retrieval granularity suffers. 5. Document vectors precomputed and stored; only the query is embedded at request time.
</details>

## 8. Interview Questions
1. Explain embeddings to a product manager in 60 seconds.
2. Design semantic search for 10M support tickets — what breaks with brute force?
3. Keyword (BM25) vs semantic search — strengths of each? (foreshadows hybrid search, Module 20)
4. You switched embedding models — what must be redone and why?

## 9. Hands-On Lab (45 min)
Run Examples 1–3. Then embed the same sentence twice — identical vector (deterministic)? Embed a sentence and its typo-ridden version — similarity?

---

## 10. Project 1 — Concept Demo: Similarity Between Two Sentences (15–30 min)
CLI: input two sentences → print cosine similarity + a verdict (>0.7 similar / 0.4–0.7 related / <0.4 unrelated). Test 10 pairs including paraphrases and negations. **Expected output:** intuition for the score scale — record surprises (negation pairs score deceptively high!).

## 11. Project 2 — Mini Project: Semantic Search (1–3 h)
**Objective:** searchable corpus from a folder of .txt files, vectors persisted to disk.
**Scenario:** search your team's meeting notes by meaning.
```
semantic-search/
├── index.py     # build: read txts → embed → save vectors.npz + meta.json
├── search.py    # load → embed query → top-k with scores
└── notes/       # 20+ .txt files (generate with an LLM if needed)
```
Key snippets:
```python
# index.py
np.savez("vectors.npz", vecs=doc_vecs)
json.dump({"files": filenames, "texts": texts}, open("meta.json","w"))
# search.py — interactive loop printing top-3 with scores and filenames
```
**Expected output:** meaningful hits for paraphrased queries; sub-second search.
**Common errors:** re-embedding the corpus on every search (persist!); mixing normalized and unnormalized vectors.
**Enhancements:** `--rebuild` flag with mtime-based incremental indexing; highlight best-matching sentence within each doc.

## 12. Project 3 — Portfolio Project: FAQ Search Engine (1–2 days)
**Objective:** production-style FAQ semantic search API with match-confidence handling.
**Scenario:** deflect support tickets by matching user questions to an FAQ before humans see them.

**Architecture:** `FastAPI /search → embed query → top-k over FAQ vectors → threshold logic → {answer | related list | escalate}`

```
faq-search-engine/
├── README.md
├── docker-compose.yml
├── data/faqs.json            # 50+ Q&A pairs (LLM-generate for a fictional SaaS)
├── app/
│   ├── main.py               # /search, /faqs, /health
│   ├── embedder.py           # model load (once, at startup) + encode
│   ├── store.py              # build/load vector matrix + metadata
│   └── logic.py              # thresholding: strong / weak / no match
└── tests/test_logic.py
```
**Build guide:**
1. Startup event loads model + builds/loads index (embed both question AND question+answer; compare which retrieves better — mini experiment for the README).
2. `/search?q=` → top-3 with scores; logic: best ≥0.65 → confident answer; 0.45–0.65 → "did you mean…" list; <0.45 → escalate flag.
3. Log every query + best score to JSONL — this is your tuning data.
4. Dockerize (model download in image build or a volume-cached layer).
5. README: threshold-tuning table from ~20 test queries (your first retrieval evaluation!).
**Expected output:** accurate matching on paraphrases; sane behavior on out-of-scope queries ("what's the weather" → escalate).
**Common errors:** loading the model per request (30× slowdown — load once); thresholds copied from this doc instead of tuned on your data.
**Enhancements:** feedback endpoint (`helpful: true/false`) feeding threshold tuning; A/B two embedding models on logged queries.

## 13. Assignment
Push all three. In LEARNINGS.md: explain to your past self why keyword search failed where semantic search worked, with one concrete query pair from your project.

## 14. Best Practices
Normalize vectors · one model per index, versioned · precompute & persist · load models once at startup · tune thresholds on real logged queries.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Mixing embedding models | Re-embed everything on model change |
| Embedding whole documents | Chunk (Module 09) |
| Per-request model loading | Load at startup |
| Hardcoded similarity thresholds | Tune on a labeled query set |

## 16. Summary
Text → vectors → geometry of meaning. You built search, classification, and a thresholded FAQ engine on raw numpy. Next: what happens when brute force stops scaling.

## 17. Next Module Preparation → `08-vector-databases.md`
Estimate: 10M docs × 384 floats × 4 bytes = ? GB in RAM, and how long is a brute-force scan? That pain is why vector DBs exist.
