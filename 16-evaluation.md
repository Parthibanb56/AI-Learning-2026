# Module 16 — Evaluation

## 1. Learning Objectives
Understand why gut-feel is dangerous for AI quality · measure retrieval with precision/recall/MRR · measure generation with RAGAS metrics (faithfulness, answer relevance, context precision) · build an LLM-as-judge pipeline · A/B test system versions empirically · run evaluations automatically.

## 2. Estimated Study Time
5–7 days (~13 h).

## 3. Prerequisites
Modules 09 (RAG), 06 (structured output) — you eval what you've built.

---

## 4. Theory

### 4.1 Why evaluation exists
"It seems better" is how good AI systems become unreliable production disasters. Evaluation answers: *better than what, by how much, on which inputs?* It enables: regression detection (did this change break something?), version comparison (RAG v2 vs v1?), component debugging (is it the retriever or the generator?), and coverage analysis (which query types still fail?).

### 4.2 Evaluation hierarchy
```
Unit:    one function tested in isolation (chunk_text, extract_dates)
         → fast, cheap, should be 100% automated
Component: one stage under test (retriever, generator, tool selector)
         → test with a labeled set; human or LLM-as-judge
End-to-end: full pipeline, user-facing output quality
         → hardest; requires golden dataset; partial automation
```
Build each layer; don't skip to end-to-end only.

### 4.3 Retrieval metrics (the forgotten half)
Given a question and your answer's ground-truth source(s):
- **Recall@k**: fraction of relevant docs in top-k. "Does the retriever find what it needs?"
- **Precision@k**: fraction of top-k that are relevant. "Is there noise?"
- **MRR** (Mean Reciprocal Rank): average of 1/rank of first relevant — rewards finding it fast.
- **Hit@k**: binary — did at least one relevant doc appear in top-k? Simple and useful.
```python
def hit_at_k(expected_source, retrieved_ids, k):
    return any(expected_source in r for r in retrieved_ids[:k])
```
Build a labeling set: 20–50 questions + their expected source file/chunk. Automate this for every retrieval parameter change.

### 4.4 Generation metrics

**Reference-based (compare to a golden answer):**
- **Exact match / F1** — good for factoid questions.
- **ROUGE / BERTScore** — structural/semantic similarity to reference. Noisy for open-ended answers.
Limitation: golden answers are expensive to write, and many correct phrasings exist.

**Reference-free (LLM-as-judge):**
The dominant pattern for RAG evaluation:
- **Faithfulness** — Is every claim in the answer supported by the retrieved context? (Hallucination detector)
- **Answer Relevance** — Does the answer address the question asked?
- **Context Precision** — Are the retrieved chunks actually relevant to the question?
- **Context Recall** — Does the retrieved context contain the necessary information?

RAGAS (ragas.io) packages these into one callable library.

### 4.5 LLM-as-judge (DIY + RAGAS)
```python
FAITHFULNESS_PROMPT = """
Given the context and the answer, evaluate whether EVERY claim in the answer
is directly supported by the context. Score 0.0–1.0 where 1.0 means fully supported.
Return JSON: {{"score": float, "unsupported_claims": [str]}}

Context: {context}
Answer: {answer}"""
```
Use `claude-sonnet-4-5` as judge with temperature 0; use `claude-haiku-4-5-20251001` for batch scale.
Calibration: spot-check 20 cases manually; if your judge disagrees >20%, revise the prompt.

### 4.6 A/B testing with eval sets
```
baseline = run_pipeline_v1(eval_set)
candidate = run_pipeline_v2(eval_set)
compare(baseline, candidate):
  - per-question score delta
  - aggregate mean ± std
  - statistical significance if n ≥ 30 (t-test)
  - regression tracking: which questions got WORSE?
```
Never ship without a regression check.

### 4.7 The eval data problem
Getting ground truth is the hard part:
- **Human-labeled questions**: best; expensive.
- **Synthetic (LLM-generated)**: fast; generate questions from your own docs; use as a starting point, then filter by hand.
- **Production logs + feedback**: best long-term signal; thumbs-up/down becomes your test suite.
A 20-question eval set with clear pass/fail criteria beats 200 unlabeled vibes.

---

## 5. Examples

### Example 1 — RAGAS in 20 lines
```python
# pip install ragas langchain-anthropic
from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from langchain_anthropic import ChatAnthropic

samples = [SingleTurnSample(
    user_input=q, response=ans, retrieved_contexts=chunks, reference=ref_ans)
    for q, ans, chunks, ref_ans in eval_data]

dataset = EvaluationDataset(samples=samples)
result = evaluate(dataset,
    metrics=[faithfulness, answer_relevancy, context_precision],
    llm=ChatAnthropic(model="claude-sonnet-4-5"))
print(result)  # {faithfulness: 0.82, answer_relevancy: 0.91, context_precision: 0.74}
```

### Example 2 — DIY LLM-as-judge with structured output
```python
from pydantic import BaseModel
class FaithfulnessScore(BaseModel):
    score: float   # 0.0–1.0
    unsupported_claims: list[str]
    reasoning: str

judge = llm.with_structured_output(FaithfulnessScore)

def score_faithfulness(answer, context):
    return judge.invoke(FAITHFULNESS_PROMPT.format(context=context, answer=answer))
```

### Example 3 — Retrieval eval harness
```python
import json

eval_set = json.load(open("eval/questions.json"))
# [{question, expected_sources: [str]}]

def run_retrieval_eval(retriever, eval_set, k=5):
    hits, precisions = [], []
    for item in eval_set:
        retrieved = retriever.invoke(item["question"])
        ids = [d.metadata["source"] for d in retrieved[:k]]
        expected = item["expected_sources"]
        hits.append(any(e in ids for e in expected))
        relevant_in_k = sum(1 for i in ids if i in expected)
        precisions.append(relevant_in_k / k)
    return {"hit_at_k": sum(hits)/len(hits), "precision_at_k": sum(precisions)/len(precisions)}
```

---

## 6. Exercises
1. Build Example 3 over your Module 09 corpus; run it with k=1,3,5 — plot the curve.
2. Run RAGAS (Example 1) on 10 Q&A pairs from your Module 09 chatbot; identify the lowest-scoring metric.
3. Generate 20 synthetic evaluation questions from your docs using an LLM; have a human accept/reject each; keep the good ones.
4. Compare chunk_size=500 vs 1000 using your retrieval harness — let the numbers decide.
5. Introduce a deliberate regression (weaken the system prompt); confirm your eval catches it.

## 7. Quiz
1. What does faithfulness measure and what failure does it detect?
2. Why is reference-free evaluation better for open-ended RAG answers?
3. What is regression testing in the AI eval context?
4. How do you validate that your LLM judge is calibrated?
5. Minimum eval set size for statistical credibility?

<details><summary>Answers</summary>
1. Whether every claim is supported by context; detects hallucination/fabrication. 2. Many valid phrasings exist; comparing to one golden answer misses them and penalizes valid variation. 3. Checking that a system change didn't decrease scores on the existing eval set. 4. Sample 20 cases, score manually, compare to judge — disagree >20% → revise prompt. 5. 20–30 for directional signal; 100+ for statistical significance.
</details>

## 8. Interview Questions
1. Walk me through evaluating a RAG system end-to-end — every metric and why.
2. Your RAG faithfulness is 0.68. Systematic fix plan.
3. Business stakeholder says "it feels worse" after your improvement. How do you respond?
4. LLM-as-judge biases — name two and how to mitigate.
5. Design a continuous evaluation system for a production RAG chatbot.

## 9. Hands-On Lab (60 min)
Build Example 3 over Module 09 corpus, then run RAGAS on 10 pairs, then compare two chunking strategies. Write a one-page "eval report" (this skill is the difference between junior and senior AI engineers).

---

## 10. Project 1 — Concept Demo: Evaluate Two Responses (15–30 min)
Use the DIY judge (Example 2) to compare two answers to the same 5 RAG questions from Module 09 (answer A from temp=0, answer B from temp=0.7). Print per-question faithfulness + relevance + winner. **Expected:** temp 0 wins on faithfulness; temp 0.7 sometimes higher on relevance. **Enhancement:** add a "prefer A/B/tie" binary judge and compute agreement with the numeric score.

## 11. Project 2 — Mini Project: RAG Evaluation Suite (1–3 h)
**Objective:** automated eval harness producing a scored report for any RAG pipeline.
**Scenario:** you need to trust any change to your Module 09 chatbot before merging.
```
rag-eval-suite/
├── eval_harness.py     # run_eval(pipeline, eval_set) → EvalReport
├── metrics.py          # hit_at_k, precision_at_k, faithfulness (DIY), answer_relevancy
├── data/eval_set.json  # 20 questions with expected_sources + reference_answers
├── generate_synthetic.py  # LLM-generated Q&A from a corpus
└── reports/            # JSONL + markdown report per run
```
`eval_harness.py` interface:
```python
report = run_eval(my_rag_pipeline, "data/eval_set.json", k=4)
# Returns: EvalReport(hit_at_k=0.85, precision=0.71, faithfulness=0.88, 
#                     answer_relevancy=0.79, regressions=[], timestamp=...)
```
**Expected output:** one `make eval` command runs all metrics, saves to `reports/`, and prints a pass/fail table (fail = any metric below threshold).
**Common errors:** judge timeouts batching 20 questions at once (rate-limit sleep); eval set leaking into training (docs in eval shouldn't be used during index build — or note the caveat).
**Enhancements:** trend graph over runs using report history; per-question score table identifying hardest inputs.

## 12. Project 3 — Portfolio Project: AI Quality Dashboard (1–2 days)
**Objective:** live quality dashboard tracking your RAG system's eval metrics over time — a production-readiness signal.
**Scenario:** your team merges RAG changes weekly; the dashboard catches regressions before they hit users.

**Architecture**
```
Eval pipeline (cron / manual) → EvalReport → JSONL store
                                         → FastAPI /metrics /runs /compare
                                         → React dashboard (metric cards, trend lines, regression alerts)
```
```
ai-quality-dashboard/
├── docker-compose.yml
├── eval/ (harness, metrics, synthetic_gen.py, eval_set.json)
├── api/ (main.py: /run-eval, /metrics/latest, /runs, /compare/{a}/{b})
├── web/ (index.html: metric cards + Recharts trend lines + diff table)
└── README.md
```
**Build guide:**
1. `POST /run-eval` triggers async eval; appends `{run_id, ts, metrics, per_question}` to `runs.jsonl`.
2. `GET /compare/{run_a}/{run_b}` returns per-question deltas; highlights regressions.
3. Dashboard: metric cards with trend arrows, sparkline per metric (last 10 runs), regression table (questions whose score dropped >0.1).
4. "Run Eval" button with live progress log streamed via SSE.
5. README: screenshot, how to add a new eval question, threshold-setting guide.
**Expected output:** clicking "Run Eval" fills the dashboard; changing the chunking strategy shows a visible score delta in the trend.
**Common errors:** running eval synchronously in a request (timeout — async task); not persisting per-question scores (needed for diff).
**Enhancements:** Slack webhook on regression; per-metric threshold config; eval-set editor UI.

## 13. Assignment
Push all three. README of the dashboard: one real regression you caught during development, what caused it, and how you fixed it.

## 14. Best Practices
Eval set before system build · component before end-to-end · calibrate the judge · regression check every change · track per-question history, not just averages · synthetic gen → human filter, not raw synthetic.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| "It looks better" | Run the eval harness |
| Only end-to-end metrics | Component-level retrieval eval |
| Uncalibrated judge | 20-case spot-check vs human |
| Ignoring regressions | Per-question tracking |
| Eval set = training data | Separate held-out questions |

## 16. Summary
You can now measure your AI systems rigorously: retrieval hit-rate, precision, faithfulness, relevance, and regression tracking — automatically. This is the craft that separates junior hobbyists from senior AI engineers.

## 17. Next Module Preparation → `17-observability.md`
Eval tells you *if* something's wrong after the fact. Observability tells you *what's happening* in real time. Install LangSmith: `pip install langsmith`, set `LANGCHAIN_TRACING_V2=true`.
