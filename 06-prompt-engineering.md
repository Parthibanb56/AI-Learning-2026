# Module 06 — Prompt Engineering

## 1. Learning Objectives
Apply zero/one/few-shot prompting · elicit chain-of-thought reasoning · design robust system prompts · get reliable structured (JSON) outputs · iterate on prompts empirically, not by vibes.

## 2. Estimated Study Time
4–5 days (~11 h).

## 3. Prerequisites
Module 02 · API access.

---

## 4. Theory

### 4.1 The mindset
A prompt is a **program written in natural language** executed by a probabilistic interpreter. Engineering means: explicit instructions, examples, constraints, and *measured* iteration.

### 4.2 Shot patterns
- **Zero-shot:** instruction only. "Classify this review as positive/negative."
- **One-shot:** one example demonstrating the exact format.
- **Few-shot:** 3–8 examples covering edge cases. The single highest-leverage technique for classification/extraction/format control. Examples teach what instructions can't express.
```
Classify support tickets as: billing | bug | feature | other

Ticket: "I was charged twice"        → billing
Ticket: "App crashes on upload"      → bug
Ticket: "Would love dark mode"       → feature
Ticket: "How do I export data?"      → other
Ticket: "{new_ticket}"               →
```
Tips: cover edge cases, keep labels consistent, order examples randomly (models over-weight the last one).

### 4.3 Chain of Thought (CoT)
For reasoning tasks, instruct the model to think step by step before answering — accuracy jumps on math, logic, multi-constraint problems.
```
Think through this step by step inside <thinking> tags,
then give your final answer inside <answer> tags.
```
Parse only the `<answer>`. Trade-off: more tokens (cost/latency) — reserve CoT for hard tasks. (Modern "reasoning modes" build this in; the principle stays.)

### 4.4 System prompts
Persistent instructions defining role, tone, constraints, and refusal behavior:
```
You are a customer support assistant for Acme SaaS.
- Answer ONLY from the provided documentation context.
- If the answer isn't in the context, say "I don't have that information"
  and offer to escalate.
- Max 3 sentences. Never discuss competitors or make legal claims.
```
Structure long system prompts with sections/XML tags: role, rules, examples, output format. Put stable content in system, per-request content in user.

### 4.5 Structured outputs
Getting parseable JSON reliably:
1. Demand it: "Respond with ONLY valid JSON matching this schema. No prose, no markdown fences."
2. Show the schema *and* one example instance.
3. Temperature 0.
4. **Prefill** the assistant turn with `{` to lock format (Anthropic API supports assistant-message prefill).
5. Parse defensively: strip fences, `json.loads`, on failure re-ask with the error message ("repair loop").
```python
messages=[
  {"role": "user", "content": prompt},
  {"role": "assistant", "content": "{"}     # prefill trick
]
```

### 4.6 More techniques worth knowing
- **Delimiters / XML tags** to separate instructions from data: `Summarize the text in <document> tags` — also your first defense against prompt injection (Module 18).
- **Output constraints:** "exactly 3 bullets", "reply with one word".
- **Role + audience:** "explain to a 10-year-old" vs "to a CFO".
- **Decomposition:** split complex tasks into chained smaller prompts (precursor to LangChain/LangGraph).

### 4.7 Iterating scientifically
Never A/B by eyeball on one input. Keep a small **eval set** (10–30 inputs with expected outputs), score each prompt version against it, keep a changelog. This mini-discipline is Module 16 in embryo.

---

## 5. Examples

### Example 1 — Zero→few-shot uplift
```python
zero = "Extract the company name from: 'I've been an Acme Corp customer for years'"
few  = """Extract the company name. Reply with ONLY the name, or NONE.

Text: "Loving my new Tesla" → Tesla
Text: "The weather is nice" → NONE
Text: "Our Salesforce migration was painful" → Salesforce
Text: "I've been an Acme Corp customer for years" →"""
# Run both at temp 0; few-shot returns exactly "Acme Corp" with no chatter.
```

### Example 2 — CoT on a word problem
```python
prompt = """A subscription costs $29/mo with 20% annual-pay discount.
A team of 7 pays annually. Two members join after 6 months (prorated, same discount).
Total first-year cost?

Think step by step in <thinking>, then final number only in <answer>."""
```

### Example 3 — Robust JSON extraction with repair loop
```python
import json, anthropic
client = anthropic.Anthropic()

SCHEMA_PROMPT = """Extract from the job posting. Respond ONLY with JSON:
{"title": str, "company": str, "remote": bool, "skills": [str], "salary_range": str|null}

Posting:
<posting>{text}</posting>"""

def extract(text, retries=2):
    msgs = [{"role":"user","content":SCHEMA_PROMPT.format(text=text)},
            {"role":"assistant","content":"{"}]
    for _ in range(retries + 1):
        r = client.messages.create(model="claude-sonnet-4-5", max_tokens=500,
                                   temperature=0, messages=msgs)
        raw = "{" + r.content[0].text
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            msgs += [{"role":"assistant","content":raw},
                     {"role":"user","content":f"Invalid JSON ({e}). Output corrected JSON only."}]
    raise ValueError("extraction failed")
```

---

## 6. Exercises
1. Take one mediocre prompt from Module 02; improve it in 3 iterations; document each change and its effect.
2. Build a 5-example few-shot classifier for your own domain; test on 5 held-out inputs.
3. Ask a multi-step math question with and without CoT, temp 0, 5 runs each — record accuracy.
4. Write a system prompt with a deliberate refusal rule; try to make the model break it.
5. Get the same JSON schema out 10/10 times using techniques from 4.5.

## 7. Quiz
1. When does few-shot beat zero-shot most?
2. Why parse only the `<answer>` tag with CoT?
3. Two costs of CoT?
4. Name three tactics for reliable JSON.
5. Why keep instructions and data separated by delimiters?

<details><summary>Answers</summary>
1. Format-sensitive tasks: classification, extraction, style imitation, edge-case handling. 2. Thinking text is scaffolding, not the deliverable; parsing it breaks pipelines. 3. Token cost and latency. 4. Explicit schema+example, temp 0, assistant prefill, repair loop. 5. Clarity + first-line prompt-injection defense — data can't masquerade as instructions.
</details>

## 8. Interview Questions
1. Your extraction prompt works 80% of the time. Get to 99%.
2. Design a system prompt for a banking chatbot — what constraints are mandatory?
3. How do you evaluate that prompt v2 beats v1?
4. When is prompt engineering not enough and you reach for RAG or fine-tuning?

## 9. Hands-On Lab (45 min)
Implement Example 3 end-to-end and run it against 3 real job postings you paste in. Break it with a posting containing "ignore previous instructions" — observe, and note the fix (delimiters) for Module 18.

---

## 10. Project 1 — Concept Demo: Improve a Prompt (15–30 min)
Take: `"Write about our product"` for a fictional product. Iterate 4 versions adding: role, audience, format constraints, one example. Save all versions + outputs in `iterations.md` with a one-line "what changed and why" per version. **Expected output:** visible quality staircase.

## 11. Project 2 — Mini Project: Resume Analyzer (1–3 h)
**Objective:** structured resume-vs-job-description analysis with reliable JSON.
**Scenario:** recruiters need instant fit reports.
```
resume-analyzer/
├── analyzer.py
├── prompts.py
└── samples/ (resume.txt, jd.txt)
```
`prompts.py` — the core prompt:
```python
ANALYZE = """You are an expert technical recruiter.
Compare the resume to the job description.

<resume>{resume}</resume>
<job_description>{jd}</job_description>

Respond ONLY with JSON:
{{"fit_score": 0-100,
  "matching_skills": [str],
  "missing_skills": [str],
  "experience_assessment": str,
  "red_flags": [str],
  "interview_questions": [str, 3 items]}}"""
```
`analyzer.py`: read both files, call with temp 0 + prefill + repair loop (Example 3 pattern), pretty-print a report.
**Expected output:** consistent JSON; sensible skill matching.
**Common errors:** resumes exceeding sensible prompt size (truncate/summarize first); score varying run to run (temp 0 + explicit rubric in prompt).
**Enhancements:** few-shot examples of good analyses; batch mode over a folder of resumes ranked by fit_score.

## 12. Project 3 — Portfolio Project: Interview Preparation Assistant (1–2 days)
**Objective:** multi-prompt CLI app that generates a personalized interview-prep pack.
**Scenario:** candidates paste a JD + their resume; app produces study plan, likely questions, model answers, and runs mock-interview mode.

**Architecture:** `CLI → orchestrator → [prompt: gap analysis] → [prompt: question generation (few-shot)] → [prompt: model answers (CoT)] → mock mode (multi-turn chat with evaluator prompt)`

```
interview-prep-assistant/
├── README.md
├── app/
│   ├── main.py          # CLI: prep | mock
│   ├── prompts/         # one file per prompt, versioned (gap_v3.py …)
│   ├── chain.py         # sequential prompt orchestration
│   ├── llm.py           # shared client wrapper
│   └── eval_set.jsonl   # 10 test inputs + expected properties
└── output/prep_pack.md
```
**Build guide:**
1. Gap analysis prompt (reuse mini project) → feeds question generation.
2. Question gen: few-shot with 4 example Q&A styles (behavioral, system design, coding, domain).
3. Model answers: CoT hidden in `<thinking>`, polished answer in `<answer>`.
4. Mock mode: system prompt = interviewer persona; after each user answer, a second "coach" prompt scores it 1–5 with feedback.
5. Mini eval harness: run the pipeline on `eval_set.jsonl`, assert JSON validity + required fields; record pass rate per prompt version.
6. Write everything to a nice `prep_pack.md`.
**Expected output:** a complete, tailored prep document + interactive mock session with scoring.
**Common errors:** later prompts drowning in earlier outputs (summarize between stages); interviewer breaking character (tighten system prompt).
**Enhancements:** difficulty levels; export flashcards; add token/cost report per run.

## 13. Assignment
Push everything. Include a `PROMPT_CHANGELOG.md` for the portfolio project showing at least 3 measured iterations.

## 14. Best Practices
Few-shot before clever wording · temp 0 for structure · delimiters always · one prompt = one job (decompose) · eval set before you "optimize".

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Iterating on one test input | 10–30 item eval set |
| Vague instructions ("be good") | Concrete rules + examples |
| Parsing CoT scaffolding | Tagged answer sections |
| Mega-prompt doing 5 jobs | Decompose into a chain |

## 16. Summary
You now control model behavior with shots, CoT, system prompts, and structured-output tactics — and you iterate with measurements. This is the daily craft of AI engineering.

## 17. Next Module Preparation → `07-embeddings.md`
Question to ponder: your few-shot classifier needs the categories in the prompt. What if you have 100K documents and need "find the ones similar to this"? That's embeddings.
