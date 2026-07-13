# Module 02 — LLM Fundamentals

## 1. Learning Objectives
- Explain what an LLM is and how next-token prediction produces intelligence-like behavior
- Understand tokens, tokenization, context windows, temperature, top-p
- Explain attention and the transformer pipeline at an intuitive level
- Understand inference, hallucinations, fine-tuning vs prompting
- Call an LLM API programmatically and control its behavior

## 2. Estimated Study Time
5–7 days (~15 h). Theory 4 h · exercises/quiz 2 h · Demo 30 min · Mini 2–3 h · Portfolio 1–2 days.

## 3. Prerequisites
Module 01 · Python basics · An Anthropic API key (console.anthropic.com)

---

## 4. Theory

### 4.1 What is an LLM?
A Large Language Model is a transformer neural network with billions of parameters trained on one task: **predict the next token**. Trained on trillions of tokens of text, doing this well forces the model to internalize grammar, facts, reasoning patterns, code, and style.

Generation is autoregressive — one token at a time, each fed back in:
```
"The capital of France is" → [ Paris: 92%, located: 3%, a: 2% ... ] → pick → append → repeat
```

### 4.2 Tokens & Tokenization
LLMs don't see words or characters — they see **tokens** (subword chunks).
```
"AI engineering is fun"  →  ["AI", " engineering", " is", " fun"]      (4 tokens)
"unbelievable"           →  ["un", "believ", "able"]                   (3 tokens)
```
Rules of thumb: **1 token ≈ 4 characters ≈ 0.75 English words**. Code and non-English text use more tokens per "word".
Why you care: **you pay per token**, latency scales with tokens, and the context window is measured in tokens.

### 4.3 Context Window
The maximum tokens (input + output) the model can attend to in one call — e.g. 200K tokens for Claude. Everything the model "knows about your conversation" must fit here; the model has **no memory** between calls. This limitation is *why RAG exists* (Module 09).

```
┌──────────────── CONTEXT WINDOW ────────────────┐
│ system prompt │ history │ your message │ output │
└────────────────────────────────────────────────┘
```

### 4.4 Sampling: Temperature & Top-P
The model outputs a probability distribution over the next token. Sampling parameters shape how you pick from it:
- **Temperature 0** → almost deterministic, picks the most likely token. Use for extraction, classification, code.
- **Temperature ~1** → creative, diverse. Use for brainstorming, fiction.
- **Top-p (nucleus)** → sample only from the smallest set of tokens whose probabilities sum to p (e.g. 0.9). Adjust temperature *or* top-p, rarely both.

### 4.5 Attention & Transformers
**Self-attention:** every token computes relevance scores against every other token, so "it" in "The cat sat because **it** was tired" attends strongly to "cat". Stacked over dozens of layers, this builds deep contextual understanding — in parallel (fast on GPUs), across long ranges.

Pipeline diagram (memorize this):
```
Input
 ↓
Tokenization           text → token IDs
 ↓
Embeddings             IDs → vectors
 ↓
Transformer layers     [attention + feed-forward] × N
 ↓
Prediction             probability over next token
 ↓
Sampling → Output      pick token, append, loop
```

### 4.6 Inference
Running the trained model. Two phases: **prefill** (process the whole prompt — parallel, fast per token) and **decode** (generate output tokens one by one — this is why long outputs feel slow, and why responses *stream*).

### 4.7 Hallucinations
LLMs generate *plausible* text, not *verified* text. When the model lacks knowledge, it confidently fabricates. Causes: gaps in training data, ambiguous prompts, forced answers. Mitigations you'll master later: RAG (ground in real documents), tool use (look things up), lower temperature, "say 'I don't know' if unsure", and evaluation (Module 16).

### 4.8 Fine-tuning vs Prompting
- **Prompting** (this program's focus): steer a frozen model with instructions/examples. Cheap, instant, flexible.
- **Fine-tuning:** further train the model on your examples. Good for style/format at scale; bad for adding knowledge (use RAG for knowledge).
Decision rule: *prompting → RAG → fine-tuning*, in that order of escalation.

### 4.9 Chat structure
APIs take **messages** with roles:
- `system` — persistent instructions ("You are a support agent for Acme…")
- `user` / `assistant` — the conversation turns
The model is stateless: you resend the whole history every call.

---

## 5. Examples

### Example 1 — First API call
```python
import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY env var

resp = client.messages.create(
    model="claude-sonnet-4-5",
    max_tokens=300,
    system="You are a concise technical assistant.",
    messages=[{"role": "user", "content": "Explain tokens in 2 sentences."}],
)
print(resp.content[0].text)
print("Tokens used:", resp.usage.input_tokens, "in /", resp.usage.output_tokens, "out")
```

### Example 2 — Temperature side-by-side
```python
for temp in [0.0, 1.0]:
    resp = client.messages.create(
        model="claude-sonnet-4-5", max_tokens=60, temperature=temp,
        messages=[{"role": "user", "content": "Give a name for a coffee shop."}],
    )
    print(f"temp={temp}: {resp.content[0].text}")
# Run 3× each — temp 0 repeats itself; temp 1 varies
```

### Example 3 — Multi-turn chat is just resending history
```python
history = []
def chat(user_msg):
    history.append({"role": "user", "content": user_msg})
    resp = client.messages.create(model="claude-sonnet-4-5",
                                  max_tokens=500, messages=history)
    reply = resp.content[0].text
    history.append({"role": "assistant", "content": reply})
    return reply

print(chat("My name is Sam."))
print(chat("What's my name?"))   # works ONLY because we resent history
```

### Example 4 — Streaming
```python
with client.messages.stream(model="claude-sonnet-4-5", max_tokens=400,
        messages=[{"role": "user", "content": "Write a haiku about GPUs"}]) as s:
    for text in s.text_stream:
        print(text, end="", flush=True)
```

---

## 6. Exercises
1. Estimate the token count of a 1,000-word blog post. Then verify with the token counter you build below.
2. Run Example 2 five times at each temperature and record the variance.
3. Break Example 3 by not appending to `history` — observe amnesia. Explain why.
4. Ask the model an obscure factual question likely beyond its knowledge. Did it hallucinate or hedge? Add "If unsure, say so" to the system prompt and retry.
5. Compute rough cost: at $3 / 1M input tokens and $15 / 1M output, what does a 100K-context, 1K-output call cost?

## 7. Quiz
1. Why do LLMs need tokenization instead of processing raw characters or whole words?
2. What are the two things that must fit in a context window?
3. Temperature 0 vs 1 — when would you use each?
4. Why is a chat model "stateless" and how do apps fake memory?
5. Why do responses stream token by token?
6. Fine-tuning is the wrong tool for adding new knowledge. What's right, and why?

<details><summary>Answers</summary>
1. Subwords balance vocabulary size vs sequence length; handle unknown words gracefully. 2. All input (system+history+message) plus the generated output. 3. 0 for deterministic tasks (extraction, code); 1 for creative diversity. 4. No state persists server-side per call; apps resend history each time. 5. Decode generates one token at a time autoregressively. 6. RAG — retrieval grounds answers in current documents; fine-tuning mostly shapes style/format, and knowledge baked-in goes stale.
</details>

## 8. Interview Questions
1. Walk through what happens end-to-end when I send a prompt to an LLM API.
2. What is attention, intuitively, and why did it replace RNNs?
3. How would you reduce hallucinations in a customer-facing chatbot?
4. Your API bill tripled. What token-level factors would you investigate?
5. Prompting vs RAG vs fine-tuning — give a decision framework.

## 9. Hands-On Lab (45 min)
Set up: `pip install anthropic`, export `ANTHROPIC_API_KEY`. Run Examples 1–4. Then: cap `max_tokens=20` and observe truncation (`resp.stop_reason == "max_tokens"`); this is a real production failure mode.

---

## 10. Project 1 — Concept Demo: Token Counter (15–30 min)
**Objective:** internalize tokens and cost. **Scenario:** your team wants a pre-flight cost estimator for prompts.

`token_counter.py`:
```python
import anthropic
client = anthropic.Anthropic()

PRICE_IN, PRICE_OUT = 3.00, 15.00  # $ per 1M tokens (check current pricing)

text = input("Paste text: ")
count = client.messages.count_tokens(
    model="claude-sonnet-4-5",
    messages=[{"role": "user", "content": text}],
).input_tokens

print(f"Characters: {len(text)}  Words: {len(text.split())}  Tokens: {count}")
print(f"Chars/token: {len(text)/count:.2f}")
print(f"Input cost: ${count/1e6*PRICE_IN:.5f}")
print(f"If output ≈ input: total ≈ ${count/1e6*(PRICE_IN+PRICE_OUT):.5f}")
```
**Expected output:** ~4 chars/token for English prose; fewer for code.
**Common errors:** missing API key env var. **Enhancements:** accept a file path; compare English vs code vs another language.

## 11. Project 2 — Mini Project: AI Chatbot (1–3 h)
**Objective:** terminal chatbot with memory, streaming, system prompt, and context-window management.
**Scenario:** internal helpdesk assistant prototype.

```
chatbot/
├── chatbot.py
└── requirements.txt   # anthropic
```

`chatbot.py`:
```python
import anthropic

client = anthropic.Anthropic()
MODEL = "claude-sonnet-4-5"
SYSTEM = "You are HelpBot, a friendly IT helpdesk assistant. Be concise."
MAX_TURNS = 20  # naive context management: keep last N turns

history = []

def trim(hist):
    return hist[-MAX_TURNS * 2:]  # each turn = user + assistant msg

print("HelpBot ready. Type 'quit' to exit, 'reset' to clear memory.\n")
while True:
    user = input("You: ").strip()
    if user == "quit": break
    if user == "reset":
        history.clear(); print("(memory cleared)"); continue
    history.append({"role": "user", "content": user})
    print("Bot: ", end="", flush=True)
    with client.messages.stream(model=MODEL, max_tokens=800,
            system=SYSTEM, messages=trim(history)) as s:
        reply = ""
        for t in s.text_stream:
            print(t, end="", flush=True); reply += t
    print("\n")
    history.append({"role": "assistant", "content": reply})
```
**Expected output:** it remembers your name across turns; `reset` induces amnesia.
**Common errors:** appending the assistant reply before it finishes streaming; forgetting to trim → runaway cost.
**Enhancements:** show running token usage per turn; add a `/temp 0.9` command; persist history to JSON.

## 12. Project 3 — Portfolio Project: AI Writing Assistant (1–2 days)
**Objective:** GitHub-ready CLI tool that rewrites, summarizes, and adjusts tone of text with configurable temperature and streaming.
**Scenario:** a marketing team needs consistent, on-brand copy transformations.

**Architecture:** `CLI (argparse) → prompt builder (per task templates) → Anthropic API (streaming) → output file/stdout`

```
ai-writing-assistant/
├── README.md
├── requirements.txt
├── writer/
│   ├── __main__.py     # CLI: rewrite|summarize|tone|expand
│   ├── prompts.py      # system prompts per task
│   ├── llm.py          # single API wrapper w/ streaming + usage tracking
│   └── config.py       # model, temps per task
└── tests/test_prompts.py
```

**Build guide:**
1. `llm.py`: one `generate(system, user, temperature)` function that streams to stdout, returns text + token usage.
2. `prompts.py`: task templates, e.g. tone task → system: "Rewrite the user's text in a {tone} tone. Preserve meaning and length." Note tasks map to temperatures: summarize=0.2, rewrite=0.4, brainstorm/expand=0.9.
3. `__main__.py`: `python -m writer tone --tone formal --file draft.txt`, `python -m writer summarize --file notes.md --sentences 3`.
4. Track cumulative token cost per session; print at exit.
5. README with demo GIF/asciinema, usage table, cost notes.

**Expected output:** correct transformations; a session cost line like `Session: 4,213 in / 1,876 out ≈ $0.041`.
**Common errors:** prompt templates leaking instructions into output (fix: clearer system prompts); no `max_tokens` headroom for long inputs.
**Enhancements:** `--stream/--no-stream`; JSON output mode; compare temp 0.2 vs 0.9 outputs side by side in README.

## 13. Assignment
Push all projects. In `LEARNINGS.md`, answer: *If an LLM only predicts the next token, why can it answer questions?* (Hint: prediction over internet-scale text forces world modeling.)

## 14. Best Practices
- Temperature 0–0.3 for anything you'll parse programmatically.
- Always set `max_tokens` deliberately and check `stop_reason`.
- Log token usage from day one — cost surprises are the #1 rookie incident.
- Never trust factual claims without grounding (RAG/tools come later).

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Assuming the model remembers past calls | Resend history yourself |
| One temperature for all tasks | Match temperature to task |
| Ignoring truncation (`max_tokens`) | Check `stop_reason` |
| Treating output as ground truth | Verify; design for hallucination |

## 16. Summary
LLM = transformer predicting next tokens · tokens drive cost/limits · context window is the model's entire working memory · temperature/top-p shape randomness · hallucination is inherent, grounding is the fix · you now call, stream, and manage a chat LLM programmatically.

## 17. Next Module Preparation → `03-python-for-ai.md`
Ensure Python 3.10+, learn to create a venv without looking it up, and think: how would you wrap your chatbot as an HTTP API others can call?

**Say "Generate Next Module" — or continue if you have the full set.**
