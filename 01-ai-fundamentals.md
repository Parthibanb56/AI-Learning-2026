# Module 01 — AI Fundamentals

> **Program:** AI Engineering Learning Program · **File:** `01-ai-fundamentals.md`
> **Next module:** `02-llm-fundamentals.md`

---

## 1. Learning Objectives

By the end of this module you will be able to:

1. Define AI, ML, Deep Learning, and Generative AI, and explain how they relate.
2. Sketch the historical arc of AI from symbolic systems to transformers.
3. Explain supervised vs. unsupervised vs. reinforcement learning with examples.
4. Describe how a neural network learns (forward pass, loss, backpropagation) at an intuitive level.
5. Explain what NLP and Computer Vision solve and name key tasks in each.
6. Explain why the Transformer architecture enabled LLMs.
7. Build and evaluate a text classifier end-to-end (your first ML pipeline).

## 2. Estimated Study Time

- **Total: 5–7 days at 2–3 hours/day (~15–18 hours)**
- Theory & diagrams: ~5 h · Exercises & quiz: ~2 h · Concept Demo: 30 min · Mini Project: 2–3 h · Portfolio Project: 1–2 days

## 3. Prerequisites

- Basic programming in any language (variables, loops, functions)
- Ability to run commands in a terminal
- Python installed (3.10+) — we'll go deeper on Python in Module 03, but the projects here use very simple Python

---

## 4. Theory

### 4.1 What is AI?

**Artificial Intelligence** is the field of building systems that perform tasks which normally require human intelligence: understanding language, recognizing images, making decisions, planning.

Two broad approaches have dominated:

- **Symbolic AI (rules):** humans hand-write logic. `IF email contains "FREE!!!" THEN spam`. Precise but brittle — you can't write rules for every case.
- **Machine Learning (data):** the system *learns* patterns from examples instead of being explicitly programmed. You show it 10,000 spam and 10,000 non-spam emails; it figures out the rules itself.

Modern AI is almost entirely the second approach.

### 4.2 A Very Short History of AI

| Era | What happened | Why it matters |
|-----|---------------|----------------|
| 1950s | Turing Test (1950), Dartmouth workshop coins "AI" (1956) | Field is born |
| 1960s–70s | Symbolic AI, expert systems, early neural nets (perceptron) | First hype cycle |
| 1974–80, 1987–93 | **AI Winters** — funding collapses when promises fail | Lesson: hype ≠ capability |
| 1990s | ML becomes statistical; Deep Blue beats Kasparov (1997) | Data-driven methods win |
| 2012 | **AlexNet** wins ImageNet using deep learning + GPUs | Deep learning revolution begins |
| 2017 | **"Attention Is All You Need"** — the Transformer paper | The architecture behind every modern LLM |
| 2018–20 | BERT, GPT-2, GPT-3 | Scaling laws: bigger models + more data = better |
| 2022+ | ChatGPT, Claude, open-source LLMs | Generative AI goes mainstream; "AI Engineer" becomes a job |

### 4.3 The Nesting: AI → ML → DL → LLMs

```
┌─────────────────────────────────────────────┐
│  ARTIFICIAL INTELLIGENCE                    │
│  Any technique that mimics intelligence     │
│  ┌───────────────────────────────────────┐  │
│  │  MACHINE LEARNING                     │  │
│  │  Learns patterns from data            │  │
│  │  (regression, decision trees, SVMs)   │  │
│  │  ┌─────────────────────────────────┐  │  │
│  │  │  DEEP LEARNING                  │  │  │
│  │  │  Multi-layer neural networks    │  │  │
│  │  │  (CNNs, RNNs, Transformers)     │  │  │
│  │  │  ┌───────────────────────────┐  │  │  │
│  │  │  │  LLMs / GENERATIVE AI     │  │  │  │
│  │  │  │  Transformer models       │  │  │  │
│  │  │  │  trained on internet-     │  │  │  │
│  │  │  │  scale text               │  │  │  │
│  │  │  └───────────────────────────┘  │  │  │
│  │  └─────────────────────────────────┘  │  │
│  └───────────────────────────────────────┘  │
└─────────────────────────────────────────────┘
```

Remember it as: **every LLM is deep learning, every deep learning model is ML, every ML system is AI — but not the reverse.**

### 4.4 Machine Learning

ML systems learn a **function** that maps inputs → outputs from examples.

**Three learning paradigms:**

1. **Supervised learning** — learn from *labeled* examples.
   - Input: email text → Label: spam / not spam
   - Tasks: **classification** (discrete labels) and **regression** (numbers, e.g., house price)
2. **Unsupervised learning** — find structure in *unlabeled* data.
   - Tasks: clustering (group similar customers), dimensionality reduction
3. **Reinforcement learning (RL)** — an *agent* takes actions in an environment and learns from **rewards**.
   - Examples: game-playing (AlphaGo), robotics
   - Relevant to LLMs: **RLHF** (Reinforcement Learning from Human Feedback) is how chat models learn to be helpful — humans rate outputs, and the model is tuned toward highly rated behavior.

**The classic ML workflow (you'll implement this today):**

```
Collect Data → Split (train/test) → Extract Features → Train Model
     → Evaluate on Test Set → Improve → Deploy
```

Key vocabulary:
- **Features:** numeric representation of the input (e.g., word counts of an email)
- **Model:** the learned function
- **Training:** adjusting model parameters to reduce error on training data
- **Overfitting:** the model memorizes training data but fails on new data — the #1 beginner trap. Always evaluate on data the model never saw.

### 4.5 Neural Networks

A neural network is layers of simple units ("neurons") that each compute:
`output = activation(weights · inputs + bias)`

```
INPUT LAYER      HIDDEN LAYERS        OUTPUT LAYER
  x1 ──┐        ┌──(n)──┐  ┌──(n)──┐
  x2 ──┼──►(n)──┤        ├──┤       ├──► spam: 0.92
  x3 ──┘        └──(n)──┘  └──(n)──┘     ham:  0.08
```

**How it learns (intuition, no calculus needed):**

1. **Forward pass:** input flows through layers → prediction
2. **Loss:** measure how wrong the prediction is (e.g., predicted 0.9 spam, truth was ham → big loss)
3. **Backpropagation:** compute how much each weight contributed to the error
4. **Gradient descent:** nudge every weight slightly in the direction that reduces error
5. Repeat over millions of examples

Depth (many layers) lets networks learn **hierarchies of features**: pixels → edges → shapes → faces. That's **Deep Learning**.

### 4.6 Deep Learning Architectures (map of the zoo)

| Architecture | Good at | Example |
|--------------|---------|---------|
| **MLP** (plain dense layers) | Tabular data | Credit scoring |
| **CNN** (convolutional) | Images — local patterns | Image classification, medical imaging |
| **RNN / LSTM** | Sequences — processed step by step | Old-school translation, speech (largely superseded) |
| **Transformer** | Sequences — processed in parallel with *attention* | LLMs, vision transformers, everything modern |

### 4.7 NLP (Natural Language Processing)

Making machines understand and generate human language. Core tasks:

- **Text classification** (spam, sentiment, topic) ← your projects today
- **Named Entity Recognition** (find people/places/dates in text)
- **Machine translation**
- **Summarization**
- **Question answering**

Classic NLP pipeline (pre-LLM, still useful and cheap):

```
Raw text → Cleaning (lowercase, strip punctuation)
        → Tokenization (split into words)
        → Vectorization (Bag-of-Words / TF-IDF → numbers)
        → ML model (e.g., Naive Bayes, Logistic Regression)
```

- **Bag-of-Words:** count how often each word appears. Ignores order but works surprisingly well.
- **TF-IDF:** like Bag-of-Words but down-weights common words ("the") and up-weights distinctive ones ("refund").

Modern NLP replaces hand-crafted vectorization with **learned embeddings** (Module 07) and Transformers.

### 4.8 Computer Vision

Making machines see. Core tasks: image classification ("cat or dog"), object detection (draw boxes around cars), segmentation (label every pixel), OCR (read text in images). Dominated by CNNs historically, now increasingly by vision transformers and multimodal LLMs (Claude can read images directly — you'll use this later for document pipelines).

### 4.9 Generative AI

**Discriminative models** answer: "which label?" (spam/ham).
**Generative models** answer: "what comes next?" — they *produce* new content.

- Text: LLMs (Claude, GPT, Llama)
- Images: diffusion models (Stable Diffusion)
- Audio, video, code: same idea

An LLM is trained on one deceptively simple task — **predict the next token** — over trillions of words. At scale, doing that well requires implicitly learning grammar, facts, reasoning patterns, and style. That is the entire foundation of everything you'll build in this program.

### 4.10 Transformers (preview — deep dive in Module 02)

The 2017 Transformer architecture introduced **self-attention**: every token can directly "look at" every other token in the input and decide which ones matter. Compared to RNNs:

- **Parallelizable** → trainable on massive GPU clusters
- **Long-range context** → understands relationships across a whole document
- **Scales** → performance keeps improving with more data/parameters

```
Input text → Tokenize → Embeddings → [Attention + Feed-Forward] × N layers → Next-token probabilities
```

That's why 2017 is the "big bang" of modern AI.

### 4.11 Where you fit: the AI Engineer

You will (mostly) **not** train models. AI Engineers *build systems around* pretrained models: prompting, retrieval (RAG), agents, evaluation, deployment. But understanding today's fundamentals is what separates engineers who debug intelligently from those who copy-paste and pray.

---

## 5. Visual Diagrams

### ML vs Traditional Programming

```
TRADITIONAL:   Rules + Data  ──► Program ──► Answers
MACHINE
LEARNING:      Data + Answers ──► Training ──► Rules (Model)
```

### Supervised Learning Loop

```
        ┌──────────────────────────────┐
        ▼                              │
 Labeled Data → Model → Prediction → Loss
                  ▲                    │
                  └── update weights ◄─┘
                     (gradient descent)
```

### The Train/Test Split (why it matters)

```
ALL DATA (100%)
├── TRAIN (80%)  → model learns from this
└── TEST  (20%)  → model NEVER sees this until evaluation
                   → honest measure of real-world performance
```

## 6. Architecture Diagram — Your First ML Pipeline

This is the architecture for all three projects in this module:

```
┌──────────┐   ┌────────────┐   ┌─────────────┐   ┌───────────┐
│ Raw Text │──►│ Preprocess │──►│  TF-IDF     │──►│ Classifier│
│ (CSV)    │   │ clean/split│   │ Vectorizer  │   │ (NaiveB/  │
└──────────┘   └────────────┘   └─────────────┘   │  LogReg)  │
                                                  └─────┬─────┘
                    ┌─────────────┐   ┌───────────┐     │
                    │ Predictions │◄──│ Evaluation│◄────┘
                    │ + Report    │   │ acc/P/R/F1│
                    └─────────────┘   └───────────┘
```

---

## 7. Examples

### Example 1 — Rules vs ML (the motivating contrast)

```python
# Symbolic AI: brittle rules
def is_spam_rules(text):
    spam_words = ["free", "winner", "click here", "$$$"]
    return any(w in text.lower() for w in spam_words)

print(is_spam_rules("You are a WINNER! Click here"))  # True ✓
print(is_spam_rules("Congratulations on the promotion"))  # False ✓
print(is_spam_rules("Fr3e m0ney n0w"))  # False ✗ — rules miss it
```

### Example 2 — A complete ML classifier in ~15 lines

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

texts = [
    "Win a free iPhone now", "Claim your prize money",
    "Meeting moved to 3pm", "Please review the attached report",
    "Free money click here", "Lunch tomorrow?",
]
labels = ["spam", "spam", "ham", "ham", "spam", "ham"]

model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(texts, labels)

print(model.predict(["Free prize waiting for you"]))   # ['spam']
print(model.predict(["Can we reschedule the call?"]))  # ['ham']
```

Notice: **no rules anywhere.** The model learned which words signal spam.

### Example 3 — Reading a probability, not just a label

```python
proba = model.predict_proba(["Free prize waiting"])[0]
print(dict(zip(model.classes_, proba.round(3))))
# {'ham': 0.18, 'spam': 0.82}  → the model is 82% confident
```

Confidence scores matter in production: you might auto-block at >0.95 and send 0.5–0.95 for human review.

---

## 8. Exercises

1. **Classify the field:** For each, say whether it's supervised, unsupervised, or RL: (a) predicting house prices from past sales, (b) grouping news articles by topic with no labels, (c) a bot learning chess by playing itself, (d) detecting tumors from labeled scans.
2. **Overfitting hunt:** A model gets 99% accuracy on training data but 62% on test data. What happened? Name two fixes.
3. **Rules vs ML:** Write down 3 real tasks at your job better suited to rules, and 3 better suited to ML. Justify each.
4. **Modify Example 2:** add 6 more training sentences and check whether predictions improve on tricky inputs like "free lunch with the team tomorrow".
5. **Vocabulary drill:** explain to a rubber duck (out loud): feature, label, loss, gradient descent, train/test split.

## 9. Quiz Questions

1. Which statement is true?
   a) All ML is deep learning  b) All deep learning is ML  c) LLMs are not neural networks  d) AI and ML are the same thing
2. What made the 2017 Transformer paper revolutionary?
3. What is overfitting and how do you detect it?
4. Supervised learning requires: a) rewards  b) labeled data  c) no data  d) GPUs
5. In one sentence: what task is an LLM trained on?
6. TF-IDF down-weights which kind of words, and why?
7. Which paradigm does RLHF belong to, and what role does it play for chat models?
8. Why must the test set stay unseen during training?

<details><summary>Answers</summary>

1. b · 2. Self-attention: parallel training and long-range context, enabling massive scale · 3. Model memorizes training data; detect via a large gap between train and test accuracy; fix with more data, simpler model, regularization · 4. b · 5. Predicting the next token in a sequence · 6. Very common words ("the", "and") because they appear in every document and carry no signal · 7. Reinforcement learning; it tunes a pretrained LLM toward outputs humans rate as helpful/safe · 8. Otherwise evaluation is contaminated — you'd measure memorization, not generalization.
</details>

## 10. Interview Questions

1. Explain the difference between AI, ML, and Deep Learning to a non-technical stakeholder.
2. Walk me through a standard supervised learning pipeline end to end.
3. Your text classifier performs great offline but poorly in production. Give three possible causes.
4. When would you choose a simple model (logistic regression) over an LLM for classification? *(Hint: cost, latency, data volume, explainability.)*
5. What is the bias-variance trade-off, intuitively?
6. Why did deep learning take off in 2012 rather than 1992? *(Data, GPUs, architectures.)*
7. What's the difference between generative and discriminative models? Give one example of each.

---

## 11. Hands-On Lab (45 min)

**Goal:** set up your ML environment and verify everything runs.

```bash
mkdir ai-fundamentals && cd ai-fundamentals
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install scikit-learn pandas matplotlib
```

Create `lab.py` with Example 2 above, run it, then:

1. Print `model.predict_proba` for 3 of your own sentences.
2. Add `TfidfVectorizer(ngram_range=(1,2))` — bigrams — and see if "click here" becomes a stronger signal.
3. Swap `MultinomialNB` for `from sklearn.linear_model import LogisticRegression`. Compare outputs.

✅ Lab complete when all three variants run and you can explain what changed.

---

## 12. Project 1 — Concept Demo: Spam Message Classifier (15–30 min)

**Objective:** train your first real classifier on a real dataset and measure accuracy honestly.

**Business scenario:** a telecom company wants to auto-flag spam SMS.

**Architecture:** the pipeline from Section 6 (CSV → TF-IDF → Naive Bayes → metrics).

**Folder structure**
```
spam-classifier/
├── data/            # dataset lands here
├── spam_classifier.py
└── requirements.txt
```

**Step-by-step**

1. Create the folder, venv, and `requirements.txt`:
   ```
   scikit-learn
   pandas
   ```
2. Download the classic **SMS Spam Collection** dataset (search "SMS Spam Collection UCI" — a ~5,500-row CSV of `label,text`). Save as `data/spam.csv`. If download is a hassle, generate a starter set: use 40 handwritten examples like in Example 2 (it still works, just less accurately).
3. Create `spam_classifier.py`:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

# 1. Load
df = pd.read_csv("data/spam.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "text"]
print(f"Loaded {len(df)} messages: {df.label.value_counts().to_dict()}")

# 2. Split — the golden rule: test data stays unseen
X_train, X_test, y_train, y_test = train_test_split(
    df.text, df.label, test_size=0.2, random_state=42, stratify=df.label
)

# 3. Train
model = make_pipeline(TfidfVectorizer(stop_words="english"), MultinomialNB())
model.fit(X_train, y_train)

# 4. Evaluate honestly
preds = model.predict(X_test)
print(f"\nAccuracy: {accuracy_score(y_test, preds):.3f}")
print(classification_report(y_test, preds))

# 5. Interactive check
while True:
    msg = input("\nType a message (or 'quit'): ")
    if msg == "quit":
        break
    label = model.predict([msg])[0]
    conf = model.predict_proba([msg]).max()
    print(f"→ {label.upper()} ({conf:.0%} confident)")
```

**Expected output**
```
Loaded 5572 messages: {'ham': 4825, 'spam': 747}
Accuracy: 0.968
              precision    recall  f1-score
         ham       0.96      1.00      0.98
        spam       0.99      0.75      0.85
```

Notice spam **recall is only 0.75** — a quarter of spam slips through. That observation is the seed of Module 16 (Evaluation).

**Common errors**
- `UnicodeDecodeError` → keep `encoding="latin-1"`.
- Different column names in your CSV → adjust the `[["v1","v2"]]` line.
- 100% accuracy → you probably evaluated on training data. Re-check the split.

**Enhancements:** try `ngram_range=(1,2)`; print the 10 most spam-indicative words; handle class imbalance with `class_weight` in LogisticRegression.

---

## 13. Project 2 — Mini Project: Movie Review Sentiment Analyzer (1–3 h)

**Objective:** binary sentiment classification with model comparison — your first "which model wins?" experiment.

**Business scenario:** a streaming platform wants to gauge audience sentiment from review text at scale.

**Architecture**
```
reviews.csv → clean → TF-IDF ─┬─► Naive Bayes ──┐
                              └─► LogisticReg ──┼─► compare metrics
                                                └─► pick winner → CLI tool
```

**Folder structure**
```
sentiment-analyzer/
├── data/
├── src/
│   ├── train.py
│   ├── predict.py
│   └── preprocess.py
├── models/            # saved model lands here
└── requirements.txt   # scikit-learn, pandas, joblib
```

**Build guide**

1. **Data:** use the IMDb reviews dataset (search "IMDb 50k movie reviews CSV" — columns `review,sentiment`). Sample down to 5,000 rows for fast iteration: `df = df.sample(5000, random_state=42)`.

2. `src/preprocess.py`:
```python
import re

def clean(text: str) -> str:
    text = re.sub(r"<.*?>", " ", text)        # strip HTML tags
    text = re.sub(r"[^a-zA-Z' ]", " ", text)  # keep letters
    return re.sub(r"\s+", " ", text).lower().strip()
```

3. `src/train.py`:
```python
import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score
from preprocess import clean

df = pd.read_csv("../data/imdb.csv").sample(5000, random_state=42)
df["review"] = df["review"].apply(clean)

X_train, X_test, y_train, y_test = train_test_split(
    df.review, df.sentiment, test_size=0.2, random_state=42
)

candidates = {
    "naive_bayes": make_pipeline(TfidfVectorizer(max_features=20000, ngram_range=(1, 2)), MultinomialNB()),
    "logreg": make_pipeline(TfidfVectorizer(max_features=20000, ngram_range=(1, 2)), LogisticRegression(max_iter=1000)),
}

best_name, best_model, best_f1 = None, None, 0
for name, model in candidates.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc, f1 = accuracy_score(y_test, preds), f1_score(y_test, preds, pos_label="positive")
    print(f"{name:12s}  acc={acc:.3f}  f1={f1:.3f}")
    if f1 > best_f1:
        best_name, best_model, best_f1 = name, model, f1

joblib.dump(best_model, "../models/sentiment.joblib")
print(f"\nSaved winner: {best_name}")
```

4. `src/predict.py` — load `models/sentiment.joblib`, clean input, print label + confidence (mirror the interactive loop from Project 1).

**Expected output**
```
naive_bayes   acc=0.851  f1=0.849
logreg        acc=0.884  f1=0.885
Saved winner: logreg
```

**Common errors:** forgetting to apply `clean()` in `predict.py` (train/serve skew — a real production bug class!); `max_iter` warnings → raise to 1000; memory issues → lower `max_features`.

**Enhancements:** 3-class version (add "neutral"); plot a confusion matrix with matplotlib; show the 15 words with the largest positive/negative logistic-regression coefficients — instant explainability.

---

## 14. Project 3 — Portfolio Project: Customer Feedback Analyzer (1–2 days)

**Objective:** a GitHub-ready tool that ingests raw customer feedback and outputs sentiment + topic insights with a report — a genuinely useful artifact you can show employers.

**Business scenario:** a SaaS company receives hundreds of feedback messages weekly across email and in-app forms. Leadership wants: overall sentiment trend, the most negative themes, and urgent items surfaced automatically.

**Architecture**
```
feedback.csv ──► Ingestion ──► Cleaning ──► Sentiment model (from Project 2)
                                        └─► Topic grouping (KMeans clustering)
                                                     │
                              ┌──────────────────────┘
                              ▼
                    Report generator ──► report.md + charts/*.png
                              │
                              ▼
                     CLI:  python -m analyzer run --input feedback.csv
```

This deliberately combines **supervised** (sentiment) and **unsupervised** (clustering) learning — the two paradigms from theory, in one system.

**Folder structure (production-style)**
```
customer-feedback-analyzer/
├── README.md
├── requirements.txt
├── data/
│   └── sample_feedback.csv
├── analyzer/
│   ├── __init__.py
│   ├── __main__.py        # CLI entry point (argparse)
│   ├── ingest.py          # load + validate CSV
│   ├── clean.py           # text preprocessing
│   ├── sentiment.py       # train/load sentiment model
│   ├── topics.py          # TF-IDF + KMeans clustering
│   └── report.py          # markdown report + matplotlib charts
├── models/
├── output/
└── tests/
    └── test_clean.py
```

**Step-by-step build guide**

1. **Day 1 morning — skeleton + ingestion.** Create the package layout. `ingest.py` loads a CSV with columns `date,channel,text`, validates required columns, drops empty rows. Create `data/sample_feedback.csv` with 60–100 rows you write or generate (mix praise, complaints about pricing, bugs, support).
2. **Day 1 afternoon — sentiment.** Reuse Project 2's pipeline in `sentiment.py`. Train on the IMDb data (general sentiment transfers reasonably), save to `models/`. Add `predict_batch(texts) -> list[(label, confidence)]`.
3. **Day 2 morning — topics.** In `topics.py`:
```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

def find_topics(texts, k=5):
    vec = TfidfVectorizer(stop_words="english", max_features=5000)
    X = vec.fit_transform(texts)
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
    terms = vec.get_feature_names_out()
    topics = {}
    for i in range(k):
        top = km.cluster_centers_[i].argsort()[-5:][::-1]
        topics[i] = [terms[t] for t in top]   # e.g. ['billing','charged','refund','invoice','twice']
    return km.labels_, topics
```
4. **Day 2 afternoon — report + CLI + polish.** `report.py` writes `output/report.md`: overall sentiment split, sentiment per topic, the 5 most-negative messages (lowest positive confidence) flagged as "urgent", plus a bar chart PNG. Wire `__main__.py` with argparse (`run --input ... --clusters 5`). Write one pytest for `clean()`. Write a README with a screenshot of the chart.

**Expected output (excerpt of report.md)**
```
# Feedback Report — 2026-07-12
Total messages: 87 | Positive: 61% | Negative: 39%

## Topics
1. [billing, charged, refund, invoice, twice] — 74% NEGATIVE ⚠
2. [love, easy, interface, clean, fast]       — 93% positive
...
## Urgent (most negative)
- "Charged twice this month and support hasn't replied in 5 days" (neg 0.97)
```

**Common errors:** KMeans on tiny datasets gives junk clusters (need ≥50 texts); mismatched preprocessing between training and inference; hardcoded paths (use `pathlib` relative to project root).

**Enhancements (great README "roadmap" section):** trend-over-time chart using the `date` column; export to JSON for a future API; FastAPI wrapper (preview of Module 03); swap the sentiment model for an LLM call (preview of Module 02) and compare quality vs. cost.

---

## 15. Assignment (submit to your own GitHub)

1. Push all three projects to GitHub with READMEs.
2. Write a 300-word `LEARNINGS.md`: explain AI → ML → DL → LLMs in your own words, and one thing that surprised you.
3. Answer in the README of Project 3: *"Why did we use a cheap classical model here instead of an LLM?"* (cost/latency/volume — think it through).

## 16. Best Practices

- **Always split before you touch the data.** Any preprocessing statistics (like TF-IDF vocabulary) must be fit on training data only — sklearn pipelines handle this for you.
- **Start with the dumbest model that could work.** Naive Bayes in 15 lines beats a week of over-engineering; it also gives you a baseline to beat.
- **Measure more than accuracy.** With 90% ham, a model that always says "ham" is 90% accurate and 100% useless. Look at precision/recall per class.
- **Version your data and models** (even just dated filenames) — you'll thank yourself.
- **Reproducibility:** set `random_state` everywhere; pin dependencies in `requirements.txt`.

## 17. Common Mistakes

| Mistake | Consequence | Fix |
|---|---|---|
| Evaluating on training data | Fantasy metrics | Strict train/test split |
| Different preprocessing at train vs predict time | Silent quality collapse in production | Share one `clean()` function / one pipeline |
| Chasing accuracy on imbalanced data | Useless model looks great | Use F1, per-class recall, stratified splits |
| Jumping straight to LLMs for everything | 100× cost for equal or worse results on simple classification | Baseline with classical ML first |
| Skipping the "why" of history | Repeating hype-cycle mistakes | Remember the AI winters |

## 18. Summary

- AI ⊃ ML ⊃ Deep Learning ⊃ LLMs.
- ML learns rules from data; supervised (labels), unsupervised (structure), RL (rewards, incl. RLHF).
- Neural networks learn via forward pass → loss → backprop → gradient descent; depth = feature hierarchies.
- Transformers (2017) unlocked parallel training and long context → LLMs.
- You built a full ML pipeline: ingest → clean → vectorize → train → **honestly evaluate** → ship a tool.
- Classical ML remains the right tool for high-volume, simple, cheap classification — an AI engineer picks the smallest tool that works.

## 19. Next Module Preparation — `02-llm-fundamentals.md`

Before starting Module 02:

1. ✅ Finish at least the Concept Demo and Mini Project.
2. Get an **Anthropic API key** (console.anthropic.com) — Module 02's projects call a real LLM.
3. Warm-up question to ponder: *if an LLM only predicts the next token, why can it answer questions it never saw?*
4. Optional reading: skim the abstract of "Attention Is All You Need" (don't worry about the math).

---

**When you're ready, say: "Generate Next Module"**
