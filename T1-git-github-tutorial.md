# Tutorial T1 — Git & GitHub

**Use from: Day 1 (before Module 01).** Every module's assignment says "push to GitHub" — this tutorial makes that painless. ~4–6 h total.

## 1. Learning Objectives
Track code with Git · write good commits · branch and merge · push to GitHub · open pull requests · use tags for milestones · add a README and badges — everything your 22 modules assume you can do.

---

## 2. Theory

### 2.1 What Git is
A version-control system: a full history of your project as **commits** (snapshots). You can rewind, compare, branch into parallel lines of work, and merge. GitHub = a hosting service for Git repos + collaboration (PRs, issues, Actions CI/CD used in Module 21).

### 2.2 The three areas
```
Working directory  →  Staging area  →  Repository (history)
   (your files)       (git add)          (git commit)
```

### 2.3 The 12 commands that cover 95% of daily work
```bash
git init                        # start a repo
git status                      # what changed?
git add file.py / git add .     # stage changes
git commit -m "Add RAG chunker" # snapshot
git log --oneline               # history
git diff                        # unstaged changes; git diff --staged for staged
git branch feature/rewriter     # create branch
git switch feature/rewriter     # move to it (or: git checkout -b name)
git merge feature/rewriter      # merge into current branch
git push origin main            # send to GitHub
git pull                        # fetch + merge from GitHub
git clone <url>                 # copy a remote repo
```

### 2.4 Commit message craft
Format: imperative, ≤50-char subject, optional body explaining *why*:
```
Add query rewriting to RAG pipeline

Follow-up questions retrieved garbage because raw text was
embedded. Rewriting with chat history fixes retrieval hit rate
from 61% to 84% on the eval set.
```
Commit **small and often** — one logical change per commit. "WIP" and "fix stuff" tell future-you nothing.

### 2.5 .gitignore — before your first commit
```
.venv/
node_modules/
__pycache__/
.env                # SECRETS NEVER GO TO GITHUB
*.jsonl             # logs
chroma_db/          # local data
.DS_Store
```
Golden rule of this whole program: **`.env` in .gitignore, `.env.example` committed.** If you ever push an API key, revoke it immediately at console.anthropic.com — deleting the file does NOT remove it from history.

### 2.6 GitHub workflow for this course
```bash
# One-time setup
git config --global user.name  "Your Name"
git config --global user.email "you@example.com"
# Auth: use GitHub CLI (easiest)
gh auth login

# Per project
git init && git add . && git commit -m "Initial commit"
gh repo create ai-writing-assistant --public --source=. --push
```

### 2.7 Branching strategy (simple + sufficient)
```
main            ← always working
└── feature/x   ← build here, merge when done
```
```bash
git switch -c feature/streaming
# ...work, commit...
git switch main
git merge feature/streaming
git push
```
For solo course work this is enough. PR workflow (below) is for practicing what teams do.

### 2.8 Pull requests (practice the team ritual)
```bash
git switch -c feature/eval-harness
git push -u origin feature/eval-harness
gh pr create --title "Add eval harness" --body "Adds hit@k and faithfulness metrics"
# Review your own diff on GitHub → Merge → delete branch
```
Reviewing your own PRs builds the code-reading habit interviewers test.

### 2.9 Tags — how you mark milestones
The roadmap says "tag the repo milestone-1" — here's how:
```bash
git tag -a milestone-1 -m "Dockerized REST API complete"
git push origin milestone-1
```

### 2.10 Undo cheat sheet
```bash
git restore file.py             # discard unstaged changes to a file
git restore --staged file.py    # unstage
git commit --amend              # fix the last commit message
git revert <sha>                # undo a commit safely (new inverse commit)
git reset --hard <sha>          # DANGER: rewind history (local only!)
git stash / git stash pop       # shelve work-in-progress temporarily
```

### 2.11 Merge conflicts (don't panic)
When two branches touch the same lines:
```
<<<<<<< HEAD
your version
=======
their version
>>>>>>> feature/x
```
Edit the file to the correct final state, remove the markers, `git add`, `git commit`. That's the whole procedure.

---

## 3. Exercises
1. Create a repo, make 5 commits with proper messages, view `git log --oneline`.
2. Create a `.gitignore` FIRST, then verify `.env` never appears in `git status`.
3. Branch, change a file, merge back. Then create a deliberate conflict (edit same line on two branches) and resolve it.
4. Push a repo to GitHub with `gh repo create`; add a README; tag it `v0.1`.
5. Practice undo: stage a file and unstage it; amend a commit message; revert a commit.

## 4. Quiz
1. Staging area — why does it exist?
2. `revert` vs `reset --hard` — which is safe on pushed history?
3. Where must `.env` appear and never appear?
4. What does a tag give you that a commit SHA doesn't?

<details><summary>Answers</summary>
1. Lets you compose a commit from selected changes, not everything at once. 2. revert — it adds an inverse commit; reset rewrites history and breaks collaborators. 3. In .gitignore; never in the repo or its history. 4. A human-readable, permanent name for a release point.
</details>

## 5. Mini Project — Course Portfolio Repo (45 min)
Create `ai-engineering-portfolio` on GitHub: README with your name, a progress table of all 22 modules (☐/✅), and links section for each module's projects. Commit the roadmap file. Update this repo as you complete each module — it becomes your interview landing page.
**Enhancement:** add a GitHub profile README (repo named exactly your username) linking to it.

## 6. When to use during the program
| When | What you'll do |
|---|---|
| **Before Module 01** | This tutorial; create the portfolio repo |
| Every module | Commit small + often; push assignments |
| Modules 05, 09, 14, 18, 23 | `git tag milestone-N` |
| Module 21 | GitHub Actions builds on everything here |

## 7. Common Mistakes
| Mistake | Fix |
|---|---|
| Committing .env / API keys | .gitignore first; revoke leaked keys immediately |
| Giant "did stuff" commits | One logical change per commit |
| Working only on main | Feature branches, merge when green |
| Fear of conflicts | Resolve one on purpose today (Exercise 3) |
