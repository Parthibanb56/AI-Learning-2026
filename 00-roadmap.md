# AI Engineering Learning Program — Master Roadmap

**From Software Developer → Production AI Engineer**

Target student: a software developer, new to AI, learning 2–3 hours/day, project-first.

---

## 1. The Learning Journey

```
AI Fundamentals
   ↓
LLM Fundamentals
   ↓
Programming Foundations (Python, Node.js, Docker)
   ↓
AI Engineering (Prompting, Embeddings, Vector DBs)
   ↓
RAG (Retrieval-Augmented Generation)
   ↓
AI Agents (LangChain, LangGraph, Tools, MCP)
   ↓
Production Systems (Eval, Observability, Security, Deployment, Cloud)
```

---

## 2. Roadmap Table

| # | Module | Difficulty | Est. Duration (2–3 h/day) | Prerequisites | Projects | Expected Skills |
|---|--------|-----------|---------------------------|---------------|----------|-----------------|
| 01 | AI Fundamentals | ⭐ Beginner | 5–7 days | Basic programming | Spam Classifier, Sentiment Analyzer, Customer Feedback Analyzer | Understand AI → ML → DL → LLM landscape; classic ML workflow |
| 02 | LLM Fundamentals | ⭐ Beginner | 5–7 days | Module 01 | Token Counter, AI Chatbot, AI Writing Assistant | Tokens, context windows, temperature, attention, hallucinations |
| 03 | Python for AI | ⭐ Beginner | 5–7 days | Basic programming | CSV Reader, Data Cleaner, FastAPI AI Service | Python, venvs, pandas, requests, FastAPI |
| 04 | Node.js | ⭐ Beginner | 4–6 days | JS basics | Hello World API, Student CRUD, Task Management API | Event loop, Express, REST design |
| 05 | Docker | ⭐⭐ Intermediate | 4–6 days | Modules 03–04 | Containerized app, Dockerized Node API, Multi-container app | Images, containers, volumes, compose |
| 06 | Prompt Engineering | ⭐⭐ Intermediate | 4–5 days | Module 02 | Prompt Lab, Resume Analyzer, Interview Prep Assistant | Zero/few-shot, CoT, system prompts, structured output |
| 07 | Embeddings | ⭐⭐ Intermediate | 3–5 days | Modules 02–03 | Sentence Similarity, Semantic Search, FAQ Search Engine | Vectors, cosine similarity, embedding models |
| 08 | Vector Databases | ⭐⭐ Intermediate | 4–6 days | Module 07 | Store & Search, Chroma System, Knowledge Search Portal | Chroma, FAISS, Pinecone, Qdrant, indexing |
| 09 | RAG Fundamentals | ⭐⭐ Intermediate | 6–8 days | Modules 06–08 | One-PDF Q&A, PDF Chatbot, Company Knowledge Assistant | Chunking, retrieval, context injection, RAG pipeline |
| 10 | LangChain | ⭐⭐ Intermediate | 5–7 days | Module 09 | LLM Chain, Doc Q&A Assistant, Multi-Tool Assistant | Chains, templates, retrievers, tools |
| 11 | LangGraph | ⭐⭐⭐ Advanced | 5–7 days | Module 10 | Workflow Graph, Support Workflow, Research Agent Workflow | StateGraph, nodes/edges, conditional routing |
| 12 | Tool Calling | ⭐⭐ Intermediate | 3–5 days | Module 10 | Calculator Tool, Weather Assistant, Productivity Assistant | Function calling, tool schemas, API integration |
| 13 | MCP | ⭐⭐⭐ Advanced | 4–6 days | Module 12 | Local File Tool, File System MCP, Database MCP Server | MCP clients/servers, tool exposure |
| 14 | AI Agents | ⭐⭐⭐ Advanced | 6–8 days | Modules 11–13 | ReAct Agent, Research Agent, Autonomous Task Agent | ReAct, planning, reflection, memory |
| 15 | Agentic RAG | ⭐⭐⭐ Advanced | 5–7 days | Modules 09 + 14 | Retrieval Agent, HR Assistant, Enterprise AI Assistant | Multi-step retrieval, reasoning over documents |
| 16 | Evaluation | ⭐⭐⭐ Advanced | 4–5 days | Module 15 | Response Eval, RAG Eval, AI Quality Dashboard | Precision/recall, RAGAS, faithfulness |
| 17 | Observability | ⭐⭐⭐ Advanced | 3–5 days | Module 16 | Trace LLM Calls, LangSmith Monitoring, Monitoring Platform | Tracing, cost analysis, dashboards |
| 18 | AI Security | ⭐⭐⭐ Advanced | 4–6 days | Module 15 | Injection Demo, Secure RAG, Security Framework | Prompt injection defense, data leakage, secure RAG |
| 19 | Knowledge Bases | ⭐⭐ Intermediate | 3–5 days | Module 09 | Import PDF, Multi-Doc Search, Knowledge Repository | Ingestion pipelines for PDFs, docs, DBs, web |
| 20 | SQL for AI | ⭐⭐ Intermediate | 3–5 days | Module 12 | Query DB, Text-to-SQL App, AI Data Analyst | SQL, text-to-SQL, hybrid search |
| 21 | Deployment | ⭐⭐⭐ Advanced | 5–7 days | Modules 05 + 14 | Deploy Docker App, Deploy AI API, Production AI System | CI/CD, Kubernetes concepts, production hardening |
| 22 | Cloud AI Platforms | ⭐⭐⭐ Advanced | 5–7 days | Module 21 | Azure OpenAI Call, Azure AI Search, Enterprise AI Platform | Azure OpenAI/AI Search/Foundry, Bedrock, Vertex AI |
| — | **Capstone: Enterprise Knowledge Assistant** | ⭐⭐⭐⭐ Expert | 2–3 weeks | All modules | Full production system | End-to-end production AI engineering |

---

## 3. Milestone Projects

| Milestone | After Module | Project | What It Proves |
|-----------|-------------|---------|----------------|
| M1 | 05 | Dockerized REST API | You can build & containerize backends |
| M2 | 09 | Complete RAG Chatbot | You can build retrieval pipelines |
| M3 | 14 | AI Agent | You can build autonomous systems |
| M4 | 18 | Secure Enterprise AI System | You can harden AI for production |
| M5 | 22 | Final Capstone | You are a production AI engineer |

---

## 4. Learning Timelines

### 🚀 3 Months — Fast Track (~3 h/day, 7 days/week)

| Weeks | Modules |
|-------|---------|
| 1–2 | 01 AI Fundamentals, 02 LLM Fundamentals |
| 3 | 03 Python for AI, 04 Node.js (skim what you know) |
| 4 | 05 Docker, 06 Prompt Engineering → **Milestone 1** |
| 5 | 07 Embeddings, 08 Vector Databases |
| 6 | 09 RAG → **Milestone 2** |
| 7 | 10 LangChain, 12 Tool Calling |
| 8 | 11 LangGraph, 13 MCP |
| 9 | 14 AI Agents, 15 Agentic RAG → **Milestone 3** |
| 10 | 16 Evaluation, 17 Observability, 18 Security → **Milestone 4** |
| 11 | 19 Knowledge Bases, 20 SQL for AI, 21 Deployment, 22 Cloud (survey level) |
| 12 | Capstone (compressed) → **Milestone 5** |

Trade-off: fewer portfolio projects — do Concept Demo + Mini Project only; pick 4–5 modules for full Portfolio Projects.

### ✅ 6 Months — Recommended (~2.5 h/day, 5–6 days/week)

| Month | Modules | Milestone |
|-------|---------|-----------|
| 1 | 01, 02, 03 | — |
| 2 | 04, 05, 06 | **M1** after Docker |
| 3 | 07, 08, 09 | **M2** RAG Chatbot |
| 4 | 10, 11, 12, 13 | — |
| 5 | 14, 15, 16, 17 | **M3** AI Agent |
| 6 | 18, 19, 20, 21, 22 + Capstone start | **M4**, then **M5 Capstone** (spills 2–3 weeks) |

All three project tiers per module. Best skill retention.

### 🐢 12 Months — Part Time (~1.5–2 h/day, 4–5 days/week)

| Months | Modules |
|--------|---------|
| 1–2 | 01, 02 (deep theory + all projects) |
| 3 | 03, 04 |
| 4 | 05, 06 → **M1** |
| 5 | 07, 08 |
| 6 | 09 → **M2** + revision sprint |
| 7 | 10, 11 |
| 8 | 12, 13 |
| 9 | 14, 15 → **M3** |
| 10 | 16, 17, 18 → **M4** |
| 11 | 19, 20, 21, 22 |
| 12 | Capstone → **M5** |

Extra time goes into revision weeks, blog posts about each portfolio project, and open-source contributions.

---

## 5. How This Program Works (Learning Mode)

1. **One module at a time.** Each module ships as its own markdown file (`01-ai-fundamentals.md`, `02-llm-fundamentals.md`, …).
2. Every module contains: objectives, theory, diagrams, examples, exercises, quiz, interview questions, hands-on lab, 3 projects (Concept Demo → Mini → Portfolio), assignment, best practices, common mistakes, summary, next-module prep.
3. After finishing a module's projects, say **"Generate Next Module"**.

---

## 6. Final Capstone Preview — Enterprise Knowledge Assistant

```
Frontend (React)
      |
Node.js API Gateway
      |
LangGraph Orchestrator
      |
Agent Layer (planning, tools, MCP)
      |
RAG Layer (chunking, retrieval, reranking)
      |
Vector Database (Qdrant/Chroma)
      |
LLM (Claude / Azure OpenAI)
      |
Monitoring (LangSmith + dashboards)
```

Features: document upload, RAG search, agents, MCP integration, evaluation, security controls, Docker + cloud deployment. Duration: 2–3 weeks.
