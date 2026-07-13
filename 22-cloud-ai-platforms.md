# Module 22 — Cloud AI Platforms

## 1. Learning Objectives
Use Azure OpenAI, Azure AI Search, and Azure AI Foundry · use AWS Bedrock and Google Vertex AI at orientation depth · understand compliance, enterprise agreements, and when managed platforms beat self-hosting · deploy your AI system on a cloud platform.

## 2. Estimated Study Time
5–7 days (~13 h).

## 3. Prerequisites
Modules 09 (RAG), 21 (Deployment) · an Azure free-tier account.

---

## 4. Theory

### 4.1 Why cloud AI platforms
Self-hosting (Module 21) gives control; cloud AI platforms give: **compliance** (SOC 2, HIPAA, data residency), **managed scaling**, **enterprise SLAs**, **no GPU ops**, **integrated security** (VNet, private endpoints), **built-in vector search + LLM + monitoring** in one SLA. Most enterprise AI projects start here. The skills transfer — the patterns (RAG, agents, eval) are identical; only the API endpoints change.

### 4.2 Azure OpenAI + Azure AI Search — the dominant enterprise stack
Azure OpenAI: you deploy GPT-4o / Claude (via Marketplace) / your chosen model into your Azure tenant — data never leaves your subscription, satisfying most enterprise compliance teams. Access via an OpenAI-compatible SDK, just pointing at your resource endpoint.

Azure AI Search (formerly Cognitive Search): managed vector + hybrid (keyword+semantic) search. The enterprise alternative to self-hosting Qdrant.
- Indexes with vector fields
- Integrated vectorizers (calls an embedding model automatically on ingest)
- Hybrid scoring (BM25 + vector + semantic re-rank)
- Built-in access control via Azure RBAC

Azure AI Foundry (formerly Azure ML Studio): the unified portal for: deploying models, building RAG pipelines with `PromptFlow`, monitoring, evaluation, fine-tuning, and model catalog (including Claude via the Marketplace).

### 4.3 AWS Bedrock — orientation
AWS Bedrock provides access to Claude (Anthropic), Llama, Mistral, Titan, and others via a unified API within your AWS account. The Claude SDK wraps Bedrock with one constructor argument:
```python
import anthropic
client = anthropic.AnthropicBedrock(
    aws_region="us-east-1"
    # Credentials from environment (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
    # or IAM role (preferred in production)
)
resp = client.messages.create(
    model="anthropic.claude-sonnet-4-5-20250514-v1:0",
    max_tokens=500,
    messages=[{"role": "user", "content": "Hello from Bedrock"}]
)
```
Bedrock Knowledge Bases: managed RAG — upload documents to S3, Bedrock handles chunking/embedding/retrieval. Quick to start; less flexible than building raw.
Amazon Kendra: enterprise search alternative to Azure AI Search.

### 4.4 Google Vertex AI — orientation
Vertex AI hosts Gemini and partners. PaLM/Gemini API access, Vertex AI Search (managed RAG), Vertex Pipelines (MLOps), and the Model Garden (open-source models). The same RAG/agent patterns apply; SDK differs.
```python
from google.cloud import aiplatform
from vertexai.generative_models import GenerativeModel
aiplatform.init(project="my-project", location="us-central1")
model = GenerativeModel("gemini-1.5-pro")
response = model.generate_content("Explain RAG in one paragraph")
```

### 4.5 Model-as-a-Service via the Marketplace
Anthropic Claude is available in: Azure AI Marketplace (models-as-a-service), AWS Bedrock, Google Vertex AI Model Garden. This means enterprise teams can use Claude with their existing cloud vendor's billing, compliance, and network controls — while you write almost the same code you already know.

### 4.6 When to choose what
| Scenario | Platform |
|---|---|
| Microsoft enterprise, Azure already in use | Azure OpenAI + AI Search + Foundry |
| AWS-native team, want Claude via existing IAM | AWS Bedrock |
| Google Workspace, GCP-native | Vertex AI |
| Startup, max flexibility, cost-control | Anthropic API direct (what you've been using) |
| Regulated industry needing data residency | Cloud platform (any) with VNet/private endpoints |

The skill set transfers: every module's patterns work on every platform.

### 4.7 Cost and compliance notes
Cloud platforms add overhead (markup over raw API + managed services) but may save total cost when you count: ops hours, security audit work, compliance certifications, uptime SLAs. For enterprise deals, the data-processing agreement (DPA) with a cloud vendor is often pre-signed — a huge legal accelerant.

---

## 5. Examples

### Example 1 — Azure OpenAI call (SDK-compatible)
```python
# pip install openai  (Azure uses the OpenAI SDK)
from openai import AzureOpenAI
import os

client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_KEY"],
    api_version="2024-02-01",
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
)

resp = client.chat.completions.create(
    model=os.environ["AZURE_DEPLOYMENT_NAME"],  # your deployment, e.g. "gpt-4o"
    messages=[{"role": "user", "content": "Summarize the benefits of RAG in 3 bullets"}],
    max_tokens=300,
)
print(resp.choices[0].message.content)
print(f"Tokens: {resp.usage.prompt_tokens} in / {resp.usage.completion_tokens} out")
```

### Example 2 — Azure AI Search vector query
```python
# pip install azure-search-documents azure-identity
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from azure.core.credentials import AzureKeyCredential
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
search_client = SearchClient(
    endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
    index_name="knowledge-base",
    credential=AzureKeyCredential(os.environ["AZURE_SEARCH_KEY"]),
)

def semantic_search(query: str, k: int = 5):
    vec = model.encode(query).tolist()
    results = search_client.search(
        search_text=query,                        # BM25 keyword component
        vector_queries=[VectorizedQuery(
            vector=vec, k_nearest_neighbors=k, fields="content_vector")],
        select=["title", "content", "source", "department"],
        top=k,
    )
    return [{"title": r["title"], "content": r["content"], "score": r["@search.score"]}
            for r in results]
```
This is hybrid search (keyword + vector) — the native mode of Azure AI Search.

### Example 3 — Abstracting provider behind a common interface
```python
import os
from anthropic import Anthropic, AnthropicBedrock
from openai import AzureOpenAI

def get_llm_client():
    """Factory — pick provider from env."""
    provider = os.getenv("LLM_PROVIDER", "anthropic")
    if provider == "anthropic":
        return AnthropicWrapper(Anthropic())
    elif provider == "bedrock":
        return AnthropicWrapper(AnthropicBedrock(aws_region="us-east-1"))
    elif provider == "azure":
        return AzureWrapper(AzureOpenAI(...))
    raise ValueError(f"Unknown provider: {provider}")
```
Your RAG pipeline from Module 09 works unchanged — swap `LLM_PROVIDER` env var.

---

## 6. Exercises
1. Sign up for Azure free tier; create an AI Foundry hub and deploy a model; run Example 1.
2. Create an Azure AI Search index with a vector field; ingest 10 documents from your Module 09 corpus; run a hybrid query (Example 2).
3. Run Example 3: make a call with `LLM_PROVIDER=anthropic` then `LLM_PROVIDER=azure`; verify the output is equivalent.
4. Compare cost per 1K tokens: Anthropic API direct vs Azure OpenAI (add ~20% managed overhead) vs Bedrock pricing page. Build a cost comparison table.
5. Read the Azure AI Search "semantic ranking" docs; enable it on your index and compare results with/without.

## 7. Quiz
1. What compliance benefit does Azure OpenAI offer vs the Anthropic API directly?
2. What does Azure AI Foundry (Prompt Flow) provide beyond just the LLM?
3. How does AWS Bedrock let you use Claude without calling Anthropic's endpoint?
4. What is hybrid search in Azure AI Search?
5. Name two scenarios where cloud platforms beat self-hosting.

<details><summary>Answers</summary>
1. Data stays in your Azure tenant (data residency + enterprise DPA + RBAC). 2. Managed RAG pipelines, evaluation, monitoring, fine-tuning, deployment — an integrated MLOps platform. 3. Anthropic models are available in Bedrock's managed API; requests routed within AWS infra under your IAM policies. 4. BM25 keyword + vector similarity, optionally with a semantic re-ranker, all in one query. 5. Regulated industries (HIPAA/GDPR data residency); large teams where ops savings outweigh markup.
</details>

## 8. Interview Questions
1. A financial services client needs Claude but their security team says "no data to Anthropic.com." What's the solution?
2. Compare self-hosted Qdrant vs Azure AI Search — when to choose each.
3. Multi-cloud AI strategy: your company uses Azure but wants Bedrock too. Architecture?
4. Vendor lock-in risk in cloud AI — how do you mitigate it architecturally? (abstraction layer, standard schemas)

## 9. Hands-On Lab (60 min)
Set up Azure AI Foundry; deploy a model; run Example 1; enable the Azure AI Search integration; run a hybrid query. Capture screenshots for your portfolio README.

---

## 10. Project 1 — Concept Demo: Azure OpenAI Call (15–30 min)
Example 1 with your system prompt from Module 06, three varied queries, streaming output. Add usage tracking (tokens/cost estimate using Azure pricing). **Expected:** identical behavior to Anthropic SDK; clear cost-per-call output. **Enhancement:** run the same queries via Anthropic SDK; verify output equivalence; note any latency differences.

## 11. Project 2 — Mini Project: Azure AI Search Integration (1–3 h)
**Objective:** port your Module 08 Knowledge Search Portal retriever to Azure AI Search — same API, enterprise-grade backend.
```
azure-search-demo/
├── ingest_azure.py      # load chunks → generate embeddings → upload to Azure index
├── search_azure.py      # hybrid search function (Example 2)
├── compare.py           # run 10 queries vs Qdrant; compare scores + top-3 sets
└── README.md            # setup steps (index schema, env vars) + comparison table
```
Azure index schema (ARM/Python SDK):
- `id` (key), `content` (text), `content_vector` (Collection(Single), dims=384), `title`, `source`, `department`
**Expected output:** search results comparable to Qdrant; hybrid mode visibly outperforms pure vector on keyword-exact queries.
**Common errors:** vector dimension mismatch (always specify dims in the index schema); API version mismatch (pin the azure-search-documents version and api_version together); empty content_vector field (must embed before upload, Azure doesn't vectorize automatically unless you configure an integrated vectorizer).
**Enhancements:** enable semantic ranker (L2 rerank pass); add a filter facet UI; connect to Module 09 RAG pipeline as a drop-in retriever.

## 12. Project 3 — Portfolio Project: Enterprise AI Platform (1–2 days)
**Objective:** a multi-cloud AI platform that runs your Company Knowledge Assistant (Module 09) on Azure, with a provider-abstraction layer that also supports Bedrock or Anthropic direct — production-grade, enterprise-presentable.

**Architecture**
```
Web UI → FastAPI (on Azure App Service or Container Apps)
       → LLM abstraction layer (provider=env var: azure | bedrock | anthropic)
       → Azure AI Search (hybrid retrieval) or Qdrant (configurable)
       → Azure Application Insights (monitoring)
       → Azure Key Vault (secrets)
       → CI/CD: GitHub Actions → Azure Container Registry → Container Apps deploy
```
```
enterprise-ai-platform/
├── .github/workflows/azure-deploy.yml
├── app/
│   ├── llm/ (base.py, azure_provider.py, bedrock_provider.py, anthropic_provider.py)
│   ├── retrieval/ (base.py, azure_search.py, qdrant_provider.py)
│   ├── rag/ (pipeline.py — provider-agnostic, same as Module 09)
│   ├── security/ (Module 18 middleware)
│   └── main.py
├── infra/ (azure_setup.sh: resource group, AI Foundry, AI Search, Key Vault)
├── web/index.html
└── README.md   (architecture diagram, provider comparison table, deploy guide)
```
**Build guide:**
1. `LLMProvider` abstract base class: `complete(messages, **kwargs) → str` + `stream(...) → Iterator`. Concrete subclasses for Azure OpenAI, Bedrock, Anthropic.
2. `RetrievalProvider` base: `search(query, k, filters) → list[Chunk]`. Azure AI Search and Qdrant subclasses.
3. `rag/pipeline.py` unchanged from Module 09 — uses the interfaces, not concrete implementations.
4. Azure deploy: Container Apps (2 replicas, autoscale on requests); secrets from Key Vault; Application Insights for traces.
5. `infra/azure_setup.sh` provisions resources in ~5 min (documented + idempotent).
6. README: provider comparison table (cost/latency/compliance features), architecture diagram, 3-step deploy guide, screenshot.
**Expected output:** `LLM_PROVIDER=azure RETRIEVAL_PROVIDER=azure_search` → runs on Azure; `LLM_PROVIDER=anthropic RETRIEVAL_PROVIDER=qdrant` → runs local. Same functionality, same tests pass.
**Common errors:** Key Vault RBAC not assigned (run `az role assignment create` for the app's managed identity); Azure AI Search vector dimension mismatch; Container Apps cold start latency on small plan.
**Enhancements:** Azure AD/Entra authentication on the web UI; A/B provider split (10% Bedrock, 90% Azure OpenAI); cost dashboard per provider.

## 13. Assignment
Push all three. Enterprise AI Platform README must include: a decision guide ("when would a client choose this over self-hosting?") and a compliance checklist (data residency ✓, DPA ✓, RBAC ✓, audit logs ✓, secrets managed ✓).

## 14. Best Practices
Abstract providers behind interfaces from day one · secrets in Key Vault / Secrets Manager, never env files in cloud deploys · use managed identities over API keys in Azure/AWS · test provider parity with the same eval set · document compliance posture for enterprise sales.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Hard-coded provider in business logic | Provider abstraction layer |
| API keys in App Service config (plaintext) | Key Vault references |
| Not testing cross-provider parity | Run eval harness on each provider |
| Ignoring cold start in serverless | Min replicas=1 or warm-up endpoint |
| Manual Azure setup steps | infra script (repeatable, documented) |

## 16. Summary
Cloud AI platforms put enterprise-grade managed LLMs, vector search, and MLOps behind your existing cloud vendor's compliance umbrella. A provider-abstraction layer makes your AI system platform-agnostic — the code in this module is the same Module 09 RAG system running on three clouds. That's the power of clean architecture.

## 17. Next Module Preparation → `23-capstone.md`
You have completed all 22 modules. Next: assemble everything — RAG + agents + MCP + security + observability + deployment — into the Enterprise Knowledge Assistant capstone. Review all milestones 1–4 and identify which project artifacts you'll reuse.
