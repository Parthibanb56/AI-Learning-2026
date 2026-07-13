# Module 21 — Deployment

## 1. Learning Objectives
Package AI apps for production · implement health checks and graceful shutdown · build a CI/CD pipeline · understand Kubernetes concepts for AI workloads · deploy a production-ready AI API with secrets management, autoscaling, and rollback.

## 2. Estimated Study Time
5–7 days (~13 h).

## 3. Prerequisites
Module 05 (Docker), Modules 03–04 (apps to deploy).

---

## 4. Theory

### 4.1 What "production" adds to Docker
Your dev `docker compose up` runs one container on one machine with secrets in `.env`. Production needs: **multiple replicas** (availability + throughput), **secrets management** (not plaintext files), **health checks** (restart unhealthy containers), **resource limits** (no runaway container crashes the host), **rolling deploys** (zero-downtime), **centralized logging**, and a **CI/CD pipeline** (auto-deploy on push without manual SSH).

### 4.2 Docker hardening for prod
```dockerfile
# Multi-stage: deps stage → runtime stage (smaller, fewer attack vectors)
FROM python:3.12-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --target=/install

FROM python:3.12-slim AS runtime
WORKDIR /app
COPY --from=builder /install /usr/lib/python3.12/site-packages
COPY app/ ./app/
# Non-root user (mandatory in regulated envs)
RUN useradd -r -s /bin/false appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```
Key additions: **multi-stage** (smaller image), **non-root user**, **HEALTHCHECK**.

### 4.3 Compose for production-like environments
```yaml
services:
  api:
    image: myregistry.io/ai-api:${IMAGE_TAG:-latest}
    deploy:
      replicas: 2
      resources:
        limits: {cpus: "1.0", memory: 1G}
        reservations: {memory: 512M}
      restart_policy:
        condition: on-failure
        max_attempts: 3
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
    environment:
      - ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}    # injected from .env or secrets manager
    logging:
      driver: json-file
      options: {max-size: "50m", max-file: "5"}
```

### 4.4 CI/CD pipeline (GitHub Actions)
```yaml
# .github/workflows/deploy.yml
name: CI/CD
on:
  push:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.12"}
      - run: pip install -r requirements.txt && pytest

  build-push:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - run: |
          docker build -t ghcr.io/${{ github.repository }}:${{ github.sha }} .
          docker push ghcr.io/${{ github.repository }}:${{ github.sha }}

  deploy:
    needs: build-push
    runs-on: ubuntu-latest
    steps:
      - uses: appleboy/ssh-action@v1
        with:
          host: ${{ secrets.DEPLOY_HOST }}
          username: ${{ secrets.DEPLOY_USER }}
          key: ${{ secrets.SSH_KEY }}
          script: |
            docker pull ghcr.io/${{ github.repository }}:${{ github.sha }}
            IMAGE_TAG=${{ github.sha }} docker compose up -d --no-deps api
```
Flow: push → test → build+push image to registry → SSH deploy on server. Image tag = git SHA → rollback = `docker compose up` with old SHA.

### 4.5 Kubernetes concepts (orientation level)
K8s runs containers at scale with self-healing. Key objects:
- **Pod**: one or more containers, the scheduling unit.
- **Deployment**: N pods of one template; rolling update on new image.
- **Service**: stable DNS + load-balances to pods.
- **Ingress**: HTTP routing + TLS termination.
- **ConfigMap / Secret**: config and sensitive values injected as env vars.
- **HorizontalPodAutoscaler**: scale replicas based on CPU/memory/custom metrics.

Minimal AI app deploy:
```yaml
apiVersion: apps/v1
kind: Deployment
metadata: {name: ai-api}
spec:
  replicas: 2
  selector: {matchLabels: {app: ai-api}}
  template:
    metadata: {labels: {app: ai-api}}
    spec:
      containers:
      - name: api
        image: ghcr.io/myorg/ai-api:abc1234
        ports: [{containerPort: 8000}]
        env:
        - name: ANTHROPIC_API_KEY
          valueFrom: {secretKeyRef: {name: ai-secrets, key: anthropic-api-key}}
        resources:
          requests: {cpu: 250m, memory: 512Mi}
          limits:   {cpu: 1000m, memory: 1Gi}
        livenessProbe:
          httpGet: {path: /health, port: 8000}
          initialDelaySeconds: 10
```
You don't need to run K8s in this course — understanding these concepts is enough; cloud platforms (Module 22) manage the cluster for you.

### 4.6 Environment configuration management
Three environments (dev/staging/prod) differ in: secrets, replica counts, log levels, LLM model (cheap for dev, best for prod). Never commit secrets; use: environment variables → docker secrets (compose) → cloud secret managers (AWS Secrets Manager, Azure Key Vault). For quick self-host: [Doppler](https://doppler.com) or [Infisical](https://infisical.com).

### 4.7 Graceful shutdown and stateless design
```python
import signal, sys, asyncio

@asyncio.lifespan
async def lifespan(app):
    # startup
    yield
    # shutdown: flush logs, drain in-flight requests (uvicorn handles SIGTERM gracefully)
```
Stateless API: no in-memory user state (use Redis/DB); containers can be killed and replaced at any time. This is the contract that makes autoscaling work.

---

## 5. Examples

### Example 1 — Health + readiness endpoints (standard pattern)
```python
@app.get("/health")
def health():
    """Liveness: is the process running?"""
    return {"status": "ok"}

@app.get("/ready")
async def ready():
    """Readiness: can the service handle requests? (check downstream deps)"""
    try:
        db.execute("SELECT 1")  # or vector_store.heartbeat()
        return {"status": "ready"}
    except Exception as e:
        raise HTTPException(503, f"not ready: {e}")
```

### Example 2 — Rolling deploy with zero downtime
```bash
# On deploy server:
docker pull ghcr.io/myorg/ai-api:${NEW_TAG}
# Compose rolling update: brings up new container, health-checks, THEN removes old
IMAGE_TAG=${NEW_TAG} docker compose up -d --no-deps --wait api
# Rollback (if new tag breaks):
IMAGE_TAG=${PREV_TAG} docker compose up -d --no-deps api
```

### Example 3 — Secrets via Docker secrets (swarm / compose v2)
```yaml
secrets:
  anthropic_key:
    external: true    # 'docker secret create anthropic_key -' reads from stdin

services:
  api:
    secrets: [anthropic_key]
    environment:
      - ANTHROPIC_API_KEY_FILE=/run/secrets/anthropic_key
```
```python
# In app:
import os
key_file = os.environ.get("ANTHROPIC_API_KEY_FILE")
api_key = open(key_file).read().strip() if key_file else os.environ["ANTHROPIC_API_KEY"]
```

---

## 6. Exercises
1. Add a HEALTHCHECK to your Module 03 FastAPI Dockerfile; verify it triggers with `docker ps` status HEALTHY.
2. Build a GitHub Actions workflow that runs your tests on PR (no deploy step yet).
3. Add a non-root user to your Dockerfile; verify with `docker exec ai-api whoami`.
4. Simulate a deploy: push a tagged image, roll it out via compose; then "roll back" to the previous tag.
5. Write a `/ready` endpoint that fails if Chroma isn't reachable; observe compose `depends_on` catch it.

## 7. Quiz
1. Liveness vs readiness probes — when does each cause a restart vs traffic removal?
2. Why is a stateless API easier to scale?
3. What does a multi-stage Docker build achieve?
4. Image tag = git SHA — why, and how does it enable rollback?
5. Where should API keys live in a production container?

<details><summary>Answers</summary>
1. Liveness failure → k8s/docker restarts the container; readiness failure → traffic removed from rotation but container not restarted. 2. Any instance can handle any request; containers killed/replaced freely; horizontal scaling adds instances without state-sync complexity. 3. Smaller final image (only runtime artifacts, not build tools) and fewer CVEs. 4. Every build has a unique, immutable, traceable identifier; rollback = re-deploy the previous SHA tag. 5. Injected at runtime via env vars or a secrets manager; never baked into the image.
</details>

## 8. Interview Questions
1. Describe a zero-downtime deploy of a FastAPI service backed by Chroma and Postgres.
2. A container goes OOM in prod — first five things you check.
3. How do you ensure dev/staging/prod config parity while keeping secrets secure?
4. Design autoscaling for an AI API where latency is dominated by LLM call time (CPU ≈ 0).

## 9. Hands-On Lab (60 min)
Harden your Module 09 Docker image (multi-stage, non-root, HEALTHCHECK); push to GHCR; write a GitHub Actions test+build workflow; practice a "deploy" and "rollback" locally with two image tags.

---

## 10. Project 1 — Concept Demo: Deploy Docker App (15–30 min)
Take your Module 05 hello-world app; add a `/health` endpoint and a Dockerfile with HEALTHCHECK; push to GHCR with a GitHub Actions "build on push" workflow. **Expected:** push to main → GitHub Actions turns green → image visible in GHCR. **Enhancement:** add a badge to the README.

## 11. Project 2 — Mini Project: Deploy AI API (1–3 h)
**Objective:** ship your Module 03 FastAPI AI service with a complete CI/CD pipeline to a real server (a free-tier VPS — DigitalOcean, Hetzner, or fly.io) or simulate with a local VM.
```
deployed-ai-api/
├── .github/workflows/ci-cd.yml   # test → build → push → SSH deploy
├── Dockerfile                     # multi-stage, non-root, healthcheck
├── docker-compose.prod.yml        # replicas:2, restart policy, logging limits
├── app/ (Module 03 service)
└── README.md                      # deploy instructions + architecture diagram
```
Pipeline: push to `main` → pytest → build → push to GHCR → SSH → pull + rolling-update compose.
**Expected output:** `git push` triggers automatic deploy; `/health` is green; `/docs` accessible; service survives a simulated crash (kill the container, watch docker restart it).
**Common errors:** SSH key not in GitHub Secrets (test manually first); container binding localhost instead of 0.0.0.0 (classic); missing `--wait` flag making rolling deploy report success before health check passes.
**Enhancements:** staging environment (branch → stage, main → prod); Slack notification on deploy success/failure; auto-rollback if healthcheck fails after deploy.

## 12. Project 3 — Portfolio Project: Production AI System (1–2 days)
**Objective:** deploy your Module 09 Company Knowledge Assistant (or Module 14 agent) as a fully production-hardened system with everything learned in the course so far.
**Scenario:** hand this to an ops team and they should be able to manage it without your involvement.

**Architecture**
```
GitHub → CI/CD → GHCR registry → VPS/cloud
    nginx (TLS + rate limit) → FastAPI AI API → Anthropic
                                         → Qdrant (volume)
                                         → Postgres (logs/audit)
    Monitoring (Module 17 stack)
```
```
production-ai-system/
├── .github/workflows/ (ci.yml: test+lint, cd.yml: build+deploy, rollback.yml)
├── docker-compose.prod.yml
├── nginx/nginx.conf              # reverse proxy + rate limiting + TLS
├── app/ (hardened AI service: Module 09 + 18 security + 17 observability)
├── monitoring/ (Module 17 dashboard)
├── ops/
│   ├── deploy.sh                 # manual deploy + smoke test
│   ├── rollback.sh              # one-command rollback to prev SHA
│   └── backup.sh                # Qdrant + Postgres volume backups
└── README.md                     # full ops runbook
```
**Build guide:**
1. CI: pytest + ruff lint + docker build test (no push) on every PR.
2. CD: push to main → build + push with SHA tag → SSH deploy with `--wait` → smoke test (curl /health + /ready + one real query) → Slack success/failure.
3. Rollback workflow: triggered manually with `prev_sha` input; deploys old image; runs smoke test.
4. nginx: rate limit 60 req/min per IP; TLS (Let's Encrypt or self-signed for local); proxy headers for real IPs.
5. Backup script: `docker compose exec qdrant qdrant-snapshot` + pg_dump → upload to S3 or local backup dir.
6. Ops runbook: sections: deploy, rollback, scale, view logs, add documents, emergency contacts, cost thresholds.
**Expected output:** automated deploys on push; rollback in <2 min; ops runbook someone else can follow; backup running.
**Common errors:** Qdrant data lost on redeploy (named volume + backup required!); nginx not passing X-Forwarded-For (affects rate limiting); smoke test too slow and CI timeout (cap at 30s, check health only).
**Enhancements:** blue/green deploy (two compose stacks, nginx upstream switch); Kubernetes manifest set (stretch); cost tracking dashboard wired to real spend (Module 17).

## 13. Assignment
Push all three. The production system README must be a genuine ops runbook (not just "instructions" — someone else should be able to follow it in an incident at 3am).

## 14. Best Practices
Multi-stage + non-root Dockerfiles · health + readiness endpoints on every service · image tag = git SHA (immutable, traceable) · CI tests before any build · rollback in one command · never secrets in images or compose files · volume backups before deploys.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| dev compose in prod | Separate prod compose with limits/logging |
| No health check | Docker + nginx both need it |
| Secrets in .env committed to git | GitHub Secrets + runtime injection |
| No rollback plan | Rollback workflow as first thing you write |
| Data loss on redeploy | Named volumes + scheduled backups |

## 16. Summary
Production = dev + hardening: multi-stage images, non-root users, health probes, CI/CD pipelines, image tagging, rolling deploys, rollbacks, secrets management, and backups. Your ops runbook is the artifact that makes a production system real.

## 17. Next Module Preparation → `22-cloud-ai-platforms.md`
You've deployed on one server. Cloud AI platforms give you managed LLMs, vector search, scaling, and compliance. Next: Azure OpenAI, AWS Bedrock, Google Vertex AI.
