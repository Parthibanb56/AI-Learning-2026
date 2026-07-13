# Module 05 — Docker

## 1. Learning Objectives
Explain images vs containers · write Dockerfiles for Python and Node apps · use volumes and networks · orchestrate multi-container apps with Docker Compose · containerize your AI services.

## 2. Estimated Study Time
4–6 days (~12 h).

## 3. Prerequisites
Modules 03–04 (you'll containerize those services) · Docker Desktop installed.

---

## 4. Theory

### 4.1 Why containers
"Works on my machine" dies here: a container packages your app + runtime + dependencies + OS libs into one portable unit that runs identically on your laptop, CI, and the cloud. Lighter than VMs (shares host kernel, starts in ms).

### 4.2 Images vs Containers
- **Image** = immutable template (recipe + frozen ingredients), built in layers.
- **Container** = a running instance of an image (the cooked dish). Many containers per image.
```
Dockerfile ──build──► Image ──run──► Container(s)
```

### 4.3 Dockerfile anatomy (Python service)
```dockerfile
FROM python:3.12-slim              # base layer
WORKDIR /app
COPY requirements.txt .            # deps first → layer caching!
RUN pip install --no-cache-dir -r requirements.txt
COPY . .                           # code last (changes most often)
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```
Key idea — **layer caching**: each instruction is a cached layer; put rarely-changing steps (deps) before frequently-changing ones (code) so rebuilds take seconds.

### 4.4 Core commands
```bash
docker build -t ai-service:1.0 .
docker run -d -p 8000:8000 --name svc -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY ai-service:1.0
docker ps / logs -f svc / exec -it svc bash / stop svc / rm svc
docker images / rmi ai-service:1.0
```
`-p host:container` publishes ports · `-e` injects env vars (secrets never baked into images!) · `-d` detached.

### 4.5 Volumes — data that survives
Containers are ephemeral: delete one, its filesystem dies. Volumes persist data outside the container:
```bash
docker run -v pgdata:/var/lib/postgresql/data postgres:16     # named volume
docker run -v $(pwd)/data:/app/data ai-service                # bind mount (dev)
```
Named volumes for databases/vector stores; bind mounts for live-reload dev.

### 4.6 Networking
Containers on the same user-defined network reach each other **by container name** as hostname:
```bash
docker network create ai-net
docker run -d --network ai-net --name db postgres:16
docker run -d --network ai-net --name api ai-service   # api connects to "db:5432"
```

### 4.7 Docker Compose — multi-container apps as code
```yaml
# docker-compose.yml
services:
  api:
    build: .
    ports: ["8000:8000"]
    environment:
      - ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}
    depends_on: [chroma]
  chroma:
    image: chromadb/chroma
    volumes: [chroma-data:/data]
volumes:
  chroma-data:
```
`docker compose up -d` · `docker compose logs -f` · `docker compose down`. Networking is automatic — services address each other by service name. This exact pattern powers every later project (API + vector DB + monitoring).

### 4.8 Image hygiene
Slim base images · `.dockerignore` (`.venv`, `node_modules`, `.git`, `.env`) · pin versions · multi-stage builds for compiled deps · one process per container.

---

## 5. Examples

### Example 1 — Node Dockerfile
```dockerfile
FROM node:20-slim
WORKDIR /app
COPY package*.json ./
RUN npm ci --omit=dev
COPY . .
EXPOSE 3000
CMD ["node", "server.js"]
```

### Example 2 — Dev vs prod compose override
```yaml
# docker-compose.override.yml (auto-merged in dev)
services:
  api:
    volumes: [".:/app"]                # live code mount
    command: uvicorn app.main:app --host 0.0.0.0 --reload
```

### Example 3 — Debugging inside a container
```bash
docker compose exec api bash
python -c "import anthropic; print('sdk ok')"
env | grep ANTHROPIC        # is the key actually there?
```

---

## 6. Exercises
1. Build the Python image twice; change one code line; rebuild — observe which layers cache.
2. Move `COPY . .` above the pip install; rebuild after a code change; watch deps reinstall. Explain.
3. Run two containers from one image on ports 8001/8002.
4. Start a postgres container with a named volume, create a table, destroy and recreate the container — data survives.
5. Write a `.dockerignore`; compare image sizes before/after.

## 7. Quiz
1. Image vs container?
2. Why copy requirements.txt before the code?
3. How do two compose services talk to each other?
4. Where should API keys live relative to images?
5. What happens to container-internal files on `docker rm`?

<details><summary>Answers</summary>
1. Immutable template vs running instance. 2. Layer caching — dep layer reused unless requirements change. 3. Automatic network; hostname = service name. 4. Env vars / secrets at runtime; never in the image or Dockerfile. 5. Gone — persist with volumes.
</details>

## 8. Interview Questions
1. Container vs VM — architecture and trade-offs.
2. Your image is 2.4 GB. Reduce it. (slim base, multi-stage, .dockerignore, no cache)
3. How do you handle secrets in Docker across dev/CI/prod?
4. A container works locally, crashes in prod — debugging approach?

## 9. Hands-On Lab (45 min)
Containerize Module 03's FastAPI service with 4.3's Dockerfile; run with `-e ANTHROPIC_API_KEY`; hit `/docs` from your browser; read logs; exec in and inspect.

---

## 10. Project 1 — Concept Demo: Containerize Hello World (15–30 min)
Take Module 04's hello-world Express app, add Example 1's Dockerfile + `.dockerignore` (`node_modules`), build, run on port 3000, curl it. **Enhancement:** tag `v1`, change response text, tag `v2`, run both simultaneously on different ports.

## 11. Project 2 — Mini Project: Dockerized Node API (1–3 h)
**Objective:** containerize the Task Management API properly.
**Scenario:** teammates must run your API with one command, no Node installed.
**Steps:**
1. Dockerfile (Example 1) + `.dockerignore` (`node_modules`, `.env`, `data/`).
2. Persist the JSON store: run with `-v taskdata:/app/data`.
3. Inject key: `-e ANTHROPIC_API_KEY`.
4. Minimal compose file so it's `docker compose up`.
5. README section: "Run with Docker" (3 commands max).
**Expected output:** full CRUD + AI endpoints working from a container; tasks survive container recreation.
**Common errors:** listening on `localhost` inside the container (bind `0.0.0.0`); baking `.env` into the image.
**Enhancements:** healthcheck in compose (`test: curl -f localhost:3000/health`); multi-stage build.

## 12. Project 3 — Portfolio Project: Multi-Container Application (1–2 days)
**Objective:** compose a realistic three-service stack — this becomes your standard project topology.
**Scenario:** internal AI summarizer with API, persistent Postgres for request history, and a static frontend.

**Architecture**
```
Browser → nginx (static UI) → FastAPI (summarize + history) → Anthropic
                                     │
                                 Postgres (request log, named volume)
```
```
multi-container-app/
├── docker-compose.yml
├── api/        (FastAPI app + Dockerfile; psycopg for history table)
├── web/        (index.html + tiny JS fetch UI; nginx image, mounted)
└── README.md
```
**Build guide:**
1. API: `/summarize` endpoint (reuse Module 03), plus on each call INSERT `{ts, input_chars, tokens}` into Postgres; `GET /history` reads last 20.
2. compose: `api` (build), `db` (postgres:16 + volume + env), `web` (nginx:alpine with `./web:/usr/share/nginx/html`), ports 8080→web only; api reachable internally.
3. Init SQL via `docker-entrypoint-initdb.d` mount.
4. Frontend: textarea → fetch `/summarize` (proxy through nginx config) → show summary + history table.
5. README: architecture diagram, `docker compose up`, screenshots.
**Expected output:** paste text in browser at :8080, get a summary, see history persist across `compose down && up`.
**Common errors:** API connecting to `localhost` instead of `db`; race on startup (add retry loop or healthcheck+depends_on condition).
**Enhancements:** add ChromaDB service now (used in Module 08); add pgAdmin service; CI build via GitHub Actions.

## 13. Milestone 1 ✅ — Dockerized REST API
You have officially hit Milestone 1. Tag the repo `milestone-1`.

## 14. Best Practices
Deps before code · slim images · one process/container · secrets at runtime · named volumes for state · compose for anything >1 container.

## 15. Common Mistakes
| Mistake | Fix |
|---|---|
| Binding localhost in-container | Bind 0.0.0.0 |
| Secrets in image layers | Runtime env / secret stores |
| No .dockerignore | Add it; huge slow builds otherwise |
| Expecting container data to persist | Volumes |

## 16. Summary
Images/containers/volumes/networks/compose — you can package any service reproducibly and run realistic multi-service stacks locally. Every subsequent project ships with compose.

## 17. Next Module Preparation → `06-prompt-engineering.md`
Skim your Module 02 prompts; collect 3 that gave mediocre outputs — you'll fix them scientifically next.
