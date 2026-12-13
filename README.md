# Job-Search Copilot

An end-to-end agentic job-search assistant built with **LangGraph**, **FastMCP**, **Qdrant**, **FastAPI**, and **Langfuse**—using 100% free and open-source tools.

It parses a candidate's resume into a grounded profile, fetches matching postings via an MCP server, retrieves semantically similar roles from Qdrant, scores fit, computes skill gaps, drafts a tailored summary, and pauses at a human-in-the-loop approval gate before finalizing.

---

## Architecture

```mermaid
flowchart TD
    Client["Client (Swagger UI / curl)"] --> API["FastAPI (/analyze, /approve, /health)"]
    API --> Graph["LangGraph Workflow + SQLite Checkpointer"]
    Graph --> Parse["parse_resume (LLM + Groundedness)"]
    Parse -->|profile OK| Fetch["fetch_jobs (MCP search_jobs, retry <= 2)"]
    Parse -->|invalid| Fallback["fallback"]
    Fetch -->|jobs found| Retrieve["retrieve_similar (BGE + Qdrant)"]
    Fetch -->|empty & attempts >= 2| Fallback
    Retrieve --> Score["score (LLM MatchScore)"]
    Score --> Gap["gap_analysis (Rule-based skill diff)"]
    Gap --> Draft["draft_summary (draft_v2, grounded)"]
    Draft --> Approve["human_approval (LangGraph interrupt)"]
    Approve -->|"/approve"| End["Final Draft / Rejection Note"]
    Graph -.->|traces, spans, eval scores| Langfuse["Langfuse Observability"]
    Graph -.->|Groq -> Gemini -> OpenRouter| LLM["LLM Fallback Chain"]
```

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Language & API** | Python 3.10+ / 3.11, FastAPI, Uvicorn, Pydantic v2, `httpx`, `tenacity` |
| **Agent Orchestration** | LangGraph, `langgraph-checkpoint-sqlite` (SQLite), LangChain Core |
| **LLMs (Free-Tier Fallback)** | Groq (`openai/gpt-oss-120b`), Google Gemini (`gemini-3.5-flash-lite`), OpenRouter (`nvidia/nemotron-3.5-lightning:free`) |
| **Retrieval & Embeddings** | `sentence-transformers` (`BAAI/bge-small-en-v1.5`), Qdrant (local & Docker), optional Cross-Encoder reranking |
| **Tool Integration (MCP)** | `mcp` Python SDK (`FastMCP`), `langchain-mcp-adapters` (`MultiServerMCPClient`) |
| **LLMOps & Observability** | Langfuse v4 (OpenTelemetry traces, spans, prompt versions, eval scores) |
| **Testing, Eval & CI** | `pytest`, custom 30-case golden eval runner & threshold gate, GitHub Actions |
| **Packaging** | Docker (`python:3.11-slim`), Docker Compose |

---

## Quick Start

### 1. Clone & configure `.env`
```bash
git clone <your-repo-url>
cd job-search-copilot
cp .env.example .env
```
Fill in your free-tier keys in `.env`:
- `GROQ_API_KEY`, `GOOGLE_API_KEY`, `OPENROUTER_API_KEY`
- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`

### 2A. Run with Docker Compose
```bash
docker compose up --build
```
On startup, the FastAPI app automatically indexes `data/sample_jobs.json` (50 postings) into the `qdrant` service if the `jobs` collection does not exist yet. Open Swagger UI at `http://localhost:8000/docs`.

### 2B. Run locally (Python 3.10+)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Index the 50 synthetic jobs into local Qdrant (qdrant_data/)
python -c "from app.retrieval import index_jobs; print('Indexed:', index_jobs())"

# Start the API server
uvicorn app.main:app --reload
```

---

## API Usage

1. **Health check**:
   ```bash
   curl http://localhost:8000/health
   ```
2. **Start analysis** (pauses at `human_approval`):
   ```bash
   curl -X POST http://localhost:8000/analyze \
     -H "Content-Type: application/json" \
     -d '{
       "thread_id": "demo-1",
       "resume_text": "Backend & AI Engineer with 3 years in Python, FastAPI, LangGraph, Qdrant, Docker.",
       "query": "AI LangGraph Python Engineer"
     }'
   ```
3. **Approve or reject the draft**:
   ```bash
   curl -X POST http://localhost:8000/approve \
     -H "Content-Type: application/json" \
     -d '{"thread_id": "demo-1", "approved": true}'
   ```

---

## Evaluation & Quality Gate

The evaluation suite ([eval/golden.json](eval/golden.json)) contains **30 labeled cases** (10 happy path, 10 missing skills, 5 edge cases including prompt-injection, 5 failure cases).

10-case stratified evaluation results (`eval/baseline_report.json` vs. `eval/report.json`):

| Metric | Baseline (`draft_v1`) | Updated (`draft_v2`) | CI Target |
| --- | --- | --- | --- |
| `routing_accuracy` | `1.0000` | `1.0000` | `>= 0.90` |
| `gap_precision` | `1.0000` | `1.0000` | — |
| `gap_recall` | `1.0000` | `1.0000` | — |
| `groundedness` | `1.0000` | `1.0000` | `>= 0.95` |
| `task_success` | `1.0000` | `1.0000` | `>= 0.80` |
| `latency_p50_sec` | `7.844s` | `9.442s` | — |
| `latency_p95_sec` | `15.712s` | `15.475s` | — |

Run tests and evaluation locally:
```bash
pytest -v
python -m eval.run_eval --limit 10 --output eval/report.json
python -m eval.check_thresholds --report eval/report.json
```

---

## Limitations
- Uses 50 synthetic job postings in `data/sample_jobs.json` rather than scraping live job boards.
- Free-tier LLM rate limits apply during uncached 30-case evaluation runs; dev/eval caching (`data/cache/`) and `--sleep` mitigate throttling.
- No user authentication or polished frontend beyond FastAPI Swagger UI (`/docs`).

---

## Resume Bullets (Verified Metrics)
- Built a stateful **LangGraph + FastAPI** job-search copilot with **SQLite checkpointing**, **LangGraph `interrupt()`** human-in-the-loop approval, and a 3-provider LLM fallback chain (**Groq → Gemini → OpenRouter**).
- Integrated a **FastMCP** tool server (`search_jobs`) and **Qdrant** semantic search (`BAAI/bge-small-en-v1.5` over 50 job postings, achieving **5/5** top-1 retrieval on benchmark resume snippets).
- Implemented **Langfuse** tracing and a **30-case** golden evaluation + **GitHub Actions** CI quality gate, achieving **100% routing accuracy**, **100% groundedness**, and **100% task success** across a 10-case stratified suite (`30` unit/integration tests passing).
