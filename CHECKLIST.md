# Job-Search Copilot — Phase Checklist

| Phase | Name | Status | Git Tag | Notes |
| --- | --- | --- | --- | --- |
| 0 | Skeleton and Langfuse connection | Done | `phase-0-pass` | Auth check passed, dummy trace `af82e61e-088e-4051-bb9c-eae01c106257`, 3 pytest passed |
| 1 | LLM layer with fallback | Done | `phase-1-pass` | Groq, Gemini, OpenRouter all answered live; broken primary fallback + structured output + 8 pytest passed |
| 2 | Data and retrieval | Done | `phase-2-pass` | 50 synthetic jobs indexed in Qdrant (`BAAI/bge-small-en-v1.5`); 5/5 resume snippets matched #1 (`0.789-0.823`), gibberish `0.591`; 11 pytest passed |
| 3 | Typed tools | Done | `phase-3-pass` | `state.py`, `prompts/*_v1.txt`, `tools.py` (4 typed tools, repair retry, groundedness, `ToolError`); live + 16 pytest passed |
| 4 | Linear LangGraph | Done | `phase-4-pass` | `app/graph.py` with `SqliteSaver` (`checkpoints.db`); 3 consecutive live runs + checkpoints + 17 pytest passed |
| 5 | Branching, retries, fallback and approval | Done | `phase-5-pass` | Conditional routing, 2-attempt `fetch_jobs` retry, `fallback`, `human_approval` `interrupt()`/`Command(resume=...)`; live + 19 pytest passed |
| 6 | MCP server and client | Done | `phase-6-pass` | `mcp_server/jobs_server.py` (FastMCP + cache), `app/mcp_client.py` (`MultiServerMCPClient` + crash/timeout guards); live + 23 pytest passed |
| 7 | FastAPI wrapper | Done | `phase-7-pass` | `app/main.py` (`/health`, `/analyze`, `/approve` with size caps & 4xx errors); live e2e + 26 pytest passed |
| 8 | Evaluation and monitoring | Done | `phase-8-pass` | 30-case `eval/golden.json`, `eval/run_eval.py`, `eval/check_thresholds.py`, `draft_v1` baseline vs `draft_v2` (`routing=1.0`, `groundedness=1.0`, `task_success=1.0`), 29 pytest passed |
| 9 | CI quality gate | Done | `phase-9-pass` | `.github/workflows/ci.yml` (`pytest`, 10-case eval, threshold gate, pip cache, secrets); red/green gate + 29 pytest (`APP_ENV=ci`) passed |
| 10 | Docker | Done | `phase-10-pass` | `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `QDRANT_URL` auto-indexing, `CHECKPOINTS_DB` env; 30 pytest passed (`docker` CLI not installed on host) |
| 11 | Polish and publish | Done | `phase-11-pass` | `README.md` with Mermaid architecture, quick start, eval table, limitations, and resume bullets; 30 pytest passed |
