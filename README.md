# PromptSmith

An agentic AI prompt generator that turns a rough idea into a clear, structured, ready-to-use prompt through an iterative Q&A flow — served locally as a web app.

## Quick Start

Start PromptSmith as a single local service:

```bash
./start.sh
```

Then open **http://127.0.0.1:8000** in your browser.

- Pass `./start.sh --build` to rebuild the frontend after UI edits.
- Works out of the box in **Demo Mode** (no API key required) so you can explore the full iterative Q&A and Prompt Studio flow immediately.

## How It Works

1. **Enter your idea** (plus optional target LLM and engine).
2. **Answer focused clarifying questions** (1–3 per round) with quick-pick chips, tracked against 6 requirement dimensions: *Goal*, *Audience / Role*, *Context & Inputs*, *Output Format*, *Constraints*, and *Tone & Style*. Click **Generate Now** at any point to skip ahead.
3. **Copy, export (`.md`), or refine** your structured prompt inside the Prompt Studio. Sessions persist locally in `backend/.data/sessions.db`.

The LangGraph agent mirrors `backend/graph.jpeg`:
`__start__` → `info` → (pause for answers, or `add_tool_message` → `prompt` → `__end__`).

## Configuring a Live LLM Provider

Copy `.env.example` to `.env` and set either:

- **Google Gemini (recommended):**
  ```env
  GOOGLE_API_KEY=your-google-api-key
  GEMINI_MODEL=gemini-2.5-flash
  ```
- **Local Ollama:**
  ```env
  OLLAMA_HOST=http://localhost:11434
  OLLAMA_MODEL=llama3.2
  ```

When neither is set, PromptSmith automatically falls back to local **Demo Mode**.

## Development

### Backend (FastAPI + LangGraph)
```bash
uv sync --directory backend
backend/.venv/bin/pytest -v backend/tests
backend/.venv/bin/uvicorn main:app --app-dir backend --reload
```

### Frontend (Next.js App Router + Tailwind)
```bash
npm --prefix frontend install
npm --prefix frontend run dev
```
*(In dev mode, Next.js runs on `http://localhost:3000` and proxies `/api/*` to FastAPI on `http://127.0.0.1:8000`. Running `./start.sh` builds a static export to `frontend/out` and serves everything from a single service on `http://127.0.0.1:8000`.)*

### API Endpoints
| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service health and active LLM provider |
| `GET` | `/api/sessions` | List recent saved sessions |
| `POST` | `/api/sessions` | Start a new session from an idea |
| `GET` | `/api/sessions/{id}` | Retrieve a session by ID |
| `POST` | `/api/sessions/{id}/answer` | Submit answers or trigger `generate_now` |
| `POST` | `/api/sessions/{id}/refine` | Revise a generated prompt |
