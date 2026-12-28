"""FastAPI server exposing the PromptSmith iterative prompt-engineering API."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agent import MAX_ROUNDS, PromptSmithService
from llm import (
    apply_runtime_config,
    get_available_providers,
    has_gemini_key,
    has_ollama_config,
    resolve_provider,
)
from schemas import (
    AnswerSessionRequest,
    ConfigureProviderRequest,
    CreateSessionRequest,
    HealthResponse,
    RefineSessionRequest,
    SessionResponse,
    SessionSummary,
    UpdatePromptRequest,
)

app = FastAPI(
    title="PromptSmith API",
    version="0.2.0",
    description="Iterative agentic prompt generator built with FastAPI and LangGraph.",
)

_allowed_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,http://localhost:8000,http://127.0.0.1:8000",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in _allowed_origins if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = PromptSmithService()


def _health_payload() -> HealthResponse:
    info = resolve_provider("auto")
    return HealthResponse(
        status="ok",
        active_provider=info.provider,
        model=info.model,
        available_providers=get_available_providers(),
        has_gemini_key=has_gemini_key(),
        has_ollama_config=has_ollama_config(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        max_rounds=MAX_ROUNDS,
    )


@app.get("/api/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return _health_payload()


@app.post("/api/config", response_model=HealthResponse)
async def update_config(payload: ConfigureProviderRequest) -> HealthResponse:
    """Update local provider configuration (keys are never echoed back)."""
    apply_runtime_config(
        google_api_key=payload.google_api_key,
        gemini_model=payload.gemini_model,
        ollama_host=payload.ollama_host,
        ollama_model=payload.ollama_model,
        default_provider=payload.default_provider,
        persist_env=payload.persist_env,
    )
    return _health_payload()


@app.get("/api/sessions", response_model=list[SessionSummary])
async def list_sessions() -> list[SessionSummary]:
    return service.list_sessions(limit=25)


@app.post("/api/sessions", response_model=SessionResponse, status_code=201)
async def create_session(payload: CreateSessionRequest) -> SessionResponse:
    return service.start_session(
        idea=payload.idea,
        target_model=payload.target_model,
        provider=payload.provider,
        style=payload.style,
    )


@app.get("/api/sessions/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str) -> SessionResponse:
    session = service.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str) -> dict[str, bool]:
    deleted = service.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"deleted": True}


@app.post("/api/sessions/{session_id}/answer", response_model=SessionResponse)
async def answer_session(session_id: str, payload: AnswerSessionRequest) -> SessionResponse:
    session = service.answer_session(
        session_id=session_id,
        answers=payload.answers,
        generate_now=payload.generate_now,
    )
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@app.post("/api/sessions/{session_id}/refine", response_model=SessionResponse)
async def refine_session(session_id: str, payload: RefineSessionRequest) -> SessionResponse:
    existing = service.get_session(session_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Session not found")
    if existing.status != "complete":
        raise HTTPException(
            status_code=409,
            detail="Generate the prompt before requesting refinements.",
        )
    updated = service.refine_session(session_id=session_id, instruction=payload.instruction)
    if not updated:
        raise HTTPException(status_code=404, detail="Session not found")
    return updated


@app.put("/api/sessions/{session_id}/prompt", response_model=SessionResponse)
async def update_prompt(session_id: str, payload: UpdatePromptRequest) -> SessionResponse:
    updated = service.update_prompt_text(session_id=session_id, final_prompt=payload.final_prompt)
    if not updated:
        raise HTTPException(status_code=404, detail="Completed session not found")
    return updated


_FRONTEND_OUT = Path(__file__).resolve().parent.parent / "frontend" / "out"
if _FRONTEND_OUT.is_dir():
    _out_resolved = _FRONTEND_OUT.resolve()
    _next_dir = _FRONTEND_OUT / "_next"
    if _next_dir.is_dir():
        app.mount("/_next", StaticFiles(directory=str(_next_dir)), name="next_assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (_FRONTEND_OUT / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(_out_resolved):
            return FileResponse(candidate)
        if full_path and (candidate / "index.html").is_file() and candidate.is_relative_to(_out_resolved):
            return FileResponse(candidate / "index.html")
        return FileResponse(_FRONTEND_OUT / "index.html")
