"""FastAPI server exposing the PromptSmith iterative prompt-engineering API."""

from __future__ import annotations

import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agent import MAX_ROUNDS, PromptSmithService
from llm import get_available_providers, resolve_provider
from schemas import (
    AnswerSessionRequest,
    CreateSessionRequest,
    HealthResponse,
    RefineSessionRequest,
    SessionResponse,
    SessionSummary,
)

app = FastAPI(
    title="PromptSmith API",
    version="0.1.0",
    description="Iterative agentic prompt generator built with FastAPI and LangGraph.",
)

_allowed_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in _allowed_origins if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = PromptSmithService()


@app.get("/api/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return service status and resolved default LLM provider."""
    info = resolve_provider("auto")
    return HealthResponse(
        status="ok",
        active_provider=info.provider,
        model=info.model,
        available_providers=get_available_providers(),
        max_rounds=MAX_ROUNDS,
    )


@app.get("/api/sessions", response_model=list[SessionSummary])
async def list_sessions() -> list[SessionSummary]:
    """List recent PromptSmith sessions."""
    return service.list_sessions(limit=20)


@app.post("/api/sessions", response_model=SessionResponse, status_code=201)
async def create_session(payload: CreateSessionRequest) -> SessionResponse:
    """Start a new session from an initial rough idea."""
    return service.start_session(
        idea=payload.idea,
        target_model=payload.target_model,
        provider=payload.provider,
    )


@app.get("/api/sessions/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str) -> SessionResponse:
    """Fetch a previously created session by ID."""
    session = service.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@app.post("/api/sessions/{session_id}/answer", response_model=SessionResponse)
async def answer_session(session_id: str, payload: AnswerSessionRequest) -> SessionResponse:
    """Submit answers for the current round or force immediate prompt generation."""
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
    """Apply a refinement instruction to an already generated prompt."""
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
