"""Pydantic request/response schemas and shared constants for PromptSmith."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

REQUIREMENT_DIMENSIONS: tuple[str, ...] = (
    "goal",
    "audience",
    "context",
    "output_format",
    "constraints",
    "tone",
)

DIMENSION_LABELS: dict[str, str] = {
    "goal": "Goal",
    "audience": "Audience / Role",
    "context": "Context & Inputs",
    "output_format": "Output Format",
    "constraints": "Constraints & Rules",
    "tone": "Tone & Style",
}

ProviderChoice = Literal["auto", "gemini", "ollama", "demo"]
SessionStatus = Literal["needs_info", "complete"]


class QuestionItem(BaseModel):
    """A single clarifying question presented to the user."""

    id: str
    dimension: str
    question: str
    placeholder: str = "Type your answer..."
    options: list[str] = Field(default_factory=list)


class AnswerItem(BaseModel):
    """A user answer to a clarifying question."""

    question_id: str
    question: str
    answer: str


class CreateSessionRequest(BaseModel):
    """Payload to start a new PromptSmith session from an initial idea."""

    idea: str = Field(..., min_length=3, max_length=4000)
    target_model: str = Field(default="General (Any LLM)", max_length=120)
    provider: ProviderChoice = "auto"


class AnswerSessionRequest(BaseModel):
    """Payload submitting answers for the current Q&A round or skipping ahead."""

    answers: list[AnswerItem] = Field(default_factory=list)
    generate_now: bool = False


class RefineSessionRequest(BaseModel):
    """Payload requesting a targeted revision of a generated prompt."""

    instruction: str = Field(..., min_length=2, max_length=2000)


class HistoryEntry(BaseModel):
    """Single exchange recorded in the session transcript."""

    role: Literal["user", "assistant", "system"]
    content: str
    round: int = 0


class SessionResponse(BaseModel):
    """Full client-facing representation of a PromptSmith session."""

    session_id: str
    status: SessionStatus
    idea: str
    target_model: str
    round: int
    max_rounds: int
    provider: str
    model: str
    coverage: dict[str, bool]
    coverage_percent: int
    questions: list[QuestionItem] = Field(default_factory=list)
    requirements: dict[str, str] = Field(default_factory=dict)
    final_prompt: str | None = None
    sections: dict[str, str] = Field(default_factory=dict)
    rationale: str | None = None
    version: int = 0
    history: list[HistoryEntry] = Field(default_factory=list)
    created_at: str
    updated_at: str


class SessionSummary(BaseModel):
    """Lightweight session entry for history listings."""

    session_id: str
    idea: str
    status: SessionStatus
    round: int
    provider: str
    updated_at: str


class HealthResponse(BaseModel):
    """Service health and active LLM provider info."""

    status: str = "ok"
    active_provider: str
    model: str
    available_providers: list[str]
    max_rounds: int
