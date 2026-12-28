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
PromptStyle = Literal["structured", "co_star", "risen", "concise", "cot", "json"]
SessionStatus = Literal["needs_info", "complete"]


class QuestionItem(BaseModel):
    """A single clarifying question presented to the user."""

    id: str
    dimension: str
    question: str
    why: str = ""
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
    style: PromptStyle = "structured"


class AnswerSessionRequest(BaseModel):
    """Payload submitting answers for the current Q&A round or skipping ahead."""

    answers: list[AnswerItem] = Field(default_factory=list)
    generate_now: bool = False


class RefineSessionRequest(BaseModel):
    """Payload requesting a targeted revision of a generated prompt."""

    instruction: str = Field(..., min_length=2, max_length=2000)


class UpdatePromptRequest(BaseModel):
    """Payload for saving manual inline edits to a prompt."""

    final_prompt: str = Field(..., min_length=5, max_length=20000)


class ConfigureProviderRequest(BaseModel):
    """Local runtime configuration update (keys are never returned)."""

    google_api_key: str | None = Field(default=None, max_length=512)
    gemini_model: str | None = Field(default=None, max_length=120)
    ollama_host: str | None = Field(default=None, max_length=256)
    ollama_model: str | None = Field(default=None, max_length=120)
    default_provider: ProviderChoice | None = None
    persist_env: bool = False


class QualityCheck(BaseModel):
    """Single automated prompt-engineering quality criterion."""

    id: str
    label: str
    passed: bool
    tip: str


class QualityBreakdown(BaseModel):
    """Prompt strength score and actionable rubric checks."""

    score: int
    grade: str
    checks: list[QualityCheck] = Field(default_factory=list)


class LintFinding(BaseModel):
    """Static prompt-engineering anti-pattern or improvement finding."""

    id: str
    severity: Literal["error", "warning", "info"]
    title: str
    detail: str
    fix: str


class ModelConfigHint(BaseModel):
    """Recommended API configuration compiled for the target model family."""

    model_family: str
    framework: str
    temperature: float
    reasoning_effort: str
    response_format: str
    max_tokens_hint: int
    estimated_tokens: int
    optimization_note: str
    schema_stub: str = ""


class EvalTestCase(BaseModel):
    """Tailored test scenario for validating the engineered prompt."""

    id: str
    kind: str
    sample_input: str
    expected_behavior: str


class RubricCriterion(BaseModel):
    """Evaluation rubric row for scoring prompt outputs."""

    criterion: str
    pass_bar: str
    weight: str


class PromptVersion(BaseModel):
    """Saved snapshot of a generated or edited prompt version."""

    version: int
    final_prompt: str
    system_prompt: str = ""
    user_template: str = ""
    sections: dict[str, str] = Field(default_factory=dict)
    rationale: str = ""
    instruction: str = "Initial generation"
    quality_score: int = 0
    created_at: str = ""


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
    style: PromptStyle = "structured"
    framework: str = "Structured Contract"
    round: int
    max_rounds: int
    provider: str
    model: str
    coverage: dict[str, bool]
    coverage_percent: int
    questions: list[QuestionItem] = Field(default_factory=list)
    requirements: dict[str, str] = Field(default_factory=dict)
    final_prompt: str | None = None
    system_prompt: str = ""
    user_template: str = ""
    sections: dict[str, str] = Field(default_factory=dict)
    rationale: str | None = None
    quality: QualityBreakdown | None = None
    lint_findings: list[LintFinding] = Field(default_factory=list)
    model_config_hint: ModelConfigHint | None = None
    eval_cases: list[EvalTestCase] = Field(default_factory=list)
    eval_rubric: list[RubricCriterion] = Field(default_factory=list)
    version: int = 0
    versions: list[PromptVersion] = Field(default_factory=list)
    history: list[HistoryEntry] = Field(default_factory=list)
    created_at: str
    updated_at: str


class SessionSummary(BaseModel):
    """Lightweight session entry for history listings."""

    session_id: str
    idea: str
    status: SessionStatus
    style: PromptStyle = "structured"
    round: int
    provider: str
    quality_score: int = 0
    updated_at: str


class HealthResponse(BaseModel):
    """Service health and active LLM provider info (never exposes secrets)."""

    status: str = "ok"
    active_provider: str
    model: str
    available_providers: list[str]
    has_gemini_key: bool = False
    has_ollama_config: bool = False
    gemini_model: str = "gemini-2.5-flash"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    max_rounds: int
