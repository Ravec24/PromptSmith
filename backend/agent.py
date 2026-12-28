"""LangGraph prompt-engineering agent mirroring backend/graph.jpeg.

Graph topology:
    __start__ -> info -> (conditional)
                           ├── ready / max_rounds / force_generate -> add_tool_message -> prompt -> __end__
                           └── needs more clarity                  -> __end__ (returns questions)
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from llm import extract_json_object, get_chat_model, resolve_provider
from schemas import (
    AnswerItem,
    DIMENSION_LABELS,
    HistoryEntry,
    QuestionItem,
    REQUIREMENT_DIMENSIONS,
    SessionResponse,
    SessionSummary,
)

MAX_ROUNDS = max(1, int(os.getenv("MAX_ROUNDS", "4")))
_DEFAULT_DB_PATH = Path(__file__).resolve().parent / ".data" / "sessions.db"


class AgentState(TypedDict):
    """State carried across the PromptSmith LangGraph workflow."""

    messages: Annotated[list[BaseMessage], add_messages]
    idea: str
    target_model: str
    provider: str
    model: str
    round: int
    max_rounds: int
    force_generate: bool
    requirements: dict[str, str]
    coverage: dict[str, bool]
    questions: list[dict[str, Any]]
    ready: bool
    final_prompt: str | None
    sections: dict[str, str]
    rationale: str | None
    version: int
    history: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Heuristic Demo Mode helpers (works cleanly with zero API keys configured)
# ---------------------------------------------------------------------------

_DOMAIN_TEMPLATES: dict[str, dict[str, list[dict[str, Any]]]] = {
    "code": {
        "audience": [
            {
                "question": "What is the developer experience level and tech stack for this task?",
                "placeholder": "e.g., Intermediate Python developer using FastAPI & PostgreSQL",
                "options": [
                    "Beginner — explain concepts step-by-step",
                    "Intermediate developer — practical code + brief notes",
                    "Senior engineer — concise, production-ready patterns",
                ],
            }
        ],
        "context": [
            {
                "question": "What existing code, inputs, or environment constraints will you provide?",
                "placeholder": "e.g., Existing repo snippet, Python 3.12, REST API endpoints",
                "options": [
                    "Starting from scratch (no existing codebase)",
                    "Pasting existing code to refactor or extend",
                    "Working inside an existing web app / API",
                ],
            }
        ],
        "output_format": [
            {
                "question": "How should the output be structured?",
                "placeholder": "e.g., File-by-file code blocks, commands, and unit tests",
                "options": [
                    "Complete working code + usage example",
                    "Architecture plan first, then code snippets",
                    "Code + automated tests + edge-case notes",
                ],
            }
        ],
        "constraints": [
            {
                "question": "Are there strict rules, libraries to avoid, or performance/security limits?",
                "placeholder": "e.g., No external dependencies, handle errors gracefully",
                "options": [
                    "Minimal dependencies & clean error handling",
                    "Production-grade security & input validation",
                    "Optimize for simplicity and readability",
                ],
            }
        ],
        "tone": [
            {
                "question": "What tone and level of explanation do you want?",
                "placeholder": "e.g., Direct and technical, no fluff",
                "options": [
                    "Concise & direct (code-first)",
                    "Technical mentor (explain trade-offs)",
                    "Detailed walkthrough with examples",
                ],
            }
        ],
    },
    "writing": {
        "audience": [
            {
                "question": "Who is the target reader for this piece?",
                "placeholder": "e.g., Startup founders, hiring managers, curious beginners",
                "options": [
                    "General audience (accessible & clear)",
                    "Technical / industry peers",
                    "Executives / decision-makers",
                ],
            }
        ],
        "context": [
            {
                "question": "What key points, facts, or background material must be included?",
                "placeholder": "e.g., Product launch highlights, metrics, key story beats",
                "options": [
                    "I will paste rough bullet notes",
                    "Generate ideas from scratch",
                    "Rewrite/polish an existing draft",
                ],
            }
        ],
        "output_format": [
            {
                "question": "What format and length should the final output have?",
                "placeholder": "e.g., 500-word blog post with headings and CTA",
                "options": [
                    "Short & punchy (150-300 words)",
                    "Structured article with headings (600-900 words)",
                    "Bullet points / social media thread",
                ],
            }
        ],
        "constraints": [
            {
                "question": "Any words to avoid, factual boundaries, or specific rules?",
                "placeholder": "e.g., Avoid jargon, no hype, cite assumptions",
                "options": [
                    "Avoid clichés and filler phrases",
                    "Keep claims factual — no invented stats",
                    "No strict limits — optimize for clarity",
                ],
            }
        ],
        "tone": [
            {
                "question": "What voice or tone fits best?",
                "placeholder": "e.g., Warm, authoritative, witty, formal",
                "options": [
                    "Professional & clear",
                    "Conversational & engaging",
                    "Authoritative & analytical",
                ],
            }
        ],
    },
    "general": {
        "audience": [
            {
                "question": "Who is the intended audience (and what role should the AI play)?",
                "placeholder": "e.g., Act as a senior product strategist advising a solo founder",
                "options": [
                    "Expert advisor helping me personally",
                    "Beginners learning this topic for the first time",
                    "Stakeholders / clients / team members",
                ],
            }
        ],
        "context": [
            {
                "question": "What background details, data, or inputs will you pass alongside the prompt?",
                "placeholder": "e.g., Project goals, budget, timeline, or sample input",
                "options": [
                    "Short description only (no extra files)",
                    "Notes / data pasted in the message",
                    "Follow-up conversation iterating over drafts",
                ],
            }
        ],
        "output_format": [
            {
                "question": "What format should the AI respond in?",
                "placeholder": "e.g., Markdown table, step-by-step checklist, JSON",
                "options": [
                    "Step-by-step actionable plan",
                    "Structured Markdown with headings & bullets",
                    "Strict JSON / table format",
                ],
            }
        ],
        "constraints": [
            {
                "question": "Are there constraints, edge cases, or things the AI must NOT do?",
                "placeholder": "e.g., Keep under 10 items, flag uncertainty clearly",
                "options": [
                    "Flag assumptions instead of guessing",
                    "Keep it concise and prioritized",
                    "Include concrete examples & edge cases",
                ],
            }
        ],
        "tone": [
            {
                "question": "What tone and style do you prefer in the response?",
                "placeholder": "e.g., Direct, encouraging, analytical, formal",
                "options": [
                    "Direct & practical",
                    "Friendly & supportive",
                    "Formal & executive-ready",
                ],
            }
        ],
    },
}


def _detect_domain(idea: str) -> str:
    lower = idea.lower()
    if any(
        kw in lower
        for kw in (
            "code",
            "api",
            "app",
            "website",
            "python",
            "javascript",
            "typescript",
            "react",
            "sql",
            "script",
            "bug",
            "backend",
            "frontend",
            "build",
            "agent",
            "bot",
        )
    ):
        return "code"
    if any(
        kw in lower
        for kw in (
            "write",
            "blog",
            "essay",
            "email",
            "post",
            "story",
            "article",
            "newsletter",
            "copy",
            "resume",
            "cover letter",
            "tweet",
            "linkedin",
        )
    ):
        return "writing"
    return "general"


def _compute_coverage_percent(coverage: dict[str, bool]) -> int:
    if not REQUIREMENT_DIMENSIONS:
        return 100
    filled = sum(1 for dim in REQUIREMENT_DIMENSIONS if coverage.get(dim))
    return round((filled / len(REQUIREMENT_DIMENSIONS)) * 100)


def _demo_analyze(state: AgentState) -> dict[str, Any]:
    """Deterministic requirement analyzer for Demo Mode."""
    idea = state["idea"].strip()
    requirements = dict(state.get("requirements") or {})
    coverage = {dim: bool(requirements.get(dim, "").strip()) for dim in REQUIREMENT_DIMENSIONS}

    # Capture goal from the initial idea.
    if not requirements.get("goal"):
        requirements["goal"] = idea
        coverage["goal"] = True

    # Light keyword extraction from the idea so users who write rich ideas skip redundant Qs.
    lower_idea = idea.lower()
    if not coverage["audience"] and any(w in lower_idea for w in ("for beginners", "for developers", "for kids", "for founders", "for executives")):
        match = re.search(r"for\s+([a-z\s]+?)(?:[.,;]|$)", lower_idea)
        if match:
            requirements["audience"] = match.group(1).strip().capitalize()
            coverage["audience"] = True
    if not coverage["output_format"] and any(w in lower_idea for w in ("json", "table", "checklist", "markdown", "step-by-step", "bullet")):
        for fmt in ("json", "table", "checklist", "markdown", "step-by-step", "bullet"):
            if fmt in lower_idea:
                requirements["output_format"] = f"Structured {fmt} format"
                coverage["output_format"] = True
                break
    if not coverage["tone"] and any(w in lower_idea for w in ("formal", "casual", "concise", "friendly", "technical", "professional")):
        for tone in ("formal", "casual", "concise", "friendly", "technical", "professional"):
            if tone in lower_idea:
                requirements["tone"] = tone.capitalize()
                coverage["tone"] = True
                break

    missing = [dim for dim in REQUIREMENT_DIMENSIONS if not coverage.get(dim)]
    should_generate = (
        state.get("force_generate", False)
        or not missing
        or state["round"] >= state["max_rounds"]
    )

    if should_generate:
        return {
            "requirements": requirements,
            "coverage": coverage,
            "questions": [],
            "ready": True,
        }

    domain = _detect_domain(idea)
    templates = _DOMAIN_TEMPLATES[domain]
    # Ask up to 2 focused questions per round so the loop feels lightweight and iterative.
    batch_dims = missing[:2]
    questions: list[dict[str, Any]] = []
    for idx, dim in enumerate(batch_dims, start=1):
        spec = templates[dim][0]
        questions.append(
            {
                "id": f"r{state['round']}_{dim}_{idx}",
                "dimension": dim,
                "question": spec["question"],
                "placeholder": spec["placeholder"],
                "options": spec["options"],
            }
        )

    return {
        "requirements": requirements,
        "coverage": coverage,
        "questions": questions,
        "ready": False,
    }


def _demo_generate_prompt(state: AgentState) -> dict[str, Any]:
    """Assemble a clean, structured, reusable prompt from collected requirements."""
    req = state["requirements"]
    domain = _detect_domain(state["idea"])
    target_model = state.get("target_model") or "General (Any LLM)"

    role_map = {
        "code": "You are a senior software architect and engineer focused on clean, maintainable, production-ready solutions.",
        "writing": "You are an experienced editor and writer known for clear, compelling, audience-tailored communication.",
        "general": "You are an expert strategist and assistant skilled at turning ambiguous requests into actionable results.",
    }
    audience_text = req.get("audience") or "a general reader looking for clear, practical guidance"
    context_text = req.get("context") or "Use the user's message below as the primary input; ask briefly only if a critical detail is missing."
    format_text = req.get("output_format") or "Clear Markdown with a brief summary, structured sections, and concrete next steps."
    constraints_text = req.get("constraints") or "Stay accurate, state any assumptions explicitly, avoid fluff, and flag trade-offs or edge cases."
    tone_text = req.get("tone") or "Clear, direct, and practical."
    goal_text = req.get("goal") or state["idea"]

    role_section = f"{role_map[domain]} Tailor your response for: {audience_text}."
    task_section = goal_text
    context_section = f"{context_text}\n\nTarget model: {target_model}."
    format_section = format_text
    constraints_section = (
        f"- {constraints_text}\n"
        "- Clearly distinguish facts from assumptions.\n"
        "- Keep every section directly relevant to the goal."
    )
    tone_section = tone_text

    final_prompt = "\n\n".join(
        [
            f"# Role\n{role_section}",
            f"# Goal\n{task_section}",
            f"# Context & Inputs\n{context_section}",
            f"# Output Format\n{format_section}",
            f"# Constraints & Rules\n{constraints_section}",
            f"# Tone & Style\n{tone_section}",
            "# User Input\n{{paste your specific input or details here}}",
        ]
    )

    sections = {
        "role": role_section,
        "task": task_section,
        "context": context_section,
        "format": format_section,
        "constraints": constraints_section,
        "tone": tone_section,
    }
    filled_count = sum(1 for d in REQUIREMENT_DIMENSIONS if state["coverage"].get(d))
    rationale = (
        f"Built from {filled_count}/{len(REQUIREMENT_DIMENSIONS)} captured requirement dimensions "
        f"with clear role framing, structured output rules, and an explicit {{User Input}} placeholder "
        f"for easy reuse across {target_model}."
    )
    return {
        "final_prompt": final_prompt,
        "sections": sections,
        "rationale": rationale,
        "version": max(1, state.get("version", 0) + 1),
    }


def _demo_refine_prompt(state: AgentState, instruction: str) -> dict[str, Any]:
    """Deterministically apply a refinement instruction in Demo Mode."""
    existing = state.get("final_prompt") or ""
    updated = (
        f"{existing.rstrip()}\n\n"
        f"# Additional Refinement (v{state.get('version', 1) + 1})\n"
        f"- {instruction.strip()}"
    )
    sections = dict(state.get("sections") or {})
    existing_constraints = sections.get("constraints", "")
    sections["constraints"] = (
        f"{existing_constraints}\n- Refinement: {instruction.strip()}".strip()
    )
    return {
        "final_prompt": updated,
        "sections": sections,
        "rationale": f"Applied refinement: \"{instruction.strip()}\".",
        "version": state.get("version", 1) + 1,
    }


# ---------------------------------------------------------------------------
# Live LLM node helpers (Gemini / Ollama) with safe fallback to Demo Mode
# ---------------------------------------------------------------------------

def _llm_analyze(state: AgentState) -> dict[str, Any]:
    provider_info = resolve_provider(state["provider"])
    chat_model = get_chat_model(provider_info)
    if chat_model is None:
        return _demo_analyze(state)

    system_prompt = (
        "You are PromptSmith's requirements analyst. Given a user's idea, already collected "
        "requirements, and conversation history, update requirements across these exact dimensions: "
        f"{', '.join(REQUIREMENT_DIMENSIONS)}.\n"
        "Respond ONLY with valid JSON matching:\n"
        '{"requirements": {"goal": "...", "audience": "...", "context": "...", '
        '"output_format": "...", "constraints": "...", "tone": "..."}, '
        '"ready": true_or_false, '
        '"questions": [{"id": "q1", "dimension": "audience", "question": "...", '
        '"placeholder": "...", "options": ["...", "...", "..."]}]}\n'
        "Ask at most 3 concise, high-leverage clarifying questions if important details are missing. "
        "Set ready=true once the core prompt can be crafted confidently."
    )
    payload = {
        "idea": state["idea"],
        "target_model": state["target_model"],
        "round": state["round"],
        "max_rounds": state["max_rounds"],
        "force_generate": state.get("force_generate", False),
        "current_requirements": state.get("requirements", {}),
        "history": state.get("history", []),
    }
    try:
        response = chat_model.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=json.dumps(payload))]
        )
        content = response.content if isinstance(response.content, str) else str(response.content)
        parsed = extract_json_object(content)
        if not parsed:
            return _demo_analyze(state)

        raw_req = parsed.get("requirements") if isinstance(parsed.get("requirements"), dict) else {}
        requirements = dict(state.get("requirements") or {})
        for dim in REQUIREMENT_DIMENSIONS:
            val = raw_req.get(dim)
            if isinstance(val, str) and val.strip():
                requirements[dim] = val.strip()
        if not requirements.get("goal"):
            requirements["goal"] = state["idea"]

        coverage = {dim: bool(requirements.get(dim, "").strip()) for dim in REQUIREMENT_DIMENSIONS}
        raw_questions = parsed.get("questions") if isinstance(parsed.get("questions"), list) else []
        questions: list[dict[str, Any]] = []
        for idx, q in enumerate(raw_questions[:3], start=1):
            if not isinstance(q, dict) or not q.get("question"):
                continue
            dim = str(q.get("dimension") or "context")
            if dim not in DIMENSION_LABELS:
                dim = "context"
            options = [str(o) for o in q.get("options", []) if o][:4]
            questions.append(
                {
                    "id": str(q.get("id") or f"r{state['round']}_{dim}_{idx}"),
                    "dimension": dim,
                    "question": str(q["question"]).strip(),
                    "placeholder": str(q.get("placeholder") or "Type your answer..."),
                    "options": options,
                }
            )

        ready = (
            bool(parsed.get("ready"))
            or state.get("force_generate", False)
            or not questions
            or state["round"] >= state["max_rounds"]
        )
        return {
            "requirements": requirements,
            "coverage": coverage,
            "questions": [] if ready else questions,
            "ready": ready,
        }
    except Exception:
        return _demo_analyze(state)


def _llm_generate_prompt(state: AgentState) -> dict[str, Any]:
    provider_info = resolve_provider(state["provider"])
    chat_model = get_chat_model(provider_info)
    if chat_model is None:
        return _demo_generate_prompt(state)

    system_prompt = (
        "You are PromptSmith, a master prompt engineer. Turn the locked requirements spec into "
        "a crisp, copy-paste-ready prompt optimized for the target model.\n"
        "Respond ONLY with valid JSON matching:\n"
        '{"final_prompt": "...", "sections": {"role": "...", "task": "...", "context": "...", '
        '"format": "...", "constraints": "...", "tone": "..."}, "rationale": "..."}'
    )
    payload = {
        "idea": state["idea"],
        "target_model": state["target_model"],
        "requirements": state["requirements"],
        "history": state.get("history", []),
    }
    try:
        response = chat_model.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=json.dumps(payload))]
        )
        content = response.content if isinstance(response.content, str) else str(response.content)
        parsed = extract_json_object(content)
        if not parsed or not parsed.get("final_prompt"):
            return _demo_generate_prompt(state)
        sections = parsed.get("sections") if isinstance(parsed.get("sections"), dict) else {}
        return {
            "final_prompt": str(parsed["final_prompt"]).strip(),
            "sections": {str(k): str(v) for k, v in sections.items()},
            "rationale": str(parsed.get("rationale") or "Generated from your gathered requirements."),
            "version": max(1, state.get("version", 0) + 1),
        }
    except Exception:
        return _demo_generate_prompt(state)


def _llm_refine_prompt(state: AgentState, instruction: str) -> dict[str, Any]:
    provider_info = resolve_provider(state["provider"])
    chat_model = get_chat_model(provider_info)
    if chat_model is None:
        return _demo_refine_prompt(state, instruction)

    system_prompt = (
        "You are PromptSmith. Revise the existing prompt according to the user's instruction while "
        "preserving its structure and strengths. Respond ONLY with valid JSON matching:\n"
        '{"final_prompt": "...", "sections": {"role": "...", "task": "...", "context": "...", '
        '"format": "...", "constraints": "...", "tone": "..."}, "rationale": "..."}'
    )
    payload = {
        "current_prompt": state.get("final_prompt"),
        "requirements": state.get("requirements"),
        "instruction": instruction,
    }
    try:
        response = chat_model.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=json.dumps(payload))]
        )
        content = response.content if isinstance(response.content, str) else str(response.content)
        parsed = extract_json_object(content)
        if not parsed or not parsed.get("final_prompt"):
            return _demo_refine_prompt(state, instruction)
        sections = parsed.get("sections") if isinstance(parsed.get("sections"), dict) else {}
        return {
            "final_prompt": str(parsed["final_prompt"]).strip(),
            "sections": {str(k): str(v) for k, v in sections.items()},
            "rationale": str(parsed.get("rationale") or f"Applied refinement: {instruction}"),
            "version": state.get("version", 1) + 1,
        }
    except Exception:
        return _demo_refine_prompt(state, instruction)


# ---------------------------------------------------------------------------
# LangGraph nodes & routing (matches backend/graph.jpeg)
# ---------------------------------------------------------------------------

def info_node(state: AgentState) -> dict[str, Any]:
    """Analyze the idea & history, track requirement coverage, and emit next questions."""
    result = _llm_analyze(state)
    updates: dict[str, Any] = {
        "requirements": result["requirements"],
        "coverage": result["coverage"],
        "questions": result["questions"],
        "ready": result["ready"],
    }
    if result["questions"]:
        q_text = "\n".join(f"- {q['question']}" for q in result["questions"])
        updates["messages"] = [AIMessage(content=f"Clarifying questions:\n{q_text}")]
    return updates


def route_after_info(state: AgentState) -> str:
    """Conditional edge: lock spec & generate prompt when ready, else pause for user answers."""
    if state.get("ready") or state.get("force_generate") or state["round"] >= state["max_rounds"]:
        return "add_tool_message"
    return END


def add_tool_message_node(state: AgentState) -> dict[str, Any]:
    """Lock the finalized structured requirement spec as a ToolMessage before generation."""
    spec_json = json.dumps(state.get("requirements", {}), ensure_ascii=False)
    tool_msg = ToolMessage(
        content=spec_json,
        name="lock_requirements_spec",
        tool_call_id=f"spec_{state['round']}_{uuid.uuid4().hex[:6]}",
    )
    return {"messages": [tool_msg]}


def prompt_node(state: AgentState) -> dict[str, Any]:
    """Generate the polished, structured final prompt from the locked spec."""
    result = _llm_generate_prompt(state)
    return {
        "final_prompt": result["final_prompt"],
        "sections": result["sections"],
        "rationale": result["rationale"],
        "version": result["version"],
        "ready": True,
        "questions": [],
        "messages": [AIMessage(content=result["final_prompt"])],
    }


def build_prompt_graph():
    """Compile the PromptSmith LangGraph workflow."""
    builder = StateGraph(AgentState)
    builder.add_node("info", info_node)
    builder.add_node("add_tool_message", add_tool_message_node)
    builder.add_node("prompt", prompt_node)

    builder.add_edge(START, "info")
    builder.add_conditional_edges(
        "info",
        route_after_info,
        {"add_tool_message": "add_tool_message", END: END},
    )
    builder.add_edge("add_tool_message", "prompt")
    builder.add_edge("prompt", END)
    return builder.compile()


PROMPT_GRAPH = build_prompt_graph()


# ---------------------------------------------------------------------------
# Lightweight SQLite session store
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionStore:
    """Thread-safe SQLite store for PromptSmith session state."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._lock = threading.Lock()
        self._memory = db_path == ":memory:"
        if self._memory:
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._db_path = None
        else:
            path = Path(db_path) if db_path else _DEFAULT_DB_PATH
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db_path = path
            self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    data TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def save(self, session_id: str, record: dict[str, Any]) -> None:
        now = _utc_now()
        record.setdefault("created_at", now)
        record["updated_at"] = now
        payload = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (session_id, data, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    data = excluded.data,
                    updated_at = excluded.updated_at
                """,
                (session_id, payload, record["created_at"], record["updated_at"]),
            )
            self._conn.commit()

    def get(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if not row:
            return None
        return json.loads(row[0])

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]


def _serialize_state(session_id: str, state: dict[str, Any], created_at: str, updated_at: str) -> SessionResponse:
    coverage = {dim: bool(state.get("coverage", {}).get(dim)) for dim in REQUIREMENT_DIMENSIONS}
    status = "complete" if state.get("final_prompt") else "needs_info"
    questions = [QuestionItem(**q) for q in state.get("questions", [])]
    history = [HistoryEntry(**h) for h in state.get("history", [])]
    return SessionResponse(
        session_id=session_id,
        status=status,
        idea=state["idea"],
        target_model=state.get("target_model", "General (Any LLM)"),
        round=state["round"],
        max_rounds=state["max_rounds"],
        provider=state["provider"],
        model=state["model"],
        coverage=coverage,
        coverage_percent=_compute_coverage_percent(coverage),
        questions=questions,
        requirements=state.get("requirements", {}),
        final_prompt=state.get("final_prompt"),
        sections=state.get("sections", {}),
        rationale=state.get("rationale"),
        version=state.get("version", 0),
        history=history,
        created_at=created_at,
        updated_at=updated_at,
    )


def _record_from_state(state: AgentState) -> dict[str, Any]:
    return {
        "idea": state["idea"],
        "target_model": state["target_model"],
        "provider": state["provider"],
        "model": state["model"],
        "round": state["round"],
        "max_rounds": state["max_rounds"],
        "requirements": state["requirements"],
        "coverage": state["coverage"],
        "questions": state["questions"],
        "ready": state["ready"],
        "final_prompt": state.get("final_prompt"),
        "sections": state.get("sections", {}),
        "rationale": state.get("rationale"),
        "version": state.get("version", 0),
        "history": state.get("history", []),
    }


class PromptSmithService:
    """High-level orchestration API used by FastAPI routes."""

    def __init__(self, store: SessionStore | None = None) -> None:
        self.store = store or SessionStore()

    def start_session(
        self,
        idea: str,
        target_model: str = "General (Any LLM)",
        provider: str = "auto",
    ) -> SessionResponse:
        provider_info = resolve_provider(provider)
        session_id = uuid.uuid4().hex[:12]
        cleaned_idea = idea.strip()
        initial_state: AgentState = {
            "messages": [HumanMessage(content=cleaned_idea)],
            "idea": cleaned_idea,
            "target_model": target_model.strip() or "General (Any LLM)",
            "provider": provider_info.provider,
            "model": provider_info.model,
            "round": 1,
            "max_rounds": MAX_ROUNDS,
            "force_generate": False,
            "requirements": {"goal": cleaned_idea},
            "coverage": {dim: dim == "goal" for dim in REQUIREMENT_DIMENSIONS},
            "questions": [],
            "ready": False,
            "final_prompt": None,
            "sections": {},
            "rationale": None,
            "version": 0,
            "history": [{"role": "user", "content": cleaned_idea, "round": 1}],
        }
        result = PROMPT_GRAPH.invoke(initial_state)
        record = _record_from_state(result)
        if result.get("questions"):
            q_summary = " | ".join(q["question"] for q in result["questions"])
            record["history"].append({"role": "assistant", "content": q_summary, "round": 1})
        elif result.get("final_prompt"):
            record["history"].append(
                {"role": "assistant", "content": "Generated final prompt.", "round": 1}
            )
        self.store.save(session_id, record)
        saved = self.store.get(session_id) or record
        return _serialize_state(session_id, saved, saved["created_at"], saved["updated_at"])

    def get_session(self, session_id: str) -> SessionResponse | None:
        record = self.store.get(session_id)
        if not record:
            return None
        return _serialize_state(session_id, record, record["created_at"], record["updated_at"])

    def list_sessions(self, limit: int = 20) -> list[SessionSummary]:
        with self.store._lock:
            rows = self.store._conn.execute(
                "SELECT session_id, data, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result: list[SessionSummary] = []
        for sid, data_str, updated_at in rows:
            data = json.loads(data_str)
            result.append(
                SessionSummary(
                    session_id=sid,
                    idea=data["idea"],
                    status="complete" if data.get("final_prompt") else "needs_info",
                    round=data["round"],
                    provider=data["provider"],
                    updated_at=updated_at,
                )
            )
        return result

    def answer_session(
        self,
        session_id: str,
        answers: list[AnswerItem],
        generate_now: bool = False,
    ) -> SessionResponse | None:
        record = self.store.get(session_id)
        if not record:
            return None

        requirements = dict(record.get("requirements") or {})
        coverage = dict(record.get("coverage") or {})
        history = list(record.get("history") or [])
        questions_by_id = {q["id"]: q for q in record.get("questions", [])}
        next_round = int(record["round"]) + (0 if generate_now and not answers else 1)

        answer_lines: list[str] = []
        for item in answers:
            cleaned = item.answer.strip()
            if not cleaned:
                continue
            q_meta = questions_by_id.get(item.question_id)
            if q_meta:
                dim = q_meta.get("dimension")
                if dim in DIMENSION_LABELS:
                    requirements[dim] = cleaned
                    coverage[dim] = True
            answer_lines.append(f"{item.question} -> {cleaned}")

        if answer_lines:
            history.append(
                {"role": "user", "content": "\n".join(answer_lines), "round": record["round"]}
            )
        elif generate_now:
            history.append(
                {"role": "user", "content": "Requested immediate prompt generation.", "round": record["round"]}
            )

        state: AgentState = {
            "messages": [HumanMessage(content="\n".join(answer_lines) or "Generate now.")],
            "idea": record["idea"],
            "target_model": record.get("target_model", "General (Any LLM)"),
            "provider": record["provider"],
            "model": record["model"],
            "round": next_round,
            "max_rounds": record["max_rounds"],
            "force_generate": generate_now,
            "requirements": requirements,
            "coverage": coverage,
            "questions": [],
            "ready": False,
            "final_prompt": record.get("final_prompt"),
            "sections": record.get("sections", {}),
            "rationale": record.get("rationale"),
            "version": record.get("version", 0),
            "history": history,
        }
        result = PROMPT_GRAPH.invoke(state)
        updated = _record_from_state(result)
        updated["created_at"] = record["created_at"]
        if result.get("questions"):
            q_summary = " | ".join(q["question"] for q in result["questions"])
            updated["history"].append(
                {"role": "assistant", "content": q_summary, "round": next_round}
            )
        elif result.get("final_prompt"):
            updated["history"].append(
                {"role": "assistant", "content": "Generated final prompt.", "round": next_round}
            )
        self.store.save(session_id, updated)
        saved = self.store.get(session_id) or updated
        return _serialize_state(session_id, saved, saved["created_at"], saved["updated_at"])

    def refine_session(self, session_id: str, instruction: str) -> SessionResponse | None:
        record = self.store.get(session_id)
        if not record or not record.get("final_prompt"):
            return None

        cleaned = instruction.strip()
        history = list(record.get("history") or [])
        history.append({"role": "user", "content": f"Refine: {cleaned}", "round": record["round"]})
        state: AgentState = {
            "messages": [],
            "idea": record["idea"],
            "target_model": record.get("target_model", "General (Any LLM)"),
            "provider": record["provider"],
            "model": record["model"],
            "round": record["round"],
            "max_rounds": record["max_rounds"],
            "force_generate": True,
            "requirements": record.get("requirements", {}),
            "coverage": record.get("coverage", {}),
            "questions": [],
            "ready": True,
            "final_prompt": record["final_prompt"],
            "sections": record.get("sections", {}),
            "rationale": record.get("rationale"),
            "version": record.get("version", 1),
            "history": history,
        }
        refined = _llm_refine_prompt(state, cleaned)
        record["final_prompt"] = refined["final_prompt"]
        record["sections"] = refined["sections"]
        record["rationale"] = refined["rationale"]
        record["version"] = refined["version"]
        history.append(
            {
                "role": "assistant",
                "content": f"Refined prompt to v{refined['version']}.",
                "round": record["round"],
            }
        )
        record["history"] = history
        self.store.save(session_id, record)
        saved = self.store.get(session_id) or record
        return _serialize_state(session_id, saved, saved["created_at"], saved["updated_at"])
