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
from prompt_engine import (
    build_domain_examples,
    compile_prompt_package,
    detect_model_family,
    lint_prompt,
    score_prompt,
)
from schemas import (
    AnswerItem,
    DIMENSION_LABELS,
    EvalTestCase,
    HistoryEntry,
    LintFinding,
    ModelConfigHint,
    PromptVersion,
    QualityBreakdown,
    QuestionItem,
    REQUIREMENT_DIMENSIONS,
    RubricCriterion,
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
    style: str
    framework: str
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
    system_prompt: str
    user_template: str
    sections: dict[str, str]
    rationale: str | None
    lint_findings: list[dict[str, Any]]
    model_config_hint: dict[str, Any] | None
    eval_cases: list[dict[str, Any]]
    eval_rubric: list[dict[str, Any]]
    version: int
    versions: list[dict[str, Any]]
    history: list[dict[str, Any]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


_TECH_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("fastapi", "FastAPI"),
    ("next.js", "Next.js"),
    ("nextjs", "Next.js"),
    ("react", "React"),
    ("python", "Python"),
    ("typescript", "TypeScript"),
    ("javascript", "JavaScript"),
    ("node.js", "Node.js"),
    ("postgres", "PostgreSQL"),
    ("sqlite", "SQLite"),
    ("langgraph", "LangGraph"),
    ("langchain", "LangChain"),
    ("docker", "Docker"),
    ("tailwind", "Tailwind CSS"),
    ("graphql", "GraphQL"),
    ("rest api", "REST API"),
    ("sql", "SQL"),
)


def _extract_topic(idea: str, *, max_len: int = 58) -> str:
    """Extract a clean short topic phrase from the user's idea for tailored questions."""
    cleaned = idea.strip().rstrip(".!?")
    cleaned = re.sub(
        r"^(?:i want (?:to |a |an )?|help me (?:to )?|please |can you |create (?:a |an )?(?:prompt (?:for|to|that) )?|build (?:a |an )?|write (?:a |an )?|design (?:a |an )?|generate (?:a |an )?|make (?:a |an )?)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    if len(cleaned) > max_len:
        truncated = cleaned[:max_len].rsplit(" ", 1)[0].rstrip(",;:")
        words = truncated.split()
        stopwords = {"a", "an", "the", "on", "in", "for", "with", "to", "of", "and", "or", "by", "at", "from"}
        while len(words) > 2 and words[-1].lower() in stopwords:
            words.pop()
        cleaned = " ".join(words).rstrip(",;:") + "…"
    return cleaned or idea.strip()[:max_len]


def _extract_tech_stack(text: str) -> list[str]:
    lower = text.lower()
    found: list[str] = []
    for needle, label in _TECH_KEYWORDS:
        if needle in lower and label not in found:
            found.append(label)
    return found


def _detect_domain(idea: str) -> str:
    lower = idea.lower()
    if any(k in lower for k in ("review", "audit", "pr ", "pull request", "critique", "debug", "refactor")):
        return "review"
    if any(k in lower for k in ("learn", "tutor", "study", "teach", "explain", "roadmap", "interview prep", "quiz")):
        return "learning"
    if any(k in lower for k in ("data", "sql", "analytics", "dashboard", "csv", "metrics", "kpi", "forecast", "report")):
        return "data"
    if any(
        k in lower
        for k in (
            "code", "api", "app", "website", "python", "javascript", "typescript", "react",
            "next.js", "nextjs", "script", "backend", "frontend", "build", "agent", "bot", "cli", "database",
        )
    ):
        return "code"
    if any(
        k in lower
        for k in (
            "write", "blog", "essay", "email", "post", "story", "article", "newsletter",
            "copy", "resume", "cover letter", "linkedin", "tweet", "pitch",
        )
    ):
        return "writing"
    if any(k in lower for k in ("product", "strategy", "launch", "pricing", "roadmap", "feature", "marketing", "startup")):
        return "product"
    return "general"


def _compute_coverage_percent(coverage: dict[str, bool]) -> int:
    if not REQUIREMENT_DIMENSIONS:
        return 100
    filled = sum(1 for dim in REQUIREMENT_DIMENSIONS if coverage.get(dim))
    return round((filled / len(REQUIREMENT_DIMENSIONS)) * 100)


def _build_tailored_questions(idea: str, domain: str, missing: list[str], round_num: int) -> list[dict[str, Any]]:
    topic = _extract_topic(idea)
    tech = _extract_tech_stack(idea)
    tech_hint = f" (using {', '.join(tech)})" if tech else ""

    bank: dict[str, dict[str, Any]] = {
        "audience": {
            "question": f'Who is the primary audience for "{topic}"?',
            "why": "Anchors assumed knowledge, vocabulary, and depth — the core of CO-STAR & Anthropic role framing.",
            "placeholder": "e.g., Senior engineers, college beginners, or non-technical founders",
            "options": {
                "code": [
                    "Beginner developers — explain reasoning clearly",
                    "Intermediate builders — practical code + brief notes",
                    "Senior engineers — concise, production-grade patterns",
                ],
                "review": [
                    "Solo developer wanting blunt, high-signal fixes",
                    "Engineering team enforcing shared PR standards",
                    "Junior developer — constructive, educational feedback",
                ],
                "writing": [
                    "Technical peers & industry builders",
                    "Busy executives / decision-makers",
                    "General readers (zero jargon, crisp flow)",
                ],
                "learning": [
                    "Complete beginner starting from zero",
                    "Self-taught learner with basics down",
                    "Interview candidate targeting deep mastery",
                ],
                "data": [
                    "Executives needing takeaways first",
                    "Analysts / engineers checking methodology",
                    "Product team prioritizing next actions",
                ],
                "product": [
                    "Founders deciding scope & trade-offs",
                    "Cross-functional engineering & design team",
                    "External stakeholders / investors",
                ],
            }.get(
                domain,
                [
                    "Personal use — act as an expert collaborator",
                    "Beginners who need clear guidance",
                    "Stakeholders / clients expecting polish",
                ],
            ),
        },
        "context": {
            "question": f'What inputs or source data will you pass into "{topic}"{tech_hint}?',
            "why": "Lets us isolate dynamic data inside safe delimiters (<source_input>) so instructions never drift.",
            "placeholder": "e.g., Existing code diff, raw bullet notes, CSV data, or constraints",
            "options": {
                "code": [
                    "Greenfield — designing & coding from scratch",
                    "Existing repo snippet pasted alongside the prompt",
                    "API / schema spec + error logs or requirements",
                ],
                "review": [
                    "Git diff or full pull request changes",
                    "Single file / function snippet to audit",
                    "Architecture doc or design proposal",
                ],
                "writing": [
                    "Rough bullet notes or voice-note transcript",
                    "Existing draft to tighten and rewrite",
                    "Brief topic only — generate structure & draft",
                ],
                "data": [
                    "Pasted CSV / table / raw metrics",
                    "Database schema + target business question",
                    "Weekly notes to synthesize into trends",
                ],
            }.get(
                domain,
                [
                    "Short prompt input only (no attachments)",
                    "Notes, draft, or data pasted in the message",
                    "Multi-turn conversation refining iteratively",
                ],
            ),
        },
        "output_format": {
            "question": f'What exact output contract do you want back for "{topic}"?',
            "why": "Explicit output contracts eliminate rambling and let you pipe results straight into tools or docs.",
            "placeholder": "e.g., Severity table, strict JSON schema, or Markdown sections",
            "options": {
                "code": [
                    "Architecture summary + file-by-file code + tests",
                    "Runnable code block first, then brief trade-offs",
                    "Step-by-step build plan + exact terminal commands",
                ],
                "review": [
                    "Severity-ranked table (Critical / Warning / Nit) + patched code",
                    "Short executive verdict + inline fix suggestions",
                    "Checklist grouped by Security, Bugs, Performance, Readability",
                ],
                "writing": [
                    "Structured article with H2 headings & strong hook",
                    "Crisp 200-word summary + 3 punchy variants",
                    "Bullet thread / email ready to send verbatim",
                ],
                "data": [
                    "TL;DR findings + Markdown table + recommended actions",
                    "Strict JSON payload ready for downstream parsing",
                    "SQL / analysis code + plain-English interpretation",
                ],
            }.get(
                domain,
                [
                    "Actionable step-by-step plan with milestones",
                    "Structured Markdown (Summary + Sections + Next Steps)",
                    "Strict JSON object with defined keys",
                ],
            ),
        },
        "constraints": {
            "question": f'What failure modes, guardrails, or limits matter most on "{topic}"?',
            "why": "Positive framing + explicit grounding boundaries drastically cut hallucinations and fluff.",
            "placeholder": "e.g., Mark unverified claims, cap at 300 words, minimal dependencies",
            "options": [
                "Ground strictly in input — mark unknowns as [UNVERIFIED]",
                "Zero filler — prioritize highest-impact points only",
                "Surface realistic edge cases, security risks, and trade-offs",
            ],
        },
        "tone": {
            "question": "What voice, pacing, and verbosity should the response hit?",
            "why": "Controls verbosity directly (key for GPT-5 / Claude) so outputs are usable with minimal edits.",
            "placeholder": "e.g., Direct & pragmatic, warm mentor, sharp executive memo",
            "options": [
                "Direct, pragmatic & high-signal (low verbosity)",
                "Thoughtful mentor — explain the why briefly",
                "Crisp, polished & executive-ready",
            ],
        },
    }

    batch = missing[:2]
    return [
        {
            "id": f"r{round_num}_{dim}_{idx}",
            "dimension": dim,
            "question": bank[dim]["question"],
            "why": bank[dim]["why"],
            "placeholder": bank[dim]["placeholder"],
            "options": bank[dim]["options"],
        }
        for idx, dim in enumerate(batch, start=1)
    ]


def _demo_analyze(state: AgentState) -> dict[str, Any]:
    idea = state["idea"].strip()
    lower_idea = idea.lower()
    requirements = dict(state.get("requirements") or {})
    coverage = {dim: bool(requirements.get(dim, "").strip()) for dim in REQUIREMENT_DIMENSIONS}

    if not requirements.get("goal"):
        requirements["goal"] = idea
        coverage["goal"] = True

    tech = _extract_tech_stack(idea)
    if tech and not coverage["context"]:
        requirements["context"] = f"Stack / domain context mentioned: {', '.join(tech)}"
        coverage["context"] = True

    if not coverage["audience"]:
        m = re.search(
            r"\bfor\s+(beginners?|developers?|engineers?|students?|founders?|executives?|kids?|teams?|managers?|product managers?|analysts?)\b",
            lower_idea,
        )
        if m:
            requirements["audience"] = m.group(1).strip().capitalize()
            coverage["audience"] = True

    if not coverage["output_format"]:
        for token, desc in (
            ("json", "Strict JSON schema output"),
            ("checklist", "Prioritized Markdown checklist"),
            ("table", "Structured Markdown table"),
            ("step-by-step", "Numbered step-by-step walkthrough"),
            ("thread", "Concise social thread format"),
            ("report", "Structured executive report with summary and action items"),
            ("bullet", "Scannable bullet points"),
            ("email", "Ready-to-send email (Subject + Body + CTA)"),
        ):
            if token in lower_idea:
                requirements["output_format"] = desc
                coverage["output_format"] = True
                break

    if not coverage["constraints"]:
        if any(w in lower_idea for w in ("no fluff", "concise", "brief", "short", "under ", "security", "edge case", "no hallucinat")):
            requirements["constraints"] = "Stay strictly focused, highlight edge cases and assumptions, and avoid filler."
            coverage["constraints"] = True

    if not coverage["tone"]:
        for tone in ("formal", "casual", "concise", "friendly", "technical", "professional", "witty", "direct", "executive"):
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
        return {"requirements": requirements, "coverage": coverage, "questions": [], "ready": True}

    return {
        "requirements": requirements,
        "coverage": coverage,
        "questions": _build_tailored_questions(idea, _detect_domain(idea), missing, state["round"]),
        "ready": False,
    }


def _demo_generate_prompt(state: AgentState) -> dict[str, Any]:
    style = state.get("style") or "structured"
    domain = _detect_domain(state["idea"])
    topic = _extract_topic(state["idea"])
    tech = _extract_tech_stack(f"{state['idea']} {state['requirements'].get('context', '')}")
    pkg = compile_prompt_package(
        idea=state["idea"],
        topic=topic,
        domain=domain,
        tech=tech,
        target_model=state.get("target_model") or "General (Any LLM)",
        style=style,
        requirements=state["requirements"],
        coverage=state["coverage"],
    )
    filled = sum(1 for d in REQUIREMENT_DIMENSIONS if state["coverage"].get(d))
    rationale = (
        f"Compiled with {pkg['framework']} for {state.get('target_model') or 'any LLM'} "
        f"using {filled}/{len(REQUIREMENT_DIMENSIONS)} captured requirement dimensions."
    )
    return {
        **pkg,
        "rationale": rationale,
        "version": max(1, state.get("version", 0) + 1),
    }


def _demo_refine_prompt(state: AgentState, instruction: str) -> dict[str, Any]:
    """Deep section-aware refinement + lint auto-fix."""
    lower = instruction.lower()
    domain = _detect_domain(state["idea"])
    topic = _extract_topic(state["idea"])
    tech = _extract_tech_stack(f"{state['idea']} {state['requirements'].get('context', '')}")
    sections = dict(state.get("sections") or {})
    style = state.get("style") or "structured"
    use_positive_framing = False
    changes: list[str] = []

    if any(w in lower for w in ("auto-fix", "autofix", "fix lint", "lint")):
        use_positive_framing = True
        if not sections.get("examples"):
            sections["examples"] = build_domain_examples(topic, domain, tech)
        changes.append("rewrote negative rules into positive framing and isolated domain few-shot examples")

    if any(w in lower for w in ("json", "schema", "api")):
        style = "json"
        sections["format"] = (
            "Emit raw valid JSON text only matching this schema:\n"
            "{\n"
            '  "summary": "Brief executive takeaway",\n'
            '  "items": [{"title": "...", "priority": "high|medium|low", "details": "..."}],\n'
            '  "assumptions": ["..."],\n'
            '  "next_steps": ["..."]\n'
            "}"
        )
        changes.append("switched Output Contract to strict JSON schema")

    if any(w in lower for w in ("example", "few-shot", "few shot", "multishot", "sample")):
        sections["examples"] = build_domain_examples(topic, domain, tech)
        changes.append("added isolated domain-authentic few-shot Examples")

    if any(w in lower for w in ("short", "concise", "tight", "40%", "brief", "smaller")):
        style = "concise"
        sections["constraints"] = (
            f"{sections.get('constraints', '').strip()}\n"
            "- Keep the entire response under 250 words; open directly with the deliverable."
        ).strip()
        changes.append("tightened to concise style with a hard 250-word target")

    if any(w in lower for w in ("step-by-step", "reasoning", "chain of thought", "cot", "think")):
        style = "cot"
        sections["instructions"] = (
            "1. Identify core objective, constraints, and hidden edge cases.\n"
            "2. Reason through candidate approaches and justify trade-offs.\n"
            "3. Produce the final deliverable matching Output Format.\n"
            "4. Verify every claim against Constraints & Guardrails before answering."
        )
        changes.append("added explicit reasoning protocol")

    if any(w in lower for w in ("strict", "guardrail", "edge case", "hallucinat", "verify", "checklist")):
        use_positive_framing = True
        sections["constraints"] = (
            f"{sections.get('constraints', '').strip()}\n"
            "- Mark any unsupported claim as [UNVERIFIED].\n"
            "- Explicitly address at least 2 realistic edge cases or failure modes.\n"
            "- End with a brief Verification Checklist confirming every requirement is met."
        ).strip()
        changes.append("strengthened grounding, edge cases, and verification checklist")

    if any(w in lower for w in ("positive framing", "positive")):
        use_positive_framing = True
        changes.append("converted negative-only rules to positive framing")

    if any(w in lower for w in ("bullet", "table", "markdown")):
        if "table" in lower:
            sections["format"] = "Present findings in a Markdown table (Item | Impact | Action), followed by a 2-bullet summary."
            changes.append("updated Output Format to Markdown table")
        else:
            sections["format"] = "Use scannable bullet points grouped under short headings, bolding the key takeaway on each line."
            changes.append("updated Output Format to scannable bullets")

    for tone_kw, tone_label in (
        ("formal", "Formal, authoritative, and polished."),
        ("executive", "Executive-ready: lead with the verdict, stay concise and decision-oriented."),
        ("casual", "Conversational, clear, and approachable."),
        ("friendly", "Warm, supportive, and easy to follow."),
        ("technical", "Precise, engineering-first, zero preamble."),
    ):
        if tone_kw in lower:
            sections["tone"] = tone_label
            changes.append(f"updated Tone ({tone_kw})")
            break

    if not changes:
        sections["constraints"] = f"{sections.get('constraints', '').strip()}\n- {instruction.strip()}".strip()
        changes.append(f'incorporated "{instruction.strip()}" into Constraints & Guardrails')

    pkg = compile_prompt_package(
        idea=state["idea"],
        topic=topic,
        domain=domain,
        tech=tech,
        target_model=state.get("target_model") or "General (Any LLM)",
        style=style,
        requirements=state.get("requirements", {}),
        coverage=state.get("coverage", {}),
        sections_override=sections,
        use_positive_framing=use_positive_framing,
    )
    return {
        **pkg,
        "style": style,
        "rationale": f"Refined v{state.get('version', 1) + 1}: {', '.join(changes)}.",
        "version": state.get("version", 1) + 1,
    }


# ---------------------------------------------------------------------------
# Live LLM meta-prompt helpers (Gemini / Ollama) infused with official guides
# ---------------------------------------------------------------------------

def _llm_analyze(state: AgentState) -> dict[str, Any]:
    provider_info = resolve_provider(state["provider"])
    chat_model = get_chat_model(provider_info)
    if chat_model is None:
        return _demo_analyze(state)

    system_prompt = (
        "You are PromptSmith's requirements analyst. Evaluate the user's idea and history across: "
        f"{', '.join(REQUIREMENT_DIMENSIONS)}.\n"
        "Respond ONLY with valid JSON:\n"
        '{"requirements": {"goal": "...", "audience": "...", "context": "...", '
        '"output_format": "...", "constraints": "...", "tone": "..."}, '
        '"ready": true_or_false, '
        '"questions": [{"id": "q1", "dimension": "audience", "question": "...", '
        '"why": "brief prompt-engineering reason this matters", "placeholder": "...", "options": ["...", "...", "..."]}]}\n'
        "Ask at most 3 sharply tailored questions targeting ambiguity, input boundaries, or output contracts."
    )
    payload = {
        "idea": state["idea"],
        "target_model": state["target_model"],
        "style": state.get("style", "structured"),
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
            questions.append(
                {
                    "id": str(q.get("id") or f"r{state['round']}_{dim}_{idx}"),
                    "dimension": dim,
                    "question": str(q["question"]).strip(),
                    "why": str(q.get("why") or ""),
                    "placeholder": str(q.get("placeholder") or "Type your answer..."),
                    "options": [str(o) for o in q.get("options", []) if o][:4],
                }
            )
        ready = (
            bool(parsed.get("ready"))
            or state.get("force_generate", False)
            or not questions
            or state["round"] >= state["max_rounds"]
        )
        return {"requirements": requirements, "coverage": coverage, "questions": [] if ready else questions, "ready": ready}
    except Exception:
        return _demo_analyze(state)


def _llm_generate_prompt(state: AgentState) -> dict[str, Any]:
    provider_info = resolve_provider(state["provider"])
    chat_model = get_chat_model(provider_info)
    if chat_model is None:
        return _demo_generate_prompt(state)

    model_family = detect_model_family(state.get("target_model", ""))
    family_guide = {
        "claude": "Use semantic XML tags (<role>, <context>, <source_input>, <instructions>, <constraints>, <examples>, <output_format>) and positive framing.",
        "gemini": "Place <context> and <source_input> FIRST and final <instructions>/<task> LAST. Use clear delimiters and explicit grounding rules.",
        "openai": 'Use ### headings and triple-quoted input blocks. Specify verbosity control explicitly and avoid bloated legacy chain-of-thought boilerplate.',
        "ollama": "Keep instructions compact, low-ambiguity, and anchored with 1 concrete example.",
    }.get(model_family, "Use clean structured sections, explicit input delimiters, positive framing, and concrete output contracts.")

    system_prompt = (
        "You are PromptSmith, a principal prompt engineer applying official Anthropic, Google Gemini, "
        f"and OpenAI GPT-5 guidelines.\nTarget model formatting rule: {family_guide}\n"
        "Respond ONLY with valid JSON:\n"
        '{"final_prompt": "...", "system_prompt": "...", "user_template": "...", '
        '"sections": {"role": "...", "task": "...", "context": "...", "instructions": "...", '
        '"format": "...", "constraints": "...", "tone": "...", "examples": "..."}, "rationale": "..."}'
    )
    payload = {
        "idea": state["idea"],
        "target_model": state["target_model"],
        "style": state.get("style", "structured"),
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

        domain = _detect_domain(state["idea"])
        topic = _extract_topic(state["idea"])
        tech = _extract_tech_stack(f"{state['idea']} {state['requirements'].get('context', '')}")
        base_pkg = compile_prompt_package(
            idea=state["idea"],
            topic=topic,
            domain=domain,
            tech=tech,
            target_model=state.get("target_model") or "General (Any LLM)",
            style=state.get("style", "structured"),
            requirements=state["requirements"],
            coverage=state["coverage"],
        )
        final_prompt = str(parsed["final_prompt"]).strip()
        sections = {
            str(k): str(v)
            for k, v in (parsed.get("sections") if isinstance(parsed.get("sections"), dict) else {}).items()
        } or base_pkg["sections"]
        style = state.get("style", "structured")
        return {
            **base_pkg,
            "final_prompt": final_prompt,
            "system_prompt": str(parsed.get("system_prompt") or final_prompt).strip(),
            "user_template": str(parsed.get("user_template") or base_pkg["user_template"]).strip(),
            "sections": sections,
            "lint_findings": lint_prompt(final_prompt, model_family, style),
            "quality": score_prompt(final_prompt, sections, state["coverage"], model_family=model_family, style=style),
            "rationale": str(parsed.get("rationale") or f"Generated via {provider_info.provider} ({provider_info.model})."),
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
        "You are PromptSmith, a principal prompt engineer. Revise the existing prompt cleanly "
        "according to the instruction, fixing contradictions and preferring positive framing with "
        "explicit input delimiters. Respond ONLY with valid JSON:\n"
        '{"final_prompt": "...", "system_prompt": "...", "user_template": "...", '
        '"sections": {"role": "...", "task": "...", "context": "...", "instructions": "...", '
        '"format": "...", "constraints": "...", "tone": "...", "examples": "..."}, "rationale": "..."}'
    )
    payload = {
        "current_prompt": state.get("final_prompt"),
        "requirements": state.get("requirements"),
        "instruction": instruction,
        "target_model": state.get("target_model"),
        "style": state.get("style", "structured"),
    }
    try:
        response = chat_model.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=json.dumps(payload))]
        )
        content = response.content if isinstance(response.content, str) else str(response.content)
        parsed = extract_json_object(content)
        if not parsed or not parsed.get("final_prompt"):
            return _demo_refine_prompt(state, instruction)
        model_family = detect_model_family(state.get("target_model", ""))
        style = state.get("style", "structured")
        domain = _detect_domain(state["idea"])
        topic = _extract_topic(state["idea"])
        tech = _extract_tech_stack(f"{state['idea']} {state['requirements'].get('context', '')}")
        base_pkg = compile_prompt_package(
            idea=state["idea"],
            topic=topic,
            domain=domain,
            tech=tech,
            target_model=state.get("target_model") or "General (Any LLM)",
            style=style,
            requirements=state.get("requirements", {}),
            coverage=state.get("coverage", {}),
        )
        final_prompt = str(parsed["final_prompt"]).strip()
        sections = {
            str(k): str(v)
            for k, v in (parsed.get("sections") if isinstance(parsed.get("sections"), dict) else {}).items()
        } or base_pkg["sections"]
        return {
            **base_pkg,
            "final_prompt": final_prompt,
            "system_prompt": str(parsed.get("system_prompt") or final_prompt).strip(),
            "user_template": str(parsed.get("user_template") or base_pkg["user_template"]).strip(),
            "sections": sections,
            "lint_findings": lint_prompt(final_prompt, model_family, style),
            "quality": score_prompt(final_prompt, sections, state.get("coverage", {}), model_family=model_family, style=style),
            "rationale": str(parsed.get("rationale") or f"Applied refinement: {instruction}"),
            "version": state.get("version", 1) + 1,
        }
    except Exception:
        return _demo_refine_prompt(state, instruction)


# ---------------------------------------------------------------------------
# LangGraph nodes & routing (matches backend/graph.jpeg)
# ---------------------------------------------------------------------------

def info_node(state: AgentState) -> dict[str, Any]:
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
    if state.get("ready") or state.get("force_generate") or state["round"] >= state["max_rounds"]:
        return "add_tool_message"
    return END


def add_tool_message_node(state: AgentState) -> dict[str, Any]:
    spec_json = json.dumps(state.get("requirements", {}), ensure_ascii=False)
    tool_msg = ToolMessage(
        content=spec_json,
        name="lock_requirements_spec",
        tool_call_id=f"spec_{state['round']}_{uuid.uuid4().hex[:6]}",
    )
    return {"messages": [tool_msg]}


def prompt_node(state: AgentState) -> dict[str, Any]:
    result = _llm_generate_prompt(state)
    quality: QualityBreakdown = result["quality"]
    snapshot = PromptVersion(
        version=result["version"],
        final_prompt=result["final_prompt"],
        system_prompt=result["system_prompt"],
        user_template=result["user_template"],
        sections=result["sections"],
        rationale=result["rationale"],
        instruction="Initial generation",
        quality_score=quality.score,
        created_at=_utc_now(),
    ).model_dump()
    versions = list(state.get("versions") or [])
    versions.append(snapshot)
    return {
        "final_prompt": result["final_prompt"],
        "system_prompt": result["system_prompt"],
        "user_template": result["user_template"],
        "sections": result["sections"],
        "framework": result.get("framework", "Structured Contract"),
        "rationale": result["rationale"],
        "lint_findings": [f.model_dump() for f in result.get("lint_findings", [])],
        "model_config_hint": result["model_config"].model_dump() if result.get("model_config") else None,
        "eval_cases": [c.model_dump() for c in result.get("eval_cases", [])],
        "eval_rubric": [r.model_dump() for r in result.get("eval_rubric", [])],
        "version": result["version"],
        "versions": versions,
        "ready": True,
        "questions": [],
        "messages": [AIMessage(content=result["final_prompt"])],
    }


def build_prompt_graph():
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


class SessionStore:
    """Thread-safe SQLite store for PromptSmith session state."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._lock = threading.Lock()
        self._memory = db_path == ":memory:"
        if self._memory:
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            path = Path(db_path) if db_path else _DEFAULT_DB_PATH
            path.parent.mkdir(parents=True, exist_ok=True)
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
        return json.loads(row[0]) if row else None

    def delete(self, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            self._conn.commit()
            return cur.rowcount > 0


def _serialize_state(session_id: str, state: dict[str, Any], created_at: str, updated_at: str) -> SessionResponse:
    coverage = {dim: bool(state.get("coverage", {}).get(dim)) for dim in REQUIREMENT_DIMENSIONS}
    final_prompt = state.get("final_prompt")
    sections = state.get("sections", {})
    target_model = state.get("target_model", "General (Any LLM)")
    model_family = detect_model_family(target_model)
    style = state.get("style", "structured")
    status = "complete" if final_prompt else "needs_info"
    quality = (
        score_prompt(final_prompt, sections, coverage, model_family=model_family, style=style)
        if final_prompt
        else None
    )
    lint_raw = state.get("lint_findings")
    lint_findings = (
        [LintFinding(**f) for f in lint_raw]
        if isinstance(lint_raw, list) and lint_raw
        else (lint_prompt(final_prompt, model_family, style) if final_prompt else [])
    )
    cfg_raw = state.get("model_config_hint")
    model_config_hint = ModelConfigHint(**cfg_raw) if isinstance(cfg_raw, dict) else None
    eval_cases = [EvalTestCase(**c) for c in state.get("eval_cases", [])]
    eval_rubric = [RubricCriterion(**r) for r in state.get("eval_rubric", [])]
    return SessionResponse(
        session_id=session_id,
        status=status,
        idea=state["idea"],
        target_model=target_model,
        style=style,
        framework=state.get("framework", "Structured Contract"),
        round=state["round"],
        max_rounds=state["max_rounds"],
        provider=state["provider"],
        model=state["model"],
        coverage=coverage,
        coverage_percent=_compute_coverage_percent(coverage),
        questions=[QuestionItem(**q) for q in state.get("questions", [])],
        requirements=state.get("requirements", {}),
        final_prompt=final_prompt,
        system_prompt=state.get("system_prompt", ""),
        user_template=state.get("user_template", ""),
        sections=sections,
        rationale=state.get("rationale"),
        quality=quality,
        lint_findings=lint_findings,
        model_config_hint=model_config_hint,
        eval_cases=eval_cases,
        eval_rubric=eval_rubric,
        version=state.get("version", 0),
        versions=[PromptVersion(**v) for v in state.get("versions", [])],
        history=[HistoryEntry(**h) for h in state.get("history", [])],
        created_at=created_at,
        updated_at=updated_at,
    )


def _record_from_state(state: AgentState) -> dict[str, Any]:
    return {
        "idea": state["idea"],
        "target_model": state["target_model"],
        "style": state.get("style", "structured"),
        "framework": state.get("framework", "Structured Contract"),
        "provider": state["provider"],
        "model": state["model"],
        "round": state["round"],
        "max_rounds": state["max_rounds"],
        "requirements": state["requirements"],
        "coverage": state["coverage"],
        "questions": state["questions"],
        "ready": state["ready"],
        "final_prompt": state.get("final_prompt"),
        "system_prompt": state.get("system_prompt", ""),
        "user_template": state.get("user_template", ""),
        "sections": state.get("sections", {}),
        "rationale": state.get("rationale"),
        "lint_findings": state.get("lint_findings", []),
        "model_config_hint": state.get("model_config_hint"),
        "eval_cases": state.get("eval_cases", []),
        "eval_rubric": state.get("eval_rubric", []),
        "version": state.get("version", 0),
        "versions": state.get("versions", []),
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
        style: str = "structured",
    ) -> SessionResponse:
        provider_info = resolve_provider(provider)
        session_id = uuid.uuid4().hex[:12]
        cleaned_idea = idea.strip()
        initial_state: AgentState = {
            "messages": [HumanMessage(content=cleaned_idea)],
            "idea": cleaned_idea,
            "target_model": target_model.strip() or "General (Any LLM)",
            "style": style,
            "framework": "Structured Contract",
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
            "system_prompt": "",
            "user_template": "",
            "sections": {},
            "rationale": None,
            "lint_findings": [],
            "model_config_hint": None,
            "eval_cases": [],
            "eval_rubric": [],
            "version": 0,
            "versions": [],
            "history": [{"role": "user", "content": cleaned_idea, "round": 1}],
        }
        result = PROMPT_GRAPH.invoke(initial_state)
        record = _record_from_state(result)
        if result.get("questions"):
            q_summary = " | ".join(q["question"] for q in result["questions"])
            record["history"].append({"role": "assistant", "content": q_summary, "round": 1})
        elif result.get("final_prompt"):
            record["history"].append({"role": "assistant", "content": "Generated final prompt.", "round": 1})
        self.store.save(session_id, record)
        saved = self.store.get(session_id) or record
        return _serialize_state(session_id, saved, saved["created_at"], saved["updated_at"])

    def get_session(self, session_id: str) -> SessionResponse | None:
        record = self.store.get(session_id)
        return _serialize_state(session_id, record, record["created_at"], record["updated_at"]) if record else None

    def delete_session(self, session_id: str) -> bool:
        return self.store.delete(session_id)

    def list_sessions(self, limit: int = 25) -> list[SessionSummary]:
        with self.store._lock:
            rows = self.store._conn.execute(
                "SELECT session_id, data, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result: list[SessionSummary] = []
        for sid, data_str, updated_at in rows:
            data = json.loads(data_str)
            fp = data.get("final_prompt")
            cov = data.get("coverage", {})
            mf = detect_model_family(data.get("target_model", ""))
            score = (
                score_prompt(fp, data.get("sections", {}), cov, model_family=mf, style=data.get("style", "structured")).score
                if fp
                else 0
            )
            result.append(
                SessionSummary(
                    session_id=sid,
                    idea=data["idea"],
                    status="complete" if fp else "needs_info",
                    style=data.get("style", "structured"),
                    round=data["round"],
                    provider=data["provider"],
                    quality_score=score,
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
            if q_meta and q_meta.get("dimension") in DIMENSION_LABELS:
                dim = q_meta["dimension"]
                requirements[dim] = cleaned
                coverage[dim] = True
            answer_lines.append(f"{item.question} -> {cleaned}")

        if answer_lines:
            history.append({"role": "user", "content": "\n".join(answer_lines), "round": record["round"]})
        elif generate_now:
            history.append({"role": "user", "content": "Requested immediate prompt generation.", "round": record["round"]})

        state: AgentState = {
            "messages": [HumanMessage(content="\n".join(answer_lines) or "Generate now.")],
            "idea": record["idea"],
            "target_model": record.get("target_model", "General (Any LLM)"),
            "style": record.get("style", "structured"),
            "framework": record.get("framework", "Structured Contract"),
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
            "system_prompt": record.get("system_prompt", ""),
            "user_template": record.get("user_template", ""),
            "sections": record.get("sections", {}),
            "rationale": record.get("rationale"),
            "lint_findings": record.get("lint_findings", []),
            "model_config_hint": record.get("model_config_hint"),
            "eval_cases": record.get("eval_cases", []),
            "eval_rubric": record.get("eval_rubric", []),
            "version": record.get("version", 0),
            "versions": list(record.get("versions") or []),
            "history": history,
        }
        result = PROMPT_GRAPH.invoke(state)
        updated = _record_from_state(result)
        updated["created_at"] = record["created_at"]
        if result.get("questions"):
            updated["history"].append(
                {"role": "assistant", "content": " | ".join(q["question"] for q in result["questions"]), "round": next_round}
            )
        elif result.get("final_prompt"):
            updated["history"].append({"role": "assistant", "content": "Generated final prompt.", "round": next_round})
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
            "style": record.get("style", "structured"),
            "framework": record.get("framework", "Structured Contract"),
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
            "system_prompt": record.get("system_prompt", ""),
            "user_template": record.get("user_template", ""),
            "sections": record.get("sections", {}),
            "rationale": record.get("rationale"),
            "lint_findings": record.get("lint_findings", []),
            "model_config_hint": record.get("model_config_hint"),
            "eval_cases": record.get("eval_cases", []),
            "eval_rubric": record.get("eval_rubric", []),
            "version": record.get("version", 1),
            "versions": list(record.get("versions") or []),
            "history": history,
        }
        refined = _llm_refine_prompt(state, cleaned)
        quality: QualityBreakdown = refined["quality"]
        record["final_prompt"] = refined["final_prompt"]
        record["system_prompt"] = refined.get("system_prompt", record.get("system_prompt", ""))
        record["user_template"] = refined.get("user_template", record.get("user_template", ""))
        record["sections"] = refined["sections"]
        record["framework"] = refined.get("framework", record.get("framework", "Structured Contract"))
        record["rationale"] = refined["rationale"]
        record["style"] = refined.get("style", record.get("style", "structured"))
        record["lint_findings"] = [f.model_dump() for f in refined.get("lint_findings", [])]
        record["model_config_hint"] = (
            refined["model_config"].model_dump() if refined.get("model_config") else record.get("model_config_hint")
        )
        record["eval_cases"] = [c.model_dump() for c in refined.get("eval_cases", [])]
        record["eval_rubric"] = [r.model_dump() for r in refined.get("eval_rubric", [])]
        record["version"] = refined["version"]

        versions = list(record.get("versions") or [])
        versions.append(
            PromptVersion(
                version=refined["version"],
                final_prompt=refined["final_prompt"],
                system_prompt=record["system_prompt"],
                user_template=record["user_template"],
                sections=refined["sections"],
                rationale=refined["rationale"],
                instruction=cleaned,
                quality_score=quality.score,
                created_at=_utc_now(),
            ).model_dump()
        )
        record["versions"] = versions
        history.append(
            {
                "role": "assistant",
                "content": f"Refined prompt to v{refined['version']} ({quality.score}/100).",
                "round": record["round"],
            }
        )
        record["history"] = history
        self.store.save(session_id, record)
        saved = self.store.get(session_id) or record
        return _serialize_state(session_id, saved, saved["created_at"], saved["updated_at"])

    def update_prompt_text(self, session_id: str, final_prompt: str) -> SessionResponse | None:
        record = self.store.get(session_id)
        if not record or not record.get("final_prompt"):
            return None
        cleaned = final_prompt.strip()
        next_version = int(record.get("version", 1)) + 1
        cov = record.get("coverage", {})
        mf = detect_model_family(record.get("target_model", ""))
        style = record.get("style", "structured")
        quality = score_prompt(cleaned, record.get("sections", {}), cov, model_family=mf, style=style)
        record["final_prompt"] = cleaned
        record["lint_findings"] = [f.model_dump() for f in lint_prompt(cleaned, mf, style)]
        record["version"] = next_version
        record["rationale"] = f"Manual edit saved as v{next_version}."
        versions = list(record.get("versions") or [])
        versions.append(
            PromptVersion(
                version=next_version,
                final_prompt=cleaned,
                system_prompt=record.get("system_prompt", ""),
                user_template=record.get("user_template", ""),
                sections=record.get("sections", {}),
                rationale=record["rationale"],
                instruction="Manual edit",
                quality_score=quality.score,
                created_at=_utc_now(),
            ).model_dump()
        )
        record["versions"] = versions
        self.store.save(session_id, record)
        saved = self.store.get(session_id) or record
        return _serialize_state(session_id, saved, saved["created_at"], saved["updated_at"])
