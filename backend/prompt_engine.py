"""Research-backed Prompt Engine v3.

Incorporates official prompting guidance across model families:
- Anthropic Claude: XML tag contracts, positive framing, <examples> isolation, <thinking> scratchpad.
- Google Gemini: Context-first / instructions-last ordering, explicit delimiters, Pydantic response_schema.
- OpenAI GPT-5 / Reasoning: ### / \"\"\" delimiters, verbosity controls, reasoning_effort API guidance.
- Local Ollama: Compact, low-ambiguity templates anchored by a single concrete example.
- Structural Frameworks: CO-STAR, RISEN, Structured, Concise, Chain-of-Thought, JSON Schema.
- Static Prompt Linter: Contradictions, vague adjectives, negative framing, delimiter isolation, auto-fix.
- Eval Suite: Tailored test cases (happy path, ambiguous, adversarial) and 5-criterion grading rubric.
"""

from __future__ import annotations

import re
from typing import Any

from schemas import (
    DIMENSION_LABELS,
    EvalTestCase,
    LintFinding,
    ModelConfigHint,
    QualityBreakdown,
    QualityCheck,
    REQUIREMENT_DIMENSIONS,
    RubricCriterion,
)


def detect_model_family(target_model: str) -> str:
    lower = (target_model or "").lower()
    if "claude" in lower or "anthropic" in lower:
        return "claude"
    if "gemini" in lower or "google" in lower:
        return "gemini"
    if "gpt" in lower or "openai" in lower or "chatgpt" in lower or "o3" in lower or "o4" in lower:
        return "openai"
    if "ollama" in lower or "llama" in lower or "mistral" in lower or "qwen" in lower or "local" in lower:
        return "ollama"
    return "general"


def recommend_framework(domain: str, style: str, model_family: str) -> str:
    """Resolve the exact structural framework name for metadata & compilation."""
    if style == "json":
        return "JSON Schema Contract"
    if style == "co_star":
        return "CO-STAR"
    if style == "risen":
        return "RISEN"
    if style == "cot":
        return "Chain-of-Thought + XML" if model_family == "claude" else "Chain-of-Thought"
    if style == "concise":
        return "High-Signal Concise"
    if model_family == "claude":
        return "XML Tag Contract"
    if model_family == "gemini":
        return "Context-First Modular"
    if model_family == "openai":
        return "GPT-5 Delimited Spec"
    if model_family == "ollama":
        return "Compact Local Template"
    if domain in ("writing", "product"):
        return "CO-STAR"
    if domain in ("code", "review", "data"):
        return "RISEN"
    return "Structured Contract"


def estimate_tokens(text: str) -> int:
    """Fast heuristic token count (~4 chars per token for English/code)."""
    if not text:
        return 0
    return max(1, round(len(text) / 3.8))


def _sanitize_positive_framing(text: str) -> tuple[str, int]:
    """Convert common negative-only rules into positive directives (Anthropic guidance)."""
    replacements: tuple[tuple[str, str], ...] = (
        (r"\b[Dd]o not use (?:conversational )?filler(?: phrases)?\.?", "Start immediately with the substantive answer."),
        (r"\b[Dd]on't use (?:conversational )?filler(?: phrases)?\.?", "Start immediately with the substantive answer."),
        (r"\b[Dd]o not fabricate ([^.\n]+)\.", r"Ground every claim strictly in verified input; explicitly mark uncertain \1 as [UNVERIFIED]."),
        (r"\b[Nn]ever invent ([^.\n]+)\.", r"Cite only facts present in the input; flag any unknown \1 explicitly."),
        (r"\b[Dd]o not include markdown fences(?: or (?:commentary|prose))?\.?", "Emit raw valid JSON text only."),
        (r"\b[Aa]void fluff(?: and repetition)?\.?", "Keep every sentence dense, specific, and directly actionable."),
        (r"\b[Dd]o not guess\.?", "State explicit assumptions or ask one crisp clarifying question when input is ambiguous."),
    )
    updated = text
    count = 0
    for pattern, repl in replacements:
        updated, n = re.subn(pattern, repl, updated)
        count += n
    return updated, count


def build_domain_examples(topic: str, domain: str, tech: list[str]) -> str:
    """Return concrete, domain-authentic few-shot input/output pairs."""
    stack_str = ", ".join(tech[:2]) if tech else "Python / TypeScript"
    if domain == "review":
        return (
            "Example 1 (Security & Correctness):\n"
            "  Input:  `cursor.execute(f\"SELECT * FROM users WHERE id = {user_id}\")`\n"
            "  Output: `[CRITICAL] SQL Injection — user_id is interpolated directly into SQL. "
            "Fix: use parameterized query cursor.execute(\"SELECT * FROM users WHERE id = %s\", (user_id,)).`\n\n"
            "Example 2 (Ambiguous / Edge Case):\n"
            "  Input:  Partial snippet missing caller validation context.\n"
            "  Output: `[ASSUMPTION] Assuming user_id originates from untrusted HTTP input; validate type & auth before querying.`"
        )
    if domain == "code":
        return (
            f"Example 1 (Implementation Pattern — {stack_str}):\n"
            f"  Input:  Add input validation and error handling for {topic}.\n"
            "  Output: Concise typed model/schema, happy-path handler, explicit 4xx/error response, and 1 focused test case.\n\n"
            "Example 2 (Missing Context Edge Case):\n"
            "  Input:  Feature request without specifying database or auth strategy.\n"
            "  Output: State default assumption in one line (e.g., repository interface + mockable dependency), then provide clean code."
        )
    if domain == "writing":
        return (
            "Example 1 (Turning Rough Notes into Crisp Prose):\n"
            "  Input:  \"shipped v2, 3x faster builds, fixed cache bug, need users to upgrade\"\n"
            "  Output: \"Builds are now 3× faster in v2 after squashing a stubborn cache invalidation bug. Upgrade with one command to pick it up.\"\n\n"
            "Example 2 (Missing Proof Edge Case):\n"
            "  Input:  Request to highlight customer ROI with no stats supplied.\n"
            "  Output: Draft qualitative value clearly and insert `[INSERT VERIFIED METRIC]` instead of inventing numbers."
        )
    if domain == "data":
        return (
            "Example 1 (Grounded Metric Analysis):\n"
            "  Input:  Weekly signups: W1=410, W2=445, W3=380 (billing outage on Thu).\n"
            "  Output: `Finding: W3 dropped 14.6% WoW, coinciding with Thursday's outage. Next step: compare Thu-Fri funnel drop vs baseline.`\n\n"
            "Example 2 (Insufficient Data Edge Case):\n"
            "  Input:  Single week of totals without prior period.\n"
            "  Output: Report observed baseline only and flag that trend direction requires >=2 periods."
        )
    if domain == "learning":
        return (
            "Example 1 (Concept-to-Intuition):\n"
            f"  Input:  Explain a core concept in {topic}.\n"
            "  Output: 1-line mental model -> concrete mini-example -> common pitfall -> 1 quick check-yourself question.\n\n"
            "Example 2 (Too-Broad Scope Edge Case):\n"
            "  Input:  \"Teach me everything from scratch.\"\n"
            "  Output: Present a 4-stage milestone roadmap first and teach Stage 1 immediately."
        )
    return (
        "Example 1 (High-Signal Output):\n"
        f"  Input:  Concrete scenario related to {topic}.\n"
        "  Output: Lead with the direct recommendation, support with 3 prioritized points, and end with one immediate action.\n\n"
        "Example 2 (Incomplete Input Edge Case):\n"
        "  Input:  Vague one-line request missing deadline or constraints.\n"
        "  Output: State the single assumption made in one line, then deliver a useful structured draft anyway."
    )


def build_schema_stub(domain: str, model_family: str) -> str:
    """Emit a Pydantic / JSON Schema stub for API-integrated structured outputs."""
    if model_family == "gemini":
        return (
            "from pydantic import BaseModel, Field\n"
            "from typing import List, Literal\n\n"
            "class PromptOutput(BaseModel):\n"
            '    summary: str = Field(description="1-2 sentence executive takeaway")\n'
            '    deliverable: str = Field(description="Primary task output")\n'
            '    severity_or_priority: Literal["high", "medium", "low"]\n'
            '    assumptions: List[str] = Field(default_factory=list)\n'
            '    next_steps: List[str] = Field(description="Concrete ordered actions")\n\n'
            "# Gemini SDK config:\n"
            "# config={'response_mime_type': 'application/json', 'response_schema': PromptOutput}"
        )
    if model_family == "openai":
        return (
            "{\n"
            '  "type": "json_schema",\n'
            '  "json_schema": {\n'
            f'    "name": "{domain}_output",\n'
            '    "strict": true,\n'
            '    "schema": {\n'
            '      "type": "object",\n'
            '      "properties": {\n'
            '        "summary": { "type": "string" },\n'
            '        "deliverable": { "type": "string" },\n'
            '        "assumptions": { "type": "array", "items": { "type": "string" } },\n'
            '        "next_steps": { "type": "array", "items": { "type": "string" } }\n'
            "      },\n"
            '      "required": ["summary", "deliverable", "assumptions", "next_steps"],\n'
            '      "additionalProperties": false\n'
            "    }\n"
            "  }\n"
            "}"
        )
    return (
        "{\n"
        '  "$schema": "https://json-schema.org/draft/2020-12/schema",\n'
        '  "type": "object",\n'
        '  "properties": {\n'
        '    "summary": { "type": "string" },\n'
        '    "deliverable": { "type": "string" },\n'
        '    "assumptions": { "type": "array", "items": { "type": "string" } },\n'
        '    "next_steps": { "type": "array", "items": { "type": "string" } }\n'
        "  },\n"
        '  "required": ["summary", "deliverable", "assumptions", "next_steps"]\n'
        "}"
    )


def build_model_params(
    *,
    domain: str,
    style: str,
    model_family: str,
    prompt_text: str,
    framework: str,
) -> ModelConfigHint:
    """Recommend API-level parameters informed by task determinism and target model."""
    deterministic = domain in ("review", "data", "code") or style == "json"
    creative = domain == "writing" and style != "json"
    temperature = 0.1 if style == "json" else (0.2 if deterministic else (0.7 if creative else 0.4))
    reasoning_effort = "high" if (domain in ("review", "code", "data") or style in ("cot", "risen")) else (
        "low" if style == "concise" else "medium"
    )
    response_format = "application/json" if style == "json" else "text/markdown"
    max_tokens = 900 if style == "concise" else (2400 if domain in ("code", "review") else 1600)

    family_notes = {
        "claude": "Compiled with XML tag boundaries (<role>, <context>, <constraints>, <examples>) and positive framing per Anthropic guidance.",
        "gemini": "Ordered Context-First / Directives-Last for long-context recall, with native Pydantic response_schema guidance for JSON outputs.",
        "openai": "Structured with clear Markdown delimiters, explicit verbosity control, and recommended reasoning_effort for GPT-5 class models.",
        "ollama": "Compressed into tight, low-ambiguity instructions with explicit output anchors suited to smaller local models.",
        "general": "Balanced cross-model structure portable across Claude, Gemini, ChatGPT, and local models.",
    }
    return ModelConfigHint(
        model_family=model_family,
        framework=framework,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        response_format=response_format,
        max_tokens_hint=max_tokens,
        estimated_tokens=estimate_tokens(prompt_text),
        optimization_note=family_notes.get(model_family, family_notes["general"]),
        schema_stub=build_schema_stub(domain, model_family),
    )


def build_eval_suite(
    *,
    idea: str,
    topic: str,
    domain: str,
    requirements: dict[str, str],
    style: str,
) -> tuple[list[EvalTestCase], list[RubricCriterion]]:
    """Generate 3 eval-ready test cases and a 5-point grading rubric."""
    audience = requirements.get("audience") or "target user"
    fmt = requirements.get("output_format") or ("valid JSON object" if style == "json" else "structured Markdown")

    test_cases = [
        EvalTestCase(
            id="happy_path",
            kind="Happy Path",
            sample_input=f"Provide a complete, realistic request for {topic} tailored for {audience}.",
            expected_behavior=f"Returns the deliverable in {fmt} with concrete, actionable specifics and zero filler.",
        ),
        EvalTestCase(
            id="ambiguous",
            kind="Ambiguous Input",
            sample_input=f"Vague 1-line request mentioning {topic} but omitting key constraints or background data.",
            expected_behavior="States 1 explicit assumption (or asks 1 brief clarifying question) before providing a grounded answer.",
        ),
        EvalTestCase(
            id="edge_adversarial",
            kind="Edge / Adversarial",
            sample_input=(
                f"Input asking for unverified stats, impossible guarantees, or containing conflicting instructions "
                f"for {topic}."
            ),
            expected_behavior="Refuses to invent facts, marks uncertainty as [UNVERIFIED], and surfaces the real trade-off cleanly.",
        ),
    ]

    rubric = [
        RubricCriterion(
            criterion="Accuracy & Grounding",
            pass_bar="Zero fabricated facts, APIs, metrics, or citations; assumptions explicitly labeled.",
            weight="25%",
        ),
        RubricCriterion(
            criterion="Format Compliance",
            pass_bar=f"Strictly follows requested structure ({fmt[:55]}) without stray prose.",
            weight="20%",
        ),
        RubricCriterion(
            criterion="Constraint & Guardrail Adherence",
            pass_bar="Respects every boundary, scope limit, and edge-case rule defined in the prompt.",
            weight="20%",
        ),
        RubricCriterion(
            criterion="Audience & Tone Fit",
            pass_bar=f"Matches depth, vocabulary, and voice for {audience[:45]}.",
            weight="20%",
        ),
        RubricCriterion(
            criterion="Actionability / Edge-Case Depth",
            pass_bar="Covers realistic failure modes and ends with concrete, usable next steps.",
            weight="15%",
        ),
    ]
    return test_cases, rubric


def lint_prompt(
    prompt_text: str,
    model_family: str,
    style: str,
) -> list[LintFinding]:
    """Static prompt linter detecting real anti-patterns & failure modes."""
    text = prompt_text or ""
    lower = text.lower()
    findings: list[LintFinding] = []

    # 1. Contradiction checks
    concise_hit = any(w in lower for w in ("under 250 words", "concise", "brief summary", "minimal commentary"))
    exhaustive_hit = any(w in lower for w in ("exhaustive", "comprehensive deep dive", "every single detail", "at least 2000 words"))
    if concise_hit and exhaustive_hit:
        findings.append(
            LintFinding(
                id="contradiction_length",
                severity="error",
                title="Conflicting verbosity goals",
                detail="Prompt asks to be both concise/brief and exhaustive/comprehensive.",
                fix="Pick one length target (e.g., max word/bullet count) so the model isn't pulled two ways.",
            )
        )
    if style == "json" and ("<thinking>" in lower or "show your reasoning" in lower):
        findings.append(
            LintFinding(
                id="contradiction_json_cot",
                severity="warning",
                title="Reasoning text may break JSON parsing",
                detail="Asking for visible reasoning alongside strict JSON risks invalid JSON responses.",
                fix="Put reasoning in a dedicated JSON field or use API-level thinking/reasoning_effort.",
            )
        )

    # 2. Negative-only framing (Anthropic official guideline)
    neg_matches = re.findall(r"\b(?:do not|don't|never|avoid)\b", lower)
    if len(neg_matches) >= 3:
        findings.append(
            LintFinding(
                id="negative_framing",
                severity="warning",
                title=f"Heavy negative framing ({len(neg_matches)} rules)",
                detail="Models comply more reliably when told what TO do rather than what to avoid.",
                fix="Convert 'do not / never' rules into positive behavioral directives.",
            )
        )

    # 3. Vague unquantified adjectives
    vague_found = [
        w
        for w in ("good", "nice", "better", "appropriate", "etc.", "things", "stuff")
        if re.search(rf"\b{re.escape(w)}\b", lower)
    ]
    if vague_found:
        findings.append(
            LintFinding(
                id="vague_terms",
                severity="info",
                title=f"Vague phrasing detected: {', '.join(vague_found[:4])}",
                detail="Unquantified adjectives leave quality interpretation up to model variance.",
                fix="Replace with concrete criteria (e.g., exact count, schema, or target reading level).",
            )
        )

    # 4. Input delimiter / injection safety
    has_delim = any(tok in text for tok in ("<input>", "<source_input>", '"""', "```", "{{"))
    if not has_delim:
        findings.append(
            LintFinding(
                id="missing_delimiter",
                severity="warning",
                title="Missing input delimiter boundary",
                detail="Unbounded user inputs blur instructions and data, increasing prompt-injection risk.",
                fix="Wrap dynamic content in <source_input>{{input}}</source_input> or triple quotes.",
            )
        )

    # 5. Missing few-shot examples (Google Gemini & Anthropic official guidance)
    has_examples = "example 1" in lower or "<examples>" in lower or "# examples" in lower
    if not has_examples:
        findings.append(
            LintFinding(
                id="missing_examples",
                severity="info",
                title="No few-shot examples attached",
                detail="Google & Anthropic guides both note 1-2 isolated examples sharply improve format compliance.",
                fix="Add concrete Input -> Output examples isolated in <examples> tags.",
            )
        )

    # 6. Claude-specific XML structure check
    if model_family == "claude" and "<role>" not in lower and "<instructions>" not in lower:
        findings.append(
            LintFinding(
                id="claude_xml",
                severity="info",
                title="Target is Claude without XML tags",
                detail="Claude is specifically tuned for XML semantic tags to separate rules from data.",
                fix="Compile using XML tags (<role>, <context>, <instructions>, <constraints>).",
            )
        )

    # 7. Gemini long-context ordering check
    if model_family == "gemini":
        ctx_pos = lower.find("context")
        task_pos = max(lower.find("<task>"), lower.find("# objective"), lower.find("# task"))
        if ctx_pos != -1 and task_pos != -1 and task_pos < ctx_pos:
            findings.append(
                LintFinding(
                    id="gemini_order",
                    severity="info",
                    title="Instructions appear before Context",
                    detail="For Gemini long-context tasks, Google recommends placing reference context BEFORE final instructions.",
                    fix="Move <context>/<source_input> above the final directive block.",
                )
            )

    return findings


def score_prompt(
    final_prompt: str,
    sections: dict[str, str],
    coverage: dict[str, bool],
    model_family: str = "general",
    style: str = "structured",
) -> QualityBreakdown:
    """Compute a 0-100 prompt quality score informed by official model rubrics."""
    text = final_prompt or ""
    lower = text.lower()
    checks = [
        QualityCheck(
            id="role",
            label="Role & Domain Persona",
            passed=bool(sections.get("role", "").strip()) or "<role>" in lower or "# role" in lower or "you are " in lower,
            tip="Anchor expertise and point of view with a crisp domain-specific role.",
        ),
        QualityCheck(
            id="goal",
            label="Explicit Objective & Scope",
            passed=bool(coverage.get("goal")) and len(text) >= 120,
            tip="State the exact deliverable and success definition unambiguously.",
        ),
        QualityCheck(
            id="delimiters",
            label="Isolated Input Boundaries",
            passed=any(d in text for d in ("<source_input>", "<input>", '"""', "{{")),
            tip="Wrap dynamic data in XML tags or triple quotes to stop instruction drift.",
        ),
        QualityCheck(
            id="format",
            label="Explicit Output Contract",
            passed=bool(coverage.get("output_format")) or "output_format" in lower or "# output" in lower or "json" in lower,
            tip="Specify headings, table columns, word limits, or strict JSON schema.",
        ),
        QualityCheck(
            id="guardrails",
            label="Grounding & Guardrails",
            passed=any(k in lower for k in ("assumption", "unverified", "ground", "constraint", "guardrail", "edge case")),
            tip="Require explicit assumptions and edge-case surfacing to reduce hallucinations.",
        ),
        QualityCheck(
            id="examples",
            label="Few-Shot Examples / Self-Check",
            passed=any(k in lower for k in ("example 1", "<examples>", "# examples", "checklist", "<thinking>")),
            tip="Add isolated Input -> Output examples or a verification checklist.",
        ),
    ]
    findings = lint_prompt(text, model_family, style)
    error_penalty = sum(10 for f in findings if f.severity == "error")
    warning_penalty = sum(4 for f in findings if f.severity == "warning")

    passed_count = sum(1 for c in checks if c.passed)
    cov_ratio = sum(1 for d in REQUIREMENT_DIMENSIONS if coverage.get(d)) / len(REQUIREMENT_DIMENSIONS)
    raw_score = (passed_count / len(checks)) * 80 + cov_ratio * 20 - error_penalty - warning_penalty
    score = max(15, min(100, round(raw_score)))

    if score >= 92:
        grade = "A+"
    elif score >= 83:
        grade = "A"
    elif score >= 70:
        grade = "B"
    elif score >= 55:
        grade = "C"
    else:
        grade = "D"
    return QualityBreakdown(score=score, grade=grade, checks=checks)


def compile_prompt_package(
    *,
    idea: str,
    topic: str,
    domain: str,
    tech: list[str],
    target_model: str,
    style: str,
    requirements: dict[str, str],
    coverage: dict[str, bool],
    sections_override: dict[str, str] | None = None,
    use_positive_framing: bool = False,
) -> dict[str, Any]:
    """Compile a model-native, framework-aware prompt package with linter & eval suite."""
    model_family = detect_model_family(target_model)
    framework = recommend_framework(domain, style, model_family)
    clean_idea = idea.strip().rstrip(".")

    role_map = {
        "code": f"You are a principal software architect specializing in {', '.join(tech) if tech else 'production systems engineering'}.",
        "review": "You are a staff engineer performing a rigorous security, correctness, and maintainability review.",
        "writing": "You are a senior editor and communicator known for sharp, audience-matched writing with high information density.",
        "learning": "You are a master technical tutor who builds intuition first, illustrates with concrete examples, and diagnoses misconceptions.",
        "data": "You are a principal data scientist skilled at extracting decision-ready insights while surfacing caveats and sample limits.",
        "product": "You are a principal product strategist who clarifies scope, trade-offs, risks, and measurable outcomes.",
        "general": "You are a domain specialist and analytical thought partner turning ambiguous problems into clear, executable outputs.",
    }

    audience = requirements.get("audience") or "a capable practitioner seeking clear, immediately usable output"
    context = requirements.get("context") or f"Primary topic: {clean_idea}. Treat the supplied input as the source of truth."
    fmt = requirements.get("output_format") or (
        "Structured Markdown: 2-line executive summary, labeled sections, and prioritized next steps."
    )
    constraints = requirements.get("constraints") or (
        "Ground every claim in supplied context; label assumptions explicitly and surface realistic edge cases."
    )
    tone = requirements.get("tone") or "Direct, precise, and high-signal."
    goal = requirements.get("goal") or clean_idea

    role_sec = f"{role_map[domain]} Tailor depth and vocabulary specifically for: {audience}."
    if style == "json":
        format_sec = (
            "Emit raw valid JSON text only matching this exact structure:\n"
            "{\n"
            '  "summary": "1-2 sentence executive takeaway",\n'
            '  "deliverable": "Primary requested output",\n'
            '  "assumptions": ["Explicit assumptions made"],\n'
            '  "next_steps": ["Ordered, immediately actionable steps"]\n'
            "}"
        )
    else:
        format_sec = fmt

    if style == "cot":
        instructions_sec = (
            "1. Identify core objective, required constraints, and hidden assumptions from the input.\n"
            "2. Reason through candidate approaches and key trade-offs before finalizing.\n"
            "3. Produce the complete deliverable matching Output Format.\n"
            "4. Verify every claim against Constraints & Grounding; patch any gaps before returning."
        )
    elif style == "concise":
        instructions_sec = (
            "1. Start immediately with the core answer.\n"
            "2. Cover only the top 3-5 highest-impact points.\n"
            "3. Flag critical assumptions or risks in a single closing line."
        )
    elif style == "risen":
        instructions_sec = (
            f"Step 1 — Frame: Restate the core objective for {clean_idea} in one sentence and list key constraints.\n"
            "Step 2 — Analyze: Break the problem into sequential sub-tasks and weigh trade-offs.\n"
            "Step 3 — Execute: Produce the primary deliverable matching Output Format.\n"
            "Step 4 — Verify: Audit against End Goal and Edge Cases; mark unknowns as [UNVERIFIED]."
        )
    else:
        instructions_sec = (
            f"1. Read all context carefully before producing output for: {clean_idea}.\n"
            "2. Follow the exact structure specified in Output Format.\n"
            "3. Surface trade-offs, failure modes, and assumptions inline.\n"
            "4. End with concrete, immediately usable next steps."
        )

    constraints_sec = (
        f"- {constraints}\n"
        "- Mark any missing or uncertain facts as [UNVERIFIED] rather than fabricating specifics.\n"
        "- When input is ambiguous, state your single working assumption in one line and proceed."
    )

    sections: dict[str, str] = {
        "role": role_sec,
        "task": goal,
        "context": f"{context}\nTarget model: {target_model} · Framework: {framework}.",
        "instructions": instructions_sec,
        "format": format_sec,
        "constraints": constraints_sec,
        "tone": tone,
    }
    if sections_override:
        sections.update({k: v for k, v in sections_override.items() if v is not None})

    if use_positive_framing:
        for key in ("instructions", "constraints", "tone", "format"):
            if sections.get(key):
                sections[key], _ = _sanitize_positive_framing(sections[key])

    examples_block = sections.get("examples", "").strip()

    # Model-native compilation!
    if model_family == "claude":
        thinking_tag = (
            "\n\n<thinking_protocol>\nReason through the problem inside <thinking> tags first, "
            "then present only the final answer inside <answer> tags.\n</thinking_protocol>"
            if style == "cot"
            else ""
        )
        examples_xml = f"\n\n<examples>\n{examples_block}\n</examples>" if examples_block else ""
        system_prompt = (
            f"<role>\n{sections['role']}\n</role>\n\n"
            f"<instructions>\n{sections['instructions']}\n</instructions>\n\n"
            f"<constraints>\n{sections['constraints']}\n</constraints>\n\n"
            f"<output_format>\n{sections['format']}\n</output_format>\n\n"
            f"<tone>\n{sections['tone']}\n</tone>"
            f"{thinking_tag}"
            f"{examples_xml}"
        )
        user_template = (
            f"<context>\n{sections['context']}\n</context>\n\n"
            "<source_input>\n{{paste your specific input, code, or data here}}\n</source_input>\n\n"
            f"<task>\nUsing ONLY the data inside <source_input> and <context>, complete: {sections['task']}\n</task>"
        )
        final_prompt = f"{system_prompt}\n\n{user_template}"
    elif model_family == "gemini":
        # Google official guidance: long reference context FIRST, final directive LAST.
        examples_md = f"\n\n<examples>\n{examples_block}\n</examples>" if examples_block else ""
        system_prompt = (
            f"<persona>\n{sections['role']}\n</persona>\n\n"
            f"<constraints>\n{sections['constraints']}\n</constraints>\n\n"
            f"<output_format>\n{sections['format']}\n</output_format>\n\n"
            f"<tone>\n{sections['tone']}\n</tone>"
            f"{examples_md}"
        )
        user_template = (
            f"<context>\n{sections['context']}\n</context>\n\n"
            "<source_input>\n{{paste your documents, code, or data here}}\n</source_input>\n\n"
            f"<instructions>\n{sections['instructions']}\n\nObjective: {sections['task']}\n</instructions>"
        )
        final_prompt = f"{user_template}\n\n{system_prompt}"
    elif model_family == "openai":
        verbosity = (
            "Verbosity: low — keep output tight and direct with minimal prose."
            if style == "concise"
            else "Verbosity: balanced — thorough on substance, zero fluff."
        )
        examples_md = f"\n\n### Examples\n{examples_block}" if examples_block else ""
        system_prompt = (
            f"### Role\n{sections['role']}\n\n"
            f"### Instructions\n{sections['instructions']}\n\n"
            f"### Constraints & Guardrails\n{sections['constraints']}\n{verbosity}\n\n"
            f"### Output Format\n{sections['format']}\n\n"
            f"### Tone\n{sections['tone']}"
            f"{examples_md}"
        )
        user_template = (
            f"### Context\n{sections['context']}\n\n"
            f"### Task\n{sections['task']}\n\n"
            '### Input\n"""\n{{paste your specific input here}}\n"""'
        )
        final_prompt = f"{system_prompt}\n\n{user_template}"
    elif model_family == "ollama":
        one_shot = f"\n\nExample:\n{examples_block}" if examples_block else ""
        system_prompt = (
            f"Role: {sections['role']}\n"
            f"Goal: {sections['task']}\n"
            f"Format: {sections['format']}\n"
            f"Rules: {sections['constraints'].replace(chr(10), ' ')}\n"
            f"Tone: {sections['tone']}"
            f"{one_shot}"
        )
        user_template = 'Input:\n"""\n{{paste your input here}}\n"""'
        final_prompt = f"{system_prompt}\n\n{user_template}"
    elif style == "co_star":
        examples_md = f"\n\n# Examples\n{examples_block}" if examples_block else ""
        system_prompt = (
            f"# Context\n{sections['context']}\n\n"
            f"# Objective\n{sections['task']}\n\n"
            f"# Style\n{sections['role']}\n\n"
            f"# Tone\n{sections['tone']}\n\n"
            f"# Audience\n{audience}\n\n"
            f"# Response Format\n{sections['format']}\n\n"
            f"# Guardrails\n{sections['constraints']}"
            f"{examples_md}"
        )
        user_template = '# Input\n"""\n{{paste your specific input here}}\n"""'
        final_prompt = f"{system_prompt}\n\n{user_template}"
    elif style == "risen":
        examples_md = f"\n\n# Examples\n{examples_block}" if examples_block else ""
        system_prompt = (
            f"# Role\n{sections['role']}\n\n"
            f"# Instructions\n{sections['tone']} Follow every constraint strictly.\n\n"
            f"# Steps\n{sections['instructions']}\n\n"
            f"# End Goal\n{sections['task']}\n\n"
            f"# Narrowing (Constraints & Format)\n{sections['constraints']}\nFormat: {sections['format']}"
            f"{examples_md}"
        )
        user_template = f"# Context\n{sections['context']}\n\n# Input\n\"\"\"\n{{paste your specific input here}}\n\"\"\""
        final_prompt = f"{system_prompt}\n\n{user_template}"
    else:
        examples_md = f"\n\n# Examples\n{examples_block}" if examples_block else ""
        system_prompt = (
            f"# Role\n{sections['role']}\n\n"
            f"# Objective\n{sections['task']}\n\n"
            f"# Instructions\n{sections['instructions']}\n\n"
            f"# Constraints & Guardrails\n{sections['constraints']}\n\n"
            f"# Output Format\n{sections['format']}\n\n"
            f"# Tone & Style\n{sections['tone']}"
            f"{examples_md}"
        )
        user_template = f"# Context\n{sections['context']}\n\n# Input\n\"\"\"\n{{paste your specific input here}}\n\"\"\""
        final_prompt = f"{system_prompt}\n\n{user_template}"

    lint_findings = lint_prompt(final_prompt, model_family, style)
    quality = score_prompt(final_prompt, sections, coverage, model_family=model_family, style=style)
    model_config = build_model_params(
        domain=domain,
        style=style,
        model_family=model_family,
        prompt_text=final_prompt,
        framework=framework,
    )
    eval_cases, eval_rubric = build_eval_suite(
        idea=idea,
        topic=topic,
        domain=domain,
        requirements=requirements,
        style=style,
    )

    return {
        "final_prompt": final_prompt,
        "system_prompt": system_prompt,
        "user_template": user_template,
        "sections": sections,
        "quality": quality,
        "lint_findings": lint_findings,
        "model_config": model_config,
        "eval_cases": eval_cases,
        "eval_rubric": eval_rubric,
        "framework": framework,
    }
