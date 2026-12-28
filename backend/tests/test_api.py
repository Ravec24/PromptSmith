"""API and Prompt Engine v3 tests for PromptSmith."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import main as main_module
from agent import PromptSmithService, SessionStore


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setenv("PROMPT_SMITH_PROVIDER", "demo")

    test_service = PromptSmithService(store=SessionStore(db_path=":memory:"))
    monkeypatch.setattr(main_module, "service", test_service)
    return TestClient(main_module.app)


def test_claude_compiles_xml_tag_contract_and_eval_suite(client: TestClient) -> None:
    s = client.post(
        "/api/sessions",
        json={
            "idea": "Review my pull requests for security bugs",
            "target_model": "Claude Sonnet / Opus",
            "style": "structured",
        },
    ).json()
    done = client.post(
        f"/api/sessions/{s['session_id']}/answer",
        json={"answers": [], "generate_now": True},
    ).json()

    assert done["framework"] == "XML Tag Contract"
    assert "<role>" in done["final_prompt"]
    assert "<source_input>" in done["final_prompt"]
    assert len(done["eval_cases"]) == 3
    assert len(done["eval_rubric"]) == 5
    assert done["model_config_hint"]["model_family"] == "claude"
    assert done["model_config_hint"]["estimated_tokens"] > 20


def test_gemini_orders_context_first_with_pydantic_schema(client: TestClient) -> None:
    s = client.post(
        "/api/sessions",
        json={
            "idea": "Analyze weekly signup CSV metrics and report anomalies",
            "target_model": "Gemini 2.5 Pro / Flash",
            "style": "json",
        },
    ).json()
    done = client.post(
        f"/api/sessions/{s['session_id']}/answer",
        json={"answers": [], "generate_now": True},
    ).json()

    fp = done["final_prompt"]
    assert fp.index("<context>") < fp.index("<instructions>")
    assert "BaseModel" in done["model_config_hint"]["schema_stub"]
    assert done["model_config_hint"]["response_format"] == "application/json"


def test_openai_gpt5_delimiters_and_lint_autofix(client: TestClient) -> None:
    s = client.post(
        "/api/sessions",
        json={
            "idea": "Build a FastAPI recipe API for college students",
            "target_model": "ChatGPT / GPT-5",
            "style": "risen",
        },
    ).json()
    done = client.post(
        f"/api/sessions/{s['session_id']}/answer",
        json={"answers": [], "generate_now": True},
    ).json()

    assert "### Role" in done["final_prompt"]
    assert "Verbosity:" in done["final_prompt"]
    assert done["model_config_hint"]["reasoning_effort"] == "high"
    assert any(f["id"] == "missing_examples" for f in done["lint_findings"])

    fixed = client.post(
        f"/api/sessions/{s['session_id']}/refine",
        json={"instruction": "auto-fix lint warnings"},
    ).json()
    assert fixed["version"] == 2
    assert "Example 1" in fixed["final_prompt"]
    assert not any(f["id"] == "missing_examples" for f in fixed["lint_findings"])
    assert fixed["quality"]["score"] >= done["quality"]["score"]


def test_co_star_framework_and_delete(client: TestClient) -> None:
    s = client.post(
        "/api/sessions",
        json={
            "idea": "Write a technical blog post about LangGraph workflows",
            "target_model": "General (Any LLM)",
            "style": "co_star",
        },
    ).json()
    done = client.post(
        f"/api/sessions/{s['session_id']}/answer",
        json={"answers": [], "generate_now": True},
    ).json()

    assert done["framework"] == "CO-STAR"
    assert "# Audience" in done["final_prompt"]
    assert "# Response Format" in done["final_prompt"]
    assert client.delete(f"/api/sessions/{done['session_id']}").status_code == 200
