"""API and workflow tests for the PromptSmith backend."""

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


def test_health_defaults_to_demo_mode(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["active_provider"] == "demo"
    assert "demo" in data["available_providers"]


def test_create_session_returns_questions_and_coverage(client: TestClient) -> None:
    resp = client.post(
        "/api/sessions",
        json={"idea": "Build a Python FastAPI service for tracking daily habits"},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["status"] == "needs_info"
    assert data["round"] == 1
    assert data["coverage"]["goal"] is True
    assert len(data["questions"]) >= 1
    assert data["final_prompt"] is None


def test_full_iterative_loop_completes_and_refines(client: TestClient) -> None:
    start = client.post(
        "/api/sessions",
        json={"idea": "Write a technical blog post introducing LangGraph workflows"},
    )
    assert start.status_code == 201
    session = start.json()
    sid = session["session_id"]

    # Iterate through Q&A rounds until the graph transitions to prompt generation.
    while session["status"] == "needs_info":
        answers = [
            {
                "question_id": q["id"],
                "question": q["question"],
                "answer": q["options"][0] if q["options"] else "Clear and practical",
            }
            for q in session["questions"]
        ]
        nxt = client.post(f"/api/sessions/{sid}/answer", json={"answers": answers})
        assert nxt.status_code == 200
        session = nxt.json()

    assert session["status"] == "complete"
    assert session["final_prompt"] is not None
    assert "# Role" in session["final_prompt"]
    assert "# Goal" in session["final_prompt"]
    assert session["version"] == 1

    # Refine the generated prompt.
    refined = client.post(
        f"/api/sessions/{sid}/refine",
        json={"instruction": "Add a checklist at the end for verifying accuracy"},
    )
    assert refined.status_code == 200
    rdata = refined.json()
    assert rdata["version"] == 2
    assert "checklist" in rdata["final_prompt"].lower()

    # Fetch persisted session.
    fetched = client.get(f"/api/sessions/{sid}")
    assert fetched.status_code == 200
    assert fetched.json()["version"] == 2


def test_generate_now_skips_remaining_questions(client: TestClient) -> None:
    start = client.post(
        "/api/sessions",
        json={"idea": "Help me design a weekend study plan for system design"},
    )
    sid = start.json()["session_id"]

    done = client.post(
        f"/api/sessions/{sid}/answer",
        json={"answers": [], "generate_now": True},
    )
    assert done.status_code == 200
    data = done.json()
    assert data["status"] == "complete"
    assert data["final_prompt"] is not None


def test_validation_and_not_found_errors(client: TestClient) -> None:
    bad = client.post("/api/sessions", json={"idea": "hi"})
    assert bad.status_code == 422

    missing = client.get("/api/sessions/does-not-exist")
    assert missing.status_code == 404

    start = client.post(
        "/api/sessions",
        json={"idea": "Create a concise code review checklist"},
    )
    sid = start.json()["session_id"]
    early_refine = client.post(
        f"/api/sessions/{sid}/refine",
        json={"instruction": "Make it shorter"},
    )
    assert early_refine.status_code == 409
