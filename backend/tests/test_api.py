"""API and workflow tests for the PromptSmith v2 backend."""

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
    assert data["has_gemini_key"] is False


def test_tailored_questions_and_tech_detection(client: TestClient) -> None:
    resp = client.post(
        "/api/sessions",
        json={
            "idea": "Build a recipe app with Next.js and FastAPI for college students",
            "style": "structured",
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["coverage"]["context"] is True
    assert "Next.js" in data["requirements"]["context"]
    assert data["coverage"]["goal"] is True
    assert len(data["questions"]) >= 1
    assert data["questions"][0]["why"] != ""
    assert "recipe app" in data["questions"][0]["question"].lower()


def test_full_loop_section_refinement_versions_and_edit(client: TestClient) -> None:
    start = client.post(
        "/api/sessions",
        json={
            "idea": "Review my pull requests for security bugs",
            "style": "cot",
        },
    )
    session = start.json()
    sid = session["session_id"]

    while session["status"] == "needs_info":
        answers = [
            {
                "question_id": q["id"],
                "question": q["question"],
                "answer": q["options"][0],
            }
            for q in session["questions"]
        ]
        session = client.post(f"/api/sessions/{sid}/answer", json={"answers": answers}).json()

    assert session["status"] == "complete"
    assert session["quality"]["score"] >= 70
    assert len(session["versions"]) == 1
    assert session["system_prompt"] != ""
    assert session["user_template"] != ""

    # Section-aware refinement: JSON + examples.
    r1 = client.post(
        f"/api/sessions/{sid}/refine",
        json={"instruction": "Output as strict JSON and add few-shot examples"},
    ).json()
    assert r1["version"] == 2
    assert len(r1["versions"]) == 2
    assert "json" in r1["final_prompt"].lower()
    assert "# examples" in r1["final_prompt"].lower()
    assert r1["quality"]["score"] >= session["quality"]["score"]

    # Manual edit saved as v3.
    edited = client.put(
        f"/api/sessions/{sid}/prompt",
        json={"final_prompt": r1["final_prompt"] + "\n\n# Custom Note\nStay concise."},
    ).json()
    assert edited["version"] == 3
    assert len(edited["versions"]) == 3

    # Delete session.
    deleted = client.delete(f"/api/sessions/{sid}")
    assert deleted.status_code == 200
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_generate_now_and_validation(client: TestClient) -> None:
    assert client.post("/api/sessions", json={"idea": "hi"}).status_code == 422

    start = client.post(
        "/api/sessions",
        json={"idea": "Design a concise weekly status report template", "style": "concise"},
    ).json()
    sid = start["session_id"]

    assert client.post(f"/api/sessions/{sid}/refine", json={"instruction": "Shorter"}).status_code == 409

    done = client.post(f"/api/sessions/{sid}/answer", json={"answers": [], "generate_now": True})
    assert done.status_code == 200
    data = done.json()
    assert data["status"] == "complete"
    assert data["quality"]["grade"] in {"A+", "A", "B", "C", "D"}
