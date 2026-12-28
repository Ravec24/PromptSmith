"""LLM provider resolution (Gemini, Ollama, or built-in Demo Mode)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Load .env from repository root first, then allow backend/.env to override.
_REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_REPO_ROOT / ".env", override=False)
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)


@dataclass(frozen=True)
class ProviderInfo:
    """Resolved LLM provider metadata."""

    provider: str
    model: str


def _has_gemini_key() -> bool:
    return bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))


def _has_ollama_config() -> bool:
    return bool(os.getenv("OLLAMA_MODEL") or os.getenv("OLLAMA_HOST"))


def get_available_providers() -> list[str]:
    """Return providers currently usable in this environment."""
    providers: list[str] = []
    if _has_gemini_key():
        providers.append("gemini")
    if _has_ollama_config():
        providers.append("ollama")
    providers.append("demo")
    return providers


def resolve_provider(requested: str = "auto") -> ProviderInfo:
    """Resolve the active LLM provider and model name."""
    env_default = os.getenv("PROMPT_SMITH_PROVIDER", "auto").strip().lower()
    choice = (requested or "auto").strip().lower()
    if choice == "auto":
        choice = env_default

    if choice == "gemini" and _has_gemini_key():
        return ProviderInfo(
            provider="gemini",
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        )
    if choice == "ollama":
        return ProviderInfo(
            provider="ollama",
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        )
    if choice == "demo":
        return ProviderInfo(provider="demo", model="local-heuristic-v1")

    # Auto-resolution fallback chain: Gemini -> Ollama (only if configured) -> Demo.
    if _has_gemini_key():
        return ProviderInfo(
            provider="gemini",
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        )
    if _has_ollama_config():
        return ProviderInfo(
            provider="ollama",
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        )
    return ProviderInfo(provider="demo", model="local-heuristic-v1")


def get_chat_model(provider_info: ProviderInfo) -> Any | None:
    """Instantiate a LangChain chat model for live providers, or None for demo mode."""
    if provider_info.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        return ChatGoogleGenerativeAI(
            model=provider_info.model,
            google_api_key=api_key,
            temperature=0.3,
        )
    if provider_info.provider == "ollama":
        from langchain_ollama import ChatOllama

        base_url = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        return ChatOllama(
            model=provider_info.model,
            base_url=base_url,
            temperature=0.3,
        )
    return None


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from an LLM response string."""
    if not text:
        return None
    stripped = text.strip()
    # Strip markdown code fences if present.
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if fenced:
        stripped = fenced.group(1)
    else:
        brace_start = stripped.find("{")
        brace_end = stripped.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            stripped = stripped[brace_start : brace_end + 1]
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None
