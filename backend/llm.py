"""LLM provider resolution (Gemini, Ollama, or built-in Demo Mode)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ROOT_ENV = _REPO_ROOT / ".env"
load_dotenv(_ROOT_ENV, override=False)
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)


@dataclass(frozen=True)
class ProviderInfo:
    """Resolved LLM provider metadata."""

    provider: str
    model: str


def has_gemini_key() -> bool:
    return bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))


def has_ollama_config() -> bool:
    return bool(os.getenv("OLLAMA_MODEL") or os.getenv("OLLAMA_HOST"))


def get_available_providers() -> list[str]:
    """Return providers currently usable in this environment."""
    providers: list[str] = []
    if has_gemini_key():
        providers.append("gemini")
    if has_ollama_config():
        providers.append("ollama")
    providers.append("demo")
    return providers


def resolve_provider(requested: str = "auto") -> ProviderInfo:
    """Resolve the active LLM provider and model name."""
    env_default = os.getenv("PROMPT_SMITH_PROVIDER", "auto").strip().lower()
    choice = (requested or "auto").strip().lower()
    if choice == "auto":
        choice = env_default

    if choice == "gemini" and has_gemini_key():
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
        return ProviderInfo(provider="demo", model="smart-engine-v2")

    if has_gemini_key():
        return ProviderInfo(
            provider="gemini",
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        )
    if has_ollama_config():
        return ProviderInfo(
            provider="ollama",
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        )
    return ProviderInfo(provider="demo", model="smart-engine-v2")


def apply_runtime_config(
    *,
    google_api_key: str | None = None,
    gemini_model: str | None = None,
    ollama_host: str | None = None,
    ollama_model: str | None = None,
    default_provider: str | None = None,
    persist_env: bool = False,
) -> None:
    """Apply provider settings in-process and optionally persist to gitignored .env."""
    updates: dict[str, str] = {}
    if google_api_key is not None:
        cleaned = google_api_key.strip()
        if cleaned:
            os.environ["GOOGLE_API_KEY"] = cleaned
            updates["GOOGLE_API_KEY"] = cleaned
        else:
            os.environ.pop("GOOGLE_API_KEY", None)
    if gemini_model is not None and gemini_model.strip():
        val = gemini_model.strip()
        os.environ["GEMINI_MODEL"] = val
        updates["GEMINI_MODEL"] = val
    if ollama_host is not None and ollama_host.strip():
        val = ollama_host.strip()
        os.environ["OLLAMA_HOST"] = val
        updates["OLLAMA_HOST"] = val
    if ollama_model is not None and ollama_model.strip():
        val = ollama_model.strip()
        os.environ["OLLAMA_MODEL"] = val
        updates["OLLAMA_MODEL"] = val
    if default_provider is not None and default_provider.strip():
        val = default_provider.strip().lower()
        os.environ["PROMPT_SMITH_PROVIDER"] = val
        updates["PROMPT_SMITH_PROVIDER"] = val

    if persist_env and updates:
        existing_lines: list[str] = []
        if _ROOT_ENV.exists():
            existing_lines = _ROOT_ENV.read_text(encoding="utf-8").splitlines()
        remaining = dict(updates)
        new_lines: list[str] = []
        for line in existing_lines:
            stripped = line.strip()
            if "=" in stripped and not stripped.startswith("#"):
                key = stripped.split("=", 1)[0].strip()
                if key in remaining:
                    new_lines.append(f"{key}={remaining.pop(key)}")
                    continue
            new_lines.append(line)
        for key, value in remaining.items():
            new_lines.append(f"{key}={value}")
        _ROOT_ENV.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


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
