"""Shared, provider-independent configuration for chat completion services."""
from __future__ import annotations

import os


def get_llm_model() -> str:
    return os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or ""


def get_llm_base_url() -> str:
    return os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "http://127.0.0.1:8000/v1"


def get_llm_api_key() -> str:
    return os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "local"
