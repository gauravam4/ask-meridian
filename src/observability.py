"""Observability: LangSmith tracing configuration and per-turn token/cost tracking."""

from __future__ import annotations

import os
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from src.config import get_langsmith_api_key

DEFAULT_LANGSMITH_PROJECT = os.environ.get("LANGSMITH_PROJECT", "Ask Meridian")

# Approximate USD pricing per 1M tokens (input / output). Used only for the
# UI cost estimate; LangSmith tracks authoritative usage server-side.
_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3-pro": (1.25, 10.0),
    "gemini-embedding-001": (0.0, 0.0),
}
_DEFAULT_PRICING = (0.10, 0.40)


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a generation given token counts and model name."""
    key = (model or "").lower()
    in_price, out_price = _DEFAULT_PRICING
    for name, prices in _PRICING_PER_1M_USD.items():
        if name in key:
            in_price, out_price = prices
            break
    return (prompt_tokens / 1_000_000) * in_price + (completion_tokens / 1_000_000) * out_price


def configure_langsmith() -> bool:
    """Enable LangChain/LangSmith tracing via env vars. Returns True if configured.

    Safe to call multiple times. Never raises if the key is missing — tracing is
    simply disabled and the app continues to work.
    """
    try:
        api_key = get_langsmith_api_key()
    except RuntimeError:
        return False

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = api_key
    os.environ["LANGCHAIN_PROJECT"] = DEFAULT_LANGSMITH_PROJECT
    # langgraph checkpoints/runs are traced when tracing is enabled
    os.environ.setdefault("LANGCHAIN_TRACING", "true")
    return True


class TokenUsageCallback(BaseCallbackHandler):
    """Accumulates token usage across every LLM call in a single graph turn."""

    def __init__(self) -> None:
        super().__init__()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.llm_calls = 0

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self.llm_calls += 1
        usage = self._extract_usage(response)
        if not usage:
            return
        self.prompt_tokens += int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        self.total_tokens += int(usage.get("total_tokens") or 0)

    @staticmethod
    def _extract_usage(response: Any) -> dict[str, int]:
        # Prefer per-generation message usage_metadata (langchain-google-genai)
        try:
            for gen_list in response.generations:
                for gen in gen_list:
                    msg = getattr(gen, "message", None)
                    um = getattr(msg, "usage_metadata", None)
                    if um:
                        return dict(um)
        except Exception:
            pass
        # Fallback to llm_output token_usage / usage_metadata
        try:
            out = getattr(response, "llm_output", None) or {}
            for key in ("usage_metadata", "token_usage", "usage"):
                if isinstance(out, dict) and out.get(key):
                    return dict(out[key])
        except Exception:
            pass
        return {}

    def as_dict(self, model: str = "") -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "estimated_cost_usd": round(
                estimate_cost_usd(model, self.prompt_tokens, self.completion_tokens), 6
            ),
        }
