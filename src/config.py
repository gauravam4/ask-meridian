"""Runtime configuration and secret loading for Ask Meridian."""

from __future__ import annotations

import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"
ASSETS_DIR = BASE_DIR / "assets"
API_KEYS_RTF_PATH = BASE_DIR / "api-keys.rtf"

DEFAULT_CHAT_MODEL = os.environ.get("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
DEFAULT_EMBEDDING_MODEL = os.environ.get(
    "GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"
)

_SKIP_RTF_DESTINATIONS = frozenset(
    {
        "fonttbl",
        "colortbl",
        "stylesheet",
        "info",
        "pict",
        "object",
        "xmlnstbl",
        "rsidtbl",
        "mmathPr",
        "latentstyles",
        "datastore",
        "themedata",
        "colorschememapping",
        "panose",
    }
)


def _strip_rtf(rtf_content: str) -> str:
    """Convert Cocoa or Microsoft Word RTF content into plain text."""
    out: list[str] = []
    stack: list[bool] = []  # True if current group is skipped
    i = 0
    n = len(rtf_content)

    while i < n:
        ch = rtf_content[i]
        if ch == "{":
            parent_skip = stack[-1] if stack else False
            skip = parent_skip
            if not skip:
                rest = rtf_content[i + 1 : i + 32]
                if rest.startswith("\\*"):
                    skip = True
                else:
                    m = re.match(r"\\([a-zA-Z]+)", rest)
                    if m and m.group(1) in _SKIP_RTF_DESTINATIONS:
                        skip = True
            stack.append(skip)
            i += 1
        elif ch == "}":
            if stack:
                stack.pop()
            i += 1
        elif stack and stack[-1]:
            i += 1
        elif ch == "\\":
            if i + 1 < n and rtf_content[i + 1] in ("\\", "{", "}"):
                out.append(rtf_content[i + 1])
                i += 2
            elif i + 1 < n and rtf_content[i + 1] in ("\n", "\r"):
                out.append("\n")
                i += 2
            elif i + 2 < n and rtf_content[i + 1] == "'":
                try:
                    out.append(bytes.fromhex(rtf_content[i + 2 : i + 4]).decode("cp1252"))
                except Exception:
                    pass
                i += 4
            else:
                m = re.match(r"\\([a-zA-Z]+)(-?\d+)? ?", rtf_content[i:])
                if m:
                    word = m.group(1)
                    if word in ("par", "line"):
                        out.append("\n")
                    elif word == "tab":
                        out.append("\t")
                    i += len(m.group(0))
                else:
                    i += 2
        elif ch in ("\r", "\n"):
            i += 1
        else:
            out.append(ch)
            i += 1

    return "".join(out)


def get_gemini_api_key() -> str:
    """Load the Gemini API key strictly in memory from env or api-keys.rtf.

    Never prints, logs, or embeds the key in exceptions.
    """
    env_key = (
        os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    ).strip()
    if env_key and not env_key.startswith("XXXX"):
        return env_key

    if API_KEYS_RTF_PATH.exists():
        raw = API_KEYS_RTF_PATH.read_text(encoding="utf-8", errors="ignore")
        plain = _strip_rtf(raw)
        lines = [line.strip() for line in plain.splitlines() if line.strip()]
        for idx, line in enumerate(lines):
            if "GEMINI" in line.upper() and idx + 1 < len(lines):
                candidate = lines[idx + 1].strip()
                if candidate and not candidate.startswith("XXXX"):
                    return candidate
        # Fallback: single non-placeholder token line (e.g. AIza... or key string)
        for line in lines:
            if (
                not line.startswith("XXXX")
                and " " not in line
                and len(line) >= 20
            ):
                return line

    raise RuntimeError(
        "Gemini API key not found. Provide GEMINI_API_KEY env var or api-keys.rtf."
    )


def get_langsmith_api_key() -> str:
    """Load the LangSmith API key strictly in memory from env or api-keys.rtf.

    Never prints, logs, or embeds the key in exceptions.
    """
    env_key = (
        os.environ.get("LANGCHAIN_API_KEY")
        or os.environ.get("LANGSMITH_API_KEY")
        or ""
    ).strip()
    if env_key and not env_key.startswith("XXXX"):
        return env_key

    if API_KEYS_RTF_PATH.exists():
        raw = API_KEYS_RTF_PATH.read_text(encoding="utf-8", errors="ignore")
        plain = _strip_rtf(raw)
        lines = [line.strip() for line in plain.splitlines() if line.strip()]
        for idx, line in enumerate(lines):
            if "LANGSMITH" in line.upper() and idx + 1 < len(lines):
                candidate = lines[idx + 1].strip()
                if candidate and not candidate.startswith("XXXX"):
                    return candidate

    raise RuntimeError(
        "LangSmith API key not found. Provide LANGCHAIN_API_KEY env var or api-keys.rtf."
    )
