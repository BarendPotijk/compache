"""What any dialect's message is known by, and how much text and media a request holds."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .shapes import _MEDIA_TYPES, _REASONING


# Where the calls that a message makes or answers have their IDs, and where its words are.
_IDS = ("tool_call_id", "tool_use_id", "call_id", "id")


_HOLDS = ("content", "tool_calls", "parts", "functionCall", "functionResponse")


_WORDS = ("content", "text", "output", "arguments", "parts", "functionCall", "name")


def _called(value: Any) -> list[str]:
    if isinstance(value, list):
        return [found for inner in value for found in _called(inner)]
    if not isinstance(value, dict):
        return []
    found = [value[k] for k in _IDS if isinstance(value.get(k), str)]
    return found + [name for key in _HOLDS for name in _called(value.get(key))]


def _spoken(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [text for inner in value for text in _spoken(inner)]
    if not isinstance(value, dict):
        return []
    return [text for key in _WORDS for text in _spoken(value.get(key))]


def landmark(message: Any) -> str:
    """A hash that knows a message however it is rendered: of its role and the call IDs it makes or answers, else its words.

    Cache marks come and go, and a text may stand there as a string or in pieces.
    """
    said = _called(message) or _spoken(message)
    role = message.get("role") if isinstance(message, dict) else None
    return hashlib.sha256(json.dumps([role, said]).encode()).hexdigest()


# What is sent along and is no text a model reads.
_NO_TEXT = {"data", "signature", "encrypted_content", "thoughtSignature"}


# What is reasoned is counted by itself, in full view or not.
_NO_TEXT |= {"thinking", *_REASONING}


def volume(value: Any) -> int:
    """How many bytes of text a request holds: what is said in it, its instructions and its tools."""
    if isinstance(value, str):
        if value.startswith("data:") and ";base64," in value[:100]:
            return 0
        return len(value) if value.isascii() else len(value.encode("utf-8", "replace"))
    if isinstance(value, dict):
        if value.get("type") == "reasoning":
            return 0
        return sum(volume(v) for k, v in value.items() if k not in _NO_TEXT)
    if isinstance(value, (list, tuple)):
        return sum(map(volume, value))
    return 0


# Where a block of a message may hold others.
_WITHIN = ("content", "output", "parts", "functionResponse", "function_response")


_GEMINI_MEDIA = ("inlineData", "fileData", "inline_data", "file_data")


def holds_media(said: Any) -> bool:
    """Whether the messages of a request hold pictures, documents or sound, whose tokens have no text."""
    if isinstance(said, list):
        return any(map(holds_media, said))
    if not isinstance(said, dict):
        return False
    if said.get("type") in _MEDIA_TYPES or said.get("type") in ("video_url", "video"):
        return True
    return any(name in said for name in _GEMINI_MEDIA) or any(
        holds_media(said[name]) for name in _WITHIN if name in said
    )
