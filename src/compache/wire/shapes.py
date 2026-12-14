"""What a request and a reply hold, and how text is read and written at a path in one."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Slot:
    """One piece of text in a request: its kind, where it sits and which message it is in.

    Retrieved pieces with the same `group` are one result of one tool call, and
    so one part: a tool that answers in several text blocks still retrieved once.
    `closes` marks an answer that says nothing and calls no tool: it has no
    text to decide on, and still ends its turn. `answers` marks what a tool
    returned to the model that called it: the turn goes on from there. `whole`
    is the path of a result's full content where it holds pictures, documents
    or sound beside its text: a result that goes out of view is replaced there.
    `stays` marks a result that holds other blocks beside its text, which no
    notice can stand for, so it stays in view.
    """

    kind: str
    path: tuple
    text: str
    message: int
    group: Any = None
    closes: bool = False
    answers: bool = False
    stays: bool = False
    whole: tuple | None = None


@dataclass
class Scan:
    """What a request holds, in the terms compache decides in."""

    model: str | None = None
    system: str = ""
    tools: list = field(default_factory=list)
    slots: list = field(default_factory=list)
    stream: bool = False
    # False when the request does not end on something for the model to answer.
    awaiting: bool = True
    # The tool calls whose results it holds, by ID, in order.
    results: list = field(default_factory=list)
    # The messages that hold reasoning of the model's, and its tokens at a guess.
    thoughts: dict = field(default_factory=dict)


@dataclass
class Reply:
    """What a response holds: its text, the tools it calls and the provider's usage."""

    text: str = ""
    calls: list = field(default_factory=list)
    usage: dict | None = None
    model: str | None = None
    cost: float | None = None
    # Where each piece of the text sits in the response body, in order.
    paths: list = field(default_factory=list)
    # Whether the output limit ended it.
    cut: bool = False
    # Whether it holds reasoning that later requests may carry.
    reasons: bool = False


class LeftAlone(Exception):
    """A request that goes out as the application wrote it, by design and not by an error.

    One whose conversation the provider keeps, or one that is no turn of a conversation.
    """


def _enclosed(held: str, base: int, per_token: float) -> int:
    """Reasoning tokens in an encrypted or signed payload, at a guess.

    Its length past `base` characters, at `per_token` characters a token, and at
    least 16. Fitted to Claude and GPT on 2026-11-24.
    """
    return max(16, round((len(held) - base) / per_token))


# A line of Claude Code's that no model reads, and that may differ from call to call.
_BILLING = "x-anthropic-billing-header"


def _leading(said: list) -> int:
    """How many pieces at the start of what is said only instruct: they open the request."""
    return next((at for at, piece in enumerate(said) if not piece[2]), len(said))


def get(body: Any, path: tuple) -> Any:
    for key in path:
        body = body[key]
    return body


def put(body: Any, path: tuple, value: Any) -> Any:
    """`body` with `value` at `path`. Containers along the path are copied, the rest is shared."""
    if not path:
        return value
    head = path[0]
    inner = body[head] if isinstance(body, list) else (body or {}).get(head)
    changed = put(inner, path[1:], value)
    if isinstance(body, list):
        return [*body[:head], changed, *body[head + 1 :]]
    return {**(body or {}), head: changed}


# Blocks that are a picture, a document or sound, in any of the APIs.
_MEDIA_TYPES = {
    "computer_screenshot",
    "document",
    "file",
    "image",
    "image_url",
    "input_audio",
    "input_file",
    "input_image",
}


def media_in(content: Any) -> list:
    """The blocks of a result's content that are pictures or the like."""
    if not isinstance(content, list):
        return []
    return [b for b in content if isinstance(b, dict) and b.get("type") in _MEDIA_TYPES]


def _beside_text(content: Any, base: tuple, types=("text",)) -> dict:
    """How a result goes out of view, where its content at `base` holds more than text."""
    if not isinstance(content, list):
        return {}
    kinds = {p.get("type", "text") for p in content if isinstance(p, dict)} - {*types}
    if not kinds:
        return {}
    return {"whole": base} if kinds <= _MEDIA_TYPES else {"stays": True}


def _text_parts(content: Any, base: tuple, types=("text",)) -> list[tuple[tuple, str]]:
    """Where the text of a content value sits: a string, or a list of typed parts."""
    if isinstance(content, str):
        return [(base, content)]
    found = []
    if isinstance(content, list):
        for j, part in enumerate(content):
            if (
                isinstance(part, dict)
                and part.get("type", "text") in types
                and isinstance(part.get("text"), str)
            ):
                found.append(((*base, j, "text"), part["text"]))
    return found


def _cost(usage: Any) -> float | None:
    """What the provider says a call cost, where it says so, as OpenRouter does."""
    if isinstance(usage, dict) and isinstance(usage.get("cost"), (int, float)):
        return float(usage["cost"])
    return None


def _arguments(value: Any) -> dict:
    """A tool call's arguments as an object, from an object or its JSON text."""
    if isinstance(value, str):
        try:
            value = json.loads(value or "{}")
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


# Where a chat-completions message carries reasoning, as gateways and model makers name it.
_REASONING = (
    "reasoning_details",
    "reasoning_content",
    "reasoning",
    "thinking_blocks",
)


def instructs(message: Any) -> bool:
    """Whether nobody said a message: it gives instructions, and may be there for one request only."""
    return isinstance(message, dict) and message.get("role") in ("system", "developer")


def set_text(dialect, body: dict, path: tuple, text: str) -> dict:
    """`body` with the text at `path` replaced."""
    value = dialect.text_value(path, text) if hasattr(dialect, "text_value") else text
    return put(body, path, value)
