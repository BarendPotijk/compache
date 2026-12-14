"""The `reopen` tool, and what a model is told about cleared parts and what it fetched back."""

from __future__ import annotations

import re

from ..optimizer.parts import notice
from ..optimizer.recovery import REOPEN_TOOL

_REOPEN = REOPEN_TOOL["function"]["name"]

# The `reopen` tool as a chat's model is told about it: what a notice is, and what to do with one.
_REOPEN_TOOL = {
    "type": "function",
    "function": {
        "name": _REOPEN,
        "description": (
            "Read text of this conversation again that was cleared to save space. A cleared part "
            "shows a short notice with a reference such as ctx:1a2b3c in place of its text. Give "
            "that reference to read the part, or give a short distinctive phrase to search every "
            "cleared part for it. Use it when a question needs something that is no longer visible, "
            "and before telling the user that you do not have something. What you answered before "
            "came from the full text: do not read it again to check that."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reference": {
                    "type": "string",
                    "description": (
                        "The ctx: reference from a notice, or a few distinctive words to search "
                        "the cleared parts for."
                    ),
                },
                "offset": {
                    "type": "integer",
                    "description": "Leave out at first. For a long part, the next_offset of the last result.",
                },
            },
            "required": ["reference"],
            "additionalProperties": False,
        },
    },
}

_REOPEN_HOW = (
    "Earlier parts of this conversation are cleared after a while to save space. You read each "
    "of them in full when it came in, and what you answered then came from it: rely on your "
    "earlier answers, and do not take them back or check them because the text is no longer "
    f"shown. A cleared part shows a notice like {notice('ctx:...')} in place of its text, and the "
    "reopen tool shows the text again. When a question needs something that is not visible, and "
    "always before you tell the user that you do not have or cannot find something, call reopen: "
    "with the reference from a notice to read that part, or with a few distinctive words to "
    "search all cleared parts. Then answer from what it returns. Never mention notices, cleared "
    "text or the reopen tool to the user."
)

_NOT_FOUND = (
    "No cleared part matches that. Try other or fewer distinctive words from the text you "
    "need, or the reference of a notice."
)

# What a model is shown of a fetched part: its text and where it goes on, not the names parts go by here.
_SHOWN = (
    "status",
    "handle",
    "offset",
    "length",
    "text",
    "next_offset",
    "next_reference",
    "total",
    "matches",
    "message",
)

# The same for an agent, which has it from its first call on and knows what a tool is for.
_AGENT_TOOL = {
    "type": "function",
    "function": {
        "name": _REOPEN,
        "description": (
            "Old tool results are cleared from this conversation to save space, some steps after "
            "you read them. In the place of a cleared result you see a notice with a reference "
            "such as ctx:1a2b3c. You did read that result in full, and what you wrote right after "
            "it comes from it: rely on that, and do not reopen results to check it. Call this "
            "tool with the reference only when you need something from a result that you did "
            "not write down, rather than running the other tool again."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reference": {
                    "type": "string",
                    "description": "The ctx: reference of a notice, or a few distinctive words to search for.",
                },
                "offset": {
                    "type": "integer",
                    "description": "For a long result, the next_offset of the last answer.",
                },
            },
            "required": ["reference"],
            "additionalProperties": False,
        },
    },
}

# The same where cleared tool results are left out whole, and listed at the end of the request:
# models whose API drops the reasoning behind an earlier item that was changed.
_AGENT_TOOL_LISTED = {
    "type": "function",
    "function": {
        **_AGENT_TOOL["function"],
        "description": (
            "Old tool results are cleared from this conversation to save space, some steps after "
            "you read them. A cleared result is taken out together with its call, and listed at "
            "the end of the conversation with a reference such as ctx:1a2b3c. You did read it in "
            "full, and what you wrote right after it comes from it: rely on that, and do not "
            "reopen results to check it. Call this tool with the reference only when you need "
            "something from a result that you did not write down, rather than running the other "
            "tool again."
        ),
    },
}

_REOPEN_TOOL_LISTED = {
    "type": "function",
    "function": {
        **_REOPEN_TOOL["function"],
        "description": _REOPEN_TOOL["function"]["description"].replace(
            "A cleared part shows a short notice with a reference such as ctx:1a2b3c in place of "
            "its text.",
            "A cleared part shows a short notice with a reference such as ctx:1a2b3c in place of "
            "its text, or, for a tool result, is taken out with its call and listed at the end of "
            "the conversation.",
        ),
    },
}

_REOPEN_HOW_LISTED = _REOPEN_HOW.replace(
    "and the reopen tool shows the text again.",
    "and cleared tool results are taken out with their calls and listed at the end of the "
    "conversation. The reopen tool shows the text again.",
)

# What stands at the end of a request whose cleared tool results were left out whole.
_CLEARED = (
    "Earlier tool results were cleared from this conversation to save space, each together "
    "with its call. You read each in full when it came, and what you wrote after it came from "
    "it: rely on that, and do not reopen results to check it. reopen with its reference shows "
    "one again when you need something from it that you did not write down:"
)

_HANDLE = re.compile(r"ctx:[0-9a-f]{24}")

# What stands in for the further pieces of a part whose first piece carries the notice.
_GONE = "…"

# What our tool returned for a notice, as the model reads it.
_FETCHED = re.compile(
    r'\{"status": "ok", .{0,300}?"handle": "(ctx:[0-9a-f]{24})"', re.S
)


def _for_model(found: dict) -> dict:
    """The answer to a `reopen` call as the model reads it."""
    if found.get("status") == "not_found":
        return {"status": "not_found", "hint": _NOT_FOUND}
    shown = {k: v for k, v in found.items() if k in _SHOWN}
    if isinstance(shown.get("matches"), list):
        shown["matches"] = [
            {k: m[k] for k in ("handle", "offset", "excerpt") if k in m}
            for m in shown["matches"]
        ]
    return shown
