"""A request read as turns, and the hashes that find its conversation by them."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..threads import canonical_usage, tagged
from .state import _Pending

# A tool call ID that is unique to its call: 16 or more letters mixed with digits, or a UUID. Other
# IDs count up, as call_1 and call_2 do, and two conversations may share them.
_ONE_OF_A_KIND = re.compile(
    r"(?=[^\W_]*[0-9])(?=[^\W_]*[A-Za-z])(?<![A-Za-z0-9])[A-Za-z0-9]{16,}"
    r"|[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
)

# What stands for the text of a result that holds pictures and says nothing.
_WORDLESS = "(no text)"


@dataclass(frozen=True)
class _Said:
    """A reply's text, standing where the next request will carry it as a slot."""

    text: str


@dataclass
class _Found:
    """One retrieved part: the pieces of text of one tool result."""

    slots: list

    @property
    def taken(self) -> Any:
        """The part as the policy's session takes it: its text, with `stays` and `more` where the result holds more than text."""
        first = self.slots[0]
        if first.stays or first.whole is not None:
            more = {"stays": first.stays, "more": first.whole is not None}
            return {"text": self.text, **more}
        return self.text

    @property
    def text(self) -> str:
        said = "\n\n".join(s.text for s in self.slots)
        return said or (_WORDLESS if self.slots[0].whole is not None else said)

    @property
    def answers(self) -> bool:
        """Whether a tool returned it to the model that called it."""
        return self.slots[0].answers


@dataclass
class _Segment:
    """One turn of a request: the slots of its question, its retrieved parts, the slots of its answer."""

    inputs: list = field(default_factory=list)
    retrievals: list = field(default_factory=list)
    outputs: list = field(default_factory=list)

    @property
    def question(self) -> str:
        return "\n\n".join(s.text for s in self.inputs)

    @property
    def answer(self) -> str:
        return "\n\n".join(s.text for s in self.outputs if s.text)


# Where a request says how much it may answer, and what says that it only warms the cache.
_LIMITS = ("max_tokens", "max_completion_tokens", "max_output_tokens")


def _warming(body: Any) -> bool:
    """Whether a request only warms the cache: it asks for no answer, or one token at most.

    Anthropic documents `max_tokens: 0` for that, OpenAI `prompt_cache_options.prewarm`,
    and agents that keep their own cache warm re-send their last request with a limit of one.
    """
    if not isinstance(body, dict):
        return False
    options = body.get("prompt_cache_options")
    if isinstance(options, dict) and options.get("prewarm"):
        return True
    config = body.get("generationConfig") or body.get("generation_config")
    found = [body.get(name) for name in _LIMITS]
    if isinstance(config, dict):
        found += [config.get("maxOutputTokens"), config.get("max_output_tokens")]
    return any(
        isinstance(limit, int) and not isinstance(limit, bool) and limit <= 1
        for limit in found
    )


def _segments(slots, remarks: bool = True) -> list[_Segment]:
    """Turns of a request: a question opens one, and everything up to the next question is its.

    What a harness puts beside the results of tools, in a tag of its own, is a
    remark in the same turn, unless `remarks` is False.
    """
    turns: list[_Segment] = []
    waiting = []
    results = None
    for slot in slots:
        if slot.answers:
            results = slot.message
        if not slot.text and not slot.closes and slot.whole is None:
            continue
        if slot.kind == "input":
            remark = remarks and slot.message == results and tagged(slot.text)
            if not turns or (turns[-1].outputs and not remark):
                turns.append(_Segment(retrievals=waiting))
                waiting = []
            turns[-1].inputs.append(slot)
        elif slot.kind == "retrieval":
            found = turns[-1].retrievals if turns else waiting
            if (
                found
                and slot.group is not None
                and found[-1].slots[-1].group == slot.group
            ):
                # Another piece of the same tool result.
                found[-1].slots.append(slot)
            else:
                found.append(_Found([slot]))
        elif turns:
            turns[-1].outputs.append(slot)
    return turns


def _rounds(found: list) -> list[list]:
    """Retrieved parts by the round of tool calls that returned them."""
    rounds: list[list] = []
    last = None
    for part in found:
        at = part.slots[0].message
        if last is None or at - last > 1:
            rounds.append([])
        rounds[-1].append(part)
        last = part.slots[-1].message
    return rounds


def _hashes(found: list) -> list[int]:
    return [hash(part.text) for part in found]


def _answer(segment: _Segment) -> str:
    """What a turn answered. An application keeps an answer that streamed in as many pieces as it likes."""
    return "".join("".join(s.text.split()) for s in segment.outputs if s.text)


def _link(chain: str, segment: _Segment) -> str:
    """The chain after a turn: a hash of the chain before it and of what the turn said."""
    said = [segment.question, [s.text for s in segment.retrievals], _answer(segment)]
    return hashlib.sha256((chain + json.dumps(said)).encode()).hexdigest()


def _answers(segment: _Segment) -> bool:
    """Whether a turn holds what its tools returned."""
    return any(slot.answers for part in segment.retrievals for slot in part.slots)


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _turn_usage(first, last) -> dict | None:
    """One usage for a turn: the last call's input, all of its output, what the first call found cached."""
    first, last = canonical_usage(first), canonical_usage(last)
    if first is None or last is None or first == last:
        return first or last
    left = min(last["cache_read"] + last["cache_write"], last["input"])
    # A policy that cut while the turn went on left less than the first call read.
    read = min(first["cache_read"], last["input"])
    return {
        "input": last["input"],
        "output": first["output"] + last["output"],
        "cache_read": read,
        "cache_write": max(0, left - read) if last["cache_write"] else 0,
    }


def _loop(chain: str, question: str, seen: list) -> str:
    """The key for tool calls without IDs: where the turn stands, its question and its results so far."""
    said = json.dumps([chain, question, seen]).encode()
    return "loop:" + hashlib.sha256(said).hexdigest()


def _goes_on(pending: _Pending, segment: _Segment) -> bool:
    """Whether a turn of a request is the one that is being answered, as far as that had come."""
    seen = _hashes(segment.retrievals[: len(pending.seen)])
    return seen == pending.seen and segment.question.startswith(pending.question)


def _opens(scan) -> tuple:
    """The size in bytes of the instructions and of the tools that open a request."""
    tools = _size(json.dumps(scan.tools)) if scan.tools else 0
    return _size(scan.system), tools
