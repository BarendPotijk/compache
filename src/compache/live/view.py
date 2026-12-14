"""Pieces of a request as the policy rewrites it: the cache lifetime it asks for, cleared tool
results, fetched parts put back in, and where its cache marks go. `Live._apply` puts them together.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from .. import wire
from ..models import drops_reasoning_on_edits
from .state import _Insert
from .tool import _CLEARED

# How far a message may have moved in a conversation for what was put in behind it to follow.
_MOVED = 4


def _asking(conversation, dialect, body):
    """A request made here, asking for the cache lifetime the conversation is planned under."""
    if conversation.session is None:
        return body
    if conversation.lifetime is not None:
        return wire.with_lifetime(body, conversation.lifetime)
    if conversation.five_minutes:
        body = wire.with_default_lifetime(body)
    if conversation.header_lifetime is not None:
        body = dialect.with_header_lifetime(body, conversation.header_lifetime)
    return body


def _lists(dialect, scan) -> bool:
    """Whether cleared tool results are left out whole and listed at the end, rather than changed.

    So it is where the API drops the reasoning that follows an earlier item that was changed,
    and not the reasoning behind items that are taken out whole.
    """
    return hasattr(dialect, "without_calls") and drops_reasoning_on_edits(scan.model)


def _without_cleared(dialect, body, out, cleared: dict) -> Any:
    """The request without the cleared tool calls and their results, and a list of them at its end."""
    lines = []
    for item in dialect.said_so_far(body):
        call = item.get("call_id") if isinstance(item, dict) else None
        kind = str(item.get("type", "")) if isinstance(item, dict) else ""
        if call in cleared and kind.endswith("_call"):
            named = item.get("name") or kind
            said = item.get("arguments") or item.get("input") or ""
            said = (
                said if isinstance(said, str) else json.dumps(said, ensure_ascii=False)
            )
            said = " ".join(said.split())
            said = said if len(said) <= 80 else said[:79] + "…"
            lines.append(f"- {cleared[call]}: {named} {said}".rstrip())
    out = dialect.without_calls(out, cleared)
    return dialect.with_cleared(out, "\n".join([_CLEARED, *lines]))


def _placed(conversation, dialect, said, insert, turn) -> _Insert | None:
    """An insert where its place is in a request now. None where it is out of view, or its place is gone."""
    session = conversation.session
    if not conversation.agentic:
        if insert.turn != turn:
            return None
    elif not any(session.shows_again(name) for name in insert.names):
        return None
    if insert.dialect == dialect.name:
        # A harness may leave out a message it had put in, or put in others.
        near = range(insert.at, max(-1, insert.at - _MOVED - 1), -1)
        for at in (*near, *range(insert.at + 1, insert.at + _MOVED + 1)):
            if at > len(said):
                continue
            behind = wire.landmark(said[at - 1]) if at else None
            if behind == insert.behind:
                return replace(insert, at=at)
    for name in insert.names if conversation.agentic else ():
        session.dropped(name)
    return None


def _places(conversation, turns, scan) -> list[int]:
    """Where a cut begins: the one that was made now, and the one that comes next.

    What lies ahead of them stays as it is, so a cache mark there lets the
    request that makes the cut read it. Given as the message that holds the
    first part to go, as the application counts its messages.
    """
    firsts = [*conversation.went[:1], conversation.holds]
    if firsts == [None]:
        return []
    at = {(("thought", p), True): p for p in scan.thoughts}
    at |= {(n, True): i.at for i in conversation.inserts for n in i.names}
    for k, segment in enumerate(turns, 1):
        for j, found in enumerate(segment.retrievals, 1):
            part_id = f"{conversation.thread_id}:{k}:retrieval:{j}"
            at[part_id, False] = found.slots[0].message
    return list(dict.fromkeys(at[first] for first in firsts if first in at))


def _went(conversation, turn) -> None:
    """Keep what an agent's plan took out of view, and what goes first with its next cut."""
    if conversation.agentic:
        conversation.went += turn.plan.decision["went"]
        conversation.holds = turn.plan.decision["holds"]


def _thought(conversation, scan, before: int) -> None:
    """Take in the reasoning that stands ahead of a message and was not seen as it was made."""
    if conversation.agentic:
        for place, tokens in scan.thoughts.items():
            if place < before:
                conversation.session.thought(place, tokens)
