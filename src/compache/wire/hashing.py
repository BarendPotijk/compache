"""Requests as hashes: what reasoning in one is bound to, and what the provider's cache reads of it."""

from __future__ import annotations

import hashlib
import json
from array import array
from dataclasses import dataclass
from operator import itemgetter
from typing import Any

from .marks import _blocks_of, _is_mark, _marked, _read, _unmarked
from .shapes import _BILLING


# -- what reasoning is bound to ----------------------------------------------------


def _hashed(value: Any) -> str:
    said = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    said = said.encode("utf-8", "surrogatepass")
    return hashlib.blake2b(said, digest_size=12).hexdigest()


def shape(body: dict) -> tuple[str, ...]:
    """What reasoning in a request is bound to, as hashes: one of its system prompt and tools, then one per message.

    Cache marks, Claude Code's billing line and tools that load only when asked for are left out.
    """
    system = _blocks_of(body.get("system"))
    if isinstance(system, list):
        system = [
            b
            for b in system
            if not (isinstance(b, dict) and str(b.get("text")).startswith(_BILLING))
        ]
    tools = [
        _unmarked(t)
        for t in body.get("tools") or ()
        # One that is only loaded once it is asked for is not there yet.
        if isinstance(t, dict) and not t.get("defer_loading")
    ]
    return (
        _hashed([system, tools]),
        *(
            _hashed({**_unmarked(m), "content": _blocks_of(m.get("content"))})
            for m in body["messages"]
        ),
    )


def changed(before: tuple, now: tuple) -> int | None:
    """The first message at which two `shape`s differ, 0 where the system prompt or tools do.

    None where the shorter is the start of the longer.
    """
    for k, (was, is_) in enumerate(zip(before, now)):
        if was != is_:
            return max(0, k - 1)
    return None


# -- what the provider's cache goes by ---------------------------------------------


def _told(value: Any) -> int:
    """A hash that tells one JSON value from another, its keys in the order they stand in.

    A cache goes by the bytes of a request, so the same keys in another order are another request.
    """
    kind = type(value)
    if kind is str:
        return hash(value)
    if kind is dict:
        try:
            # Most pieces hold nothing but words and numbers, and are hashed at once.
            return hash(tuple(value.items()))
        except TypeError:
            return hash(tuple([(key, _told(inner)) for key, inner in value.items()]))
    if kind is list or kind is tuple:
        return hash(tuple([_told(inner) for inner in value]))
    try:
        return hash((kind.__name__, value))
    except TypeError:
        return hash(repr(value))


@dataclass(frozen=True)
class Prefix:
    """A request as the provider's cache reads it: a running hash after each of its pieces.

    The pieces come in the order a cache goes by: what is set for the request, its tools, its
    instructions, then the conversation piece by piece. A change in one piece changes every hash
    from there on, so two requests read the same cache entry as far as their hashes agree. The
    hashes hold within one process, which is all they are compared in.
    """

    hashes: Any
    # How many pieces there are up to and including its settings, its tools and its instructions.
    opens: tuple
    # How many pieces the provider holds for the request that comes next: up to the last cache
    # mark, or where it needs none, all but what stands at the end for this request only.
    kept: int

    @property
    def conversation(self) -> bool:
        """Whether any of the conversation is among what the provider holds, beside what opens it."""
        return self.kept > self.opens[-1]

    def begins_with(self, before: Prefix) -> bool:
        """Whether this request begins with all that `before` left in the provider's cache."""
        at = before.kept - 1
        if at < 0:
            return True
        return at < len(self.hashes) and self.hashes[at] == before.hashes[at]

    def shared(self, other: Prefix) -> int:
        """How many pieces two requests begin with in common."""
        low, high = 0, min(len(self.hashes), len(other.hashes))
        while low < high:
            middle = (low + high + 1) // 2
            if self.hashes[middle - 1] == other.hashes[middle - 1]:
                low = middle
            else:
                high = middle - 1
        return low

    def parted(self, before: Prefix) -> str:
        """What of this request is the first thing to differ from the one before it, in words."""
        at = self.shared(before)
        names = ("the model or what is set for it", "the tools", "the instructions")
        # A tool more or less moves everything behind it: it is the tools that changed.
        ends = zip(names, self.opens, before.opens)
        return next(
            (name for name, mine, theirs in ends if at < max(mine, theirs)),
            "an earlier message",
        )

    def opened(self) -> list:
        """What opens it, as hashes, the most telling first: all of it, without its instructions, its settings alone."""
        return [self.hashes[end - 1] for end in reversed(self.opens)]


def prefix(
    dialect,
    body: dict,
    model: str | None = None,
    tail: int = 0,
    known: dict | None = None,
    ours: bool = False,
) -> Prefix:
    """A request as the provider's cache reads it.

    `model` is what it is asked of where the request does not say. `tail` is how many pieces at
    its end are there for this request only, such as an added note. `known` takes the hash of each
    piece by the object it was read from, and gives it back the next time: a request is read
    twice, as the application wrote it and as it goes out, and the two share most of their pieces.
    `ours` says that it goes out with a cache mark of ours at the end of its conversation, which
    a request as its application wrote it does not show.
    """
    settings, tools, said, instructions, told = dialect.cached(body, model)
    pieces = [(None, settings, False)]
    pieces += [(tool, _read(tool), False) for tool in tools]
    opens = (1, len(pieces), len(pieces) + instructions)
    pieces += said
    before = known or {}
    hashes, each, running = array("q"), [], 0
    marked, spoken = 0, opens[-1]
    for at, (source, value, aside) in enumerate(pieces, 1):
        piece = before.get(id(source))
        if piece is None:
            piece = _told(value)
        each.append(piece)
        running = hash((running, piece))
        hashes.append(running)
        if told and _marked(source):
            marked = at
        if not aside and at > spoken:
            spoken = at
    if known is not None and not known:
        known.update(zip(map(id, map(itemgetter(0), pieces)), each))
        # What is set for a request is read anew each time. The pieces are kept with the hashes,
        # so that no other object takes over the id() of one.
        del known[id(None)]
        known["pieces"] = pieces
    # A provider that is told what to cache holds a request up to its last mark, and nothing of
    # one without. One mark for the whole request stands on its last piece, and so does ours.
    if told and not ours and not _is_mark(body.get("cache_control")):
        kept = marked
    else:
        kept = spoken
    return Prefix(hashes, opens, max(0, min(kept, len(pieces) - tail)))
