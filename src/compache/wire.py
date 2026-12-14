"""Provider request and response shapes, read and rewritten as plain JSON.

compache decides per part of a conversation: a question, a retrieved text, an
answer. A provider's API speaks in messages, blocks and items. A dialect maps
one onto the other, in both directions, for the body of one endpoint:

    OpenAI Chat Completions   POST …/chat/completions
    Anthropic Messages        POST …/messages
    OpenAI Responses          POST …/responses
    Google Gemini             POST …/models/<model>:generateContent

Only text is ever replaced, and only in a copy: tool calls, images, thinking
blocks and everything a dialect does not know pass through as they came.
"""

from __future__ import annotations

import hashlib
import json
from array import array
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from operator import itemgetter
from typing import Any, Iterable, Iterator

__all__ = [
    "DIALECTS",
    "LeftAlone",
    "Reply",
    "Scan",
    "Slot",
    "TTLS",
    "TextStream",
    "cache_mark",
    "dialect_for",
    "has_cache_mark",
    "sse_events",
    "with_default_lifetime",
    "with_lifetime",
    "without_lifetime",
]

_CACHE = {"type": "ephemeral"}
# How a cache mark spells the lifetimes a provider can be asked for, by their seconds.
TTLS = {300: "5m", 3600: "1h"}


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


# -- what reasoning is bound to ----------------------------------------------------

# A line of Claude Code's that no model reads, and that may differ from call to call.
_BILLING = "x-anthropic-billing-header"


def _unmarked(value: Any) -> Any:
    return {k: v for k, v in value.items() if k != "cache_control"}


def _block(block: Any) -> Any:
    if not isinstance(block, dict):
        return block
    block = _unmarked(block)
    if isinstance(block.get("content"), list):
        # A result's own blocks may have marks too.
        block["content"] = [_block(b) for b in block["content"]]
    return block


def _blocks_of(content: Any) -> Any:
    """Content as the provider reads it: without cache marks, and a string as the one text it is."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [_block(b) for b in content] if isinstance(content, list) else content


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

# What says where to cache up to. It moves on with the conversation, and is no part of what is cached.
_MARKS = ("cache_control", "prompt_cache_breakpoint")
# What is set for a request beside its model that its provider's cache goes by, as OpenAI names them.
# How much it may answer, whether it streams and how it samples are no part of what is cached.
_CHAT_SETTINGS = (
    "prompt_cache_key",
    "service_tier",
    "parallel_tool_calls",
    "response_format",
    "reasoning_effort",
    "reasoning",
    "verbosity",
)
_RESPONSES_SETTINGS = (
    "prompt_cache_key",
    "service_tier",
    "parallel_tool_calls",
    "text",
)


def _read(piece: Any) -> Any:
    """A piece of a request as a provider's cache reads it: without marks, also on the pieces it holds."""
    if not isinstance(piece, dict):
        return piece
    held = piece.get("content")
    if isinstance(held, list):
        bare = {k: v for k, v in piece.items() if k not in _MARKS}
        return {**bare, "content": [_read(inner) for inner in held]}
    if "cache_control" in piece or "prompt_cache_breakpoint" in piece:
        return {k: v for k, v in piece.items() if k not in _MARKS}
    return piece


def _content(content: Any) -> Any:
    """Content as a cache reads it: a string is the one text it holds."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [_read(b) for b in content] if isinstance(content, list) else content


def _is_mark(value: Any) -> bool:
    """Whether a value is a cache mark. A request may hold the word with nothing behind it."""
    return isinstance(value, dict) and value.get("type") == _CACHE["type"]


def _marked(piece: Any) -> bool:
    """Whether a piece, or one that it holds, says to cache up to it."""
    if not isinstance(piece, dict):
        return False
    if _is_mark(piece.get("cache_control")):
        return True
    held = piece.get("content")
    return isinstance(held, list) and any(
        isinstance(inner, dict) and _is_mark(inner.get("cache_control"))
        for inner in held
    )


def _leading(said: list) -> int:
    """How many pieces at the start of what is said only instruct: they open the request."""
    return next((at for at, piece in enumerate(said) if not piece[2]), len(said))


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


def cache_mark(lifetime: float | None = None) -> dict:
    """A cache mark that asks for a lifetime in seconds, or for the provider's default."""
    if lifetime is None:
        return dict(_CACHE)
    if lifetime not in TTLS:
        raise ValueError(f"no cache mark asks for {lifetime:g} seconds")
    return {**_CACHE, "ttl": TTLS[lifetime]}


def _with_marks(body: Any, change, where=("system", "tools", "messages", "input")):
    """A request with `change` applied to every cache mark in it. The same object where none changed.

    Marks are looked for where one can stand: on the request, its instructions, tools and messages,
    and the pieces of those. What an application or a model wrote itself, such as a tool's schema
    or a call's arguments, may use the same word and is left alone.
    """
    pieces = ("content", "output", "function", "source")

    def within(value, keys):
        if isinstance(value, list):
            made = [within(inner, pieces) for inner in value]
            return made if any(a is not b for a, b in zip(made, value)) else value
        if not isinstance(value, dict):
            return value
        changed = {}
        mark = value.get("cache_control")
        if isinstance(mark, dict) and mark.get("type") == _CACHE["type"]:
            asked = change(mark)
            if asked != mark:
                changed["cache_control"] = asked
        for key in keys:
            inner = value.get(key)
            if isinstance(inner, (dict, list)):
                made = within(inner, pieces)
                if made is not inner:
                    changed[key] = made
        return {**value, **changed} if changed else value

    return within(body, where)


def _plain_mark(mark: dict) -> dict:
    return {key: value for key, value in mark.items() if key != "ttl"}


def with_lifetime(body: Any, lifetime: float) -> Any:
    """A request with every cache mark in it asking for this lifetime. What has none comes back as it is.

    All of them change: an entry with a longer lifetime may not follow one with
    a shorter, so one mark alone would be refused.
    """
    asked = cache_mark(lifetime)
    return _with_marks(body, lambda mark: {**mark, **asked})


def without_lifetime(body: Any) -> Any:
    """A request with every cache mark in it asking for the provider's default lifetime."""
    return _with_marks(body, _plain_mark)


def with_default_lifetime(body: Any) -> Any:
    """A request whose conversation is cached for the provider's default lifetime.

    What an application marks ahead of it, such as instructions that all its
    users share, keeps the lifetime the application chose.
    """
    return _with_marks(body, _plain_mark, ("messages", "input"))


def _header_marked(body: dict, mark: dict, spot, ahead) -> dict:
    """A request whose instructions and tools are cached as `mark` says, the conversation behind them as before.

    `ahead(path)` says whether a mark is one of theirs. Marks there already take
    `mark`'s lifetime. Where there are none, `spot(body, mark)` gives the path and
    value of a new one, unless the request holds four marks. A longer lifetime may
    come ahead of a shorter one, so nothing else has to change.
    """
    marks = _marks(body)
    found = [path for path in marks if ahead(path)]
    for path in found:
        path = (*path, "cache_control")
        body = put(body, path, {**get(body, path), **mark})
    if found or len(marks) + ("cache_control" in body) >= _MOST_MARKS:
        return body
    place = spot(body, mark)
    return body if place is None else put(body, *place)


def _marks_in(body: Any) -> int:
    """How many cache marks a request holds, or a part of one."""
    found: list = []

    def count(mark):
        found.append(mark)
        return mark

    _with_marks(body, count)
    return len(found)


def has_cache_mark(body: Any) -> bool:
    """Whether a request, or a part of one, holds a cache mark."""
    return bool(_marks_in(body))


def _marked_if_room(body: dict, mark: dict, mark_last) -> dict:
    """A request with a cache mark on its last piece, where it has room for one more.

    A request takes four marks, and an application may use them all. What it marked is then
    what a request after this one reads, so it goes out with those alone.
    """
    return body if _marks_in(body) >= _MOST_MARKS else mark_last(body, mark)


def _marked_before(body: dict, mark: dict, before, mark_last) -> dict:
    """A request with a cache mark on what stands before the question it ends on. The same request where nothing can take one."""
    head = before(body)
    if head is None:
        return body
    marked = mark_last(head, mark)
    if marked is head:
        return body
    rest = body["messages"][len(head["messages"]) :]
    return {**marked, "messages": [*marked["messages"], *rest]}


def _marked_at_end(
    body: dict,
    ahead: dict,
    said: dict,
    mark_last,
    beside: bool = False,
    told: dict | None = None,
) -> dict:
    """A request with a cache mark of ours at the end of its conversation. The same request where it takes none.

    An application may mark what opens its requests, its instructions and tools, and nothing
    behind them. Its conversation is then paid in full with every request, as with no mark at
    all, so it gets ours. A mark for the whole request stands at the end already, and a request
    takes four marks. A mark within the conversation is the application's own way of caching
    it: ours goes behind those only where `beside` says so, and not where one of them stands
    in its last message. `ahead` and `said` are what opens the request and its conversation,
    to count their marks in. Where ours goes behind those, `told["behind"]` is set, if `told` is given.
    """
    if _is_mark(body.get("cache_control")):
        return body
    within = _marks_in(said)
    if within + _marks_in(ahead) >= _MOST_MARKS:
        return body
    if within:
        last = list((said.get("messages") or ())[-1:])
        if not beside or _marks_in(last):
            return body
        if told is not None:
            told["behind"] = True
    return mark_last(body, _CACHE)


def _marks(body: Any) -> list[tuple]:
    """Where a request's cache marks are, in the order the provider reads them: its tools, then its messages."""
    found = []
    tools = body.get("tools")
    for i, tool in enumerate(tools if isinstance(tools, list) else ()):
        if isinstance(tool, dict) and tool.get("cache_control"):
            found.append(("tools", i))
    for key in ("system", "messages"):
        value = body.get(key)
        for i, item in enumerate(value if isinstance(value, list) else ()):
            if not isinstance(item, dict):
                continue
            if item.get("cache_control"):
                found.append((key, i))
            content = item.get("content")
            for j, piece in enumerate(content if isinstance(content, list) else ()):
                if isinstance(piece, dict) and piece.get("cache_control"):
                    found.append((key, i, "content", j))
    return found


# The most cache marks one request may hold.
_MOST_MARKS = 4


def _with_boundaries(body: dict, places, pieces) -> dict:
    """A request with a cache mark at the end of what comes ahead of each of these messages.

    A request that was cut still shares its start with the one before it. The
    provider looks for that only a little way back from each mark, so there has
    to be one. `pieces(message)` gives a message's content as pieces that can
    carry a mark, or None. The first place matters most.
    """
    placed: list = []
    for at in places:
        body = _with_boundary(body, at, pieces, placed)
    return body


def _with_boundary(body: dict, at: int, pieces, placed: list) -> dict:
    """A cache mark on the last block that can take one before message `at`, its path added to `placed`.

    Where four marks are in use, one goes first: one of two or more ahead of the conversation,
    else the earliest within it that is neither the last nor in `placed`.
    """
    found = _marks(body)
    used = len(found) + ("cache_control" in body)
    for i in range(min(at, len(body["messages"])) - 1, -1, -1):
        blocks = pieces(body["messages"][i])
        good = [
            j
            for j, block in enumerate(blocks or ())
            if isinstance(block, dict)
            and "thinking" not in str(block.get("type"))
            and not (block.get("type") == "text" and not block.get("text"))
        ]
        if good:
            break
    else:
        return body
    j = good[-1]
    here = ("messages", i, "content", j)
    if blocks[j].get("cache_control"):
        placed.append(here)
        return body
    # The mark copies the lifetime of the last one: a longer may not follow a shorter.
    mark = dict(get(body, found[-1])["cache_control"]) if found else dict(_CACHE)
    if used >= _MOST_MARKS:
        # One of two marks ahead of the conversation can go: the later one covers it.
        ahead = [path for path in found if path[0] in ("tools", "system")]
        ahead += [p for p in found if p[0] == "messages" and p[1] == 0]
        ahead = [path for path in ahead if path not in placed]
        others = [p for p in found[:-1] if p not in ahead and p not in placed]
        spare = ahead if len(ahead) > 1 else others
        if not spare:
            return body
        held = get(body, spare[0])
        bare = {k: v for k, v in held.items() if k != "cache_control"}
        body = put(body, spare[0], bare)
        blocks = pieces(body["messages"][i])
    marked = [*blocks]
    marked[j] = {**marked[j], "cache_control": mark}
    placed.append(here)
    return put(body, here[:3], marked)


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


def sse_events(chunks: Iterable[bytes]) -> Iterator[tuple[bytes, str | None, Any]]:
    """Server-sent events from a byte stream: each raw event, its name and its JSON data.

    Data that is not JSON, such as `[DONE]`, and comment lines come back with
    None for the data, so a caller can pass them on untouched.
    """
    pending = b""
    for chunk in chunks:
        pending += chunk
        while True:
            ends = [
                i for i in (pending.find(b"\n\n"), pending.find(b"\r\n\r\n")) if i >= 0
            ]
            if not ends:
                break
            cut = min(ends)
            size = 4 if pending[cut : cut + 4] == b"\r\n\r\n" else 2
            raw, pending = pending[: cut + size], pending[cut + size :]
            yield _event(raw)
    if pending:
        yield _event(pending)


def _event(raw: bytes) -> tuple[bytes, str | None, Any]:
    name, data = None, []
    for line in raw.decode("utf-8", "replace").splitlines():
        if line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if not data:
        return raw, name, None
    try:
        return raw, name, json.loads("\n".join(data))
    except ValueError:
        return raw, name, None


def sse_bytes(name: str | None, data: Any) -> bytes:
    """One server-sent event carrying JSON."""
    head = f"event: {name}\n" if name else ""
    return (head + "data: " + json.dumps(data, separators=(",", ":")) + "\n\n").encode()


class TextStream:
    """A reply as it streams: passed on as it comes, its text and usage read off.

    `feed` takes one server-sent event and returns the events to pass on now.
    `end` returns what is still owed when the provider's stream is over.
    `text` is the reply as the application has seen it. Every dialect builds on
    this, and sets `again` when the provider stopped only to call the tool
    named here: the caller then answers the calls in `ours`, sends `said` back,
    calls `next_round` and feeds the next stream into the same object. `over`
    says that nothing more will come, where the API has an event for that.
    """

    def __init__(self, dialect, tool: str | None = None):
        self.dialect, self.tool = dialect, tool
        self.usage: dict | None = None
        self.cost: float | None = None
        self.model: str | None = None
        self.reasons = False
        # Tool calls the application sees, and calls of our tool answered here.
        self.calls: list = []
        self.ours: list = []
        self.again = False
        self.finished = self.over = False
        self._shown = ""

    @property
    def text(self) -> str:
        return self._shown

    def _meter(self, data: dict) -> None:
        usage = self.dialect.stream_usage(data)
        if isinstance(usage, dict):
            self.usage = {**(self.usage or {}), **usage}
            self.cost = _cost(usage) if _cost(usage) is not None else self.cost

    def feed(self, raw: bytes, name: str | None, data: Any) -> list[bytes]:
        raise NotImplementedError

    def end(self) -> list[bytes]:
        return []

    def failed(self, status: int, error: dict) -> list[bytes]:
        """What ends a reply that cannot go on, as the API says so inside a stream."""
        return [sse_bytes(None, {"error": error})]

    def next_round(self) -> None:
        self.again, self.ours, self.calls = False, [], []
        self.finished = self.over = False


# Where a chat-completions message carries reasoning, as gateways and model makers name it.
_REASONING = (
    "reasoning_details",
    "reasoning_content",
    "reasoning",
    "thinking_blocks",
)


def _named(part: Any) -> str | None:
    """The name that a piece of reasoning goes by, which may be that of a call."""
    return part.get("id") if isinstance(part, dict) else None


def _joined(held: Any, more: Any) -> Any:
    """Reasoning that arrives piece by piece: text, or a list of blocks of it."""
    if isinstance(more, str):
        return (held or "") + more
    if not isinstance(more, list):
        return more
    blocks = list(held or ())
    for piece in more:
        if not isinstance(piece, dict):
            blocks.append(piece)
            continue
        last = blocks[-1] if blocks and isinstance(blocks[-1], dict) else None
        same = (
            last is not None
            and last.get("type") == piece.get("type")
            and last.get("index") == piece.get("index")
            and ("index" in piece or not last.get("signature"))
        )
        if not same:
            blocks.append(dict(piece))
            continue
        merged = dict(last)
        for key, value in piece.items():
            if key in ("text", "summary", "thinking") and isinstance(value, str):
                merged[key] = (merged.get(key) or "") + value
            elif value is not None:
                merged[key] = value
        blocks[-1] = merged
    return blocks


class OpenAIChat:
    """`POST /chat/completions`, as OpenAI and every compatible gateway serve it."""

    name = "openai-chat"
    # What a block of text in a result is called, beside blocks of something else.
    text_block = "text"
    suffixes = ("/chat/completions",)

    # -- request -----------------------------------------------------------

    @staticmethod
    def scan(body: dict) -> Scan:
        scan = Scan(model=body.get("model"), stream=body.get("stream") is True)
        scan.tools = list(body.get("tools") or ())
        system, messages = [], body["messages"]
        for i, message in enumerate(messages):
            role, base = message.get("role"), ("messages", i, "content")
            found = _text_parts(message.get("content"), base, ("text", "refusal"))
            if role in ("system", "developer"):
                system += [text for _, text in found]
                continue
            kind = {"user": "input", "assistant": "output"}.get(role, "retrieval")
            answers = role == "function" or bool(message.get("tool_call_id"))
            more: dict = {}
            if answers:
                scan.results.append(message.get("tool_call_id"))
                found = found or [(base, "")]
                more = _beside_text(message.get("content"), base)
            scan.slots += [
                Slot(kind, path, text, i, i, answers=answers, **more)
                for path, text in found
            ]
            calls = message.get("tool_calls") or message.get("function_call")
            if role == "assistant" and any(message.get(k) for k in _REASONING):
                # A gateway may say the same in two of them. Enclosed, it is longer than it was.
                sizes = {k: len(json.dumps(message.get(k) or "")) for k in _REASONING}
                enclosed = max(sizes["reasoning_details"], sizes["thinking_blocks"])
                plain = max(sizes["reasoning_content"], sizes["reasoning"])
                scan.thoughts[i] = max(
                    16, enclosed // 6 if enclosed > 2 else plain // 4
                )
            if role == "assistant" and not calls and not any(text for _, text in found):
                scan.slots.append(Slot("output", base, "", i, i, closes=True))
        scan.system = "\n\n".join(system)
        scan.awaiting = bool(messages) and messages[-1].get("role") != "assistant"
        return scan

    @staticmethod
    def waits_for_tools(body: dict) -> bool:
        """Whether the last thing said is a tool call whose result has not come in."""
        said = [
            m
            for m in body.get("messages") or ()
            if m.get("role") not in ("system", "developer")
        ]
        return bool(said) and bool(
            said[-1].get("tool_calls") or said[-1].get("function_call")
        )

    @staticmethod
    def tool_names(body: dict) -> set:
        return {(t.get("function") or {}).get("name") for t in body.get("tools") or ()}

    @staticmethod
    def cached(body: dict, model: str | None = None) -> tuple:
        """What a cache goes by, in its order: what is set, the tools, then what is said.

        What is said comes as one piece to a message: what it was read from, how a cache reads
        it, and whether it only instructs. Then how many of those pieces are the instructions
        that open the request, and whether the provider has to be told what to cache.
        """
        named = body.get("model") or model
        settings = [named, *(body.get(key) for key in _CHAT_SETTINGS)]
        told = "claude" in str(named) or "anthropic" in str(named)
        if told:
            # Claude reads its conversation anew where the choice of tools changes.
            settings.append(body.get("tool_choice"))
        said = [
            (
                message,
                {**_read(message), "content": _content(message.get("content"))}
                if isinstance(message, dict)
                else message,
                instructs(message),
            )
            for message in body.get("messages") or ()
        ]
        return settings, body.get("tools") or (), said, _leading(said), told

    @staticmethod
    def _mark_last(body: dict, mark: dict) -> dict:
        """The request with a cache mark on the last piece of its last message."""
        if not body.get("messages"):
            return body
        at = len(body["messages"]) - 1
        content = body["messages"][at].get("content")
        if isinstance(content, str) and content:
            parts = [{"type": "text", "text": content, "cache_control": mark}]
        elif isinstance(content, list) and content and isinstance(content[-1], dict):
            parts = [*content[:-1], {**content[-1], "cache_control": mark}]
        else:
            return body
        return put(body, ("messages", at, "content"), parts)

    @classmethod
    def pinned(cls, body: dict) -> dict:
        """The request with a cache mark for the whole request put on its last piece instead.

        What is added after it then stays out of what is cached: a note must
        not be cached, because the next request will not carry it.
        """
        if "cache_control" not in body:
            return body
        rest = {k: v for k, v in body.items() if k != "cache_control"}
        return cls._mark_last(rest, body["cache_control"])

    @classmethod
    def with_note(cls, body: dict, text: str) -> dict:
        """The request with `text` at its end, for this request only."""
        body = cls.pinned(body)
        return {
            **body,
            "messages": [*body["messages"], {"role": "user", "content": text}],
        }

    @classmethod
    def with_cache_mark(
        cls,
        body: dict,
        beside: bool = False,
        told: dict | None = None,
        anew: bool = False,
    ) -> dict:
        """Mark the end of the conversation as cacheable, for a model that has to be told.

        `beside` says to do so behind marks the application set within its conversation too,
        and `told` learns where that was done. `anew` says that the application asks its
        latest question in other words next time: what stands before it is marked instead.
        """
        model = str(body.get("model") or "")
        if "claude" not in model and "anthropic" not in model:
            return body
        messages = body.get("messages") or ()
        lead = next(
            (at for at, m in enumerate(messages) if not instructs(m)), len(messages)
        )
        ahead = {"tools": body.get("tools"), "messages": messages[:lead]}
        said = {"messages": messages[lead:]}
        mark = cls._mark_last
        if anew:
            mark = partial(
                _marked_before, before=cls.before_question, mark_last=cls._mark_last
            )
        return _marked_at_end(body, ahead, said, mark, beside, told)

    @staticmethod
    def before_question(body: dict) -> dict | None:
        """The request without the question it ends on, and what follows that. None where nothing stands before it."""
        messages = body.get("messages") or ()
        at = max(
            (at for at, m in enumerate(messages) if m.get("role") == "user"),
            default=None,
        )
        if not at:
            return None
        return {**body, "messages": list(messages[:at])}

    @staticmethod
    def with_header_lifetime(body: dict, lifetime: float) -> dict:
        """The request with its instructions and tools cached for a lifetime of their own."""
        model = str(body.get("model") or "")
        if "claude" not in model and "anthropic" not in model:
            return body
        opening = 0
        for message in body["messages"]:
            if message.get("role") not in ("system", "developer"):
                break
            opening += 1

        def spot(body, mark):
            for i in range(opening):
                content = body["messages"][i].get("content")
                if isinstance(content, str) and content:
                    content = [{"type": "text", "text": content}]
                if isinstance(content, list) and content:
                    last = {**content[-1], "cache_control": mark}
                    return ("messages", i, "content"), [*content[:-1], last]
            return None

        def ahead(path):
            return path[0] == "tools" or (path[0] == "messages" and path[1] < opening)

        return _header_marked(body, cache_mark(lifetime), spot, ahead)

    @staticmethod
    def said_so_far(body: dict) -> list:
        """The conversation, as the list that grows with every request."""
        return body["messages"]

    @staticmethod
    def reasoned(message: dict) -> str | None:
        """What the reasoning in a message is known by. None where it holds none."""
        if message.get("role") != "assistant":
            return None
        found = {k: message[k] for k in _REASONING if message.get(k)}
        return _hashed(found) if found else None

    @staticmethod
    def without_thoughts(body: dict, places) -> tuple[dict, list]:
        """The request without the reasoning in some messages, and the places that are gone with it."""
        messages = list(body["messages"])
        for i in places:
            kept = {k: v for k, v in messages[i].items() if k not in _REASONING}
            messages[i] = kept
        return {**body, "messages": messages}, []

    @staticmethod
    def with_inserted(body: dict, at: int, extra: list) -> dict:
        """The request with messages of our own put in at place `at` of the conversation."""
        said = body["messages"]
        return {**body, "messages": [*said[:at], *extra, *said[at:]]}

    @staticmethod
    def with_boundaries(body: dict, places) -> dict:
        """The request with a cache mark ahead of each message at `places`, for a model that has to be told."""
        model = str(body.get("model") or "")
        if "claude" not in model and "anthropic" not in model:
            return body

        def pieces(message):
            content = message.get("content")
            if isinstance(content, str):
                return [{"type": "text", "text": content}] if content else None
            return content

        return _with_boundaries(body, places, pieces)

    @staticmethod
    def fetched(said: dict, results: dict) -> list:
        """Our own tool's calls in the reply `said` and their results, as messages of the conversation."""
        message = said["choices"][0]["message"]
        calls = [
            call
            for call in message.get("tool_calls") or ()
            if call.get("id") in results
        ]
        # What has a name or a signature is in the application's own message, and may be there once
        # only, unless it belongs to one of these calls.
        plain = ("reasoning_content", "reasoning")
        reasoned = {k: message[k] for k in plain if message.get(k)}
        named = [
            part
            for part in message.get("reasoning_details") or ()
            if isinstance(part, dict) and part.get("id") in results
        ]
        if named:
            reasoned["reasoning_details"] = named
        return [
            {"role": "assistant", "content": None, "tool_calls": calls, **reasoned},
            *(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": results[call["id"]],
                }
                for call in calls
            ),
        ]

    @staticmethod
    def again(body: dict, limit: int) -> dict | None:
        """The same request with next to no output, which reads what it left in the cache."""
        out = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
        key = (
            "max_completion_tokens" if "max_completion_tokens" in out else "max_tokens"
        )
        out[key] = limit
        return out

    @staticmethod
    def with_tool(body: dict, tool: dict, instructions: str = "") -> dict:
        """The request with one more tool, and how to use it at the end of the system prompt.

        Every dialect takes `tool` in this API's form, `{"type": "function", "function": ...}`.
        """
        if not instructions:
            return {**body, "tools": [*(body.get("tools") or ()), tool]}
        messages = list(body["messages"])
        for i, message in enumerate(messages):
            if message.get("role") in ("system", "developer"):
                content = message.get("content")
                if isinstance(content, str):
                    said = f"{content}\n\n{instructions}"
                else:
                    said = [*(content or ()), {"type": "text", "text": instructions}]
                messages[i] = {**message, "content": said}
                break
        else:
            messages.insert(0, {"role": "system", "content": instructions})
        return {
            **body,
            "tools": [*(body.get("tools") or ()), tool],
            "messages": messages,
        }

    @staticmethod
    def schema(body: dict) -> dict | None:
        fmt = body.get("response_format")
        if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
            found = (fmt.get("json_schema") or {}).get("schema")
            return found if isinstance(found, dict) else None
        return None

    @staticmethod
    def with_schema(body: dict, schema: dict) -> dict:
        return put(body, ("response_format", "json_schema", "schema"), schema)

    @staticmethod
    def without_schema(body: dict) -> dict:
        """The request free to answer in plain text."""
        return {k: v for k, v in body.items() if k != "response_format"}

    @staticmethod
    def after_tools(body: dict, said: dict, results: dict) -> dict:
        """The request that answers the tool calls of the reply `said`, with `results` by call ID."""
        message = said["choices"][0]["message"]
        turn = {
            "role": "assistant",
            "content": message.get("content"),
            "tool_calls": message["tool_calls"],
            # Some models only go on from their reasoning.
            **{k: message[k] for k in _REASONING if message.get(k)},
        }
        answers = [
            {"role": "tool", "tool_call_id": call_id, "content": text}
            for call_id, text in results.items()
        ]
        return {**body, "messages": [*body["messages"], turn, *answers]}

    @classmethod
    def follow_up(cls, body: dict, answer: str | None, text: str, limit: int) -> dict:
        """The conversation continued past its answer by one short user message.

        A keep-warm ping is this with a full stop and one token of output: it
        reads what the answer's request left in the cache and adds the answer,
        where the request has room for the mark that takes.
        """
        out = {
            k: v
            for k, v in body.items()
            if k not in ("stream", "stream_options", "cache_control")
        }
        # Without an answer the request ends on one already.
        added = [] if answer is None else [{"role": "assistant", "content": answer}]
        out["messages"] = [*body["messages"], *added]
        model = str(body.get("model") or "")
        if "claude" in model or "anthropic" in model:
            mark = body.get("cache_control") or _CACHE
            out = _marked_if_room(out, mark, cls._mark_last)
        out["messages"] = [*out["messages"], {"role": "user", "content": text}]
        key = (
            "max_completion_tokens" if "max_completion_tokens" in out else "max_tokens"
        )
        out[key] = limit
        return out

    # -- response ----------------------------------------------------------

    @staticmethod
    def reply(body: dict) -> Reply:
        message = body["choices"][0]["message"]
        reply = Reply(
            usage=body.get("usage"),
            model=body.get("model"),
            cost=_cost(body.get("usage")),
            cut=body["choices"][0].get("finish_reason") == "length",
        )
        reply.reasons = any(message.get(k) for k in _REASONING)
        if isinstance(message.get("content"), str):
            reply.text = message["content"]
            reply.paths = [("choices", 0, "message", "content")]
        for call in message.get("tool_calls") or ():
            function = call.get("function") or {}
            reply.calls.append(
                {
                    "id": call.get("id"),
                    "name": function.get("name"),
                    "arguments": _arguments(function.get("arguments")),
                }
            )
        return reply

    @staticmethod
    def without_tool(body: dict, name: str) -> dict:
        """A response without its calls of the tool `name`."""
        choice = body["choices"][0]
        message = dict(choice["message"])
        calls = message.pop("tool_calls", None) or ()
        kept = [c for c in calls if (c.get("function") or {}).get("name") != name]
        if kept:
            message["tool_calls"] = kept
        elif choice.get("finish_reason") == "tool_calls":
            choice = {**choice, "finish_reason": "stop"}
        gone = {c.get("id") for c in calls} - {c.get("id") for c in kept}
        if any(_named(part) in gone for part in message.get("reasoning_details") or ()):
            # What belongs to a call goes where that call is.
            message["reasoning_details"] = [
                part
                for part in message["reasoning_details"]
                if _named(part) not in gone
            ]
        return {
            **body,
            "choices": [{**choice, "message": message}, *body["choices"][1:]],
        }

    @staticmethod
    def prune(body: dict) -> dict:
        return body

    # -- streams -----------------------------------------------------------

    @staticmethod
    def stream_usage(data: dict) -> dict | None:
        return data.get("usage")

    class Stream(TextStream):
        """A chat-completions stream, with calls of one tool taken out and answered unseen."""

        def __init__(self, dialect, tool=None):
            super().__init__(dialect, tool)
            self._calls: dict[int, dict] = {}
            self._mine: set[int] = set()
            # Calls by the number the application sees: they count from nought.
            self._out: dict[int, int] = {}
            self._round = ""
            self._thought: dict = {}
            self._last: dict | None = None

        def feed(self, raw, name, data):
            if self.again:
                # The provider stopped for our tool. What ends this stream is not passed on.
                if isinstance(data, dict):
                    self._meter(data)
                return []
            if not isinstance(data, dict):
                self.over = self.over or b"[DONE]" in raw
                return [raw]
            self._meter(data)
            self.model = data.get("model") or self.model
            choices = data.get("choices") or ()
            if not choices:
                return [raw]
            self._last = data
            choice = choices[0]
            delta = dict(choice.get("delta") or {})
            changed = False
            for key in _REASONING:
                if delta.get(key):
                    self.reasons = True
                    self._thought[key] = _joined(self._thought.get(key), delta[key])
            fragments = delta.get("tool_calls") or ()
            for call in fragments:
                index, function = call.get("index", 0), call.get("function") or {}
                seen = self._calls.setdefault(
                    index, {"id": None, "name": None, "arguments": "", "more": {}}
                )
                named = ("index", "id", "type", "function")
                seen["more"].update({k: v for k, v in call.items() if k not in named})
                seen["id"] = call.get("id") or seen["id"]
                seen["name"] = function.get("name") or seen["name"]
                seen["arguments"] += function.get("arguments") or ""
                if self.tool is not None and seen["name"] == self.tool:
                    self._mine.add(index)
            if fragments:
                kept = []
                for call in fragments:
                    index = call.get("index", 0)
                    if index in self._mine:
                        continue
                    number = self._out.setdefault(index, len(self._out))
                    kept.append(call if number == index else {**call, "index": number})
                if kept != list(fragments):
                    changed = True
                    delta.pop("tool_calls")
                    if kept:
                        delta["tool_calls"] = kept
            mine = {self._calls[i]["id"] for i in self._mine}
            details = delta.get("reasoning_details")
            if isinstance(details, list) and any(_named(p) in mine for p in details):
                changed = True
                delta.pop("reasoning_details")
                others = [part for part in details if _named(part) not in mine]
                if others:
                    delta["reasoning_details"] = others
            if isinstance(delta.get("content"), str):
                self._shown += delta["content"]
                self._round += delta["content"]
            reason = choice.get("finish_reason")
            if reason is not None:
                self.finished = True
                calls = sorted(self._calls.items())
                self.calls = [c for i, c in calls if i not in self._mine]
                self.ours = [
                    {"id": c["id"], "arguments": _arguments(c["arguments"])}
                    for i, c in calls
                    if i in self._mine
                ]
                if self.ours and not self.calls:
                    self.again = True
                    return []
            if not changed:
                return [raw]
            if not delta and reason is None and "usage" not in data:
                return []
            event = {**data, "choices": [{**choice, "delta": delta}, *choices[1:]]}
            return [sse_bytes(name, event)]

        def end(self):
            if not self.again or self._last is None:
                return []
            # Our tool was called and no further round could follow: close the reply as it stands.
            choice = {"index": 0, "delta": {}, "finish_reason": "stop"}
            closing = {k: v for k, v in self._last.items() if k != "usage"}
            return [
                sse_bytes(None, {**closing, "choices": [choice]}),
                b"data: [DONE]\n\n",
            ]

        def next_round(self):
            super().next_round()
            self._calls, self._mine, self._round = {}, set(), ""
            self._out, self._thought = {}, {}

        @property
        def said(self) -> dict:
            calls = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                    **c["more"],
                }
                for _, c in sorted(self._calls.items())
            ]
            message: dict = {"role": "assistant", "content": self._round or None}
            message |= self._thought
            if calls:
                message["tool_calls"] = calls
            return {"choices": [{"message": message}]}


class Anthropic:
    """`POST /messages`, the Anthropic Messages API, and the same on Google's Vertex AI."""

    name = "anthropic"
    text_block = "text"
    suffixes = ("/messages", ":rawPredict", ":streamRawPredict")

    @staticmethod
    def scan(body: dict) -> Scan:
        if body.get("thread"):
            # A message thread: the provider keeps the conversation, its tools and its marks, and
            # a request carries only what is new. Nothing here may be changed.
            raise LeftAlone("the conversation is kept by the provider")
        scan = Scan(model=body.get("model"), stream=body.get("stream") is True)
        scan.tools = list(body.get("tools") or ())
        system = [t for _, t in _text_parts(body.get("system"), ("system",))]
        messages = body["messages"]
        for i, message in enumerate(messages):
            content, base = message.get("content"), ("messages", i, "content")
            if message.get("role") == "system":
                # An instruction given in the middle of the conversation. Nobody said it.
                system += [t for _, t in _text_parts(content, base)]
                continue
            mine = "input" if message.get("role") == "user" else "output"
            if isinstance(content, str):
                scan.slots.append(
                    Slot(
                        mine, base, content, i, closes=mine == "output" and not content
                    )
                )
                continue
            said = called = False
            for j, block in enumerate(content or ()):
                if not isinstance(block, dict):
                    continue
                kind = str(block.get("type"))
                called = called or kind.endswith("tool_use")
                if mine == "output" and "thinking" in kind:
                    held = block.get("signature") or block.get("data") or ""
                    size = len(block.get("thinking") or "") // 4
                    size = max(size, _enclosed(held, 960, 2.3))
                    scan.thoughts[i] = scan.thoughts.get(i, 0) + size
                if kind == "text" and isinstance(block.get("text"), str):
                    scan.slots.append(Slot(mine, (*base, j, "text"), block["text"], i))
                    said = said or bool(block["text"])
                elif kind == "tool_result":
                    scan.results.append(block.get("tool_use_id"))
                    at, held = (*base, j, "content"), block.get("content")
                    more = _beside_text(held, at)
                    for path, text in _text_parts(held, at) or [(at, "")]:
                        scan.slots.append(
                            Slot(
                                "retrieval", path, text, i, (i, j), answers=True, **more
                            )
                        )
            if mine == "output" and not said and not called:
                scan.slots.append(Slot("output", base, "", i, closes=True))
        scan.system = "\n\n".join(system)
        spoken = [m for m in messages if m.get("role") != "system"]
        scan.awaiting = bool(spoken) and spoken[-1].get("role") == "user"
        return scan

    @classmethod
    def waits_for_tools(cls, body: dict) -> bool:
        at = cls._last_said(body)
        content = None if at is None else body["messages"][at].get("content")
        return isinstance(content, list) and any(
            str(b.get("type")).endswith("tool_use")
            for b in content
            if isinstance(b, dict)
        )

    @staticmethod
    def tool_names(body: dict) -> set:
        return {t.get("name") for t in body.get("tools") or ()}

    @staticmethod
    def cached(body: dict, model: str | None = None) -> tuple:
        """What the cache goes by: what is set, the tools, the instructions and the conversation block by block."""
        config = body.get("output_config")
        config = config if isinstance(config, dict) else {}
        settings = [
            body.get("model") or model,
            *(body.get(key) for key in ("thinking", "speed", "tool_choice")),
            *(config.get(key) for key in ("effort", "format")),
        ]
        system = body.get("system")
        if isinstance(system, str):
            system = [{"type": "text", "text": system}] if system else []
        system = [
            b
            for b in system or ()
            if not (isinstance(b, dict) and str(b.get("text")).startswith(_BILLING))
        ]
        # A tool that is only loaded once it is asked for is not in what the model reads yet.
        tools = [
            t
            for t in body.get("tools") or ()
            if not (isinstance(t, dict) and t.get("defer_loading"))
        ]
        said: list = [(block, _read(block), True) for block in system]
        for message in body.get("messages") or ():
            if not isinstance(message, dict):
                said.append((message, message, False))
                continue
            role, content = message.get("role"), message.get("content")
            aside = instructs(message)
            if isinstance(content, list):
                said += [(block, [role, _read(block)], aside) for block in content]
            elif isinstance(content, str):
                # A string is the one text block it holds.
                text = {"type": "text", "text": content}
                said.append((message, [role, text], aside))
            else:
                said.append((message, [role, content], aside))
        return settings, tools, said, len(system), True

    @staticmethod
    def _blocks(content: Any) -> list:
        if isinstance(content, str):
            return [{"type": "text", "text": content}] if content else []
        return list(content or ())

    @staticmethod
    def _last_said(body: dict) -> int | None:
        """Where the last message that somebody said is: an instruction may follow it."""
        said = [
            i
            for i, m in enumerate(body.get("messages") or ())
            if m.get("role") != "system"
        ]
        return said[-1] if said else None

    @classmethod
    def _mark_last(cls, body: dict, mark: dict) -> dict:
        at = cls._last_said(body)
        if at is None:
            return body
        blocks = cls._blocks(body["messages"][at].get("content"))
        if (
            not blocks
            or not isinstance(blocks[-1], dict)
            or "thinking" in blocks[-1].get("type", "")
        ):
            return body
        blocks[-1] = {**blocks[-1], "cache_control": mark}
        return put(body, ("messages", at, "content"), blocks)

    @classmethod
    def pinned(cls, body: dict) -> dict:
        """The request with a cache mark for the whole request put on its last block instead."""
        if "cache_control" not in body:
            return body
        rest = {k: v for k, v in body.items() if k != "cache_control"}
        return cls._mark_last(rest, body["cache_control"])

    @classmethod
    def with_note(cls, body: dict, text: str) -> dict:
        body = cls.pinned(body)
        at = cls._last_said(body)
        blocks = [
            *cls._blocks(body["messages"][at].get("content")),
            {"type": "text", "text": text},
        ]
        return put(body, ("messages", at, "content"), blocks)

    @classmethod
    def with_cache_mark(
        cls,
        body: dict,
        beside: bool = False,
        told: dict | None = None,
        anew: bool = False,
    ) -> dict:
        ahead = {"tools": body.get("tools"), "system": body.get("system")}
        said = {"messages": body.get("messages")}
        mark = cls._mark_last
        if anew:
            mark = partial(
                _marked_before, before=cls.before_question, mark_last=cls._mark_last
            )
        return _marked_at_end(body, ahead, said, mark, beside, told)

    @classmethod
    def before_question(cls, body: dict) -> dict | None:
        """The request without the question it ends on. None where nothing stands before it."""
        at = cls._last_said(body)
        messages = body.get("messages") or ()
        if not at or messages[at].get("role") != "user":
            return None
        return {**body, "messages": list(messages[:at])}

    said_so_far = OpenAIChat.said_so_far
    with_inserted = OpenAIChat.with_inserted

    @staticmethod
    def _thinks(block: Any) -> bool:
        return isinstance(block, dict) and "thinking" in str(block.get("type"))

    @classmethod
    def reasoned(cls, message: dict) -> str | None:
        content = message.get("content")
        if message.get("role") != "assistant" or not isinstance(content, list):
            return None
        found = [_unmarked(b) for b in content if cls._thinks(b)]
        return _hashed(found) if found else None

    @classmethod
    def without_thoughts(cls, body: dict, places) -> tuple[dict, list]:
        messages = list(body["messages"])
        for i in places:
            kept = [b for b in messages[i]["content"] if not cls._thinks(b)]
            # A message that held nothing else has to say something.
            kept = kept or [{"type": "text", "text": "\u2026"}]
            messages[i] = {**messages[i], "content": kept}
        return {**body, "messages": messages}, []

    @staticmethod
    def with_header_lifetime(body: dict, lifetime: float) -> dict:
        def spot(body, mark):
            system = body.get("system")
            if isinstance(system, str) and system:
                block = {"type": "text", "text": system, "cache_control": mark}
                return ("system",), [block]
            if isinstance(system, list) and system:
                return ("system", len(system) - 1, "cache_control"), mark
            tools = body.get("tools")
            if isinstance(tools, list) and tools:
                return ("tools", len(tools) - 1, "cache_control"), mark
            return None

        def ahead(path):
            return path[0] in ("tools", "system")

        return _header_marked(body, cache_mark(lifetime), spot, ahead)

    @classmethod
    def with_boundaries(cls, body: dict, places) -> dict:
        return _with_boundaries(body, places, lambda m: cls._blocks(m.get("content")))

    @staticmethod
    def fetched(said: dict, results: dict) -> list:
        calls = [
            {k: v for k, v in b.items() if k != "cache_control"}
            for b in said.get("content") or ()
            if b.get("type") == "tool_use" and b.get("id") in results
        ]
        answers = [
            {
                "type": "tool_result",
                "tool_use_id": call["id"],
                "content": results[call["id"]],
            }
            for call in calls
        ]
        return [
            {"role": "assistant", "content": calls},
            {"role": "user", "content": answers},
        ]

    @staticmethod
    def again(body: dict, limit: int) -> dict | None:
        thinking = body.get("thinking")
        if isinstance(thinking, dict) and thinking.get("budget_tokens"):
            # A thinking budget must fit under the output limit, so no short request is possible.
            return None
        out = {k: v for k, v in body.items() if k != "stream"}
        out["max_tokens"] = limit
        return out

    @staticmethod
    def with_tool(body: dict, tool: dict, instructions: str = "") -> dict:
        function = tool["function"]
        named = {
            "name": function["name"],
            "description": function["description"],
            "input_schema": function["parameters"],
        }
        if not instructions:
            return {**body, "tools": [*(body.get("tools") or ()), named]}
        system = body.get("system")
        if isinstance(system, list):
            said: Any = [*system, {"type": "text", "text": instructions}]
        else:
            said = f"{system}\n\n{instructions}" if system else instructions
        return {**body, "tools": [*(body.get("tools") or ()), named], "system": said}

    @staticmethod
    def schema(body: dict) -> dict | None:
        fmt = (body.get("output_config") or {}).get("format")
        if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
            return fmt.get("schema") if isinstance(fmt.get("schema"), dict) else None
        return None

    @staticmethod
    def with_schema(body: dict, schema: dict) -> dict:
        return put(body, ("output_config", "format", "schema"), schema)

    @staticmethod
    def without_schema(body: dict) -> dict:
        config = body.get("output_config")
        if not isinstance(config, dict) or "format" not in config:
            return body
        rest = {k: v for k, v in config.items() if k != "format"}
        out = {k: v for k, v in body.items() if k != "output_config"}
        return {**out, "output_config": rest} if rest else out

    @staticmethod
    def after_tools(body: dict, said: dict, results: dict) -> dict:
        answers = [
            {"type": "tool_result", "tool_use_id": call_id, "content": text}
            for call_id, text in results.items()
        ]
        turn = {"role": "assistant", "content": said["content"]}
        return {
            **body,
            "messages": [*body["messages"], turn, {"role": "user", "content": answers}],
        }

    @classmethod
    def follow_up(
        cls, body: dict, answer: str | None, text: str, limit: int
    ) -> dict | None:
        thinking = body.get("thinking")
        if isinstance(thinking, dict) and thinking.get("budget_tokens"):
            # A thinking budget must fit under the output limit, so no short request is possible.
            return None
        out = {k: v for k, v in body.items() if k not in ("stream", "cache_control")}
        # Without an answer the request ends on one already.
        added = [] if answer is None else [{"role": "assistant", "content": answer}]
        out["messages"] = [*body["messages"], *added]
        # The answer is the last thing worth caching: the short message after it is not.
        out = _marked_if_room(out, body.get("cache_control") or _CACHE, cls._mark_last)
        out["messages"] = [*out["messages"], {"role": "user", "content": text}]
        out["max_tokens"] = limit
        return out

    @staticmethod
    def reply(body: dict) -> Reply:
        reply = Reply(
            usage=body.get("usage"),
            model=body.get("model"),
            cost=_cost(body.get("usage")),
            cut=body.get("stop_reason") == "max_tokens",
        )
        texts = []
        for j, block in enumerate(body.get("content") or ()):
            if block.get("type") == "text":
                texts.append(block.get("text") or "")
                reply.paths.append(("content", j, "text"))
            elif block.get("type") == "tool_use":
                reply.calls.append(
                    {
                        "id": block.get("id"),
                        "name": block.get("name"),
                        "arguments": _arguments(block.get("input")),
                    }
                )
            elif "thinking" in str(block.get("type")):
                reply.reasons = True
        reply.text = "\n\n".join(texts)
        return reply

    @staticmethod
    def without_tool(body: dict, name: str) -> dict:
        kept = [
            b
            for b in body.get("content") or ()
            if not (b.get("type") == "tool_use" and b.get("name") == name)
        ]
        out = {**body, "content": kept}
        if body.get("stop_reason") == "tool_use" and not any(
            b.get("type") == "tool_use" for b in kept
        ):
            out["stop_reason"] = "end_turn"
        return out

    @staticmethod
    def prune(body: dict) -> dict:
        """A response without text blocks that are empty: a later request may not carry one."""
        content = body.get("content") or ()
        kept = [
            b for b in content if not (b.get("type") == "text" and not b.get("text"))
        ]
        return (
            body if len(kept) == len(content) or not kept else {**body, "content": kept}
        )

    @staticmethod
    def stream_usage(data: dict) -> dict | None:
        if data.get("type") == "message_start":
            return (data.get("message") or {}).get("usage")
        return data.get("usage") if data.get("type") == "message_delta" else None

    class Stream(TextStream):
        """A Messages stream. Blocks of one tool are taken out, and empty text blocks never start."""

        def __init__(self, dialect, tool=None):
            super().__init__(dialect, tool)
            self._blocks: dict[int, dict] = {}
            self._mine: set[int] = set()
            self._out: dict[int, int] = {}
            self._next = 0
            self._texts: list[str] = []
            self._rounds = 0

        @property
        def text(self) -> str:
            return "\n\n".join(self._texts)

        def _index(self, index: int) -> int:
            if index not in self._out:
                self._out[index] = self._next
                self._next += 1
            return self._out[index]

        def _text(self, index: int, shown: str) -> list[bytes]:
            """Events that show `shown` as text of block `index`, opening the block if this is its first."""
            if not shown:
                return []
            block, out = self._blocks[index], []
            if "at" not in block:
                block["at"] = len(self._texts)
                self._texts.append("")
                start = {
                    "type": "content_block_start",
                    "index": self._index(index),
                    "content_block": {"type": "text", "text": ""},
                }
                out.append(sse_bytes("content_block_start", start))
            self._texts[block["at"]] += shown
            block["shown"] = block.get("shown", "") + shown
            event = {
                "type": "content_block_delta",
                "index": self._index(index),
                "delta": {"type": "text_delta", "text": shown},
            }
            out.append(sse_bytes("content_block_delta", event))
            return out

        def feed(self, raw, name, data):
            if not isinstance(data, dict):
                return [raw]
            self._meter(data)
            kind = data.get("type")
            if self.again:
                return []
            if kind == "message_start":
                self.model = (data.get("message") or {}).get("model") or self.model
                return [] if self._rounds else [raw]
            index = data.get("index")
            if kind == "content_block_start":
                block = dict(data.get("content_block") or {})
                self.reasons = self.reasons or "thinking" in str(block.get("type"))
                self._blocks[index] = {
                    "block": block,
                    "json": "",
                    "type": block.get("type"),
                }
                if (
                    self.tool is not None
                    and block.get("type") == "tool_use"
                    and block.get("name") == self.tool
                ):
                    self._mine.add(index)
                    return []
                if block.get("type") == "text":
                    # Opened once it has something to show.
                    return self._text(index, block.get("text") or "")
                at = self._index(index)
                return (
                    [raw] if at == index else [sse_bytes(name, {**data, "index": at})]
                )
            if kind == "content_block_delta":
                block, delta = self._blocks.get(index), data.get("delta") or {}
                if block is None:
                    return [raw]
                if delta.get("type") == "input_json_delta":
                    block["json"] += delta.get("partial_json") or ""
                elif delta.get("type") == "thinking_delta":
                    block["block"]["thinking"] = block["block"].get("thinking", "") + (
                        delta.get("thinking") or ""
                    )
                elif delta.get("type") == "signature_delta":
                    block["block"]["signature"] = delta.get("signature")
                if index in self._mine:
                    return []
                if delta.get("type") == "text_delta":
                    return self._text(index, delta.get("text") or "")
                at = self._index(index)
                return (
                    [raw] if at == index else [sse_bytes(name, {**data, "index": at})]
                )
            if kind == "content_block_stop":
                block = self._blocks.get(index)
                if block is None:
                    return [raw]
                if index in self._mine:
                    return []
                if block["type"] == "text":
                    if "at" not in block:
                        # Nothing of it was shown, so it never opened.
                        return []
                    return [sse_bytes(name, {**data, "index": self._index(index)})]
                at = self._index(index)
                return (
                    [raw] if at == index else [sse_bytes(name, {**data, "index": at})]
                )
            if kind == "message_delta":
                self.finished = True
                tools = [
                    (i, b)
                    for i, b in sorted(self._blocks.items())
                    if b["type"] == "tool_use"
                ]
                self.calls = [
                    {
                        "id": b["block"].get("id"),
                        "name": b["block"].get("name"),
                        "arguments": _arguments(b["json"]),
                    }
                    for i, b in tools
                    if i not in self._mine
                ]
                self.ours = [
                    {"id": b["block"].get("id"), "arguments": _arguments(b["json"])}
                    for i, b in tools
                    if i in self._mine
                ]
                if self.ours and not self.calls:
                    self.again = True
                    self._ending = data
                    return []
                return [raw]
            self.over = self.over or kind == "message_stop"
            return [raw]

        def failed(self, status, error):
            said = {"type": "error", "error": {"type": "api_error", **error}}
            return [sse_bytes("error", said)]

        def end(self):
            if not self.again:
                return []
            closing = {
                **self._ending,
                "delta": {
                    **(self._ending.get("delta") or {}),
                    "stop_reason": "end_turn",
                },
            }
            return [
                sse_bytes("message_delta", closing),
                sse_bytes("message_stop", {"type": "message_stop"}),
            ]

        def next_round(self):
            super().next_round()
            self._blocks, self._mine, self._out = {}, set(), {}
            self._rounds += 1

        @property
        def said(self) -> dict:
            """What the model said in this round, as the content of an assistant message."""
            content = []
            for _, entry in sorted(self._blocks.items()):
                block = dict(entry["block"])
                if entry["type"] == "text":
                    if not entry.get("shown"):
                        continue
                    block["text"] = entry["shown"]
                elif str(entry["type"]).endswith("tool_use") and entry["json"]:
                    # The provider's own tools too, such as its web search.
                    block["input"] = _arguments(entry["json"])
                content.append(block)
            return {"content": content}


# Calls that the application itself has to make. Others, such as a web search, the provider makes.
_CLIENT_CALLS = {
    "function_call",
    "custom_tool_call",
    "local_shell_call",
    "shell_call",
    "apply_patch_call",
    "computer_call",
}


class OpenAIResponses:
    """`POST /responses`, with the conversation sent in full on every request."""

    name = "openai-responses"
    text_block = "input_text"
    suffixes = ("/responses",)

    @staticmethod
    def _items(body: dict) -> list:
        items = body.get("input")
        return (
            [{"role": "user", "content": items}]
            if isinstance(items, str)
            else list(items or ())
        )

    @staticmethod
    def scan(body: dict) -> Scan:
        if body.get("previous_response_id") or body.get("conversation"):
            # The provider holds the history. There is nothing here to decide on.
            raise LeftAlone("the conversation is kept by the provider")
        scan = Scan(model=body.get("model"), stream=body.get("stream") is True)
        scan.tools = list(body.get("tools") or ())
        system = (
            [body["instructions"]] if isinstance(body.get("instructions"), str) else []
        )
        items = body.get("input")
        if isinstance(items, str):
            scan.slots.append(Slot("input", ("input",), items, 0))
            scan.system = "\n\n".join(system)
            return scan
        last = None
        for i, item in enumerate(items or ()):
            kind = item.get("type", "message")
            if kind == "message":
                role, base = item.get("role"), ("input", i, "content")
                found = _text_parts(
                    item.get("content"), base, ("input_text", "output_text", "text")
                )
                if role in ("system", "developer"):
                    system += [text for _, text in found]
                    continue
                mine = "input" if role == "user" else "output"
                scan.slots += [Slot(mine, path, text, i) for path, text in found]
                if mine == "output" and not any(text for _, text in found):
                    # Tool calls are items of their own here, so an empty message is an empty answer.
                    scan.slots.append(Slot("output", base, "", i, closes=True))
                last = role
            elif kind.endswith("_call_output"):
                # A function's, a custom tool's, a shell's: what it returned is under `output`.
                base = ("input", i, "output")
                scan.results.append(item.get("call_id"))
                found = _text_parts(
                    item.get("output"), base, ("input_text", "output_text", "text")
                )
                if kind == "shell_call_output" and isinstance(item.get("output"), list):
                    found = [
                        ((*base, j, "stdout"), part["stdout"])
                        for j, part in enumerate(item["output"])
                        if isinstance(part, dict)
                        and isinstance(part.get("stdout"), str)
                    ]
                more = {}
                if kind != "shell_call_output":
                    types = ("input_text", "output_text", "text")
                    more = _beside_text(item.get("output"), base, types)
                scan.slots += [
                    Slot("retrieval", path, text, i, i, answers=True, **more)
                    for path, text in found or [(base, "")]
                ]
                last = "tool"
            elif kind in _CLIENT_CALLS or (kind.endswith("_call") and last != "tool"):
                last = "call"
            elif kind == "reasoning":
                held = item.get("encrypted_content") or ""
                scan.thoughts[i] = _enclosed(held, 1850, 10)
            elif kind == "additional_tools":
                # Codex gives its tools this way, ahead of everything that is said.
                scan.tools += item.get("tools") or ()
            elif kind == "item_reference":
                # Part of the history is at the provider, and only its name is here.
                raise LeftAlone("the conversation is kept by the provider")
        scan.system = "\n\n".join(system)
        scan.awaiting = last in ("user", "tool")
        return scan

    @classmethod
    def waits_for_tools(cls, body: dict) -> bool:
        items = cls._items(body)
        return bool(items) and items[-1].get("type") in _CLIENT_CALLS

    @staticmethod
    def tool_names(body: dict) -> set:
        return {t.get("name") for t in body.get("tools") or ()}

    @classmethod
    def cached(cls, body: dict, model: str | None = None) -> tuple:
        """What the cache goes by: what is set, the tools, the instructions and the conversation item by item."""
        reasoning = body.get("reasoning")
        settings = [
            body.get("model") or model,
            *(body.get(key) for key in _RESPONSES_SETTINGS),
            reasoning.get("effort") if isinstance(reasoning, dict) else reasoning,
        ]
        instructions = body.get("instructions")
        said = [(instructions, instructions, True)] if instructions else []
        said += [(item, _read(item), instructs(item)) for item in cls._items(body)]
        return settings, body.get("tools") or (), said, _leading(said), False

    @classmethod
    def with_note(cls, body: dict, text: str) -> dict:
        return {**body, "input": [*cls._items(body), {"role": "user", "content": text}]}

    # OpenAI caches a request's start without being told: this, `with_header_lifetime` and
    # `with_boundaries` leave a request as it is.
    @staticmethod
    def with_cache_mark(
        body: dict,
        beside: bool = False,
        told: dict | None = None,
        anew: bool = False,
    ) -> dict:
        return body

    @staticmethod
    def with_header_lifetime(body: dict, lifetime: float) -> dict:
        return body

    @classmethod
    def said_so_far(cls, body: dict) -> list:
        return cls._items(body)

    @classmethod
    def without_thoughts(cls, body: dict, places) -> tuple[dict, list]:
        gone, kept, alone = sorted(places), [], False
        for i, item in enumerate(cls._items(body)):
            kind = item.get("type", "message")
            if kind == "reasoning":
                alone = i in gone
                if alone:
                    continue
            elif kind.endswith("_call") or item.get("role") == "assistant":
                # What was said after reasoning is only taken with it, under the name it was given then.
                if alone and "id" in item:
                    item = {k: v for k, v in item.items() if k != "id"}
            else:
                alone = False
            kept.append(item)
        return {**body, "input": kept}, gone

    @classmethod
    def with_inserted(cls, body: dict, at: int, extra: list) -> dict:
        said = cls._items(body)
        return {**body, "input": [*said[:at], *extra, *said[at:]]}

    @classmethod
    def without_calls(cls, body: dict, call_ids) -> dict:
        """The request without these tool calls and what they returned, whole items only.

        Reasoning that led to nothing that is left goes with them: the API takes reasoning
        only with what it led to. Nothing else is changed, so the reasoning after them stays.
        """
        gone = set(call_ids)

        def taken(item) -> bool:
            kind = str(item.get("type", "")) if isinstance(item, dict) else ""
            return item.get("call_id") in gone and kind.endswith(
                ("_call", "_call_output")
            )

        items = [item for item in cls._items(body) if not taken(item)]
        kept = []
        for k, item in enumerate(items):
            if isinstance(item, dict) and item.get("type") == "reasoning":
                after = items[k + 1] if k + 1 < len(items) else None
                kind = (
                    str(after.get("type", "message")) if isinstance(after, dict) else ""
                )
                leads = kind.endswith("_call") or (
                    kind == "message" and after.get("role") == "assistant"
                )
                if not leads:
                    continue
            kept.append(item)
        return {**body, "input": kept}

    @classmethod
    def with_cleared(cls, body: dict, text: str) -> dict:
        """The request with `text`, which says what was left out of it, as a developer message at its end."""
        said = {"type": "input_text", "text": text}
        last = {"type": "message", "role": "developer", "content": [said]}
        return {**body, "input": [*cls._items(body), last]}

    @staticmethod
    def with_boundaries(body: dict, places) -> dict:
        return body

    @staticmethod
    def fetched(said: dict, results: dict) -> list:
        # Without the IDs it was made under: nothing has to be looked up or paired with reasoning.
        calls = [
            {k: v for k, v in item.items() if k not in ("id", "status")}
            for item in said.get("output") or ()
            if item.get("type") == "function_call" and item.get("call_id") in results
        ]
        return [
            *calls,
            *(
                {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": results[call["call_id"]],
                }
                for call in calls
            ),
        ]

    @staticmethod
    def again(body: dict, limit: int) -> dict | None:
        out = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
        # The API takes no limit under sixteen tokens.
        out["max_output_tokens"] = max(16, limit)
        return out

    @staticmethod
    def with_tool(body: dict, tool: dict, instructions: str = "") -> dict:
        named = {"type": "function", **tool["function"]}
        out = {**body, "tools": [*(body.get("tools") or ()), named]}
        if instructions:
            said = body.get("instructions")
            out["instructions"] = f"{said}\n\n{instructions}" if said else instructions
        return out

    @staticmethod
    def schema(body: dict) -> dict | None:
        fmt = (body.get("text") or {}).get("format")
        if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
            return fmt.get("schema") if isinstance(fmt.get("schema"), dict) else None
        return None

    @staticmethod
    def with_schema(body: dict, schema: dict) -> dict:
        return put(body, ("text", "format", "schema"), schema)

    @staticmethod
    def without_schema(body: dict) -> dict:
        text = body.get("text")
        if not isinstance(text, dict) or "format" not in text:
            return body
        rest = {k: v for k, v in text.items() if k != "format"}
        out = {k: v for k, v in body.items() if k != "text"}
        return {**out, "text": rest} if rest else out

    @classmethod
    def after_tools(cls, body: dict, said: dict, results: dict) -> dict:
        answers = [
            {"type": "function_call_output", "call_id": call_id, "output": text}
            for call_id, text in results.items()
        ]
        output = list(said.get("output") or ())
        if body.get("store") is False:
            # Nothing of it is kept at the provider, so reasoning only goes back where it is enclosed.
            output = [
                item
                for item in output
                if item.get("type") != "reasoning" or item.get("encrypted_content")
            ]
        return {**body, "input": [*cls._items(body), *output, *answers]}

    @classmethod
    def follow_up(cls, body: dict, answer: str, text: str, limit: int) -> dict:
        out = {k: v for k, v in body.items() if k != "stream"}
        out["input"] = [
            *cls._items(body),
            {"role": "assistant", "content": answer},
            {"role": "user", "content": text},
        ]
        # The API takes no limit under sixteen tokens.
        out["max_output_tokens"] = max(16, limit)
        return out

    @classmethod
    def reply(cls, body: dict) -> Reply:
        reply = Reply(
            usage=body.get("usage"),
            model=body.get("model"),
            cost=_cost(body.get("usage")),
            cut=(body.get("incomplete_details") or {}).get("reason")
            == "max_output_tokens",
        )
        texts = []
        for i, item in enumerate(body.get("output") or ()):
            if item.get("type") == "message":
                for j, part in enumerate(item.get("content") or ()):
                    if part.get("type") == "output_text":
                        texts.append(part.get("text") or "")
                        reply.paths.append(("output", i, "content", j, "text"))
            elif item.get("type") in _CLIENT_CALLS:
                reply.calls.append(cls._call(item))
            elif item.get("type") == "reasoning":
                reply.reasons = True
        reply.text = "\n\n".join(texts)
        return reply

    @staticmethod
    def _call(item: dict) -> dict:
        if item.get("type") == "function_call":
            arguments = _arguments(item.get("arguments"))
        else:
            # What it is to do stands under a name of its own for every kind.
            known = ("type", "id", "call_id", "status", "name")
            arguments = {k: v for k, v in item.items() if k not in known}
        return {
            "id": item.get("call_id"),
            "name": item.get("name") or item.get("type"),
            "arguments": arguments,
        }

    @staticmethod
    def without_tool(body: dict, name: str) -> dict:
        kept: list = []
        thoughts: list = []
        led = False
        for item in body.get("output") or ():
            if item.get("type") == "reasoning":
                # Reasoning that led to our call and to nothing else goes with it.
                kept += [] if led else thoughts
                thoughts, led = [item], False
            elif item.get("type") == "function_call" and item.get("name") == name:
                led = True
            else:
                kept += [*thoughts, item]
                thoughts, led = [], False
        return {**body, "output": kept + ([] if led else thoughts)}

    @staticmethod
    def prune(body: dict) -> dict:
        return body

    @staticmethod
    def stream_usage(data: dict) -> dict | None:
        if data.get("type") in ("response.completed", "response.incomplete"):
            return (data.get("response") or {}).get("usage")
        return None

    class Stream(TextStream):
        """A Responses stream. Items of one tool are taken out, and the reply goes on without them.

        A reply's closing event repeats every item it held, so once one is taken
        out, that event is rebuilt from the items passed on. Reasoning is held
        back until it shows what it led to: an application may not be given
        reasoning without what followed it.
        """

        _ENDS = ("response.completed", "response.incomplete", "response.failed")

        def __init__(self, dialect, tool=None):
            super().__init__(dialect, tool)
            self._items: dict[int, dict] = {}
            self._mine: set[int] = set()
            self._out: dict[int, int] = {}
            self._held: list[tuple] = []
            # Whether what is held back led to a call of our tool.
            self._led = False
            self._passed: list[dict] = []
            self._next = self._number = self._rounds = 0
            self._edited = False
            self._ending: dict = {}
            self._begun: dict = {}
            # The piece of text that came last.
            self._piece: tuple | None = None

        def _pass(self, raw, name, data) -> bytes:
            """An event for the application: as it came, or numbered anew once something was left out."""
            number = self._number
            self._number += 1
            changed = {}
            if "sequence_number" in data and data["sequence_number"] != number:
                changed["sequence_number"] = number
            index = data.get("output_index")
            if index is not None:
                if index not in self._out:
                    self._out[index] = self._next
                    self._next += 1
                if self._out[index] != index:
                    changed["output_index"] = self._out[index]
            if data.get("type") == "response.output_item.done":
                self._passed.append(data.get("item") or {})
            if data.get("type") in self._ENDS and self._edited:
                whole = {**(data.get("response") or {}), "output": self._passed}
                changed["response"] = whole
            return sse_bytes(name, {**data, **changed}) if changed else raw

        def _release(self) -> list[bytes]:
            held, self._held, self._led = self._held, [], False
            return [self._pass(*event) for event in held]

        def feed(self, raw, name, data):
            if not isinstance(data, dict):
                return [] if self.again else [raw]
            self._meter(data)
            if self.again:
                return []
            kind, index = data.get("type"), data.get("output_index")
            if kind in (
                "response.created",
                "response.in_progress",
                "response.queued",
            ):
                self._begun = data.get("response") or {}
                self.model = self._begun.get("model") or self.model
                return [] if self._rounds else [self._pass(raw, name, data)]
            if kind == "response.output_item.added":
                item = data.get("item") or {}
                if (
                    self.tool is not None
                    and item.get("type") == "function_call"
                    and item.get("name") == self.tool
                ):
                    self._mine.add(index)
                    self._edited = self._led = True
                    return []
                if item.get("type") == "reasoning" and self._led:
                    # What came before it led to our call and to nothing else.
                    self._held, self._led = [], False
                return [*self._release(), self._pass(raw, name, data)]
            if kind == "response.output_item.done":
                item = data.get("item") or {}
                self._items[index] = item
                if index in self._mine:
                    return []
                if item.get("type") == "reasoning":
                    self.reasons = True
                    if self.tool is not None:
                        self._held.append((raw, name, data))
                        return []
                if item.get("type") in _CLIENT_CALLS:
                    self.calls.append(self.dialect._call(item))
            elif index in self._mine:
                return []
            if kind == "response.output_text.delta" and data.get("delta"):
                piece = (self._rounds, index, data.get("content_index"))
                if self._shown and piece != self._piece:
                    self._shown += "\n\n"
                self._piece = piece
                self._shown += data["delta"]
            if kind in self._ENDS:
                self.finished = kind != "response.failed"
                self.over = True
                self.ours = [
                    self.dialect._call(self._items[i])
                    for i in sorted(self._mine)
                    if i in self._items
                ]
                if self.ours and not self.calls and self.finished:
                    self.again, self._ending = True, data
                    # What led to our call is no part of what the application saw.
                    self._held = []
                    return []
                if self._led:
                    self._held = []
                return [*self._release(), self._pass(raw, name, data)]
            return [self._pass(raw, name, data)]

        def end(self):
            if not self.again:
                return []
            closing = {**self._ending, "type": "response.completed"}
            return [self._pass(b"", "response.completed", closing)]

        def failed(self, status, error):
            code = error.get("code") or error.get("type") or str(status)
            said = {"code": str(code), "message": str(error.get("message") or status)}
            whole = {**self._begun, "status": "failed", "error": said}
            whole["output"] = self._passed
            event = {"type": "response.failed", "response": whole}
            event["sequence_number"] = self._number
            return [sse_bytes("response.failed", event)]

        def next_round(self):
            super().next_round()
            self._items, self._mine, self._out = {}, set(), {}
            self._led = False
            self._rounds += 1

        @property
        def said(self) -> dict:
            return {"output": [item for _, item in sorted(self._items.items())]}


# What Gemini takes in place of a signature for a call that it did not make where it stands.
_UNSIGNED = "skip_thought_signature_validator"


class Gemini:
    """`POST …/models/<model>:generateContent` and its streaming twin."""

    name = "gemini"
    suffixes = (":generateContent", ":streamGenerateContent")

    @staticmethod
    def scan(body: dict) -> Scan:
        scan = Scan()
        instruction = (
            body.get("systemInstruction") or body.get("system_instruction") or {}
        )
        scan.system = "\n\n".join(
            p["text"]
            for p in instruction.get("parts") or ()
            if isinstance(p.get("text"), str)
        )
        scan.tools = list(body.get("tools") or ())
        contents = body["contents"]
        for i, content in enumerate(contents):
            mine = "output" if content.get("role") == "model" else "input"
            parts = content.get("parts") or ()
            if mine == "output" and not any(
                p.get("functionCall") or (p.get("text") and not p.get("thought"))
                for p in parts
            ):
                scan.slots.append(
                    Slot("output", ("contents", i, "parts"), "", i, closes=True)
                )
            for j, part in enumerate(parts):
                base = ("contents", i, "parts", j)
                if isinstance(part.get("text"), str) and not part.get("thought"):
                    scan.slots.append(Slot(mine, (*base, "text"), part["text"], i))
                elif isinstance(part.get("functionResponse"), dict):
                    answer = part["functionResponse"].get("response")
                    text = (
                        answer
                        if isinstance(answer, str)
                        else json.dumps(answer, ensure_ascii=False)
                    )
                    scan.results.append(part["functionResponse"].get("id"))
                    scan.slots.append(
                        Slot(
                            "retrieval",
                            (*base, "functionResponse", "response"),
                            text,
                            i,
                            answers=True,
                            stays=bool(part["functionResponse"].get("parts")),
                        )
                    )
        scan.awaiting = bool(contents) and contents[-1].get("role") != "model"
        return scan

    @staticmethod
    def waits_for_tools(body: dict) -> bool:
        contents = body.get("contents") or ()
        parts = (contents[-1].get("parts") or ()) if contents else ()
        return any("functionCall" in p or "function_call" in p for p in parts)

    @staticmethod
    def tool_names(body: dict) -> set:
        return {
            d.get("name")
            for t in body.get("tools") or ()
            for d in t.get("functionDeclarations")
            or t.get("function_declarations")
            or ()
        }

    @staticmethod
    def cached(body: dict, model: str | None = None) -> tuple:
        """What the cache goes by: what is set, the tools, the instructions and the conversation part by part."""
        settings = [
            model,
            body.get("cachedContent") or body.get("cached_content"),
            body.get("toolConfig") or body.get("tool_config"),
        ]
        instruction = body.get("systemInstruction") or body.get("system_instruction")
        said: list = [(instruction, instruction, True)] if instruction else []
        for content in body.get("contents") or ():
            parts = content.get("parts") if isinstance(content, dict) else None
            if isinstance(parts, list):
                said += [(part, [content.get("role"), part], False) for part in parts]
            else:
                said.append((content, content, False))
        return settings, body.get("tools") or (), said, int(bool(instruction)), False

    @staticmethod
    def text_value(path: tuple, text: str) -> Any:
        """What to write at `path` for replacement text: a tool's response stays an object."""
        return {"output": text} if path[-1] == "response" else text

    @staticmethod
    def with_note(body: dict, text: str) -> dict:
        at = len(body["contents"]) - 1
        parts = [*(body["contents"][at].get("parts") or ()), {"text": text}]
        return put(body, ("contents", at, "parts"), parts)

    # Gemini caches a request's start without being told and takes no cache marks: this,
    # `with_header_lifetime` and `with_boundaries` leave a request as it is.
    @staticmethod
    def with_cache_mark(
        body: dict,
        beside: bool = False,
        told: dict | None = None,
        anew: bool = False,
    ) -> dict:
        return body

    @staticmethod
    def with_header_lifetime(body: dict, lifetime: float) -> dict:
        return body

    @staticmethod
    def without_thoughts(body: dict, places) -> tuple[dict, list]:
        # What a part carries of it has to stay with the part.
        return body, []

    @staticmethod
    def said_so_far(body: dict) -> list:
        return body["contents"]

    @staticmethod
    def with_inserted(body: dict, at: int, extra: list) -> dict:
        said = body["contents"]
        return {**body, "contents": [*said[:at], *extra, *said[at:]]}

    @staticmethod
    def with_boundaries(body: dict, places) -> dict:
        return body

    @classmethod
    def fetched(cls, said: dict, results: dict) -> list:
        parts = cls._parts(said)
        made = [(p, key) for p, key in cls._keyed(parts) if key in results]
        calls = [part for part, _ in made]
        if any(p.get("thoughtSignature") for p in parts) and calls:
            # The first call of a step has to carry one, and that may have been another's.
            calls[0] = {"thoughtSignature": _UNSIGNED, **calls[0]}
        return [
            {"role": "model", "parts": calls},
            {"role": "user", "parts": cls._answers(made, results)},
        ]

    @staticmethod
    def _keyed(parts) -> list[tuple]:
        """The parts that call a tool, each with what its call goes by: its ID, or its name and number."""
        found: list = []
        count: Counter = Counter()
        for part in parts:
            call = part.get("functionCall")
            if not isinstance(call, dict):
                continue
            name = call.get("name")
            count[name] += 1
            number = f"{name}:{count[name]}" if count[name] > 1 else name
            found.append((part, call.get("id") or number))
        return found

    @staticmethod
    def _answers(made, results: dict) -> list:
        answers = []
        for part, key in made:
            call = part["functionCall"]
            answer = {"name": call.get("name"), "response": {"output": results[key]}}
            if call.get("id"):
                answer["id"] = call["id"]
            answers.append({"functionResponse": answer})
        return answers

    @staticmethod
    def _signed(kept: list, gone: list) -> list:
        """Parts with the signature of what was taken out on the first call that stays, which must have one."""
        signs = [p["thoughtSignature"] for p in gone if p.get("thoughtSignature")]
        first = next((i for i, p in enumerate(kept) if p.get("functionCall")), None)
        if not signs or first is None or kept[first].get("thoughtSignature"):
            return kept
        signed = {**kept[first], "thoughtSignature": signs[0]}
        return [*kept[:first], signed, *kept[first + 1 :]]

    @classmethod
    def again(cls, body: dict, limit: int) -> dict | None:
        name, config = cls._config(body)
        return {**body, name: {**config, "maxOutputTokens": limit}}

    @staticmethod
    def with_tool(body: dict, tool: dict, instructions: str = "") -> dict:
        function = tool["function"]

        def plain(schema):
            # Gemini's schema dialect has no additionalProperties, length limits or minimum.
            if isinstance(schema, dict):
                dropped = ("additionalProperties", "minLength", "maxLength", "minimum")
                return {k: plain(v) for k, v in schema.items() if k not in dropped}
            return schema

        declared = {
            "name": function["name"],
            "description": function["description"],
            "parameters": plain(function["parameters"]),
        }
        tools = [*(body.get("tools") or ()), {"functionDeclarations": [declared]}]
        if not instructions:
            return {**body, "tools": tools}
        key = (
            "system_instruction"
            if "system_instruction" in body
            else "systemInstruction"
        )
        parts = [*((body.get(key) or {}).get("parts") or ()), {"text": instructions}]
        return {**body, "tools": tools, key: {**(body.get(key) or {}), "parts": parts}}

    @staticmethod
    def _config(body: dict) -> tuple[str, dict]:
        key = "generation_config" if "generation_config" in body else "generationConfig"
        return key, dict(body.get(key) or {})

    @classmethod
    def schema(cls, body: dict) -> dict | None:
        config = cls._config(body)[1]
        for key in (
            "responseJsonSchema",
            "response_json_schema",
            "responseSchema",
            "response_schema",
        ):
            if isinstance(config.get(key), dict):
                return config[key]
        return None

    @classmethod
    def with_schema(cls, body: dict, schema: dict) -> dict:
        name, config = cls._config(body)
        for key in (
            "responseJsonSchema",
            "response_json_schema",
            "responseSchema",
            "response_schema",
        ):
            if isinstance(config.get(key), dict):
                return {**body, name: {**config, key: schema}}
        return body

    @classmethod
    def without_schema(cls, body: dict) -> dict:
        name, config = cls._config(body)
        shaped = (
            "responseJsonSchema",
            "response_json_schema",
            "responseSchema",
            "response_schema",
            "responseMimeType",
            "response_mime_type",
        )
        if not any(key in config for key in shaped):
            return body
        return {**body, name: {k: v for k, v in config.items() if k not in shaped}}

    @classmethod
    def after_tools(cls, body: dict, said: dict, results: dict) -> dict:
        made = [(p, key) for p, key in cls._keyed(cls._parts(said)) if key in results]
        answers = cls._answers(made, results)
        turn = said["candidates"][0]["content"]
        return {
            **body,
            "contents": [*body["contents"], turn, {"role": "user", "parts": answers}],
        }

    @classmethod
    def follow_up(cls, body: dict, answer: str, text: str, limit: int) -> dict:
        name, config = cls._config(body)
        return {
            **body,
            "contents": [
                *body["contents"],
                {"role": "model", "parts": [{"text": answer}]},
                {"role": "user", "parts": [{"text": text}]},
            ],
            name: {**config, "maxOutputTokens": limit},
        }

    @staticmethod
    def _parts(body: dict) -> list:
        candidates = body.get("candidates") or ()
        return (
            list((candidates[0].get("content") or {}).get("parts") or ())
            if candidates
            else []
        )

    @classmethod
    def reply(cls, body: dict) -> Reply:
        candidates = body.get("candidates") or ({},)
        reply = Reply(
            usage=body.get("usageMetadata"),
            model=body.get("modelVersion"),
            cut=candidates[0].get("finishReason") == "MAX_TOKENS",
        )
        texts, parts = [], cls._parts(body)
        for j, part in enumerate(parts):
            if isinstance(part.get("text"), str) and not part.get("thought"):
                texts.append(part["text"])
                reply.paths.append(("candidates", 0, "content", "parts", j, "text"))
        for part, key in cls._keyed(parts):
            reply.calls.append(cls._call(part["functionCall"], key))
        reply.text = "\n\n".join(texts)
        return reply

    @staticmethod
    def _call(call: dict, key) -> dict:
        arguments = _arguments(call.get("args"))
        return {"id": key, "name": call.get("name"), "arguments": arguments}

    @classmethod
    def without_tool(cls, body: dict, name: str) -> dict:
        kept, gone = [], []
        for part in cls._parts(body):
            ours = (part.get("functionCall") or {}).get("name") == name
            (gone if ours else kept).append(part)
        path = ("candidates", 0, "content", "parts")
        return put(body, path, cls._signed(kept, gone))

    @staticmethod
    def prune(body: dict) -> dict:
        return body

    @staticmethod
    def stream_usage(data: dict) -> dict | None:
        return data.get("usageMetadata")

    class Stream(TextStream):
        """A Gemini stream, with calls of one tool taken out and answered unseen."""

        def __init__(self, dialect, tool=None):
            super().__init__(dialect, tool)
            self._round: list[dict] = []
            self._last: dict = {}
            # Parts that were taken out, until a call that stays carries their signature.
            self._gone: list[dict] = []

        def feed(self, raw, name, data):
            if not isinstance(data, dict):
                return [] if self.again else [raw]
            self._meter(data)
            self.model = data.get("modelVersion") or self.model
            if self.again:
                return []
            parts = self.dialect._parts(data)
            kept, mine = [], []
            for part in parts:
                call = (part.get("functionCall") or {}).get("name")
                ours = self.tool is not None and call == self.tool
                (mine if ours else kept).append(part)
                if isinstance(part.get("text"), str) and not part.get("thought"):
                    self._shown += part["text"]
            before = len(self.dialect._keyed(self._round))
            self._round += parts
            for part, key in self.dialect._keyed(self._round)[before:]:
                made = self.dialect._call(part["functionCall"], key)
                ours = self.tool is not None and made["name"] == self.tool
                (self.ours if ours else self.calls).append(made)
            candidates = data.get("candidates") or ()
            ends = bool(candidates and candidates[0].get("finishReason"))
            if ends:
                self.finished = True
                if self.ours and not self.calls:
                    self.again, self._last = True, data
                    return []
            self._gone += mine
            signed = self.dialect._signed(kept, self._gone)
            if any(part.get("functionCall") for part in kept):
                # Only the first call of a reply has to have one.
                self._gone = []
            if not mine and signed is kept:
                return [raw]
            if not kept and not ends:
                return []
            path = ("candidates", 0, "content", "parts")
            return [sse_bytes(name, put(data, path, signed))]

        def failed(self, status, error):
            said = {"code": status, "message": str(error.get("message") or status)}
            return [sse_bytes(None, {"error": {**said, **error}})]

        def end(self):
            if not self.again:
                return []
            path = ("candidates", 0, "content", "parts")
            return [sse_bytes(None, put(self._last, path, [{"text": ""}]))]

        def next_round(self):
            super().next_round()
            self._round, self._gone = [], []

        @property
        def said(self) -> dict:
            content = {"role": "model", "parts": self._round}
            return {"candidates": [{"content": content}]}


DIALECTS = (OpenAIChat, Anthropic, OpenAIResponses, Gemini)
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


def instructs(message: Any) -> bool:
    """Whether nobody said a message: it gives instructions, and may be there for one request only."""
    return isinstance(message, dict) and message.get("role") in ("system", "developer")


def dialect_for(path: str):
    """The dialect of a request path, or None for an endpoint compache leaves alone."""
    path = path.split("?", 1)[0].rstrip("/")
    if path.endswith("awPredict") and (
        "/publishers/anthropic/" not in path or model_of(path) == "count-tokens"
    ):
        # Vertex AI has models of others under the same name, and asks for a count that way too.
        return None
    for dialect in DIALECTS:
        if path.endswith(dialect.suffixes):
            return dialect
    return None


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


def model_of(path: str) -> str | None:
    """The model a path names, as Gemini's and Vertex AI's do."""
    _, found, rest = path.partition("/models/")
    # Vertex AI puts the date of a model's version behind an @.
    return rest.partition(":")[0].partition("@")[0] or None if found else None


def streams(path: str) -> bool:
    """Whether a path alone says that its reply streams, as Gemini's does."""
    return ":streamGenerateContent" in path or ":streamRawPredict" in path


def set_text(dialect, body: dict, path: tuple, text: str) -> dict:
    """`body` with the text at `path` replaced."""
    value = dialect.text_value(path, text) if hasattr(dialect, "text_value") else text
    return put(body, path, value)
