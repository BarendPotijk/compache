"""Cache marks: making, finding and counting them, their lifetimes, and where compache puts them."""

from __future__ import annotations

from typing import Any

from .shapes import get, put


_CACHE = {"type": "ephemeral"}


# How a cache mark spells the lifetimes a provider can be asked for, by their seconds.
TTLS = {300: "5m", 3600: "1h"}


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


# What says where to cache up to. It moves on with the conversation, and is no part of what is cached.
_MARKS = ("cache_control", "prompt_cache_breakpoint")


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
    if found or _marks_in(body) >= _MOST_MARKS:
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
    # Every mark counts toward the limit, also one inside a tool result, which `found` leaves out.
    used = _marks_in(body)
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
