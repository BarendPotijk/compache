"""Server-sent events, and the base of every dialect's stream editor."""

from __future__ import annotations

import json
from typing import Any, Iterable, Iterator

from .shapes import _cost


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
