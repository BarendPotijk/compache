"""What came back from a provider, and a streamed reply passed on as it arrives."""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Iterator

from .. import wire

logger = logging.getLogger("compache.live")


@dataclass
class Result:
    """What came back from a provider: a status, headers, and a JSON body or a stream.

    `events` is an iterator of bytes for a streamed reply. `raw` is the body as
    it arrived, and is None once `json` no longer is what arrived. `close`
    releases the connection of a stream that is abandoned.
    """

    status: int
    headers: Any = None
    json: Any = None
    events: Iterator[bytes] | None = None
    raw: bytes | None = None
    close: Callable[[], None] | None = None


class _Later:
    """A thread for work that must not run while the garbage collector finalizes a stream.

    That happens in whatever thread comes by, which may hold a lock, or be the
    event loop that would have to do the work.
    """

    def __init__(self):
        self._waiting: queue.SimpleQueue = queue.SimpleQueue()
        self._thread: threading.Thread | None = None

    def ready(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._run, name="compache-later", daemon=True
            )
            self._thread.start()

    def do(self, action: Callable[[], None]) -> None:
        self._waiting.put(action)

    def _run(self) -> None:
        while True:
            action = self._waiting.get()
            # One may have to wait for its conversation, and the others not for that.
            made = threading.Thread(target=self._try, args=(action,), daemon=True)
            del action
            try:
                made.start()
            except RuntimeError:
                made.run()
            del made

    @staticmethod
    def _try(action: Callable[[], None]) -> None:
        try:
            action()
        except Exception:
            logger.debug("compache: a stream was not closed", exc_info=True)


_LATER = _Later()


@dataclass
class _Reading:
    """How far a streamed reply is: whether its events have begun, and whether somebody closes them."""

    begun: bool = False
    asked: bool = False


class _Passing:
    """A streamed reply on its way. One that is closed before it was read lets go of what it holds too."""

    def __init__(self, events, release: Callable[[], None], reading: _Reading):
        self._events, self._release, self._reading = events, release, reading
        self._wanted = self._over = False

    def __iter__(self) -> _Passing:
        return self

    def __next__(self) -> bytes:
        try:
            found = next(self._events)
        except BaseException:
            self._over = True
            raise
        if self._wanted:
            # Another thread closed it while this one was reading.
            self.close()
            raise StopIteration
        return found

    @staticmethod
    def _close(events, release, reading) -> bool:
        reading.asked = True
        try:
            events.close()
        except ValueError:
            # It is being read at this moment, in another thread.
            reading.asked = False
            return False
        if not reading.begun:
            # Once, whatever becomes of it.
            reading.begun = True
            release()
        return True

    def close(self) -> None:
        self._wanted = True
        if not self._over:
            # What is being read is closed by its reader, once that comes back.
            self._over = self._close(self._events, self._release, self._reading)

    def __del__(self):
        if not self._over:
            _LATER.do(partial(self._close, self._events, self._release, self._reading))


def _whole(dialect, result: Result):
    """The reply to a request of our own, read in full. None if the provider refused it.

    It comes as JSON, or as a stream where the path always streams: that is read to its end.
    """
    if result.status >= 400:
        return None
    if result.json is not None:
        return dialect.reply(result.json)
    if result.events is None:
        return None
    editor = dialect.Stream(dialect)
    try:
        for raw, name, data in wire.sse_events(result.events):
            editor.feed(raw, name, data)
    finally:
        if result.close is not None:
            result.close()
    return editor
