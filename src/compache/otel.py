"""Threads from OpenTelemetry spans.

Spans exported as OTLP JSON become the rows `compache.langfuse` reads, and the
conversations are rebuilt there. A span is read as a model call, a retrieval
or a tool run by the OpenTelemetry GenAI conventions or by OpenInference, and
its conversation is its `gen_ai.conversation.id` or `session.id`.

    threads, report = pull("spans.jsonl")
    policy = compache.fit(threads)

`rows_from_spans` maps the spans, `threads_from_spans` rebuilds the
conversations, and `pull` reads an export file and does both.
"""

from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from ._observations import (
    _CHAT as _CHAT,
    _buckets as _buckets,
    _flat_message as _flat_message,
    _first as _first,
    _genai as _genai,
    _listed as _listed,
    _loads as _loads,
    _openinference as _openinference,
    _part as _part,
    _spoken as _spoken,
    _value as _value,
    _with_system as _with_system,
)
from ._observations import _attributes, _fields, _time, threads_from_observations
from .errors import ContractError

__all__ = ["pull", "rows_from_spans", "threads_from_spans"]


# -- OTLP JSON -------------------------------------------------------------


def _spans(source: Any) -> Iterator[dict]:
    """Every span of an OTLP export, of several, or of a plain list of spans."""
    if isinstance(source, dict):
        batches = source.get("resourceSpans", source.get("resource_spans"))
        if batches is None:
            yield source
            return
        for batch in batches or ():
            scopes = batch.get("scopeSpans", batch.get("scope_spans"))
            for scope in scopes or ():
                yield from scope.get("spans") or ()
    elif isinstance(source, Iterable) and not isinstance(source, (str, bytes)):
        for item in source:
            yield from _spans(item)


# -- rows and threads ------------------------------------------------------


def _either(span: dict, camel: str, snake: str) -> Any:
    return span.get(camel, span.get(snake))


def _id(value: Any) -> str | None:
    """A span's ID as it is written. An empty or all-zero one is no span."""
    return value if isinstance(value, str) and value.strip("0") else None


def rows_from_spans(spans: Any) -> list[dict]:
    """Rows as `threads_from_observations` takes them, from OTLP JSON spans.

    `spans` is a parsed OTLP export (`resourceSpans`), an iterable of them as
    a JSON Lines export holds, or a plain iterable of spans. A span without a
    conversation of its own belongs to that of its trace.
    """
    rows = []
    sessions: dict[Any, str] = {}
    for span in _spans(spans):
        if not isinstance(span, dict):
            continue
        start = _time(_either(span, "startTimeUnixNano", "start_time_unix_nano"))
        if start is None:
            continue
        trace = _either(span, "traceId", "trace_id")
        row = {
            "id": _either(span, "spanId", "span_id"),
            "traceId": trace,
            "parentObservationId": _id(_either(span, "parentSpanId", "parent_span_id")),
            "name": span.get("name"),
            "startTime": start,
            "endTime": _time(_either(span, "endTimeUnixNano", "end_time_unix_nano")),
            **_fields(_attributes(span.get("attributes"))),
        }
        if row["sessionId"]:
            sessions.setdefault(trace, row["sessionId"])
        rows.append(row)
    for row in rows:
        row["sessionId"] = row["sessionId"] or sessions.get(row["traceId"])
    return rows


def threads_from_spans(
    spans: Any, *, observed_until: str | None = None
) -> tuple[list[dict], dict]:
    """Chat-log threads from OTLP JSON spans, and a report of what was left out.

    Every conversation that can be read becomes one thread that `fit`,
    `replay` and `profile` take as it is.
    """
    return threads_from_observations(
        rows_from_spans(spans), observed_until=observed_until
    )


def _exported(path: Path) -> list:
    """The exports of a file: one JSON document, or one per line."""
    opener = gzip.open if path.name.endswith(".gz") else open
    try:
        with opener(path, "rt", encoding="utf-8") as stream:
            text = stream.read()
    except UnicodeDecodeError as exc:
        raise ContractError(f"{path}: expected UTF-8 text") from exc
    try:
        return [json.loads(text)]
    except json.JSONDecodeError:
        pass
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        if line.strip():
            try:
                found.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ContractError(
                    f"{path}:{number}: invalid JSON: {exc.msg}"
                ) from exc
    return found


def pull(path: str | Path, *, until: str | None = None) -> tuple[list[dict], dict]:
    """Threads of an OTLP export file, ready for `fit`, and a report of the read.

    The file holds OTLP JSON, or JSON Lines with one export a line as a
    collector's file exporter writes, gzipped or not. `until` is when the
    export was made, for one that was not made just now.
    """
    now = datetime.now(timezone.utc).replace(microsecond=0)
    observed = until or now.isoformat().replace("+00:00", "Z")
    threads, report = threads_from_spans(_exported(Path(path)), observed_until=observed)
    return threads, {**report, "since": None, "until": observed}
