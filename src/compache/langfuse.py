"""Threads from a Langfuse project.

A Langfuse session is a thread. Each model call is recorded with the messages
it was sent, so a conversation is rebuilt from what every call added: the
messages after the last assistant message of its input, and then its answer.

    threads, report = pull(since="2026-11-01T00:00:00Z", tags=["chat"])
    policy = compache.fit(threads)

`fetch` reads the observations, `threads_from_observations` rebuilds the
conversations, and `pull` does both. Nothing here needs the Langfuse SDK.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Iterator

from . import _tls
from ._observations import (
    _PIECE_KEYS as _PIECE_KEYS,
    _RESENT_SHARE as _RESENT_SHARE,
    _RESULT_BLOCKS as _RESULT_BLOCKS,
    _ROLES as _ROLES,
    _TEXT_BLOCKS as _TEXT_BLOCKS,
    _answer as _answer,
    _asked as _asked,
    _blocks as _blocks,
    _chat_log as _chat_log,
    _conversation as _conversation,
    _loads as _loads,
    _message as _message,
    _messages as _messages,
    _one_per_call as _one_per_call,
    _pieces as _pieces,
    _plain as _plain,
    _retrieved_before as _retrieved_before,
    _same as _same,
    _slim as _slim,
    _tools as _tools,
    _trace_log as _trace_log,
    _unpaste as _unpaste,
    _usage as _usage,
    threads_from_observations as threads_from_observations,
)
from .errors import ContractError

__all__ = ["fetch", "pull", "threads_from_observations"]

CLOUD = "https://cloud.langfuse.com"
_FIELDS = "core,basic,io,model,usage"


# -- reading ---------------------------------------------------------------


def _get(url: str, headers: dict, timeout: float):
    """One GET: the status, the headers and the body, of an HTTP error too."""
    secret = {k: v for k, v in headers.items() if k.lower() == "authorization"}
    request = urllib.request.Request(
        url, headers={k: v for k, v in headers.items() if k not in secret}
    )
    for key, value in secret.items():
        # urllib copies the other headers to wherever a redirect points, any host.
        request.add_unredirected_header(key, value)
    try:
        with urllib.request.urlopen(
            request, timeout=timeout, context=_tls.FOUND["context"]
        ) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()
    except urllib.error.URLError as error:
        if _tls.unverified(error) and _tls.fall_back():
            return _get(url, headers, timeout)
        raise


def fetch(
    *,
    since: str | None = None,
    until: str | None = None,
    environment: str | None = None,
    tags: Iterable[str] = (),
    filters: Iterable[dict] = (),
    public_key: str | None = None,
    secret_key: str | None = None,
    base_url: str | None = None,
    page: int = 100,
    timeout: float = 120,
    pause=time.sleep,
) -> Iterator[dict]:
    """Observation rows of a Langfuse project between two start times.

    Keys and host default to LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and
    LANGFUSE_BASE_URL (or LANGFUSE_HOST), then Langfuse Cloud. `tags` keeps
    observations of traces with any of them, and `filters` are further
    conditions in Langfuse's own filter form. Rows come from the observations
    API of Langfuse 4, newest first.
    """
    public_key = public_key or os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = secret_key or os.environ.get("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        raise ContractError(
            "Langfuse keys missing: set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"
        )
    host = (
        base_url
        or os.environ.get("LANGFUSE_BASE_URL")
        or os.environ.get("LANGFUSE_HOST")
        or CLOUD
    ).rstrip("/")
    query: dict[str, Any] = {"fields": _FIELDS}
    if since:
        query["fromStartTime"] = since
    if until:
        query["toStartTime"] = until
    if environment:
        query["environment"] = environment
    conditions = list(filters)
    tags = list(tags)
    if tags:
        conditions.append(
            {
                "type": "arrayOptions",
                "column": "tags",
                "operator": "any of",
                "value": tags,
            }
        )
    if conditions:
        query["filter"] = json.dumps(conditions, separators=(",", ":"))
    token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    headers = {
        "Authorization": "Basic " + token,
        "Accept": "application/json",
        "User-Agent": "compache",
    }
    cursor, limit, failures = None, max(1, page), 0
    while True:
        params = {**query, "limit": limit}
        if cursor:
            params["cursor"] = cursor
        url = f"{host}/api/public/v2/observations?{urllib.parse.urlencode(params)}"
        try:
            status, reply, body = _get(url, headers, timeout)
        except (urllib.error.URLError, TimeoutError) as error:
            reason = str(getattr(error, "reason", error))
            if "CERTIFICATE_VERIFY_FAILED" in reason:
                raise ContractError(
                    f"{host}: this Python has no root certificates to verify the host. "
                    "Install them, or export the observations and pass the file."
                ) from error
            status, reply, body = 599, {}, reason.encode()
        if status == 200:
            data = json.loads(body)
            failures = 0
            yield from data.get("data") or []
            cursor = (data.get("meta") or {}).get("cursor")
            if not cursor:
                return
            continue
        detail = body.decode("utf-8", "replace")[:300]
        if status in (401, 403):
            raise ContractError(f"{host} rejected the Langfuse keys ({status})")
        if status in (404, 410):
            raise ContractError(
                f"{host} has no observations API v2 ({status}). It needs Langfuse 4."
            )
        if status == 400:
            raise ContractError(f"Langfuse refused the query: {detail}")
        failures += 1
        if failures > 8:
            raise ContractError(f"Langfuse keeps failing ({status}): {detail}")
        if status == 429:
            waits = {k.lower(): v for k, v in reply.items()}.get("retry-after", "")
            pause(min(120.0, float(waits) if waits.isdigit() else 5.0 * failures))
        else:
            # A page too large to serve: ask for fewer rows.
            limit = max(1, limit // 2)
            pause(1.0)


def pull(
    *,
    since: str | None = None,
    until: str | None = None,
    days: float = 30,
    rows: Iterable[dict] | None = None,
    **options,
) -> tuple[list[dict], dict]:
    """Threads of a Langfuse project, ready for `fit`, and a report of the read.

    Reads the last `days` days unless `since` says otherwise. `options` go to
    `fetch`: `environment`, `tags`, `filters`, the keys and the host. `rows`
    takes observations already exported, and nothing is fetched.
    """
    now = datetime.now(timezone.utc).replace(microsecond=0)
    if rows is None:
        if since is None:
            since = (now - timedelta(days=days)).isoformat().replace("+00:00", "Z")
        rows = fetch(since=since, until=until, **options)
    observed = until or now.isoformat().replace("+00:00", "Z")
    threads, report = threads_from_observations(rows, observed_until=observed)
    return threads, {**report, "since": since, "until": observed}
