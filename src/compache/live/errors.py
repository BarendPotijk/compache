"""Errors on the request path: `COMPACHE_STRICT`, the statuses of a refused request, and what a
provider said was wrong.
"""

from __future__ import annotations

import json
import os

from .streams import Result

# The environment variable that makes an error in here be raised, where a request would
# otherwise go out without the policy because of it. For tests and staging: there such a
# request hides the error, and in production it is what keeps the application running.
STRICT = "COMPACHE_STRICT"


def strict() -> bool:
    """Whether errors are raised before a request goes out: `COMPACHE_STRICT` is 1, true, yes or on."""
    return os.environ.get(STRICT, "").strip().lower() in ("1", "true", "yes", "on")


# The statuses of a request the provider refused as written: only these send it again in a plainer form.
_REFUSED = (400, 422)


class _Unsent(Exception):
    """A request of the application's own could not be sent: what is wrong is for it to hear."""


class _NotTaken(Exception):
    """A conversation the policy does not take, by design. From there on it is only recorded."""


def _said_wrong(result: Result) -> dict:
    """What a provider says is wrong, as an object with a message."""
    found = result.json
    if found is None and result.raw:
        try:
            found = json.loads(result.raw)
        except ValueError:
            found = None
    if isinstance(found, dict) and isinstance(found.get("error"), dict):
        return found["error"]
    said = found.get("error") if isinstance(found, dict) else None
    return {"message": str(said or f"the provider answered {result.status}")}
