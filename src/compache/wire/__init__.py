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

from .anthropic import Anthropic as Anthropic
from .chat import (
    OpenAIChat as OpenAIChat,
    _CHAT_SETTINGS as _CHAT_SETTINGS,
    _joined as _joined,
    _named as _named,
)
from .gemini import Gemini as Gemini, _UNSIGNED as _UNSIGNED
from .hashing import (
    Prefix as Prefix,
    _hashed as _hashed,
    _told as _told,
    changed as changed,
    prefix as prefix,
    shape as shape,
)
from .marks import (
    TTLS as TTLS,
    _CACHE as _CACHE,
    _MARKS as _MARKS,
    _MOST_MARKS as _MOST_MARKS,
    _block as _block,
    _blocks_of as _blocks_of,
    _content as _content,
    _header_marked as _header_marked,
    _is_mark as _is_mark,
    _marked as _marked,
    _marked_at_end as _marked_at_end,
    _marked_before as _marked_before,
    _marked_if_room as _marked_if_room,
    _marks as _marks,
    _marks_in as _marks_in,
    _plain_mark as _plain_mark,
    _read as _read,
    _unmarked as _unmarked,
    _with_boundaries as _with_boundaries,
    _with_boundary as _with_boundary,
    _with_marks as _with_marks,
    cache_mark as cache_mark,
    has_cache_mark as has_cache_mark,
    with_default_lifetime as with_default_lifetime,
    with_lifetime as with_lifetime,
    without_lifetime as without_lifetime,
)
from .responses import (
    OpenAIResponses as OpenAIResponses,
    _CLIENT_CALLS as _CLIENT_CALLS,
    _RESPONSES_SETTINGS as _RESPONSES_SETTINGS,
)
from .shapes import (
    LeftAlone as LeftAlone,
    Reply as Reply,
    Scan as Scan,
    Slot as Slot,
    _BILLING as _BILLING,
    _MEDIA_TYPES as _MEDIA_TYPES,
    _REASONING as _REASONING,
    _arguments as _arguments,
    _beside_text as _beside_text,
    _cost as _cost,
    _enclosed as _enclosed,
    _leading as _leading,
    _text_parts as _text_parts,
    get as get,
    instructs as instructs,
    media_in as media_in,
    put as put,
    set_text as set_text,
)
from .sizes import (
    _GEMINI_MEDIA as _GEMINI_MEDIA,
    _HOLDS as _HOLDS,
    _IDS as _IDS,
    _NO_TEXT as _NO_TEXT,
    _WITHIN as _WITHIN,
    _WORDS as _WORDS,
    _called as _called,
    _spoken as _spoken,
    holds_media as holds_media,
    landmark as landmark,
    volume as volume,
)
from .sse import (
    TextStream as TextStream,
    _event as _event,
    sse_bytes as sse_bytes,
    sse_events as sse_events,
)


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


DIALECTS = (OpenAIChat, Anthropic, OpenAIResponses, Gemini)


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


def model_of(path: str) -> str | None:
    """The model a path names, as Gemini's and Vertex AI's do."""
    _, found, rest = path.partition("/models/")
    # Vertex AI puts the date of a model's version behind an @.
    return rest.partition(":")[0].partition("@")[0] or None if found else None


def streams(path: str) -> bool:
    """Whether a path alone says that its reply streams, as Gemini's does."""
    return ":streamGenerateContent" in path or ":streamRawPredict" in path
