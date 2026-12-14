"""Read token counters from a provider's usage, in its own shape or the canonical one."""

from __future__ import annotations

from typing import Any

_USAGE_FIELDS = {"input", "output", "cache_read", "cache_write"}


def cache_read_reported(usage: Any) -> bool:
    """Whether a usage reports cache reads at all, an explicit zero included.

    A usage without the count says nothing of the cache, which is not the same as a read of zero.
    """
    if not isinstance(usage, dict):
        dump = getattr(usage, "model_dump", None)
        usage = dump() if callable(dump) else None
    if not isinstance(usage, dict):
        return False
    counts = [
        v for k, v in usage.items() if "cache" in k and ("read" in k or "cached" in k)
    ]
    for key in ("input_tokens_details", "prompt_tokens_details"):
        if isinstance(usage.get(key), dict):
            counts.append(usage[key].get("cached_tokens"))
    return any(type(n) is int and n >= 0 for n in counts)


def reasoning_tokens(usage: Any) -> int | None:
    """How much of a call's output was reasoning, where the provider counts it apart."""
    if not isinstance(usage, dict):
        dump = getattr(usage, "model_dump", None)
        usage = dump() if callable(dump) else None
    if not isinstance(usage, dict):
        return None
    for details in ("output_tokens_details", "completion_tokens_details"):
        found = usage.get(details)
        for name in ("thinking_tokens", "reasoning_tokens"):
            count = found.get(name) if isinstance(found, dict) else None
            if type(count) is int and count >= 0:
                return count
    count = usage.get("thoughtsTokenCount")
    return count if type(count) is int and count >= 0 else None


def long_writes(usage: Any) -> int:
    """Tokens a call wrote to entries that live an hour, where the provider counts them apart."""
    if not isinstance(usage, dict):
        dump = getattr(usage, "model_dump", None)
        usage = dump() if callable(dump) else None
    made = usage.get("cache_creation") if isinstance(usage, dict) else None
    count = made.get("ephemeral_1h_input_tokens") if isinstance(made, dict) else None
    return count if type(count) is int and count > 0 else 0


def canonical_usage(usage: Any) -> dict | None:
    """Token counters in the canonical form, from that form or a provider's.

    Takes a dict or an SDK usage object. `input` includes cache reads and
    writes. Anthropic reports the three apart, OpenAI reports cached tokens
    inside the prompt total. An unknown shape is treated as no usage.
    """
    if not isinstance(usage, dict):
        # A provider SDK's usage object.
        dump = getattr(usage, "model_dump", None)
        usage = dump() if callable(dump) else None
        if not isinstance(usage, dict):
            return None
    if set(usage) == _USAGE_FIELDS:
        return dict(usage)

    def count(*path):
        value = usage
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        return value if type(value) is int and value >= 0 else None

    output = count("output_tokens")
    if output is None:
        output = count("completion_tokens")
    if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
        read = count("cache_read_input_tokens") or 0
        write = count("cache_creation_input_tokens") or 0
        fresh = count("input_tokens")
        # LiteLLM adds these names to the OpenAI shape, whose prompt total counts them already.
        total = count("prompt_tokens") if fresh is None else fresh + read + write
    elif "promptTokenCount" in usage:
        # Gemini: the prompt count includes what was cached, and thoughts are billed as output.
        total = count("promptTokenCount")
        read, write = count("cachedContentTokenCount") or 0, 0
        output = (count("candidatesTokenCount") or 0) + (
            count("thoughtsTokenCount") or 0
        )
    else:
        total = count("input_tokens")
        if total is None:
            total = count("prompt_tokens")
        read = (
            count("input_tokens_details", "cached_tokens")
            or count("prompt_tokens_details", "cached_tokens")
            or 0
        )
        write = (
            count("input_tokens_details", "cache_write_tokens")
            or count("prompt_tokens_details", "cache_write_tokens")
            or 0
        )
    if total is None or output is None or read + write > total:
        return None
    return {"input": total, "output": output, "cache_read": read, "cache_write": write}
