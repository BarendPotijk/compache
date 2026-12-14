"""Request, ping and repeated-call pricing, in fresh input token equivalents."""

from __future__ import annotations

from .contracts import number


def request_charge(
    spec, input_tokens, shared_prefix_tokens, output_tokens, read_share=1.0
):
    """Price one request in fresh input token equivalents, as replay charges it."""
    number(input_tokens, "input_tokens", integer=True)
    number(shared_prefix_tokens, "shared_prefix_tokens", 0, input_tokens, integer=True)
    number(output_tokens, "output_tokens", integer=True)
    number(read_share, "read_share", 0, 1)
    return _charge(spec, input_tokens, shared_prefix_tokens, output_tokens, read_share)


def modeled_read_tokens(spec, shared, read_share):
    """Expected billed reads from a matching prefix, under the fitted cache model."""
    eligible = shared // spec.cache_block_tokens * spec.cache_block_tokens
    return int(eligible * read_share) if eligible >= spec.cache_min_tokens else 0


def _input_buckets(spec, size, shared, read_share=1.0):
    if spec.cache_ttl_seconds <= 0 or size < spec.cache_min_tokens:
        return size, 0, 0
    read = modeled_read_tokens(spec, shared, read_share)
    return 0, size - read, read


def _charge(spec, size, shared, output, read_share=1.0):
    fresh, writes, reads = _input_buckets(spec, size, shared, read_share)
    return spec.token_charge(fresh, writes, reads, output)


def repeat_ping_charge(
    spec,
    input_tokens,
    reusable_tokens,
    output_tokens,
    *,
    uncached_input_rate=None,
    read_share=1.0,
):
    """Price a repeated ping in fresh input token equivalents.

    Its modeled reads, block-rounded, cost the read rate. Its other input tokens
    cost `uncached_input_rate`, the blended fresh and write rate measured on the
    last ping's receipt; without that rate it is priced as `request_charge`.
    """
    number(read_share, "read_share", 0, 1)
    number(input_tokens, "input_tokens", integer=True)
    number(reusable_tokens, "reusable_tokens", 0, input_tokens, integer=True)
    number(output_tokens, "output_tokens", integer=True)
    if uncached_input_rate is None:
        return _charge(spec, input_tokens, reusable_tokens, output_tokens, read_share)
    number(uncached_input_rate, "uncached_input_rate")
    _, _, reads = _input_buckets(spec, input_tokens, reusable_tokens, read_share)
    input_cost = (
        reads * spec.read_multiplier + (input_tokens - reads) * uncached_input_rate
    )
    return input_cost * spec.input_price_factor(
        input_tokens
    ) + output_tokens * spec.output_rate(input_tokens)


def repeat_input_usage(spec, input_tokens, additional_calls, read_share=1.0):
    """Price the initial input view on subsequent physical calls in one run.

    Each call is modeled as reusing that view inside the TTL. Block rounding
    and cache eligibility still apply, including fresh billing with no cache.
    Tool-loop suffixes, extra output and refresh timestamps are unobserved.
    """
    number(input_tokens, "input_tokens", integer=True)
    number(additional_calls, "additional_calls", integer=True)
    fresh, writes, reads = _input_buckets(spec, input_tokens, input_tokens, read_share)
    return {
        "input_tokens": additional_calls * input_tokens,
        "fresh_input_tokens": additional_calls * fresh,
        "cache_write_tokens": additional_calls * writes,
        "cache_read_tokens": additional_calls * reads,
        "cost_input_equivalents": additional_calls
        * _charge(spec, input_tokens, input_tokens, 0, read_share),
    }
