"""The demand fit: per turn position, return gaps, arriving tokens and answers."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import log1p
from random import Random
from statistics import NormalDist, fmean, pstdev
from types import MappingProxyType

from compache.errors import ContractError

from .contracts import ModelSpec, number, seconds

SCHEMA = "compache-thread-demand-v2"
SINGLE_GENERATION_SCHEMA = "compache-thread-demand-v1"
ENDPOINT_SCHEMA = "compache-thread-demand-v3"


def validate_calls_per_run(calls_per_run, run_ids):
    """Validate a run-ID sidecar and return only explicitly observed counts.

    Count the first model call and each subsequent foreground call on the
    same serial, append-only prompt. Exclude timers, rewrites, recovery and
    independent model requests. Missing and null counts mean unknown.
    """
    if calls_per_run is None:
        return {}
    if not isinstance(calls_per_run, Mapping):
        raise ContractError("calls_per_run must map run IDs to counts or null")
    allowed = set(run_ids)
    observed = {}
    for rid, count in calls_per_run.items():
        if rid not in allowed:
            raise ContractError("calls_per_run contains a foreign run ID")
        if count is not None:
            number(count, "calls_per_run", 1, integer=True)
            observed[rid] = count
    return observed


def _arriving(run, spec):
    texts = [run.input.text, *(p.text for p in run.retrievals if p.exposed_to_model)]
    if any(t is None for t in texts) or run.output.text is None:
        raise ContractError(
            "distribution fitting needs visible user, retrieval and output text"
        )
    return sum(spec.part_tokens(t) for t in texts)


def measure_cache_reads(threads, spec, next_endpoint_reuse_fraction=None):
    """Measure the share of a cached prefix the provider actually read back.

    Each metered return inside the TTL that carries the whole history (at least
    80% of its expected size) gives cache_read over the previous request's input,
    rounded down to whole cache blocks and capped at one. Returns whose known
    next_endpoint_reuse_fraction is below one are skipped. `share` is the mean, or
    None without `observations`. A thread whose usage never shows a cache read or
    write says nothing: the application may not have switched caching on, and its
    zeros are not misses.
    """
    shares = []
    overlap = next_endpoint_reuse_fraction or {}
    if not spec.cache_ttl_seconds:
        return {"observations": 0, "share": None}
    for thread in threads:
        metered = [dict(r.generation.usage) for r in thread.runs if r.generation.usage]
        if not any(u["cache_read"] or u["cache_write"] for u in metered):
            continue
        history = 0
        previous = None
        for run in thread.runs:
            g = run.generation
            usage = dict(g.usage) if g.usage else None
            visible = [
                run.input,
                run.output,
                *(p for p in run.retrievals if p.exposed_to_model),
            ]
            if any(part.text is None for part in visible):
                # Subsequent history size is also unknown after a masked turn.
                break
            expected = history + _arriving(run, spec)
            sent = seconds(g.started_at)
            # A much smaller input indicates an already trimmed or rewritten request.
            carries_history = usage is not None and usage["input"] >= 0.8 * expected
            if previous and carries_history and g.cache_read_reported:
                run_id, at, size = previous
                capacity = size // spec.cache_block_tokens * spec.cache_block_tokens
                if (
                    0 <= sent - at < spec.cache_ttl_seconds
                    and overlap.get(run_id) in (None, 1.0)
                    and capacity >= max(1, spec.cache_min_tokens)
                    and usage["input"] >= spec.cache_min_tokens
                ):
                    shares.append(min(1.0, usage["cache_read"] / capacity))
            previous = (run.run_id, sent, usage["input"]) if carries_history else None
            history = expected + spec.part_tokens(run.output.text)
    return {
        "observations": len(shares),
        "share": sum(shares) / len(shares) if shares else None,
    }


def fit_distribution(
    threads,
    spec: ModelSpec,
    *,
    observation_end,
    horizon_seconds=86400,
    calls_per_run=None,
    next_endpoint_reuse_fraction=None,
):
    """Fit observable return/size pairs and response/duration pairs by position.

    A landmark contributes to return probabilities only when its entire idle
    horizon was observable, regardless of whether an early return occurred.
    Terminal probability means no return inside that horizon. Changes in
    retained history from previous compaction are never fitted as demand.
    The optional calls_per_run sidecar supplies observed foreground counts.
    The canonical trace's single answer record alone does not measure them.
    A numeric next_endpoint_reuse_fraction sidecar can attest the share of a
    published foreground prefix reachable in the next request assuming a live
    entry. Key each fraction by the originating training run. A timed-out
    return provides no evidence about this layout fraction. Omit unknowns.
    """
    threads = sorted(threads, key=lambda t: t.thread_id)
    counts = validate_calls_per_run(
        calls_per_run, (r.run_id for thread in threads for r in thread.runs)
    )
    overlap = next_endpoint_reuse_fraction
    if overlap is None:
        overlap = {}
    nonterminal_ids = {r.run_id for thread in threads for r in thread.runs[:-1]}
    if not isinstance(overlap, Mapping) or overlap.keys() - nonterminal_ids:
        raise ContractError(
            "next_endpoint_reuse_fraction must map originating nonterminal training run IDs to fractions"
        )
    groups, run_ids = {}, set()
    reported = 0
    for thread in threads:
        if thread.thread_id in groups:
            raise ContractError("duplicate fitting thread")
        observed = []
        for run in thread.runs:
            if run.run_id in run_ids or run.generation.model != spec.model_id:
                raise ContractError(
                    "distribution fitting requires unique runs of the specified model"
                )
            run_ids.add(run.run_id)
            arriving = _arriving(run, spec)
            if run.generation.usage is not None:
                output = dict(run.generation.usage)["output"]
                reported += 1
            else:
                output = spec.text_tokens(run.output.text)
            observed.append(
                DemandRun(
                    seconds(run.generation.started_at),
                    seconds(run.ended_at),
                    arriving,
                    output,
                    spec.part_tokens(run.output.text),
                    counts.get(run.run_id),
                    overlap.get(run.run_id),
                )
            )
        groups[thread.thread_id] = observed
    return fit_counted_distribution(
        groups,
        spec,
        observation_end=observation_end,
        horizon_seconds=horizon_seconds,
        reported_output_runs=reported,
    )


@dataclass(frozen=True, slots=True)
class DemandRun:
    """Numerical demand at one serial turn, from measured counts or a trace adapter.

    `start` and `end` are POSIX seconds. Token counts use the spec's token ruler,
    except `output_tokens`, which is the billed output where usage reports it.
    """

    start: float
    end: float
    added_tokens: int
    output_tokens: int
    visible_output_tokens: int
    calls_per_run: int | None
    next_endpoint_reuse_fraction: float | None = None


def fit_counted_distribution(
    groups, spec, *, observation_end, horizon_seconds, reported_output_runs
):
    """Fit the same position and censoring model to already-normalized demand."""
    number(horizon_seconds, "horizon_seconds", 0)
    if horizon_seconds <= 0:
        raise ContractError("a positive idle observation horizon is required")
    cutoff = seconds(observation_end)
    has_endpoint_observations = any(
        run.next_endpoint_reuse_fraction is not None
        for runs in groups.values()
        for run in runs
    )
    rows = defaultdict(
        lambda: {
            "response": [],
            "returns": [],
            "no_return": 0,
            "censored": 0,
            "calls_per_run": [],
        }
    )
    for runs in groups.values():
        for i, run in enumerate(runs):
            fraction = run.next_endpoint_reuse_fraction
            if fraction is not None:
                number(fraction, "next_endpoint_reuse_fraction", 0, 1)
                if i + 1 == len(runs):
                    raise ContractError(
                        "a terminal run has no next foreground endpoint observation"
                    )
            if run.end > cutoff:
                raise ContractError("observation_end precedes a run end")
            row = rows[i + 1]
            row["response"].append(
                [run.output_tokens, run.visible_output_tokens, run.end - run.start]
            )
            row["calls_per_run"].append(run.calls_per_run)
            if cutoff - run.end < horizon_seconds:
                row["censored"] += 1
                continue
            if i + 1 < len(runs):
                nxt = runs[i + 1]
                gap = nxt.start - run.end
                if gap <= horizon_seconds:
                    observation = [gap, run.added_tokens, nxt.added_tokens]
                    if has_endpoint_observations:
                        observation.append(fraction)
                    row["returns"].append(observation)
                    continue
            row["no_return"] += 1
    if not rows:
        raise ContractError("distribution fitting needs at least one thread")
    if not any(r["returns"] or r["no_return"] for r in rows.values()):
        raise ContractError(
            "no fully observed idle horizons; supply a supported shorter horizon or later observation cutoff"
        )
    return {
        "schema_version": ENDPOINT_SCHEMA if has_endpoint_observations else SCHEMA,
        "model_id": spec.model_id,
        "token_ruler": [spec.bytes_per_token, spec.part_overhead_tokens],
        "observation_end": observation_end,
        "horizon_seconds": horizon_seconds,
        "training_threads": len(groups),
        "training_runs": sum(map(len, groups.values())),
        "reported_output_runs": reported_output_runs,
        "by_position": {str(k): rows[k] for k in sorted(rows)},
    }


@dataclass(frozen=True)
class _Row:
    responses: tuple
    returns: tuple
    no_return: int
    censored: int
    observed_runs: int
    observed_calls: int

    @property
    def unknown_runs(self):
        return len(self.responses) - self.observed_runs

    @cached_property
    def observed_endpoints(self):
        return sum(row[3] is not None for row in self.returns)


@dataclass(frozen=True, eq=False)
class _Demand:
    """A validated demand profile: a row per turn position, and all rows pooled."""

    positions: MappingProxyType
    pooled: _Row
    horizon: float
    model: str
    ruler: tuple
    threads: int

    def call_forecast(self, pos):
        row = self.positions.get(pos)
        if row and row.observed_runs:
            return row.observed_calls / row.observed_runs, "position"
        if self.pooled.observed_runs:
            return self.pooled.observed_calls / self.pooled.observed_runs, "pooled"
        return 1.0, "one_call_assumption"

    @cached_property
    def return_support(self):
        # Keep original gap/growth pairs available for late timer receipts,
        # including rare returns absent from an earlier set of quadrature draws.
        return lru_cache(maxsize=512)(
            lambda pos, sampler: _return_support(self, pos, sampler)
        )

    @cached_property
    def kernel(self):
        # A compiled profile owns its small quadrature cache. Dropping the
        # profile releases both data and cache across installations.
        return lru_cache(maxsize=512)(
            lambda pos, strata, seed, sampler, start=0: _outcomes(
                self, pos, strata, seed, sampler, start
            )
        )


def freeze_distribution(profile, spec):
    """Validate an artifact once and reuse its immutable representation during replay."""
    if isinstance(profile, _Demand):
        if profile.model != spec.model_id or profile.ruler != (
            spec.bytes_per_token,
            spec.part_overhead_tokens,
        ):
            raise ContractError("distribution model or token ruler mismatch")
        return profile
    fields = {
        "schema_version",
        "model_id",
        "token_ruler",
        "observation_end",
        "horizon_seconds",
        "training_threads",
        "training_runs",
        "reported_output_runs",
        "by_position",
    }
    if (
        not isinstance(profile, dict)
        or set(profile) != fields
        or profile["schema_version"]
        not in (SCHEMA, SINGLE_GENERATION_SCHEMA, ENDPOINT_SCHEMA)
    ):
        raise ContractError("invalid distribution profile")
    if profile["model_id"] != spec.model_id or profile["token_ruler"] != [
        spec.bytes_per_token,
        spec.part_overhead_tokens,
    ]:
        raise ContractError("distribution model or token ruler mismatch")
    horizon = profile["horizon_seconds"]
    number(horizon, "horizon_seconds")
    if horizon <= 0:
        raise ContractError("a positive horizon is required")
    seconds(profile["observation_end"])
    number(profile["training_threads"], "training_threads", 1, integer=True)
    number(
        profile["training_runs"],
        "training_runs",
        profile["training_threads"],
        integer=True,
    )
    number(
        profile["reported_output_runs"],
        "reported_output_runs",
        0,
        profile["training_runs"],
        integer=True,
    )
    raw = profile["by_position"]
    if (
        not isinstance(raw, dict)
        or not raw
        or set(raw) != {str(k) for k in range(1, len(raw) + 1)}
    ):
        raise ContractError("demand positions must be consecutive and start at one")
    positions = {}
    row_fields = {"response", "returns", "no_return", "censored"}
    has_endpoints = profile["schema_version"] == ENDPOINT_SCHEMA
    if profile["schema_version"] != SINGLE_GENERATION_SCHEMA:
        row_fields.add("calls_per_run")
    for k, row in raw.items():
        if not isinstance(row, dict) or set(row) != row_fields:
            raise ContractError("invalid demand row")
        for name in ("no_return", "censored"):
            number(row[name], name, integer=True)
        if (
            not isinstance(row["returns"], list)
            or not isinstance(row["response"], list)
            or not row["response"]
        ):
            raise ContractError(
                "demand observations must be arrays with a response at each position"
            )
        for obs in row["returns"]:
            if not isinstance(obs, list) or len(obs) != (4 if has_endpoints else 3):
                raise ContractError("invalid return observation")
            number(obs[0], "return gap", 0, horizon)
            number(obs[1], "prior arrival", integer=True)
            number(obs[2], "arrival", integer=True)
            if has_endpoints and obs[3] is not None:
                number(obs[3], "next_endpoint_reuse_fraction", 0, 1)
        for obs in row["response"]:
            if not isinstance(obs, list) or len(obs) != 3:
                raise ContractError("invalid response observation")
            number(obs[0], "output", integer=True)
            number(obs[1], "rendered output", integer=True)
            number(obs[2], "duration")
        observed = []
        if "calls_per_run" in row:
            counts = row["calls_per_run"]
            if not isinstance(counts, list) or len(counts) != len(row["response"]):
                raise ContractError("calls_per_run must include every response")
            for count in counts:
                if count is not None:
                    number(count, "calls_per_run", 1, integer=True)
                    observed.append(count)
        if (
            len(row["response"])
            != len(row["returns"]) + row["no_return"] + row["censored"]
        ):
            raise ContractError("inconsistent demand observation counts")
        positions[int(k)] = _Row(
            tuple(map(tuple, row["response"])),
            tuple(tuple(o) if has_endpoints else (*o, None) for o in row["returns"]),
            row["no_return"],
            row["censored"],
            len(observed),
            sum(observed),
        )
    if (
        len(positions[1].responses) != profile["training_threads"]
        or sum(len(row.responses) for row in positions.values())
        != profile["training_runs"]
    ):
        raise ContractError("inconsistent demand training counts")
    pooled = _Row(
        tuple(s for row in positions.values() for s in row.responses),
        tuple(s for row in positions.values() for s in row.returns),
        sum(row.no_return for row in positions.values()),
        sum(row.censored for row in positions.values()),
        sum(row.observed_runs for row in positions.values()),
        sum(row.observed_calls for row in positions.values()),
    )
    if not pooled.returns and not pooled.no_return:
        raise ContractError("fitted return distribution is entirely censored")
    return _Demand(
        MappingProxyType(positions),
        pooled,
        horizon,
        spec.model_id,
        (spec.bytes_per_token, spec.part_overhead_tokens),
        profile["training_threads"],
    )


def alive_chance(demand, spec, run_index, *, max_pings=0, ping_lead_seconds=45.0):
    """How likely a user who comes back for run `run_index` still finds the conversation cached.

    From the fitted returns after the run before: its answer took some time and the user
    some more, and the lifetime counts from the start of that request. Pings planned while
    users are away keep it alive for longer. A conversation whose last request was not
    seen here is decided on this chance.
    """
    ttl = spec.cache_ttl_seconds
    if ttl <= 0:
        return 0.0
    row = demand.positions.get(run_index - 1, demand.pooled)
    if not row.returns:
        row = demand.pooled
    gaps = sorted(observation[0] for observation in row.returns)
    if not gaps:
        return 0.0
    durations = [response[2] for response in row.responses] or [0.0]
    window = ttl + max(0, max_pings) * max(0.0, ttl - ping_lead_seconds)
    found = sum(bisect_left(gaps, window - duration) for duration in durations)
    return found / (len(gaps) * len(durations))


def _quadrature(ordered, branches, seed, start=0):
    """Return (value, probability) pairs for ordered[start:].

    The exact empirical distribution when it has at most `branches` values, else
    one seeded draw from each of `branches` equal strata, weighted by stratum size.
    """
    count = len(ordered) - start
    if count <= branches:
        return tuple((k, v / count) for k, v in Counter(ordered[start:]).items())
    rng = Random(seed)
    samples = Counter()
    for i in range(branches):
        lo = start + i * count // branches
        hi = start + (i + 1) * count // branches
        samples[ordered[rng.randrange(lo, hi)]] += hi - lo
    return tuple((s, n / count) for s, n in samples.items())


def _return_support(demand, pos, sampler):
    row = demand.positions.get(pos, demand.pooled)
    if not row.returns and not row.no_return:
        row = demand.pooled
    if not row.returns:
        return (), row.no_return
    returns = []
    if sampler == "brownian":
        deltas = [log1p(new) - log1p(old) for _, old, new, _ in row.returns]
        drift, sigma = fmean(deltas), pstdev(deltas)
        # Keep pairing between observed return gaps and growth ranks. Transform
        # the empirical growth rank into a normal innovation on log arrivals.
        ranks = {}
        seen = 0
        for value, count in sorted(Counter(deltas).items()):
            ranks[value] = (seen + count / 2) / len(deltas)
            seen += count
        for (gap, old, new, fraction), delta in zip(row.returns, deltas):
            shift = drift + sigma * NormalDist().inv_cdf(ranks[delta])
            returns.append(
                (gap, old, new, shift, 1.0 if fraction is None else fraction)
            )
    else:
        returns = [
            (gap, old, new, 0.0, 1.0 if fraction is None else fraction)
            for gap, old, new, fraction in row.returns
        ]
    return tuple(sorted(returns)), row.no_return


def _outcomes(demand, pos, branches, seed, sampler, start):
    row = demand.positions.get(pos, demand.pooled)
    responses = _quadrature(sorted(row.responses), branches, seed + 2 * pos)
    returns, stops = demand.return_support(pos, sampler)
    count = len(returns) - start
    total = count + stops
    if not count:
        return responses, float(bool(stops)), ()
    scale = count / total
    return (
        responses,
        stops / total,
        tuple(
            (obs, p * scale)
            for obs, p in _quadrature(returns, branches, seed + 2 * pos + 1, start)
        ),
    )
