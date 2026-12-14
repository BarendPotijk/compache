"""The planner: each request's view and the pings after its answer, by expected cost."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from math import expm1, inf, isfinite, log1p
from operator import itemgetter

from compache.errors import ContractError

from .contracts import number
from .demand import freeze_distribution
from .pricing import _charge, repeat_ping_charge


@dataclass(frozen=True)
class _View:
    name: str
    size: int
    shared: int
    rewrite_shared: int
    extra: float
    admitted: bool
    admission_margin_tokens: int


def _views(candidates):
    if not isinstance(candidates, (list, tuple)) or not 1 <= len(candidates) <= 32:
        raise ContractError(
            "supply 1–32 feasible views, with the current unmodified view first"
        )
    result = []
    names = set()
    for c in candidates:
        required = {
            "name",
            "input_tokens",
            "shared_prefix_tokens",
            "rewrite_prefix_tokens",
        }
        if not isinstance(c, dict) or not required <= set(c) <= required | {
            "extra_cost",
            "admitted",
            "admission_margin_tokens",
        }:
            raise ContractError("invalid distribution view fields")
        name, size, shared, rewrite = (
            c[k]
            for k in (
                "name",
                "input_tokens",
                "shared_prefix_tokens",
                "rewrite_prefix_tokens",
            )
        )
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ContractError("candidate names must be unique and nonempty")
        number(size, "input_tokens", integer=True)
        number(shared, "shared_prefix_tokens", 0, size, integer=True)
        number(
            rewrite,
            "rewrite_prefix_tokens",
            0,
            min(size, result[0].size if result else size),
            integer=True,
        )
        extra = c.get("extra_cost", 0)
        number(extra, "extra_cost")
        if not result and (rewrite != size or extra):
            raise ContractError(
                "first (keep) view must share its full current view and have zero rewrite cost"
            )
        admitted = c.get("admitted", True)
        if type(admitted) is not bool:
            raise ContractError("admitted must be boolean")
        margin = c.get("admission_margin_tokens", 0)
        number(margin, "admission_margin_tokens", integer=True)
        result.append(_View(name, size, shared, rewrite, extra, admitted, margin))
        names.add(name)
    return tuple(result)


# Bounds the states one planning call expands, whatever the size of the fitted
# profile. Past it the planner returns no action (status search_budget_exhausted)
# rather than a partial score.
MAX_SEARCH_STATES = 25000


class _BudgetExceeded(Exception):
    pass


@dataclass(frozen=True)
class _PingContinuation:
    """A confirmed ping's receipt, and the deadlines that can still keep the cache warm."""

    dispatch: float
    observed: float
    deadlines: tuple
    input_tokens: int
    reusable_tokens: int
    foreground_reusable_tokens: int | None
    output_tokens: int
    uncached_input_rate: float | None
    return_start: int
    returns: int
    stops: int

    @classmethod
    def from_receipt(cls, receipt, search, duration, max_pings):
        required = {
            "elapsed_seconds",
            "remaining_due_after_start_seconds",
            "input_tokens",
            "reusable_tokens",
            "output_tokens",
        }
        if not isinstance(receipt, Mapping) or not (
            required
            <= receipt.keys()
            <= required
            | {
                "observed_elapsed_seconds",
                "uncached_input_rate",
                "foreground_reusable_tokens",
            }
        ):
            raise ContractError("invalid after_ping fields")
        dispatch = receipt["elapsed_seconds"]
        observed = receipt.get("observed_elapsed_seconds", dispatch)
        number(dispatch, "elapsed_seconds", duration)
        number(observed, "observed_elapsed_seconds", dispatch)
        held = receipt["input_tokens"]
        reusable = receipt["reusable_tokens"]
        output = receipt["output_tokens"]
        number(held, "input_tokens", integer=True)
        number(reusable, "reusable_tokens", 0, held, integer=True)
        foreground = receipt.get("foreground_reusable_tokens")
        if foreground is not None:
            number(foreground, "foreground_reusable_tokens", 0, reusable, integer=True)
        number(output, "output_tokens", integer=True)
        rate = receipt.get("uncached_input_rate")
        if rate is not None:
            number(rate, "uncached_input_rate")
        slots = receipt["remaining_due_after_start_seconds"]
        if not isinstance(slots, (list, tuple)) or len(slots) > max(0, max_pings - 1):
            raise ContractError("remaining deadlines exceed the original ping budget")
        deadlines = []
        previous = None
        for slot in slots:
            number(slot, "remaining ping deadline")
            if previous is not None and slot <= previous:
                raise ContractError("remaining ping deadlines must strictly increase")
            previous = slot
            if slot > dispatch and slot >= observed:
                deadlines.append(slot)
        # The newly confirmed cache expires from dispatch, even if its receipt
        # arrives late. Only a consecutive, still-warm chain is actionable.
        last_refresh = dispatch
        for i, due in enumerate(deadlines):
            if (
                due - last_refresh >= search.spec.cache_ttl_seconds
                or due > duration + search.demand.horizon
            ):
                deadlines = deadlines[:i]
                break
            last_refresh = due
        returns, stops = search.demand.return_support(search.index, search.sampler)
        start = bisect_right(returns, observed - duration, key=itemgetter(0))
        return cls(
            dispatch,
            observed,
            tuple(deadlines),
            held,
            reusable,
            foreground,
            output,
            rate,
            start,
            len(returns) - start,
            stops,
        )

    def anchor_views(self, views, answer):
        """Move all candidate baselines to the measured keep input including its answer."""
        anchored = []
        original = views[0].size
        for i, view in enumerate(views):
            held = self.input_tokens + view.size - original
            if i and held <= 0:
                # The forecast cut would remove the entire measured prompt.
                # Retain its existing size estimate, as in edit accounting.
                held = view.size + answer
            shared = min(view.rewrite_shared, held, self.input_tokens)
            anchored.append(
                replace(view, size=held, rewrite_shared=shared if i else held)
            )
        return tuple(anchored)


class _Search:
    """One planning call: checked options, the frozen profile and the cost recursion.

    `arrived` scores a run before it is answered and `after` once it is. Both are
    memoized for this call only.
    """

    def __init__(
        self,
        profile,
        spec,
        run_index,
        candidates,
        *,
        ping_allowed,
        ping_has_private_suffix,
        max_pings,
        ping_lead_seconds,
        lookahead,
        reserve_tokens,
        branches,
        seed,
        sampler,
        current_arrival_tokens,
        shared_header_tokens,
        ambient_header_tokens,
        ambient_hit_probability,
        cache_read_share,
    ):
        number(run_index, "run_index", 1, integer=True)
        number(lookahead, "lookahead", 1, 4, integer=True)
        number(branches, "branches", 1, 12, integer=True)
        number(seed, "seed", 0, integer=True)
        number(max_pings, "max_pings", 0, 8, integer=True)
        number(ping_lead_seconds, "ping_lead_seconds")
        number(reserve_tokens, "reserve_tokens", 0, spec.context_tokens, integer=True)
        if type(ping_allowed) is not bool or sampler not in ("empirical", "brownian"):
            raise ContractError("invalid ping availability or demand sampler")
        if type(ping_has_private_suffix) is not bool:
            raise ContractError("ping_has_private_suffix must be boolean")
        number(cache_read_share, "cache_read_share", 0, 1)
        self.read_share = cache_read_share
        self.private_ping = ping_has_private_suffix
        self.actual_idle = False
        self.ping_economics = {}
        if current_arrival_tokens is not None:
            number(current_arrival_tokens, "current_arrival_tokens", integer=True)
        number(shared_header_tokens, "shared_header_tokens", integer=True)
        number(ambient_header_tokens, "ambient_header_tokens", integer=True)
        number(ambient_hit_probability, "ambient_hit_probability", 0, 1)
        self.shared_header_tokens = shared_header_tokens
        self.ambient_header_tokens = ambient_header_tokens
        self.ambient_hit_probability = ambient_hit_probability
        self.demand = freeze_distribution(profile, spec)
        self.views = _views(candidates)
        self.spec = spec
        self.expanded_states = 0
        self.index = run_index
        self.depth = lookahead
        self.cap = spec.context_tokens - reserve_tokens
        self.interval = spec.cache_ttl_seconds - ping_lead_seconds
        self.max_pings = (
            max_pings
            if ping_allowed and 0 < self.interval < spec.cache_ttl_seconds
            else 0
        )
        self.branches = branches
        self.seed = seed
        self.sampler = sampler
        # Scope the memo tables to this decision, with numeric state rather than
        # thread IDs, model answers or hypothetical future demand paths as keys.
        self.arrived = lru_cache(maxsize=8192)(self._arrived)
        self.after = lru_cache(maxsize=8192)(self._after)

    def count_state(self):
        self.expanded_states += 1
        if self.expanded_states > MAX_SEARCH_STATES:
            raise _BudgetExceeded

    def clear(self):
        self.arrived.cache_clear()
        self.after.cache_clear()

    def metadata(self, *, idle=False):
        row = self.demand.positions.get(self.index)
        start = self.index + int(idle)
        forecasts = {}
        for pos in range(start, start + self.depth):
            calls, source = self.demand.call_forecast(pos)
            cohort = self.demand.positions.get(pos)
            forecasts[str(pos)] = {
                "expected_calls": calls,
                "source": source,
                "observed_runs": cohort.observed_runs if cohort else 0,
                "unknown_runs": cohort.unknown_runs if cohort else 0,
            }
        return {
            "objective": "expected cumulative modeled cost",
            "unit": "fresh_input_token_equivalents",
            "lookahead": self.depth,
            "expanded_states": self.expanded_states,
            "max_search_states": MAX_SEARCH_STATES,
            "terminal_value": 0,
            "idle_horizon_seconds": self.demand.horizon,
            "sampler": self.sampler,
            "quadrature_strata": self.branches,
            "seed": self.seed,
            "training_threads": self.demand.threads,
            "calls_per_run": {
                "training_observed_runs": self.demand.pooled.observed_runs,
                "training_unknown_runs": self.demand.pooled.unknown_runs,
                "by_position": forecasts,
            },
            "shared_header_tokens_now": self.shared_header_tokens,
            "ambient_header_tokens": self.ambient_header_tokens,
            "ambient_hit_probability": self.ambient_hit_probability,
            "position_threads": len(row.responses) if row else 0,
            "position_return_landmarks": len(row.returns) + row.no_return if row else 0,
            "endpoint_evidence": {
                "training_returns_observed": self.demand.pooled.observed_endpoints,
                "training_returns_unknown": len(self.demand.pooled.returns)
                - self.demand.pooled.observed_endpoints,
                "unknown_reuse_fraction_assumption": 1.0,
            },
            "pooled_return_fallback_at_position": not row
            or not (row.returns or row.no_return),
            "ping_actions_enabled": self.max_pings > 0,
            "continuation": "Eligible current-history rewrites can be deferred. Newly arriving content appends until the next real decision; the host revalidates actual views.",
        }

    def kernel(self, pos):
        return self.demand.kernel(pos, self.branches, self.seed, self.sampler, 0)

    def arrival_size(self, observation, previous):
        _, old, new, shift, _ = observation
        if self.sampler == "empirical":
            return new
        log_size = log1p(old if previous is None else previous) + shift
        if log_size > log1p(self.spec.context_tokens + 1):
            # All larger current arrivals exceed the hard cap by themselves.
            return self.spec.context_tokens + 1
        return max(0, round(expm1(log_size)))

    def foreground_cost(self, pos, size, shared):
        cost = _charge(self.spec, size, shared, 0, self.read_share)
        header = min(size, self.ambient_header_tokens)
        if pos > self.index and self.ambient_hit_probability and header > shared:
            # Other threads may preserve the same header on either path.
            cost += self.ambient_hit_probability * (
                _charge(self.spec, size, header, 0, self.read_share) - cost
            )
        return cost

    def _arrived(self, pos, depth, view, growth, shared, arrival):
        """Expected cost from run `pos` on, once view `view` is chosen for it.

        Its input with `shared` tokens cached, its extra calls, and over the
        sampled answers their output plus the best schedule after each. Infinite
        when the view is not admitted, exceeds the input cap, or a sampled answer
        overflows the context window.
        """
        self.count_state()
        choice = self.views[view]
        size = choice.size + growth
        # This error allowance is measured for the actual edit at arrival.
        # Future simulated edits have their own growth distribution and reserve.
        margin = choice.admission_margin_tokens if pos == self.index else 0
        if not choice.admitted or size + margin > self.cap:
            return inf
        responses, _, _ = self.kernel(pos)
        total = self.foreground_cost(pos, size, shared)
        # The view is chosen before knowing the run's physical call count.
        # Its initial prompt recurs on every extra call, even after a cold
        # first send. This cost is linear in the count, so its empirical mean
        # is exact for this term regardless of the response quadrature.
        expected_calls, _ = self.demand.call_forecast(pos)
        if expected_calls > 1:
            total += (expected_calls - 1) * _charge(
                self.spec, size, size, 0, self.read_share
            )
        for (out, history_out, duration), p in responses:
            if size + margin + out > self.spec.context_tokens:
                return inf
            continuation = (
                min(
                    self.after(
                        pos, depth - 1, view, growth, history_out, duration, arrival
                    )
                )
                if depth > 1
                else 0.0
            )
            total += p * (self.spec.output_rate(size) * out + continuation)
        return total

    def _after(
        self,
        pos,
        depth,
        view,
        growth,
        history_out,
        duration,
        arrival,
        held_cache_tokens=None,
        after_ping=None,
    ):
        """Expected cost after run `pos` is answered, one score per ping count.

        Score n sends up to n pings, cancelled by a return. Each weighs the chance
        the user never returns against the sampled returns, and on each return
        takes the cheapest next view.
        """
        self.count_state()
        size = self.views[view].size + growth
        held = size + history_out
        if after_ping is None:
            initial_prefix = (
                size if held_cache_tokens is None else min(size, held_cache_tokens)
            )
            repeat_prefix = held
            output = self.spec.ping_output_tokens
            refreshed = 0
            start = 0
            deadlines = tuple(
                i * self.interval
                for i in range(1, self.max_pings + 1)
                if duration < self.interval
                and i * self.interval <= duration + self.demand.horizon
            )
        else:
            # The ping already paid for the appended answer. Even a lapse can
            # use its cached blocks on a return before the new TTL expires.
            initial_prefix = repeat_prefix = after_ping.reusable_tokens
            held = after_ping.input_tokens
            output = after_ping.output_tokens
            refreshed = after_ping.dispatch
            start = after_ping.return_start
            deadlines = after_ping.deadlines if self.max_pings else ()
        # A repeat's actual input can exceed the canonical foreground view
        # when the host appends a maintenance-only suffix.
        eligible_size = size if after_ping is None else held
        if (
            eligible_size < self.spec.cache_min_tokens
            or held > self.cap
            or held + output > self.spec.context_tokens
        ):
            deadlines = ()
        _, p_stop, returns = self.demand.kernel(
            pos, self.branches, self.seed, self.sampler, start
        )
        ping_costs = [0.0]
        if deadlines:
            if after_ping is None:
                first = _charge(
                    self.spec, held, initial_prefix, output, self.read_share
                )
                repeat = _charge(
                    self.spec, held, repeat_prefix, output, self.read_share
                )
            else:
                first = repeat = repeat_ping_charge(
                    self.spec,
                    held,
                    repeat_prefix,
                    output,
                    uncached_input_rate=after_ping.uncached_input_rate,
                    read_share=self.read_share,
                )
            ping_costs.extend(first + n * repeat for n in range(len(deadlines)))
        scores = []
        next_views = range(len(self.views)) if view == 0 else (view,)

        def foreground_prefix(sent, warm, fraction):
            if not warm:
                return 0
            available = repeat_prefix if sent else initial_prefix
            if (
                after_ping is not None
                and after_ping.foreground_reusable_tokens is not None
            ):
                available = min(available, after_ping.foreground_reusable_tokens)
            elif after_ping is None and self.private_ping:
                # Refreshing a sibling maintenance message can extend the
                # prior eligible foreground prefix, but cannot promote its tail.
                available = min(available, initial_prefix)
            return int(available * fraction)

        for n, stop_cost in enumerate(ping_costs):
            total = p_stop * stop_cost
            for obs, p in returns:
                gap = obs[0]
                incoming = self.arrival_size(obs, arrival)
                future_growth = growth + history_out + incoming
                # An arriving user cancels a timer even at the same timestamp.
                end = duration + gap
                sent = bisect_left(deadlines, end, hi=n)
                last_refresh = deadlines[sent - 1] if sent else refreshed
                warm = end - last_refresh < self.spec.cache_ttl_seconds
                cached = foreground_prefix(sent, warm, obs[4])
                choices = []
                for other in next_views:
                    rewrite = other != view
                    # All newly appended demand comes after the historical
                    # checkpoint. A later rewrite retains only its original
                    # matching prefix, irrespective of appended history size.
                    shared = (
                        min(cached, self.views[other].rewrite_shared)
                        if rewrite
                        else cached
                    )
                    cost = self.arrived(
                        pos + 1, depth, other, future_growth, shared, incoming
                    )
                    choices.append(cost + (self.views[other].extra if rewrite else 0))
                total += p * (ping_costs[sent] + min(choices))
            scores.append(total)
        if self.actual_idle and pos == self.index and len(scores) > 1:
            # Only one future foreground call can monetize this idle interval.
            # Once that call executes, both branches have published its prefix.
            # The recursive model still prices subsequent calls and view choices.
            support, stops = self.demand.return_support(pos, self.sampler)
            support = support[start:]
            landmarks = len(support) + stops
            if not landmarks:
                return tuple(scores[:1])
            for n in range(1, len(scores)):
                paid = stops * ping_costs[n]
                gross = sent_count = helped = 0
                for obs in support:
                    end = duration + obs[0]
                    sent = bisect_left(deadlines, end, hi=n)
                    if not sent:
                        continue
                    sent_count += 1
                    paid += ping_costs[sent]
                    before = foreground_prefix(
                        0, end - refreshed < self.spec.cache_ttl_seconds, obs[4]
                    )
                    last = deadlines[sent - 1]
                    after = foreground_prefix(
                        sent, end - last < self.spec.cache_ttl_seconds, obs[4]
                    )
                    if after <= before:
                        continue
                    appended = growth + history_out + self.arrival_size(obs, arrival)
                    gain = 0.0
                    for other in next_views:
                        candidate = self.views[other]
                        next_size = candidate.size + appended
                        if not candidate.admitted or next_size > self.cap:
                            # A forced host rewrite has no attested reusable prefix.
                            continue
                        bound = candidate.rewrite_shared if other != view else next_size
                        gain = max(
                            gain,
                            self.foreground_cost(pos + 1, next_size, min(before, bound))
                            - self.foreground_cost(
                                pos + 1, next_size, min(after, bound)
                            ),
                        )
                    gross += gain
                    helped += gain > 0
                sent_count += stops
                cost = paid / landmarks
                gross /= landmarks
                if isfinite(scores[0]) and isfinite(scores[n]):
                    # Adaptive view selection bounds the incremental gain by
                    # the largest per-action discount on an admissible view.
                    floor = scores[0] - (gross - cost)
                    scores[n] = floor if len(next_views) == 1 else max(scores[n], floor)
                self.ping_economics[n] = {
                    "return_landmarks": len(support),
                    "terminal_landmarks": stops,
                    "dispatch_probability": sent_count / landmarks,
                    "beneficial_return_probability": helped / landmarks,
                    "expected_ping_cost": cost,
                    "max_expected_foreground_savings": gross,
                    "expected_net_savings": scores[0] - scores[n]
                    if isfinite(scores[0]) and isfinite(scores[n])
                    else None,
                }
        return tuple(scores)


def _cost_dict(costs):
    return {k: (v if isfinite(v) else None) for k, v in costs.items()}


def plan_distribution(
    profile,
    spec,
    *,
    run_index,
    candidates,
    warm,
    ping_allowed=True,
    ping_has_private_suffix=False,
    max_pings=1,
    ping_lead_seconds=45,
    lookahead=3,
    reserve_tokens=0,
    branches=3,
    seed=0,
    sampler="empirical",
    current_arrival_tokens=None,
    shared_header_tokens=0,
    ambient_header_tokens=0,
    ambient_hit_probability=0.0,
    cache_read_share=1.0,
):
    """Choose the feasible current view with lowest expected cost over `lookahead` runs.

    Supply the unmodified view first, followed by the cuts the policy admits.
    `shared_prefix_tokens` compares each view to the previous actual request.
    `rewrite_prefix_tokens` compares each view to the unmodified current request.
    Both count only tokens whose bytes match, under the host token ruler. An
    optional `extra_cost` is in fresh input token equivalents.
    `shared_header_tokens` is the available scoped common system/default-tools
    prefix now. Later requests use the separate ambient forecast. Prefixes
    rooted at the same first token overlap, so only the larger match is priced.
    """
    if type(warm) is not bool:
        raise ContractError("warm must be boolean")
    search = _Search(
        profile,
        spec,
        run_index,
        candidates,
        ping_allowed=ping_allowed,
        ping_has_private_suffix=ping_has_private_suffix,
        max_pings=max_pings,
        ping_lead_seconds=ping_lead_seconds,
        lookahead=lookahead,
        reserve_tokens=reserve_tokens,
        branches=branches,
        seed=seed,
        sampler=sampler,
        current_arrival_tokens=current_arrival_tokens,
        shared_header_tokens=shared_header_tokens,
        ambient_header_tokens=ambient_header_tokens,
        ambient_hit_probability=ambient_hit_probability,
        cache_read_share=cache_read_share,
    )
    try:
        costs = {
            v.name: search.arrived(
                run_index,
                lookahead,
                i,
                0,
                max(v.shared if warm else 0, min(v.size, shared_header_tokens)),
                current_arrival_tokens,
            )
            + v.extra
            for i, v in enumerate(search.views)
        }
        best = min(costs, key=costs.get)
        viable = isfinite(costs[best])
        return {
            "action": best if viable else None,
            "expected_cost": costs[best] if viable else None,
            "costs": _cost_dict(costs),
            "status": "ok" if viable else "no_feasible_view_in_modeled_horizon",
            **search.metadata(),
        }
    except _BudgetExceeded:
        return {
            "action": None,
            "expected_cost": None,
            "costs": {},
            "status": "search_budget_exhausted",
            **search.metadata(),
        }
    finally:
        search.clear()


def plan_distribution_idle(
    profile,
    spec,
    *,
    run_index,
    candidates,
    answer_tokens,
    duration_seconds,
    held_cache_tokens=None,
    after_ping=None,
    ping_allowed=True,
    ping_has_private_suffix=False,
    max_pings=1,
    ping_lead_seconds=45,
    lookahead=3,
    reserve_tokens=0,
    branches=3,
    seed=0,
    sampler="empirical",
    current_arrival_tokens=None,
    shared_header_tokens=0,
    ambient_header_tokens=0,
    ambient_hit_probability=0.0,
    cache_read_share=1.0,
):
    """Optimize a cancel-on-return ping schedule and costs over `lookahead` future runs.

    The first view is the actual submitted input. `answer_tokens` is the rendered
    history footprint of the known response. Any additional views are eligible
    deferred cuts of that same prompt. Supply `held_cache_tokens` when the host
    knows the completed request's reusable prefix capacity. It caps reads on
    the next request or first ping, until a new request refreshes the cache.
    Due times and offsets are seconds from the request start.
    The actual idle decision integrates timer charges and maximum incremental
    return credits across the full fitted timing cohort before selecting a
    schedule. Optional fitted endpoint evidence reduces the common reusable
    prefix after ordinary and private maintenance refreshes. Each additional
    foreground call rereads the first foreground call. If a timer sends an
    extra private maintenance message, set ping_has_private_suffix so the
    initial decision caps its foreground benefit at the known prior prefix.

    After a confirmed ping, pass its actual dispatch offset in elapsed_seconds,
    optional receipt offset in observed_elapsed_seconds, remaining offered
    deadlines in remaining_due_after_start_seconds, and its input_tokens,
    reusable_tokens and output_tokens together in after_ping. An optional
    foreground_reusable_tokens caps what a foreground return can read, as after
    a ping with a private suffix. Scores then cover future spend only,
    conditional on no return through receipt time. The ping input includes the
    foreground answer. A repeat sends the same input and uses the measured
    output count as its output forecast. Its optional uncached_input_rate, the
    measured fresh/write cost per unread input token, prices the repeat's unread
    tokens. Each new foreground run keeps its original modeled ping budget and
    output assumption.
    """
    number(answer_tokens, "answer_tokens", integer=True)
    number(duration_seconds, "duration_seconds")
    if held_cache_tokens is not None:
        number(held_cache_tokens, "held_cache_tokens", integer=True)
    search = _Search(
        profile,
        spec,
        run_index,
        candidates,
        ping_allowed=ping_allowed,
        ping_has_private_suffix=ping_has_private_suffix,
        max_pings=max_pings,
        ping_lead_seconds=ping_lead_seconds,
        lookahead=lookahead,
        reserve_tokens=reserve_tokens,
        branches=branches,
        seed=seed,
        sampler=sampler,
        current_arrival_tokens=current_arrival_tokens,
        shared_header_tokens=shared_header_tokens,
        ambient_header_tokens=ambient_header_tokens,
        ambient_hit_probability=ambient_hit_probability,
        cache_read_share=cache_read_share,
    )
    search.actual_idle = True
    extra = {"ping_economics": search.ping_economics}
    continuation = None
    try:
        if after_ping is not None:
            continuation = _PingContinuation.from_receipt(
                after_ping, search, duration_seconds, max_pings
            )
            total = continuation.returns + continuation.stops
            extra["support"] = {
                "returns": continuation.returns,
                "no_return": continuation.stops,
                "return_probability": continuation.returns / total if total else None,
            }
            if (
                continuation.observed >= duration_seconds + search.demand.horizon
                or not total
            ):
                return {
                    "pings": 0,
                    "due_after_start_seconds": [],
                    "costs": {},
                    "expected_cost": None,
                    "status": "idle_horizon_elapsed"
                    if total
                    else "no_observed_idle_survivors",
                    **extra,
                    **search.metadata(idle=True),
                }
            if continuation.foreground_reusable_tokens is None:
                search.views = continuation.anchor_views(search.views, answer_tokens)
                answer_tokens = 0  # Already included in every rebased candidate.
        values = search.after(
            run_index,
            lookahead,
            0,
            0,
            answer_tokens,
            duration_seconds,
            current_arrival_tokens,
            held_cache_tokens,
            continuation,
        )
        best = min(range(len(values)), key=values.__getitem__)
        viable = isfinite(values[best])
        n = best if viable else 0
        return {
            "pings": n,
            "due_after_start_seconds": list(continuation.deadlines[:n])
            if continuation is not None
            else [i * search.interval for i in range(1, n + 1)],
            "costs": _cost_dict(dict(enumerate(values))),
            "expected_cost": values[best] if viable else None,
            "status": "ok" if viable else "no_feasible_view_in_modeled_horizon",
            **extra,
            **search.metadata(idle=True),
        }
    except _BudgetExceeded:
        return {
            "pings": 0,
            "due_after_start_seconds": [],
            "expected_cost": None,
            "costs": {},
            "status": "search_budget_exhausted",
            **extra,
            **search.metadata(idle=True),
        }
    finally:
        search.clear()
