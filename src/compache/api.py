"""Fit a policy on recorded threads, price it on others, and apply it to live ones."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import agent
from .errors import ContractError
from .models import Model, cache_lifetimes, model_spec, pricing
from .optimizer.contracts import number, seconds
from .optimizer.replay import arm_costs, replay_workload
from .optimizer.solve import solve_workload
from .policy import _CHAT as _CHAT
from .policy import Policy
from .policy import _duration as _duration
from .policy import _window as _window
from .profile import header_size, measure, workload
from .record import SIZES_ONLY, is_record
from .record import load as load_record
from .session import _AGENT_PAGE as _AGENT_PAGE
from .session import _SESSIONS as _SESSIONS
from .session import Session, Turn
from .session import _counters as _counters
from .session import _thought as _thought
from .threads import (
    Rows,
    Thread,
    load_threads,
    read_jsonl,
    recorded,
    system_prompt_of,
)
from .wire import TTLS

__all__ = ["Policy", "Session", "Turn", "fit", "replay"]

_HORIZON_SECONDS = 86400


def _rows(source) -> list:
    if source is None:
        return []
    if isinstance(source, (str, Path)):
        return list(read_jsonl(source))
    return list(source)


def _labels(labels, threads) -> list:
    """Label rows as given, or those a record folder of threads carries itself."""
    if labels is None and is_record(threads):
        return load_record(threads)[1]
    return _rows(labels)


def _threads(source, model=None):
    """Threads priced as one model, its spec, what the rows record about themselves, and the model.

    Without `model` the threads are priced as the model most of them record.
    """
    rows = _rows(source)
    if not rows:
        raise ContractError("no threads: expected at least one conversation")
    found = recorded(rows)
    if model is None:
        model = found["model"]
        if model is None:
            raise ContractError(
                "the threads do not record which model answered: name it with --model or model="
            )
    spec = model_spec(model)
    found["headers"] = _headers(rows, spec)
    return load_threads(rows, model=spec.model_id), spec, found, model


def _headers(rows, spec) -> dict:
    """Tokens of the instructions and tools that each thread says it opened its requests with."""
    sizes = {}
    for row in rows:
        row = row.to_dict() if isinstance(row, Thread) else row
        if not isinstance(row, dict) or not isinstance(row.get("thread_id"), str):
            continue
        tokens = sum(
            spec.text_tokens("." * row[key])
            for key in ("system_bytes", "tools_bytes")
            if type(row.get(key)) is int
        )
        if not tokens:
            prompt, tools = system_prompt_of(row), row.get("tools")
            tools = tools if isinstance(tools, list) else ()
            tokens = header_size(spec, prompt or "", tools)
        sizes[row["thread_id"].strip()] = tokens
    return sizes


def _calls(threads):
    """Model calls per turn where the record has them and any turn made more than one."""
    counts = {run.run_id: run.calls for t in threads for run in t.runs if run.calls}
    return counts if any(n > 1 for n in counts.values()) else None


def _observed_until(threads, given, read=None):
    """When the record ends: `given` if set, else `read`, when the rows say they were read.

    `read` is passed over when even the earliest turn ended less than a day before it. Then, as
    when neither is known, the record ends a day after the last turn, and every thread is taken
    to be over.
    """
    if given is not None:
        return given
    ends = [seconds(run.ended_at) for t in threads for run in t.runs]
    if read is not None and seconds(read) - min(ends) >= _HORIZON_SECONDS:
        return read
    end = datetime.fromtimestamp(max(ends), timezone.utc) + timedelta(
        seconds=_HORIZON_SECONDS
    )
    return end.isoformat().replace("+00:00", "Z")


def fit(
    threads: Rows,
    labels: Rows | None = None,
    *,
    model: Model | None = None,
    system_prompt: str | None = None,
    tools: Iterable[dict] | None = None,
    observed_until: str | None = None,
    min_retention: float | None = None,
    **options: Any,
) -> Policy:
    """Fit what to keep in view, how many keep-warm pings to send and how long the cache is to live.

    `threads` and `labels` are paths to JSONL files or folders of them, or
    lists of dicts. A `compache.record` folder as `threads` brings its own
    labels. Without labels a chat policy fits only the caching and keeps the
    whole history in view. `model` names a known model or gives a model spec.
    Left out, it is the model the threads record, as are the system prompt,
    the tools and when the record was read. `observed_until` is when the
    record was cut, for a record that ends while conversations were still going.

    `min_retention` is the training minimum before recovery (default 0.8). It
    holds on the training threads only: `replay` measures it on others.
    `agent=True` or `False` overrides whether the threads are fitted as an
    agent's. `lifetimes` replaces the other cache lifetimes priced: model
    specs, or `()` for the default lifetime only. Other `options` go to the solver.

    Every candidate is replayed against the provider's cache rules at the
    threads' own timestamps, each thread priced by a model of returns fitted on
    the others, and the cheapest wins after paying for what it would fetch back.
    Where a known model can be asked for another cache lifetime, as Claude can
    for an hour, every candidate is priced under that too. Where the threads
    record several model calls in a turn, those are priced.

    Where turns are loops of many model calls, as an agent's are, the policy
    decides call by call instead: which tool results stay in view, and what
    keeps the cache warm while a tool runs. What replies quote from earlier
    results says which were still needed, so an agent's record needs no labels.
    """
    labels = _labels(labels, threads)
    threads, spec, found, model = _threads(threads, model)
    lifetimes = options.pop("lifetimes", None)
    if lifetimes is None:
        lifetimes = cache_lifetimes(model)
    for other in lifetimes:
        if other.cache_ttl_seconds not in TTLS:
            raise ContractError(
                f"no request can ask for cache entries of {other.cache_ttl_seconds:g} seconds"
            )
    opens = found["headers"] if system_prompt is None and tools is None else {}
    if system_prompt is None:
        system_prompt = found["system_prompt"] or ""
    tools = list(found["tools"] or ()) if tools is None else list(tools)
    header = {"system_prompt": system_prompt, "default_tools": tools}
    agentic = options.pop("agent", None)
    is_agent = agent.is_agentic(threads) if agentic is None else agentic
    if min_retention is not None:
        number(min_retention, "min_retention", 0, 1)
        if {"floor", "retention_floor", "tradeoff_floor"} & options.keys():
            raise ContractError("use min_retention by itself to set a training minimum")
        options["floor" if is_agent else "retention_floor"] = min_retention
    if is_agent:
        unknown = sorted(set(options) - {"floor", "reserve", "pings"})
        if unknown:
            raise ContractError(
                f"a policy that decides call by call is not fitted with {', '.join(unknown)}: "
                "give agent=False for one that decides per message"
            )
        artifact = agent.fit_agent(
            threads,
            spec,
            labels=labels,
            lifetimes=lifetimes,
            header_tokens=opens or header_size(spec, system_prompt, tools),
            **options,
        )
        return Policy({**artifact, "header": header, "pricing": pricing(model)})
    if all(t.to_dict().get("provenance") == SIZES_ONLY for t in threads):
        # No words to match a question against: see `solve_workload`.
        options.setdefault("match_questions", False)
    artifact = solve_workload(
        threads,
        labels,
        spec,
        observation_end=_observed_until(
            threads, observed_until, found["observed_until"]
        ),
        system_prompt=system_prompt,
        default_tools=tools,
        lifetimes=lifetimes,
        **{"calls_per_run": _calls(threads), **options},
    )
    scored = artifact["recipes"]
    artifact["fitted"] = {
        "threads": len(threads),
        "turns": artifact["solve"]["turns"],
        "labelled_turns": scored[0]["turns"] - scored[0]["unlabeled_runs"]
        if scored
        else 0,
        "unknown_requirements": scored[0]["unknown_requirements"] if scored else 0,
        "assessed_requirements": scored[0]["direct_required"]
        + scored[0]["historical_required"]
        if scored
        else 0,
        "unknown_turns": scored[0]["unknown_runs"] if scored else 0,
        "historical_requirements": scored[0]["historical_required"] if scored else 0,
        "candidate_cuts": len(scored),
    }
    # The policy file keeps the cut that won. The priced candidates stay under `solve`.
    artifact["recipes"] = [row for row in scored if row["eligible"]]
    artifact["header"] = {
        **header,
        "share_headers": options.get("share_headers", True),
    }
    artifact["pricing"] = pricing(model)
    # The measured workload, so that the calculator can show the policy at work on it.
    preset, scenario = workload(
        measure(threads, spec, labels),
        spec,
        model,
        header_size(spec, system_prompt, tools),
    )
    policy = Policy(artifact)
    scenario["retentionRequirement"] = policy.min_retention
    artifact["workload"] = {
        "model": preset,
        "scenario": scenario,
        "source": f"{len(threads):,} threads, {artifact['fitted']['turns']:,} turns",
    }
    return policy


def replay(
    policy: Policy | dict,
    threads: Rows,
    labels: Rows | None = None,
    *,
    observed_until: str | None = None,
    **options: Any,
) -> dict:
    """Price a fitted policy on threads it has not seen, against keeping everything.

    `policy` is a `Policy` or its artifact dict, not a path: read a file with
    `Policy.load`. Threads the policy was fitted on are refused. Returns the
    report as a dict. With labels it also says how much of what those threads
    needed stays in view, and adds the cost of fetching the rest back.
    """
    if not isinstance(policy, Policy):
        policy = Policy(policy)
    labels = _labels(labels, threads)
    threads, spec, found, _ = _threads(threads, policy.spec)
    header = policy.artifact.get("header") or {}
    retention = {
        "min_retention": policy.min_retention,
        "training_retention": (
            (policy.artifact.get("solve") or {}).get("chosen") or {}
        ).get("coverage"),
    }
    if policy.agentic:
        prompt, tools = header.get("system_prompt", ""), header.get("default_tools")
        opens = header_size(spec, prompt, tools or ())
        report = agent.replay_agent(
            policy.artifact,
            threads,
            labels=labels,
            header_tokens={k: v or opens for k, v in found["headers"].items()},
        )
        calls = report["calls"]
        costs = {"policy": report["policy_cost"]}
        if report["keep_everything_cost"] is not None:
            costs["keep_everything"] = report["keep_everything_cost"]
        return {
            **report,
            **retention,
            "heldout_retention": report["coverage"],
            "cost_per_1000_calls": policy._per_1000(costs, calls),
        }
    # Threads share a cached system prompt in the replay if they did in the fit.
    options.setdefault("share_headers", header.get("share_headers", True))
    options.setdefault("calls_per_run", _calls(threads))
    detail = replay_workload(
        threads,
        labels,
        policy.artifact,
        observation_end=_observed_until(
            threads, observed_until, found["observed_until"]
        ),
        system_prompt=header.get("system_prompt", ""),
        default_tools=header.get("default_tools", []),
        **options,
    )
    candidate, baseline = detail["candidate"], detail["baseline"]
    turns, replayed, recovery = arm_costs(candidate["ledger"])
    cost = replayed + recovery
    baseline_turns, keep, _ = arm_costs(baseline["ledger"])
    complete = candidate["complete"] and baseline["complete"]
    answers = [r for r in candidate["ledger"] if r["role"] == "answer"]
    per_thread = {}
    for row in answers:
        counts = per_thread.setdefault(row["thread_id"], [0, 0])
        counts[0] += row["historical_retained"]
        counts[1] += row["historical_required"]
    full_tokens = sum(r["canonical_part_tokens"] for r in answers)
    common_runs = {r["run_id"] for r in answers} & {
        r["run_id"] for r in baseline["ledger"] if r["role"] == "answer"
    }
    paired = {}
    for name, arm in (("policy", candidate), ("keep_everything", baseline)):
        _, charges, extra = arm_costs(
            [r for r in arm["ledger"] if r["run_id"] in common_runs]
        )
        paired[name] = charges + extra
    return {
        "threads": len(threads),
        "turns": turns,
        "planned_turns": candidate["planned_answers"],
        "policy_turns": turns,
        "baseline_turns": baseline_turns,
        "complete": complete,
        "policy_cost": cost,
        "replayed_cost": replayed,
        "recovery_cost": recovery,
        "keep_everything_cost": keep,
        "saving": 1 - cost / keep if complete and keep else None,
        "common_prefix": {
            "turns": len(common_runs),
            "cost_per_1000_turns": policy._per_1000(paired, len(common_runs)),
            "saving": 1 - paired["policy"] / paired["keep_everything"]
            if paired["keep_everything"]
            else None,
        },
        "pings": candidate["pings"],
        "needs_history": candidate["historical_required"] if labels else None,
        **retention,
        "heldout_retention": candidate["coverage"],
        "coverage": candidate["coverage"],
        "coverage_by_thread": {
            tid: {"retained": n, "required": d, "coverage": n / d if d else None}
            for tid, (n, d) in per_thread.items()
        },
        "unassessable_turns": candidate["unassessable_runs"],
        "unknown_requirements": sum(r["unknown_requirements"] for r in answers),
        "assessed_requirements": sum(r["assessed_requirements"] for r in answers),
        "tokens_kept": sum(r["sent_part_tokens"] for r in answers) / full_tokens
        if full_tokens
        else None,
        "cost_per_1000_turns": {
            **policy._per_1000({"policy": cost}, turns),
            **policy._per_1000({"keep_everything": keep}, baseline_turns),
        },
        "detail": detail,
    }
