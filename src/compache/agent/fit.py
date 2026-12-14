"""What a recipe costs on recorded conversations, the fit that picks one, and its replay."""

from __future__ import annotations

from dataclasses import asdict, replace

from ..agent_tools import ToolEvidence
from ..errors import ContractError
from ..optimizer.contracts import (
    DEFAULT_MIN_RETENTION,
    ModelSpec,
    digest,
    number,
    require_held_out,
)
from .calls import _ages, _conversations
from .flow import AgentRecipe, Flow

SCHEMA = "compache-agent-v1"
# A model's call for an archived result, in output tokens.
REOPEN_OUTPUT_TOKENS = 32
# Least share of the calls that rely on an earlier result that find it in view.
FLOOR = DEFAULT_MIN_RETENTION
# Minimum evidence for searching beyond the starter recipe.
_LEAST_KNOWN = 200
# The grid the fit prices: rounds kept in full, ratios, and ping caps.
_ROUNDS = (3, 5, 8, 12, 20, 30)
_RATIOS = (0.5, 1.0, 1.5, 2.0, 3.0, None)
_TOOL_PINGS = (0, 1, 3, 8, 11)
_USER_PINGS = (0, 1, 3)


def _priced(conversation, recipe, spec, reserve, header, heeded=True):
    """What one conversation costs under a recipe. `heeded` says whether what its calls need and is out
    of view is fetched back. None where a request would not fit.
    """
    cost = 0.0
    missed = pings = cuts = peak = 0
    lasting = header or spec
    flow = Flow(spec, recipe, reserve)
    opens = getattr(conversation, "header", 0)
    if opens < spec.cache_min_tokens or lasting.cache_ttl_seconds <= 0:
        opens = 0
    for i, call in enumerate(conversation):
        if call.thought:
            flow.add(call.thought, ("thought", i), again=True, held=True)
        if i and not conversation[i - 1].tool:
            # A new turn: what was reasoned in the ones before it can go.
            flow.release()
        flow.add(call.said)
        if call.found:
            flow.rounds += 1
            group = (
                conversation[i - 1].tool_group
                if i and conversation[i - 1].tool
                else None
            )
            for name, tokens in call.found:
                flow.add(tokens, name, group=group)
        cuts += bool(flow.cut(call.at))
        if opens and not flow.warm(call.at):
            # The conversation has gone from the cache. What opens it may be there still.
            used = conversation.header_used(call.at)
            there = used is not None and call.at - used < lasting.cache_ttl_seconds
            flow.sent(call.at, opens if there else 0)
            if header is not None and not there:
                more = header.write_multiplier - spec.write_multiplier
                cost += opens * more * spec.input_price_factor(flow.size)
        if flow.size > flow.cap:
            return None
        peak = max(peak, flow.size)
        lost = [n for n in call.needs or () if flow.gone(n)] if heeded else ()
        if lost:
            # The model asks for them first: a call that reads the same request.
            missed += 1
            cost += flow.charge(call.at, REOPEN_OUTPUT_TOKENS)
            flow.sent(call.at)
            for name in lost:
                flow.add(flow.sizes[name], name, again=True)
            if flow.size > flow.cap:
                return None
            peak = max(peak, flow.size)
        cost += flow.charge(call.at, call.output)
        flow.sent(call.at)
        most = recipe.wait_cap(call.tool_group) if call.tool else recipe.user_pings
        if most:
            back = conversation[i + 1].at if i + 1 < len(conversation) else None
            for due in flow.ping_times(call.end, most):
                if back is not None and due >= back:
                    break
                cost += flow.charge(due, spec.ping_output_tokens)
                flow.sent(due)
                pings += 1
    return cost, missed, pings, cuts, peak


def simulate(
    conversations,
    recipe: AgentRecipe,
    spec: ModelSpec,
    reserve: int = 0,
    header: ModelSpec | None = None,
):
    """What conversations cost under a recipe, every call and ping by the provider's cache rules.

    `header` is the lifetime that instructions and tools are cached for, where
    that is another than the conversation's. What fetching back costs is seen
    on the calls whose needs are known, and taken to be as much on the others.
    """
    cost = fetched = 0.0
    calls = known = asked = missed = pings = cuts = peak = 0
    for conversation in conversations:
        found = _priced(conversation, recipe, spec, reserve, header)
        if found is None:
            return None
        whole = plain = found[0]
        if found[1]:
            # The same with nothing fetched back: the difference is what that costs, here and later.
            plain = _priced(conversation, recipe, spec, reserve, header, False)[0]
        cost, fetched = cost + plain, fetched + whole - plain
        missed, pings, cuts = missed + found[1], pings + found[2], cuts + found[3]
        peak = max(peak, found[4])
        calls += len(conversation)
        known += sum(call.needs is not None for call in conversation)
        asked += sum(bool(call.needs) for call in conversation)
    return {
        "cost": cost + fetched * (calls / known if known else 1),
        "calls": calls,
        "asked": asked,
        "missed": missed,
        "pings": pings,
        "cuts": cuts,
        "largest_request": peak,
        "coverage": 1 - missed / asked if asked else None,
    }


def _cuts(conversations, spec) -> list[AgentRecipe]:
    """The cuts worth pricing: a grid that follows how far back these conversations reach."""
    if sum(c.needs is not None for calls in conversations for c in calls) < (
        _LEAST_KNOWN
    ):
        # Too little says what can go: only the cut that public runs taught is considered.
        return [replace(default_recipe(spec), tool_pings=0, user_pings=0)]
    ages = _ages(conversations)
    reach = {
        max(_ROUNDS[0], ages[min(len(ages) - 1, int(q * len(ages)))] + 1)
        for q in (0.8, 0.9, 0.95)
        if ages
    }
    return [
        AgentRecipe(rounds, ratio)
        for rounds in sorted({*_ROUNDS} | reach)
        for ratio in _RATIOS
    ]


def fit_agent(
    threads,
    spec: ModelSpec,
    *,
    labels=(),
    lifetimes=(),
    header_tokens: int | dict = 0,
    floor: float = FLOOR,
    reserve: int = 8192,
    pings: bool = True,
) -> dict:
    """Fit what an agent's conversations keep, on recorded ones. Returns a policy artifact.

    `floor` is the least share of calls that rely on an earlier result and find
    it in view before recovery. Each miss is priced as fetching it back. Every lifetime
    is priced for the whole request, and the longer ones for its instructions
    and tools alone. `pings=False` leaves keep-warm pings out of it.
    """
    number(floor, "min_retention", 0, 1)
    conversations = _conversations(threads, spec, header_tokens, labels)
    if sum(map(len, conversations)) < 2:
        raise ContractError("fitting an agent's policy needs recorded calls")
    specs = {s.cache_ttl_seconds: s for s in (spec, *lifetimes)}
    cuts = _cuts(conversations, spec)
    evidence = ToolEvidence(conversations)
    known = sum(c.needs is not None for calls in conversations for c in calls)
    relying = sum(bool(c.needs) for calls in conversations for c in calls)
    rows = []

    def price(recipe, asked, header=None):
        result = simulate(conversations, recipe, asked, reserve, header)
        if result is None:
            return None
        row = {
            "recipe": asdict(recipe),
            "cache_ttl_seconds": asked.cache_ttl_seconds,
            "header_ttl_seconds": (header or asked).cache_ttl_seconds,
            "cost": result["cost"],
            "coverage": result["coverage"],
            "missed_calls": result["missed"],
            "pings": result["pings"],
            "cuts": result["cuts"],
        }
        rows.append(row)
        return row

    def allowed(row):
        # With no observed dependencies, coverage is unmeasured. For sparse
        # records, _cuts already restricts the choice to the starter and full history.
        return row["coverage"] is None or row["coverage"] >= floor

    for asked in specs.values():
        price(AgentRecipe(), asked)
        for recipe in cuts:
            price(recipe, asked)
            if known >= _LEAST_KNOWN:
                keep = evidence.keep(recipe.rounds, floor)
                if keep:
                    price(replace(recipe, keep_by_tool=keep), asked)
    # Limit the joint search to the leading no-ping cuts per TTL and full history.
    best: dict = {}
    for row in sorted(filter(allowed, rows), key=lambda r: r["cost"]):
        best.setdefault(row["cache_ttl_seconds"], []).append(
            AgentRecipe(**row["recipe"])
        )
    longer = {
        ttl: [s for s in specs.values() if s.cache_ttl_seconds > ttl] for ttl in specs
    }
    for ttl, recipes in best.items():
        for recipe in dict.fromkeys([*recipes[:4], AgentRecipe()]):
            paid = {}
            for tool in _TOOL_PINGS[1:] if pings else ():
                result = price(replace(recipe, tool_pings=tool), specs[ttl])
                if result is not None:
                    paid[tool] = result["cost"]
            tool = min(paid, key=paid.get) if paid else 0
            for header in (None, *longer[ttl]):
                for some in sorted({0, tool}):
                    for user in _USER_PINGS if pings else (0,):
                        if header is not None or user:
                            pinged = replace(recipe, tool_pings=some, user_pings=user)
                            price(pinged, specs[ttl], header)

    def cheapest(some):
        return min(
            some,
            key=lambda r: (
                r["cost"],
                -(r["coverage"] or 0),
                r["cache_ttl_seconds"],
                r["header_ttl_seconds"],
                r["recipe"]["tool_pings"] + r["recipe"]["user_pings"],
                len(r["recipe"].get("pings_by_tool", ())),
            ),
        )

    usable = [r for r in rows if allowed(r)]
    if not usable:
        raise ContractError(
            "no candidate policy fits the context window and retention minimum on these conversations"
        )
    # Refine the best pooled policies under each lifetime. Price every proposed override
    # on complete training conversations so a refreshed prefix also changes the next cut.
    if pings and evidence.groups:
        starts = {}
        for row in sorted(usable, key=lambda r: r["cost"]):
            key = row["cache_ttl_seconds"], row["header_ttl_seconds"]
            starts.setdefault((*key, "best"), row)
            if row["recipe"]["rounds"] is None:
                starts.setdefault((*key, "whole"), row)
        for key, initial in starts.items():
            if key[-1] == "whole" and initial is starts[(*key[:2], "best")]:
                continue
            ttl = initial["cache_ttl_seconds"]
            if ttl <= 0:
                continue
            asked = specs[ttl]
            header = specs[initial["header_ttl_seconds"]]
            current = initial
            interval = Flow(asked, AgentRecipe()).interval
            for group in evidence.ping_groups(interval):
                recipe = AgentRecipe(**current["recipe"])
                options = [current]
                for cap in evidence.ping_caps(group, ttl, interval):
                    if cap == recipe.wait_cap(group):
                        continue
                    overrides = dict(recipe.pings_by_tool)
                    overrides[group] = cap
                    tuned = replace(recipe, pings_by_tool=tuple(overrides.items()))
                    result = price(
                        tuned, asked, header if header is not asked else None
                    )
                    if result is not None and allowed(result):
                        options.append(result)
                current = cheapest(options)
        usable = [r for r in rows if allowed(r)]
    chosen = cheapest(usable)
    whole = [r for r in usable if r["recipe"]["rounds"] is None]
    plain = [
        r
        for r in whole
        if r["cache_ttl_seconds"] == spec.cache_ttl_seconds
        and r["header_ttl_seconds"] == spec.cache_ttl_seconds
        and not r["recipe"]["tool_pings"]
        and not r["recipe"]["user_pings"]
        and not r["recipe"].get("pings_by_tool")
    ]
    keep = plain[0]["cost"] if plain else None
    asked = specs[chosen["cache_ttl_seconds"]]
    header = specs[chosen["header_ttl_seconds"]]
    return {
        "schema_version": SCHEMA,
        "model_spec": asked.to_dict(),
        **({} if asked is spec else {"standard_spec": spec.to_dict()}),
        **({} if header is asked else {"header_spec": header.to_dict()}),
        "recipe": chosen["recipe"],
        "reserve_tokens": reserve,
        "solve": {
            "unit": "fresh_input_token_equivalents",
            "calls": sum(map(len, conversations)),
            "turns": sum(len(t.runs) for t in threads),
            "relying_calls": relying,
            "known_calls": known,
            "floor": floor,
            "min_retention": floor,
            "chosen": chosen,
            "keep_everything_cost": keep,
            "caching_alone": cheapest(whole) if whole else None,
            "saving_fraction": 1 - chosen["cost"] / keep if keep else None,
            "candidates": rows,
        },
        "training_threads": sorted(digest(t.thread_id) for t in threads),
        "training_tasks": sorted({digest(t.task_id) for t in threads}),
    }


def replay_agent(
    artifact: dict, threads, *, labels=(), header_tokens: int | dict = 0
) -> dict:
    """What a policy would have cost on other conversations, next to keeping everything."""
    threads = list(threads)
    require_held_out(threads, artifact["training_threads"])
    trained = set(artifact.get("training_tasks", artifact["training_threads"]))
    if any(digest(t.task_id) in trained for t in threads):
        raise ContractError(
            "held-out evaluation includes a context from a training task"
        )
    spec = ModelSpec.from_dict(artifact["model_spec"])
    standard = ModelSpec.from_dict(
        artifact.get("standard_spec", artifact["model_spec"])
    )
    conversations = _conversations(threads, spec, header_tokens, labels)
    reserve = artifact.get("reserve_tokens", 0)
    header = artifact.get("header_spec")
    ours = simulate(
        conversations,
        AgentRecipe(**artifact["recipe"]),
        spec,
        reserve,
        ModelSpec.from_dict(header) if header else None,
    )
    keep = simulate(conversations, AgentRecipe(), standard, reserve)
    if ours is None:
        raise ContractError("a conversation does not fit the context window")
    return {
        "threads": len(conversations),
        "turns": sum(len(t.runs) for t in threads),
        "calls": ours["calls"],
        "policy_cost": ours["cost"],
        "keep_everything_cost": keep["cost"] if keep else None,
        "saving": 1 - ours["cost"] / keep["cost"] if keep and keep["cost"] else None,
        "relying_calls": ours["asked"],
        "coverage": ours["coverage"],
        "missed_calls": ours["missed"],
        "pings": ours["pings"],
        "cuts": ours["cuts"],
    }


def default_recipe(spec: ModelSpec) -> AgentRecipe:
    """Where to start without recorded conversations.

    What does well over seven kinds of sessions made of 174 public coding-agent runs, from
    one task at a stretch to prompts of eight calls with a user in between, and over sessions
    of real issues with Claude Code and Codex (benchmarks/agents).
    """
    if spec.cache_ttl_seconds <= 0:
        return AgentRecipe(rounds=8, ratio=0.0)
    return AgentRecipe(rounds=8, ratio=2.0, tool_pings=3)


def default_header(spec: ModelSpec, lifetimes) -> ModelSpec | None:
    """The lifetime to start with for instructions and tools: the longest a provider can be asked for.

    They stay the same from session to session, so an entry that lives an hour is written once
    and read for as long as somebody is at work.
    """
    longer = [s for s in lifetimes if s.cache_ttl_seconds > spec.cache_ttl_seconds]
    return max(longer, key=lambda s: s.cache_ttl_seconds, default=None)


# -- in words ----------------------------------------------------------------------


def _count(n, noun):
    return f"{n} {noun}{'' if n == 1 else 's'}"


def sentences(recipe: AgentRecipe) -> list[str]:
    """What a recipe does, in sentences."""
    lines = []
    if recipe.rounds is None:
        lines.append("Keep every tool result.")
    else:
        which = (
            "the newest round of tool results"
            if recipe.rounds == 1
            else f"the newest {recipe.rounds} rounds of tool results"
        )
        lines.append(f"Keep {which} in full. Older ones become a notice")
        if recipe.ratio is None:
            lines[-1] += " once the cache has expired."
        else:
            lines[-1] += (
                " once the cache has expired, or once they are "
                f"{recipe.ratio:g} times as large as what follows them."
            )
    if recipe.keep_by_tool:
        lines.append(
            "Keep results from selected tool batches longer ("
            + ", ".join(f"{group}: {n} rounds" for group, n in recipe.keep_by_tool)
            + ")."
        )
    pings = []
    if recipe.tool_pings:
        pings.append(f"{_count(recipe.tool_pings, 'keep-warm ping')} while a tool runs")
    if recipe.user_pings:
        noun = "" if pings else " keep-warm ping" + "s" * (recipe.user_pings != 1)
        pings.append(f"{recipe.user_pings}{noun} while a user is away")
    lines.append(
        f"Send up to {' and '.join(pings)}."
        if pings
        else "Default to no keep-warm pings."
    )
    if recipe.pings_by_tool:
        lines.append(
            "Ping caps for specific tool batches: "
            + ", ".join(f"{group}: {n}" for group, n in recipe.pings_by_tool)
            + "."
        )
    return lines
