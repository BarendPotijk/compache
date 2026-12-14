"""A fitted policy: what it keeps in view, its pings and cache lifetime, and its sessions."""

from __future__ import annotations

import json
import threading
import weakref
from pathlib import Path

from . import agent
from .errors import ContractError
from .optimizer.cache_breaks import CacheBreakChecker
from .optimizer.contracts import ModelSpec
from .optimizer.retention import RetentionRecipe
from .optimizer.session import WorkloadPolicy
from .session import Session
from .wire import cache_mark

_CHAT = "compache-workload-planner-v1"


def _duration(seconds):
    """A cache lifetime as a word before a noun: one-hour, 12-hour."""
    hours = seconds / 3600
    return "one-hour" if hours == 1 else f"{hours:g}-hour"


def _window(count, noun):
    if count is None:
        return f"all {noun}"
    if count == 0:
        return f"no earlier {noun}"
    return f"{noun} from the last {'turn' if count == 1 else f'{count} turns'}"


class Policy:
    """A fitted policy: what stays in view, and how many pings keep the cache warm.

    Takes a policy file's contents as a dict. Read a file with `Policy.load`, not by its path.
    """

    def __init__(self, artifact: dict):
        if not isinstance(artifact, dict) or artifact.get("schema_version") not in (
            _CHAT,
            agent.SCHEMA,
        ):
            raise ContractError("expected a fitted policy")
        self.artifact = artifact
        # Whether it decides call by call, for an agent, or once per user message.
        self.agentic = artifact["schema_version"] == agent.SCHEMA
        self._compiled = None
        self._checker = None
        self._lock = threading.Lock()

    @classmethod
    def load(cls, path: str | Path) -> Policy:
        """Read a policy file, as `save` and `compache fit -o` write it."""
        return cls(json.loads(Path(path).read_text("utf-8")))

    def save(self, path: str | Path) -> None:
        """Write the policy as JSON, making its folder where it is missing."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.artifact, ensure_ascii=False, indent=2) + "\n", "utf-8"
        )

    @property
    def spec(self) -> ModelSpec:
        """The model spec the policy was fitted for, at the cache lifetime it asks for."""
        return ModelSpec.from_dict(self.artifact["model_spec"])

    @property
    def cache_lifetime(self) -> float | None:
        """How long the provider is asked to keep what it caches, in seconds. None for its default."""
        standard = self.artifact.get("standard_spec")
        if standard is None or standard["cache_ttl_seconds"] == (
            self.spec.cache_ttl_seconds
        ):
            return None
        return self.spec.cache_ttl_seconds

    @property
    def cache_control(self) -> dict:
        """The cache mark for a Claude request you assemble yourself."""
        return cache_mark(self.cache_lifetime)

    @property
    def header_lifetime(self) -> float | None:
        """How long the provider is asked to keep instructions and tools, where that is longer than the rest."""
        spec = self.artifact.get("header_spec")
        return spec["cache_ttl_seconds"] if spec else None

    def at_default_lifetime(self) -> Policy:
        """The same cut and pings, planned under the provider's default cache lifetime."""
        if self.cache_lifetime is None and self.header_lifetime is None:
            return self
        dropped = ("standard_spec", "header_spec")
        artifact = {k: v for k, v in self.artifact.items() if k not in dropped}
        standard = self.artifact.get("standard_spec", self.artifact["model_spec"])
        return Policy({**artifact, "model_spec": standard})

    @property
    def recipe(self) -> RetentionRecipe | agent.AgentRecipe | None:
        """The cut the policy applies, or None when it keeps the whole history."""
        if self.agentic:
            return agent.AgentRecipe(**self.artifact["recipe"])
        for row in self.artifact["recipes"]:
            if row["eligible"]:
                return RetentionRecipe(**row["recipe"])
        return None

    @property
    def max_pings(self) -> int:
        """Most keep-warm pings in one wait: while a user is away, or while an agent's tool runs."""
        if self.agentic:
            return self.recipe.max_pings
        return (self.artifact.get("planner_options") or {}).get("max_pings", 1)

    def _per_1000(self, costs, count):
        """Costs per 1,000 turns or calls: in dollars for a known model, else in input tokens."""
        price = (self.artifact.get("pricing") or {}).get("input_price_per_million")
        scale = 1000 / count if count else None
        if price is None:
            return {
                "unit": "input-token equivalents",
                **{
                    k: v * scale if scale is not None else None
                    for k, v in costs.items()
                },
            }
        return {
            "unit": "USD",
            **{
                k: v * scale * price / 1e6 if scale is not None else None
                for k, v in costs.items()
            },
        }

    @property
    def min_retention(self):
        """Enforced training minimum, when the saved policy specifies one."""
        if self.agentic:
            # Older agent policies could waive their nominal floor on sparse labels.
            return (self.artifact.get("solve") or {}).get("min_retention")
        relaxed = (self.artifact.get("recipe_selection") or {}).get("tradeoff_floor")
        return self.artifact.get("retention_floor") if relaxed is None else relaxed

    @property
    def summary(self) -> dict:
        """The decision and what it costs on the fitted threads, as plain numbers."""
        if self.agentic:
            return self._agent_summary
        solved = self.artifact.get("solve") or {}
        chosen = solved.get("chosen") or {}
        recipe = self.recipe
        keep = solved.get("keep_everything_cost")
        costs = {
            "policy": chosen.get("expected_cost"),
            "keep_everything": keep,
        }
        alone = (solved.get("caching_alone") or {}).get("expected_cost")
        if alone is not None:
            # Everything kept, at the cheapest pings and lifetime: what caching can do by itself.
            costs["caching_alone"] = alone
        fitted = self.artifact.get("fitted") or {}
        return {
            "model": self.spec.model_id,
            "threads": fitted.get("threads", len(self.artifact["training_threads"])),
            "turns": solved.get("turns"),
            "labelled_turns": fitted.get("labelled_turns", 0),
            "unknown_requirements": fitted.get("unknown_requirements"),
            "assessed_requirements": fitted.get("assessed_requirements"),
            "unknown_turns": fitted.get("unknown_turns"),
            "historical_requirements": fitted.get("historical_requirements"),
            "keep": None
            if recipe is None
            else {
                "questions": recipe.input_runs,
                "answers": recipe.output_runs,
                "retrieved": recipe.retrieval_runs,
                "matching_retrieved": recipe.protect_query_matches,
                "always_under_tokens": recipe.keep_under_tokens,
                **(
                    {"cited_answer_runs": recipe.cited_answer_runs}
                    if recipe.cited_answer_runs != 0
                    else {}
                ),
            },
            "max_pings": self.max_pings,
            "cache_lifetime_seconds": self.cache_lifetime,
            "coverage": chosen.get("coverage"),
            "min_retention": self.min_retention,
            "saving": solved.get("saving_fraction"),
            "cost_per_1000_turns": None
            if None in costs.values()
            else self._per_1000(costs, solved.get("turns")),
        }

    @property
    def _agent_summary(self) -> dict:
        solved, recipe = self.artifact.get("solve") or {}, self.recipe
        chosen = solved.get("chosen") or {}
        costs = {
            "policy": chosen.get("cost"),
            "keep_everything": solved.get("keep_everything_cost"),
            "caching_alone": (solved.get("caching_alone") or {}).get("cost"),
        }
        return {
            "model": self.spec.model_id,
            "threads": len(self.artifact.get("training_threads") or ()),
            "turns": solved.get("turns"),
            "calls": solved.get("calls"),
            "relying_calls": solved.get("relying_calls"),
            "keep": None
            if recipe.rounds is None
            else {"rounds": recipe.rounds, "ratio": recipe.ratio},
            "pings": {"tool": recipe.tool_pings, "user": recipe.user_pings},
            **(
                {"tool_keep_rounds": dict(recipe.keep_by_tool)}
                if recipe.keep_by_tool
                else {}
            ),
            **(
                {"tool_ping_caps": dict(recipe.pings_by_tool)}
                if recipe.pings_by_tool
                else {}
            ),
            "max_pings": self.max_pings,
            "cache_lifetime_seconds": self.cache_lifetime,
            "header_lifetime_seconds": self.header_lifetime,
            "coverage": chosen.get("coverage"),
            "min_retention": self.min_retention,
            "missed_calls": chosen.get("missed_calls"),
            "saving": solved.get("saving_fraction"),
            "cost_per_1000_calls": None
            if None in costs.values()
            else self._per_1000(costs, solved.get("calls")),
        }

    def _describe_agent(self) -> str:
        summary, recipe = self.summary, self.recipe
        lines = agent.sentences(recipe)
        if summary["cache_lifetime_seconds"]:
            lines.insert(
                1,
                f"Ask for {_duration(summary['cache_lifetime_seconds'])} cache entries.",
            )
        if summary["header_lifetime_seconds"]:
            lines.insert(
                1,
                f"Ask for {_duration(summary['header_lifetime_seconds'])} cache entries for the "
                "instructions and tools that open every request.",
            )
        if self.min_retention is not None:
            lines.append(f"Minimum training retention: {self.min_retention:.2%}.")
        if summary["coverage"] is not None:
            kept = f"On the training threads, {summary['coverage']:.2%} of the calls that rely on an earlier result find it in view."
            if summary["missed_calls"]:
                share = summary["missed_calls"] / summary["calls"]
                kept += f" The others, {share:.1%} of all calls, fetch it back, and that is in the cost."
            lines.append(kept)
        else:
            lines.append(
                "Training retention is unmeasured because there are no observed dependencies."
            )
        costs, saving = summary["cost_per_1000_calls"], summary["saving"]
        if costs and saving is not None:
            if costs["unit"] == "USD":
                lines.append(
                    f"${costs['policy']:,.2f} per 1,000 calls against "
                    f"${costs['keep_everything']:,.2f} keeping everything: {saving:.0%} less."
                )
                if costs["caching_alone"] < costs["keep_everything"]:
                    lines.append(
                        f"Caching alone, at its best, would cost ${costs['caching_alone']:,.2f}."
                    )
            else:
                lines.append(f"{saving:.0%} cheaper than keeping everything.")
        return "\n".join(lines)

    def describe(self) -> str:
        """The decision in sentences."""
        if self.agentic:
            return self._describe_agent()
        summary, recipe = self.summary, self.recipe
        lines = []
        if recipe is None:
            lines.append(
                "Keep the whole history in view."
                if summary["labelled_turns"]
                else "Keep the whole history in view: without labels only the caching is fitted."
            )
        else:
            lines.append(
                f"Keep {_window(recipe.input_runs, 'questions')}, "
                f"{_window(recipe.output_runs, 'answers')} and "
                f"{_window(recipe.retrieval_runs, 'retrieved text')}."
            )
            if recipe.protect_query_matches and recipe.retrieval_runs is not None:
                lines.append(
                    "Earlier retrieved text that matches the new question stays too."
                )
            if recipe.cited_answer_runs != 0:
                lines.append(
                    f"Keep visible sources cited by {_window(recipe.cited_answer_runs, 'answers')}."
                )
            if recipe.keep_under_tokens:
                lines.append(
                    f"Parts of at most {recipe.keep_under_tokens} tokens always stay."
                )
        if summary["cache_lifetime_seconds"]:
            lines.append(
                f"Ask for {_duration(summary['cache_lifetime_seconds'])} cache entries."
            )
        pings = summary["max_pings"]
        lines.append(
            f"Send up to {pings} keep-warm ping{'' if pings == 1 else 's'} while a user is away."
            if pings
            else "Send no keep-warm pings."
        )
        if self.min_retention is not None:
            lines.append(f"Minimum training retention: {self.min_retention:.2%}.")
        if summary["coverage"] is not None:
            kept = f"On the training threads, {summary['coverage']:.2%} of what the labelled turns need from earlier turns stays in view."
            if summary["coverage"] < 0.995:
                kept += " The rest is fetched back, and that call is in the cost."
            lines.append(kept)
        else:
            lines.append(
                "Training retention is unmeasured because there are no observed dependencies."
            )
        costs, saving = summary["cost_per_1000_turns"], summary["saving"]
        if costs and saving is not None:
            if costs["unit"] == "USD":
                lines.append(
                    f"${costs['policy']:,.2f} per 1,000 turns against "
                    f"${costs['keep_everything']:,.2f} keeping everything: {saving:.0%} less."
                )
                alone = costs.get("caching_alone")
                if recipe is not None and alone and alone < costs["keep_everything"]:
                    lines.append(
                        f"Caching alone, at its best, would cost ${alone:,.2f}."
                    )
            else:
                lines.append(f"{saving:.0%} cheaper than keeping everything.")
        return "\n".join(lines)

    def session(
        self,
        thread_id: str,
        *,
        system_prompt: str | None = None,
        tools: list | None = None,
    ) -> Session:
        """The session of one conversation. Keep it for as long as the conversation lives."""
        with self._lock:
            # Conversations open at the same moment on a server: set up once, and in full.
            if self._compiled is None and not self.agentic:
                checker = CacheBreakChecker()
                weakref.finalize(self, checker.close)
                self._checker = checker
                self._compiled = WorkloadPolicy(self.artifact)
        header = self.artifact.get("header") or {}
        return Session(
            self,
            thread_id,
            header.get("system_prompt", "") if system_prompt is None else system_prompt,
            header.get("default_tools", []) if tools is None else tools,
        )
