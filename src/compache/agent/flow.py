"""The recipe, the calls, and `Flow`: what a conversation sends and what is cached of it."""

from __future__ import annotations

from bisect import bisect_left, insort
from dataclasses import dataclass

from ..agent_tools import check_group
from ..errors import ContractError
from ..models import binds_reasoning
from ..optimizer.contracts import ModelSpec, number
from ..optimizer.pricing import _charge
from ..optimizer.parts import NOTICE_BYTES

# How long before a cache entry would expire a ping goes out.
PING_LEAD_SECONDS = 45.0
# The most rounds of results that stay because the model keeps fetching back.
_LONGEST = 100
# How far the provider's count of a text is taken to be from four bytes a token, at most.
_MOST_OFF = 4.0


@dataclass(frozen=True)
class AgentRecipe:
    """What an agent's conversation keeps.

    `rounds` None keeps every tool result. `ratio` None cuts while the cache is
    alive only where that is cheaper in the very call, or the request would not fit.
    """

    # Newest rounds of tool results that always go out in full.
    rounds: int | None = None
    # How large what goes has to be next to what would be written again, while the cache is alive.
    ratio: float | None = None
    # Most keep-warm pings while a tool runs, and while a user is away.
    tool_pings: int = 0
    user_pings: int = 0
    keep_by_tool: tuple[tuple[str, int], ...] = ()
    pings_by_tool: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        if self.rounds is not None:
            number(self.rounds, "rounds", 1, integer=True)
        if self.ratio is not None:
            number(self.ratio, "ratio", 0)
        number(self.tool_pings, "tool_pings", 0, 60, integer=True)
        number(self.user_pings, "user_pings", 0, 60, integer=True)
        for field in ("keep_by_tool", "pings_by_tool"):
            rules = []
            for group, value in getattr(self, field):
                check_group(group)
                if field == "keep_by_tool":
                    number(value, field, 1, integer=True)
                else:
                    number(value, field, 0, 60, integer=True)
                rules.append((group, value))
            if len(dict(rules)) != len(rules):
                raise ContractError(f"duplicate group in {field}")
            object.__setattr__(self, field, tuple(sorted(rules)))

    def wait_cap(self, group):
        return (
            dict(self.pings_by_tool).get(group, self.tool_pings)
            if self.pings_by_tool
            else self.tool_pings
        )

    @property
    def max_pings(self):
        return max(
            self.tool_pings, self.user_pings, *(n for _, n in self.pings_by_tool)
        )


@dataclass(frozen=True, slots=True)
class Call:
    """One model call: what had joined the conversation since the one before it, and what came back."""

    at: float
    end: float
    # Tokens of everything that is no tool result: the question, and what the reply before it said.
    said: int
    # The tool results that arrived, by ID and size.
    found: tuple[tuple[str, int], ...]
    output: int
    # Results of earlier rounds that the reply relies on. None where that is not known.
    needs: frozenset | None
    # Whether the reply waits for a tool. Otherwise it waits for the user.
    tool: bool
    # Reasoning of the reply before it that the request carries.
    thought: int = 0
    tool_group: str | None = None


class Talk(list):
    """The calls of one conversation, in order."""

    # Tokens of the instructions and tools that open every request.
    header: int = 0
    task_id: str | None = None
    # When calls were made behind the same ones, in any conversation.
    times: list[float] = []

    def header_used(self, at: float) -> float | None:
        """When a call was last made behind these instructions and tools before `at`."""
        k = bisect_left(self.times, at)
        return self.times[k - 1] if k else None


class Flow:
    """A conversation as it goes out: what is in it, what went out as a notice, what is cached."""

    __slots__ = (
        "ahead",
        "archived",
        "at",
        "back",
        "binds",
        "cached",
        "cap",
        "ended",
        "freed",
        "held",
        "live",
        "longer",
        "names",
        "notice",
        "reasons",
        "recipe",
        "ripe",
        "round",
        "rounds",
        "shown",
        "size",
        "sizes",
        "spec",
        "whole",
    )

    def __init__(self, spec: ModelSpec, recipe: AgentRecipe, reserve: int = 0):
        self.spec, self.recipe = spec, recipe
        self.notice = spec.part_tokens("." * NOTICE_BYTES)
        self.cap = spec.context_tokens - reserve
        # One entry per block, in order: tokens as sent and in full, the result's ID, its round.
        self.shown: list[int] = []
        self.whole: list[int] = []
        self.names: list = []
        self.round: list[int] = []
        # Where the results still are that could become a notice, how many of them are old
        # enough, and what those would free.
        self.live: list[int] = []
        self.ripe = self.freed = 0
        # Reasoning of the turn that goes on, and all of it. Where the model binds it, what stands
        # behind a cut is lost with the cut.
        self.held: list[int] = []
        self.reasons: list[int] = []
        self.binds = binds_reasoning(spec.model_id)
        # The last block that went with the latest cut.
        self.ended: int | None = None
        # How many rounds results stay beyond what the recipe says.
        self.longer = 0
        # Up to which block the tokens ahead of it were counted last, and how many there are.
        self.ahead = (0, 0)
        self.sizes: dict = {}
        self.size = 0
        self.rounds = 0
        self.cached, self.at = 0, None
        self.archived: set = set()
        # Archived results that were fetched back and stand at the end again.
        self.back: set = set()

    def copy(self) -> Flow:
        made = Flow.__new__(Flow)
        for name in Flow.__slots__:
            value = getattr(self, name)
            held = isinstance(value, (list, set, dict))
            setattr(made, name, value.copy() if held else value)
        return made

    def add(
        self,
        tokens: int,
        name=None,
        *,
        again: bool = False,
        held: bool = False,
        group=None,
    ) -> None:
        """Something joined the end. `again` marks what leaves no notice: a result that was fetched
        back, and the model's reasoning, which is `held` until `release` while its turn goes on.
        """
        self.shown.append(tokens)
        self.whole.append(tokens)
        self.names.append((name, again) if name is not None else None)
        extra = 0
        if group and self.recipe.keep_by_tool and self.recipe.rounds is not None:
            keep = dict(self.recipe.keep_by_tool).get(group, self.recipe.rounds)
            extra = max(0, keep - self.recipe.rounds)
        self.round.append(self.rounds + extra)
        self.size += tokens
        if name is None:
            return
        self.sizes.setdefault(name, tokens)
        if again:
            self.back.add(name)
        if held:
            self.held.append(len(self.shown) - 1)
            self.reasons.append(len(self.shown) - 1)
        elif again or tokens > self.notice:
            self.live.append(len(self.shown) - 1)

    def release(self) -> None:
        """The turn is over: its reasoning can go from here on."""
        if self.held:
            self.live = sorted(self.live + self.held)
            self.held, self.ripe, self.freed, self.ahead = [], 0, 0, (0, 0)

    def forget(self, i: int) -> None:
        """Block `i` is no longer sent, and what could go is counted again."""
        if self.shown[i] or self.whole[i]:
            self.size -= self.shown[i]
            self.shown[i] = self.whole[i] = 0
            for name in ("live", "held", "reasons"):
                setattr(self, name, [k for k in getattr(self, name) if k != i])
            self.ripe, self.freed, self.ahead = 0, 0, (0, 0)

    def settle(self, i: int, tokens: int) -> None:
        """Block `i`, which can no longer go, is taken to hold so many tokens more."""
        self.size += tokens
        self.shown[i] += tokens
        self.ahead = (0, 0)

    def resize(self, i: int, tokens: int) -> None:
        """What block `i`, which is in full view, turned out to hold. What could go is counted again."""
        self.size += tokens - self.shown[i]
        self.shown[i] = self.whole[i] = tokens
        if self.names[i] is not None:
            self.sizes[self.names[i][0]] = tokens
            if tokens > self.notice and i not in self.held and i not in self.live:
                # It is worth a notice after all.
                insort(self.live, i)
        self.ripe, self.freed, self.ahead = 0, 0, (0, 0)

    def stay_longer(self) -> None:
        """What went is wanted again, and not for the first time: results stay for twice as long."""
        if self.recipe.rounds is not None:
            self.longer = min(2 * self.longer + self.recipe.rounds, _LONGEST)
            self.ripe, self.freed, self.ahead = 0, 0, (0, 0)

    def gone(self, name) -> bool:
        """Whether a result is out of view."""
        return name in self.archived and name not in self.back

    def warm(self, at: float) -> bool:
        return self.at is not None and 0 <= at - self.at < self.spec.cache_ttl_seconds

    def _before(self, first: int) -> int:
        """How many tokens go out ahead of block `first`."""
        at, tokens = self.ahead
        if first < at:
            at, tokens = 0, 0
        if first != at:
            tokens += sum(self.shown[at:first])
        self.ahead = (first, tokens)
        return tokens

    def _lost(self, first: int, eligible: list[int]) -> list[int]:
        """Reasoning that a cut at block `first` would take along: it was made behind what goes."""
        if not self.binds:
            return []
        goes = set(eligible)
        return [i for i in self.reasons if i > first and i not in goes]

    def _pays(self, at: float, before: int, lost: list[int]) -> bool:
        """Whether a cut with `before` tokens ahead of it, taking the reasoning `lost` along, pays now."""
        spec, freed = self.spec, self.freed
        if self.size > self.cap:
            return True
        # Reasoning of the turn that goes on is only given up for as much again.
        going_on = set(self.held)
        worth = freed >= sum(self.shown[i] for i in lost if i in going_on)
        if not self.warm(at):
            return worth
        # What stays behind the cut would be written again.
        taken = sum(self.shown[i] for i in lost)
        rest = max(0, self.size - before - freed - taken)
        ratio = self.recipe.ratio
        if ratio is not None and worth and freed >= ratio * rest:
            return True
        # Or it is cheaper in this very call, as where a long request is billed dearer. What is lost
        # beside counts for no gain: it is taken to be read from the cache as before.
        held = min(self.cached, self.size)
        read, write = spec.read_multiplier, spec.write_multiplier
        if spec.long_input_threshold is None:
            again = max(0, held - min(held, before) - taken)
            return worth and (write - read) * again < write * freed
        after = self.size - freed - taken
        kept = read * taken * spec.input_price_factor(after)
        return _charge(spec, after, min(held, before, after), 0) + kept < (
            _charge(spec, self.size, held, 0)
        )

    def cut(self, at: float) -> list:
        """Turn older results into notices, if that pays now.

        Returns what went, oldest first: each by its name and whether it had been fetched back.
        """
        if self.recipe.rounds is None:
            return []
        if self.longer and self.size > (self.spec.long_input_threshold or self.cap):
            # There is no room for that, or it is paid for dearer.
            self.longer, self.ripe, self.freed, self.ahead = 0, 0, 0, (0, 0)
        limit, live = self.rounds - self.recipe.rounds - self.longer, self.live
        if self.recipe.keep_by_tool:
            # A durable result can precede a disposable one. Keep wire order for cache pricing.
            eligible = [i for i in live if self.round[i] <= limit]
            self.freed = sum(
                self.whole[i] - (0 if self.names[i][1] else self.notice)
                for i in eligible
            )
        else:
            while self.ripe < len(live) and self.round[live[self.ripe]] <= limit:
                i = live[self.ripe]
                self.freed += self.whole[i] - (0 if self.names[i][1] else self.notice)
                self.ripe += 1
            eligible = live[: self.ripe]
        if not eligible:
            return []
        first = eligible[0]
        before, lost = self._before(first), self._lost(first, eligible)
        if not self._pays(at, before, lost):
            return []
        if self.warm(at):
            self.cached = min(self.cached, before)
        went = []
        for i in [*eligible, *lost]:
            name, again = self.names[i]
            self.size -= self.shown[i] - (0 if again else self.notice)
            self.shown[i] = 0 if again else self.notice
            if again:
                self.back.discard(name)
            else:
                self.archived.add(name)
            went.append((name, again))
        self.ended = eligible[-1]
        gone = {*eligible, *lost}
        self.live = (
            [i for i in live if i not in gone]
            if self.recipe.keep_by_tool
            else live[self.ripe :]
        )
        self.ripe, self.freed = 0, 0
        self.reasons = [i for i in self.reasons if i not in gone]
        if lost:
            self.live = [i for i in self.live if i not in gone]
            self.held = [i for i in self.held if i not in gone]
        return went

    def charge(self, at: float, output: int) -> float:
        """What the request costs as it stands, in fresh-input-token equivalents."""
        shared = min(self.cached, self.size) if self.warm(at) else 0
        return _charge(self.spec, self.size, shared, output)

    def sent(self, at: float, cached: int | None = None) -> None:
        """A request went out at `at`. The provider now caches `cached` tokens of it, or all of it."""
        self.cached = self.size if cached is None else cached
        self.at = at

    @property
    def interval(self) -> float:
        """How long after a request or ping the next ping is due."""
        ttl = self.spec.cache_ttl_seconds
        return ttl - min(PING_LEAD_SECONDS, ttl / 4)

    def ping_times(self, end, cap):
        """Times the last sent prefix can be refreshed once its reply is available."""
        if (
            not cap
            or not self.cached
            or self.cached < self.spec.cache_min_tokens
            or not self.warm(end)
        ):
            return ()
        first = max(end, self.at + self.interval)
        return tuple(first + n * self.interval for n in range(cap))
