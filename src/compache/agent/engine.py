"""At runtime: `AgentEngine` decides on one conversation, call by call."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

from ..agent_tools import tool_group
from ..optimizer.contracts import ModelSpec
from ..optimizer.parts import NOTICE_BYTES, placeholder
from ..quotes import spoken
from .flow import _MOST_OFF, AgentRecipe, Flow


@dataclass(frozen=True)
class AgentView:
    parts: tuple
    archived_ids: frozenset
    tokens: int


@dataclass(frozen=True)
class AgentPlan:
    request: object
    view: AgentView
    decision: dict


class AgentEngine:
    """Decides on one conversation, call by call. It stands behind a `compache.Session`."""

    def __init__(self, artifact: dict, thread_id: str):
        self.spec = ModelSpec.from_dict(artifact["model_spec"])
        self.recipe = AgentRecipe(**artifact["recipe"])
        self.thread_id = thread_id
        self.flow = Flow(self.spec, self.recipe, artifact.get("reserve_tokens", 0))
        self._known: set = set()
        self._sent_at = None
        # Tokens of text the turn's replies have added so far.
        self._spoken = 0
        self._due: tuple = ()
        self._tool_group = None
        self._last_view = None
        # What has joined since the provider last counted: the block, and its tokens by our ruler.
        self._fresh: list = []
        # What tool results came to by the provider's count and by our ruler, and the ratio of the two.
        self._counted = self._ruled = 0
        self._off = 1.0
        # Where reasoning of its replies stands: the block, by message. Whether the provider counts it
        # while its turn goes on, and once that is over, as far as that is known.
        self._thoughts: dict = {}
        # The messages whose reasoning is out of view for good, whatever it is counted as.
        self._out: set = set()
        self._counts_thoughts: bool | None = None
        self._keeps_thoughts: bool | None = None
        # Results of the request under way that hold more than text, and what the text of those that
        # can go is taken to hold.
        self._more: list = []
        self._pictures: dict = {}
        # Where the cut ended that the request under way was made with.
        self._just_cut: int | None = None
        # The turn that is being answered, and how everything stood before it.
        self._turn: tuple | None = None

    def copy(self) -> AgentEngine:
        made = AgentEngine.__new__(AgentEngine)
        made.__dict__.update(self.__dict__)
        made.flow, made._known = self.flow.copy(), set(self._known)
        made._fresh, made._thoughts = list(self._fresh), dict(self._thoughts)
        made._out, made._more = set(self._out), list(self._more)
        made._pictures = dict(self._pictures)
        return made

    def _begins(self, run_id) -> None:
        """A turn begins, or begins again: a retry starts from where the turn did."""
        if self._turn is not None and self._turn[0] == run_id:
            tried, before = self.copy(), self._turn
            self.__dict__.update(before[1].copy().__dict__)
            self._turn = before
            self.follows(tried)
        else:
            # The snapshot must not hold the one before it, or each turn would keep every earlier one.
            self._turn = None
            self._turn = (run_id, self.copy())

    def follows(self, other: AgentEngine) -> None:
        """Take over how warm the cache is from a conversation that went on from the same start."""
        mine, theirs = self.flow, other.flow
        if (
            mine.at is not None
            and theirs.at is not None
            and theirs.at > mine.at
            and theirs.archived == mine.archived
        ):
            mine.sent(theirs.at, min(mine.size, theirs.cached))

    # -- a request -------------------------------------------------------------

    def _arrived(self, parts) -> None:
        """Take in the parts not seen before. A tool result among them opens a new round."""
        fresh = [p for p in parts if p.part_id not in self._known]
        if any(p.kind == "retrieval" for p in fresh):
            self.flow.rounds += 1
        for part in fresh:
            self._known.add(part.part_id)
            named = part.part_id if part.kind == "retrieval" else None
            ruled = self.spec.part_tokens(part.text)
            if part.stays or part.more:
                # What it holds besides its text has tokens that no ruler tells.
                self._more.append(len(self.flow.shown))
                if part.stays:
                    named = None
                else:
                    self._pictures[named] = round(ruled * self._off)
            self._joins(ruled, named, group=self._tool_group if named else None)

    @property
    def left_more(self) -> int:
        """Tokens counted for out-of-view results with pictures and the like, beyond their text."""
        sizes = self.flow.sizes
        gone = (n for n in self._pictures if self.flow.gone(n))
        return sum(max(0, sizes[n] - self._pictures[n]) for n in gone)

    def _joins(self, ruled: int, name=None, *, group=None) -> None:
        self._fresh.append((len(self.flow.shown), ruled))
        self.flow.add(round(ruled * self._off), name, group=group)

    def elsewhere(self, plan, answer) -> None:
        """A turn went to another model: it joins the conversation, and nothing of it is cached for this one."""
        at, cached = self.flow.at, self.flow.cached
        self.complete(plan, answer, ended_at=self._sent_at)
        self.flow.at, self.flow.cached, self._due = at, cached, ()

    @property
    def holds(self):
        """What goes first with the next cut."""
        live = self.flow.live
        return self.flow.names[live[0]] if live else None

    def _plan(self, request, at) -> AgentPlan:
        self._due, self._sent_at = (), at
        went = self.flow.cut(at)
        self._just_cut = self.flow.ended if went else None
        archived = frozenset(self.flow.archived)
        parts = tuple(
            replace(p, text=placeholder(self.thread_id, p))
            if p.part_id in archived
            else p
            for p in request.parts
        )
        decision = {
            "action": "cut" if went else "keep",
            "went": tuple(went),
            "holds": self.holds,
        }
        self._last_view = AgentView(parts, archived, max(0, self.flow.size))
        return AgentPlan(request, self._last_view, decision)

    def prepare(self, request, *, started_at, system_prompt, tools, **_) -> AgentPlan:
        """Plan the first request of a turn: end the turn before, take in its parts and decide."""
        self._begins(request.run_id)
        if not self._known:
            header = f"{system_prompt or ''}{json.dumps(tools) if tools else ''}"
            self._joins(self.spec.text_tokens(header))
        self._spoken = 0
        self._tool_group = None
        self.flow.release()
        if self._keeps_thoughts is False:
            self._drop(self._thoughts)
        self._arrived(request.parts)
        return self._plan(request, started_at)

    def extend(self, plan, parts, *, at=None) -> AgentPlan:
        """The results of a round of tool calls, and the request that carries them."""
        parts = tuple(parts)
        request = replace(plan.request, parts=plan.request.parts + parts)
        self._arrived(parts)
        return self._plan(request, self._sent_at if at is None else at)

    # -- its reply --------------------------------------------------------------

    def _seen(self, counters) -> None:
        """Take the provider's count for the request, and what it holds in its cache now."""
        reported = counters.get("input_tokens")
        cached = None
        if reported is not None:
            self._measure(reported)
            read = counters.get("cached_input_tokens")
            written = counters.get("cache_write_input_tokens")
            cached = reported
            if written:
                cached = min(reported, (read or 0) + written)
            elif read is not None and self.spec.write_multiplier > 1:
                # A model that bills writes wrote nothing: what was read is all that is cached.
                cached = read
            block = self.spec.cache_block_tokens
            cached = cached // block * block
            if cached < self.spec.cache_min_tokens:
                cached = 0
        self.flow.sent(self._sent_at, cached)

    # -- its reasoning -----------------------------------------------------------

    def thought(self, place, tokens: int) -> None:
        """Reasoning of a reply has joined the conversation, in the message at `place`.

        It is left out where the provider is known not to count it.
        """
        name = ("thought", place)
        if (
            tokens > 0
            and self._counts_thoughts is not False
            and name not in self._known
        ):
            self._known.add(name)
            self._thoughts[place] = len(self.flow.shown)
            self.flow.add(tokens, name, again=True, held=True)

    def carries(self, places) -> None:
        """Say which messages still hold reasoning: what an application leaves out itself is not sent."""
        for place in [p for p in self._thoughts if p not in places]:
            self.flow.forget(self._thoughts.pop(place))

    def without(self, places) -> list:
        """Those of the messages with reasoning whose reasoning has gone out of view."""
        names = self.flow.back
        return [
            p
            for p in places
            if p in self._out or (p in self._thoughts and ("thought", p) not in names)
        ]

    @property
    def counts_thoughts(self) -> bool:
        return self._counts_thoughts is not False and self._keeps_thoughts is not False

    def _drop(self, places) -> None:
        """The provider does not count the reasoning in those messages, so it takes none of the room."""
        for place in list(places):
            if ("thought", place) not in self.flow.back:
                self._out.add(place)
            self.flow.forget(self._thoughts.pop(place))

    def unbound(self, places) -> None:
        """Reasoning in those messages was made behind something else than is sent now: it stays out."""
        self._drop([p for p in places if p in self._thoughts])
        self._out.update(places)

    def _counted_thoughts(self, reported: int) -> None:
        """See whether the provider counts reasoning: each once, on a request that nothing else changed."""
        flow = self.flow
        held = {p: i for p, i in self._thoughts.items() if i in flow.held}
        over = {p: i for p, i in self._thoughts.items() if i not in flow.held}
        for name, places in (("_counts_thoughts", held), ("_keeps_thoughts", over)):
            tokens = sum(flow.shown[i] for i in places.values())
            if getattr(self, name) is None and tokens >= 64:
                counts = reported - flow.size >= -tokens / 2
                setattr(self, name, counts)
                if not counts:
                    self._drop(places)

    def _measure(self, reported: int) -> None:
        """Let what has joined hold what the provider's count of the request grew by."""
        flow = self.flow
        # What a cut has taken already is a notice, and that is as long as it is.
        fresh = [(i, r) for i, r in self._fresh if r and flow.shown[i] == flow.whole[i]]
        more = [i for i in self._more if flow.shown[i] == flow.whole[i]]
        self._fresh, self._more = [], []
        if self._just_cut is None:
            self._counted_thoughts(reported)
        hidden = reported - flow.size
        if more and hidden > 0:
            # A picture's tokens outweigh whatever else was not told by the ruler.
            for i in more:
                flow.resize(i, flow.shown[i] + hidden // len(more))
            flow.resize(more[-1], flow.shown[more[-1]] + hidden % len(more))
            return
        if self._just_cut is not None:
            # What went was larger, or smaller, than it was counted as.
            flow.settle(self._just_cut, hidden)
            return
        held = sum(flow.shown[i] for i, _ in fresh)
        if not held or held + hidden <= 0:
            if hidden > 0:
                flow.add(hidden)
            elif hidden and flow.shown:
                # Something has gone from it, and nothing says where: ahead of all that can go.
                flow.settle(0, hidden)
            return
        ruled = sum(r for _, r in fresh)
        if any(flow.names[i] is not None for i, _ in fresh):
            self._counted += held + hidden
            self._ruled += ruled
            off = self._counted / self._ruled
            self._off = min(_MOST_OFF, max(1 / _MOST_OFF, off))
            flow.notice = round(
                self.spec.part_tokens("." * NOTICE_BYTES) * max(1.0, self._off)
            )
        left = held + hidden
        for i, r in fresh[:-1]:
            share = (held + hidden) * r // ruled
            flow.resize(i, share)
            left -= share
        flow.resize(fresh[-1][0], left)

    def _wait(self, most, at) -> None:
        flow = self.flow
        self._due = flow.ping_times(at, most) if flow.size <= flow.cap else ()

    def replied(
        self,
        plan,
        *,
        at,
        text="",
        calls=(),
        tool_names=(),
        output_tokens=None,
        thought=0,
        place=None,
        **counters,
    ):
        """A reply that calls tools is in. The next request comes when they are done."""
        self._seen(counters)
        said = self.spec.text_tokens(text) if text else 0
        self._spoken += said
        called = spoken("", calls)
        visible = said + (self.spec.text_tokens(called) if called else 0)
        if place is not None:
            self.thought(place, thought)
        # Reasoning that was billed and stays out of the conversation may not be told apart from what
        # was said, so the next count is taken to speak of the reply too.
        self._fresh.append((len(self.flow.shown), visible))
        self.flow.add(
            visible if output_tokens is None else max(0, output_tokens - thought)
        )
        self._tool_group = tool_group(tool_names)
        self._wait(self.recipe.wait_cap(self._tool_group), at)

    def complete(
        self, plan, answer, *, ended_at, thought=0, place=None, **counters
    ) -> None:
        """The reply that ends the turn. The next request comes from the user."""
        self._seen(counters)
        self._known.add(answer.part_id)
        if place is not None:
            self.thought(place, thought)
        # What was said in between its tool calls has joined already.
        said = self.spec.part_tokens(answer.text) - self._spoken
        self.flow.add(round(max(0, said) * self._off))
        self._spoken = 0
        self._wait(self.recipe.user_pings, ended_at)

    @property
    def archived_ids(self) -> frozenset:
        return frozenset(self.flow.archived)

    def reopened(self, name, tokens: int) -> None:
        """Something was fetched back: it stands at the end of the conversation from here on."""
        self._fresh.append((len(self.flow.shown), tokens))
        self.flow.add(round(tokens * self._off), name, again=True)

    def shows_again(self, name) -> bool:
        """Whether what was fetched back under `name` still stands where it was put."""
        return name in self.flow.back

    def dropped(self, name) -> None:
        """What was fetched back under `name` could not be put in its place any more."""
        self.flow.back.discard(name)
        for i in range(len(self.flow.names) - 1, -1, -1):
            if self.flow.names[i] == (name, True):
                self.flow.forget(i)
                break

    # -- pings -------------------------------------------------------------------

    def lost(self) -> None:
        """The provider holds nothing of the conversation any more: no ping is due until a call writes it again."""
        self.flow.at, self._due = None, ()

    @property
    def next_ping_at(self):
        return self._due[0] if self._due else None

    def ping_view(self, *, run_id, at):
        """What a ping at `at` sends: the last request's view. None when none is due or it is too late."""
        if not self._due or at < self._due[0]:
            return None
        if at >= self.flow.at + self.spec.cache_ttl_seconds:
            # Too late: what it would keep alive is gone, and it would pay to write it again.
            self._due = ()
            return None
        return self._last_view

    def acknowledge_ping(
        self, *, run_id, at, completed_at=None, output_tokens=None, **counters
    ) -> bool:
        """Take a ping's usage. One that read nothing has kept nothing warm: no more are sent."""
        read = counters.get("cached_input_tokens")
        if not self._due or at < self._due[0]:
            return False
        if not self.flow.warm(at) or read is None or read < self.flow.cached / 2:
            # It read nothing, or only what opens every request: the conversation is not kept by it.
            self._due = ()
            return False
        self.flow.sent(at, self.flow.cached)
        # The next ones follow this one, whenever it really went out.
        self._due = tuple(at + n * self.flow.interval for n in range(1, len(self._due)))
        return True
