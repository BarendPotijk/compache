"""One conversation under a policy: the requests to send, the answers it takes and its pings."""

from __future__ import annotations

import itertools
import json
import time
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import agent
from .errors import ContractError
from .optimizer.cache_breaks import CacheScope
from .optimizer.demand import alive_chance
from .optimizer.parts import Request, Source
from .optimizer.recovery import reopen as _reopen
from .optimizer.session import WorkloadSession
from .usage import cache_read_reported, canonical_usage, reasoning_tokens

if TYPE_CHECKING:
    from .policy import Policy

_SESSIONS = itertools.count(1)
# Characters an agent reads back at once: the whole of most tool results.
_AGENT_PAGE = 32_000


@dataclass(frozen=True)
class Turn:
    """One request to send: its parts in order, with archived ones reduced to a notice.

    `action` is the policy's choice for this request, "keep" or "cut", or "ping" for a keep-warm
    ping.
    """

    parts: tuple[Source, ...]
    archived_ids: frozenset
    tokens: int
    action: str
    plan: object = None

    @property
    def messages(self) -> list[dict]:
        """One chat message per part: answers from the assistant, everything else from the user."""
        return [
            {"role": "assistant" if p.kind == "output" else "user", "content": p.text}
            for p in self.parts
        ]


def _counters(usage) -> dict:
    """Provider usage as the counters the session takes. Unknown shapes count as no usage."""
    counted = canonical_usage(usage)
    if counted is None:
        return {}
    return {
        "input_tokens": counted["input"],
        "cached_input_tokens": counted["cache_read"]
        if cache_read_reported(usage)
        else None,
        "cache_write_input_tokens": counted["cache_write"],
    }


def _thought(usage) -> int:
    """Tokens of reasoning in a reply, as far as the provider counts them apart."""
    return reasoning_tokens(usage) or 0


class Session:
    """One conversation under a policy. Get one from `Policy.session`.

    `prepare` returns the request for a new user message. `complete` records the
    answer. `next_ping_at` says when a keep-warm ping is due. The session keeps
    the full history itself, so an archived part can always be reopened.

    The methods from `thought` to `dropped`, with `copy` and `follows`, are how `Live` tells an
    agent's session what it sees in the requests. A host that builds its own requests does not
    need them.
    """

    def __init__(self, policy: Policy, thread_id: str, system_prompt, tools):
        self.policy, self.thread_id = policy, thread_id
        self.system_prompt, self.tools = system_prompt, tools
        self._model = policy.spec.model_id
        if policy.agentic:
            self._engine = agent.AgentEngine(policy.artifact, thread_id)
        else:
            # A cache scope of its own per session: two sessions of one thread_id, as a server that
            # makes one per request has, know nothing of each other.
            mine = str(next(_SESSIONS))
            scope = CacheScope("compache", "declared", self._model, thread_id, mine)
            checker = policy._checker
            self._engine = WorkloadSession(policy._compiled, scope, checker)
            ended = weakref.finalize(self._engine, checker.forget, scope.fingerprint)
            ended.atexit = False
        self._history: list[Source] = []
        self._run = 0
        self._pending = None
        # What the latest answered turn opened with, and the one being answered, as hashes.
        self._opened = self._opening = None
        # Whether the latest turn opened with the instructions and tools of the turn before it: a
        # cache is read only behind what opens a request. A host that sees the whole requests, as
        # `Live` does, sets it from those.
        self.steady = True

    def copy(self) -> Session | None:
        """The session as it stands, for a conversation that branches. None for a chat policy."""
        if not self.policy.agentic:
            return None
        made = Session.__new__(Session)
        made.__dict__.update(self.__dict__)
        made._engine, made._history = self._engine.copy(), list(self._history)
        return made

    def follows(self, other: Session) -> None:
        """Take over how warm the cache is from a conversation that went on from the same start."""
        if self.policy.agentic:
            self._engine.follows(other._engine)

    def _request(self, run, parts):
        return Request(
            self.thread_id,
            f"{self.thread_id}:{run}",
            run,
            self._model,
            tuple(self._history) + tuple(parts),
        )

    def _retrieved(self, run, items, first) -> list[Source]:
        """Retrieved items of one run as parts, numbered from `first`."""
        prefix, parts = f"{self.thread_id}:{run}", []
        for k, item in enumerate(items, first):
            fields = {"text": item} if isinstance(item, str) else dict(item)
            part_id = fields.get("part_id", f"{prefix}:retrieval:{k}")
            if (
                not isinstance(part_id, str)
                or not part_id.strip()
                or part_id.strip() != part_id
            ):
                raise ContractError(
                    "a retrieval part_id must be a nonempty trimmed string"
                )
            if part_id == f"{prefix}:output":
                raise ContractError(
                    "a retrieval part_id collides with the current answer"
                )
            if not isinstance(fields.get("text"), str):
                raise ContractError("a question and every retrieved item need text")
            parts.append(
                Source(
                    part_id,
                    "retrieval",
                    run,
                    fields["text"],
                    fields.get("document_id", part_id),
                    fields.get("version", "1"),
                    fields.get("chunk_id", part_id),
                    more=bool(fields.get("more")),
                    stays=bool(fields.get("stays")),
                )
            )
        return parts

    def prepare(
        self,
        question: str,
        retrieved=(),
        *,
        at=None,
        system_prompt=None,
        tools=None,
        uncertain: bool = False,
    ) -> Turn:
        """The request to send for a new user message and the text retrieved for it.

        Each retrieved item is text, or a dict with `text` and optionally
        `part_id`, `document_id`, `version` and `chunk_id`. An explicit part ID
        identifies this occurrence and must be unique in the thread. Call again with the same
        arguments to retry a request that was never answered. Pass `uncertain=True` where it is
        not known when the request before went out, as for a conversation met in the middle: a
        chat policy then weighs the chance that the cache is still warm.
        """
        run = self._run + 1
        parts = [Source(f"{self.thread_id}:{run}:input", "input", run, question)]
        parts += self._retrieved(run, retrieved, 1)
        if not isinstance(question, str):
            raise ContractError("a question and every retrieved item need text")
        request = self._request(run, parts)
        system_prompt = self.system_prompt if system_prompt is None else system_prompt
        tools = self.tools if tools is None else tools
        more = {}
        if uncertain and not self.policy.agentic:
            compiled = self.policy._compiled
            more["warm_chance"] = alive_chance(
                compiled.forecast,
                self.policy.spec,
                run,
                max_pings=compiled.options["max_pings"],
                ping_lead_seconds=compiled.options["ping_lead_seconds"],
            )
        plan = self._engine.prepare(
            request,
            started_at=time.time() if at is None else at,
            system_prompt=system_prompt,
            tools=tools,
            **more,
        )
        self._pending = (request, tuple(parts))
        # In the order they stand in: a cache goes by the bytes of what opens a request.
        opens = json.dumps([system_prompt, tools], ensure_ascii=False, default=str)
        self._opening = hash(opens)
        self.steady = self._opened in (None, self._opening)
        view = plan.view
        return Turn(
            view.parts,
            view.archived_ids,
            view.tokens,
            "keep" if plan.decision["action"] == "keep" else "cut",
            plan,
        )

    def extend(self, turn: Turn, retrieved, *, at=None) -> Turn:
        """Add text retrieved while `turn` is being answered, such as the results of a tool loop.

        The history stays as `prepare` sent it and the new items follow it, so
        the cached prefix is untouched. An agent's policy decides again here,
        on the results of one round of tool calls at a time, and `at` is when
        the request that carries them goes out. Returns the turn to pass to
        `complete`.
        """
        if self._pending is None or self._pending[0] is not turn.plan.request:
            raise ContractError("no prepared turn to extend")
        request, parts = self._pending
        found = sum(p.kind == "retrieval" for p in parts)
        added = self._retrieved(request.run_index, retrieved, found + 1)
        if at is None:
            at = time.time()
        plan = self._engine.extend(turn.plan, added, at=at)
        self._pending = (plan.request, parts + tuple(added))
        view, action = plan.view, turn.action
        if self.policy.agentic:
            action = plan.decision["action"]
        return Turn(view.parts, view.archived_ids, view.tokens, action, plan)

    def replied(
        self,
        turn: Turn,
        text: str = "",
        calls=(),
        *,
        tool_names=(),
        at=None,
        usage=None,
        place=None,
    ):
        """Record a reply that calls tools, and so does not end `turn`. Returns when the next ping is due.

        `text` is what it said and `calls` the arguments of its tool calls.
        Optional `tool_names` lists the tools dispatched together. From `usage`
        an agent's policy learns what the provider holds in its cache and when a
        ping is due while the tools run. Without it the policy goes by its own
        count. `place` says which message will carry the reply, where that keeps
        the reply's reasoning in later requests. A chat policy records nothing
        here and returns None.
        """
        if self._pending is None or self._pending[0] is not turn.plan.request:
            raise ContractError("no prepared turn to reply to")
        if not self.policy.agentic:
            return None
        counted = canonical_usage(usage) or {}
        self._engine.replied(
            turn.plan,
            at=time.time() if at is None else at,
            text=text,
            calls=calls,
            tool_names=tool_names,
            output_tokens=counted.get("output"),
            thought=_thought(usage),
            place=place,
            **_counters(usage),
        )
        return self.next_ping_at

    def thought(self, place, tokens: int) -> None:
        """Say that a message of the conversation holds reasoning of about that size."""
        if self.policy.agentic:
            self._engine.thought(place, tokens)

    def carries(self, places) -> None:
        """Say which messages of the request still hold reasoning."""
        if self.policy.agentic:
            self._engine.carries(places)

    def without(self, places) -> list:
        """Which of the messages at `places` go out without their reasoning, because it is out of view."""
        return self._engine.without(places) if self.policy.agentic else []

    def binds(self, does: bool) -> None:
        """Say whether the model's reasoning is kept only while everything before it is sent unchanged.

        `models.binds_reasoning` tells that from the model's name.
        """
        if self.policy.agentic:
            self._engine.flow.binds = does

    def unbound(self, places) -> None:
        """Say which messages go out without their reasoning from here on."""
        if self.policy.agentic:
            self._engine.unbound(places)

    @property
    def left_more(self) -> int:
        """Tokens of pictures and the like that are out of view, as the provider counted them."""
        return self._engine.left_more if self.policy.agentic else 0

    @property
    def counts_thoughts(self) -> bool:
        """Whether the provider counts the reasoning that a request holds, as far as that is known."""
        return not self.policy.agentic or self._engine.counts_thoughts

    @property
    def holds(self):
        """The ID of the result the next cut takes first. None for a chat policy."""
        return self._engine.holds if self.policy.agentic else None

    def reopened(self, name: str, text: str) -> None:
        """Say that fetched-back text now stands at the end of the conversation, under `name`."""
        if self.policy.agentic:
            self._engine.reopened(name, self.policy.spec.part_tokens(text))

    def elsewhere(self, turn: Turn, answer: str) -> None:
        """Record the answer to a turn that another model gave. Only an agent's session takes it."""
        if not self.policy.agentic:
            raise ContractError(
                "only a policy that decides call by call takes an answer given elsewhere"
            )
        if self._pending is None or self._pending[0] is not turn.plan.request:
            raise ContractError("no prepared turn to answer")
        request, parts = self._pending
        named, run = f"{request.run_id}:output", request.run_index
        source = Source(named, "output", run, answer)
        self._engine.elsewhere(turn.plan, source)
        self._history.extend((*parts, source))
        self._run, self._pending = run, None

    def stay_longer(self) -> None:
        """Say that the model wanted again what went out of view: results then stay twice as long."""
        if self.policy.agentic:
            self._engine.flow.stay_longer()

    def gone(self, name: str) -> bool:
        """Whether a result is out of view, where the policy decides call by call."""
        return self.policy.agentic and self._engine.flow.gone(name)

    def lost(self) -> None:
        """Say that the provider has nothing of the conversation in its cache any more."""
        if self.policy.agentic:
            self._engine.lost()

    def warm(self, at: float) -> bool:
        """Whether the provider is taken to have the conversation in its cache."""
        return self.policy.agentic and self._engine.flow.warm(at)

    def shows_again(self, name: str) -> bool:
        """Whether text that was fetched back under `name` still stands where it was put."""
        return self.policy.agentic and self._engine.shows_again(name)

    def dropped(self, name: str) -> None:
        """Say that what was fetched back under `name` no longer stands in the conversation."""
        if self.policy.agentic:
            self._engine.dropped(name)

    def complete(
        self,
        turn: Turn,
        answer: str,
        *,
        at=None,
        usage=None,
        last_usage=None,
        cited_part_ids=(),
        place=None,
        changed: bool = False,
    ):
        """Record the answer to `turn`. Returns when the next ping is due, if one is.

        `usage` is the provider's usage for the answer call: its SDK object, or a
        dict in Anthropic's, OpenAI's or Gemini's shape. With it the session
        tracks real input sizes and notices a cache that stopped hitting. Without
        it the request is taken to be cached the way the model's rules say. When
        the turn made several calls, `usage` is that of the first and
        `last_usage` that of the last: the first shows what the turn found
        cached, the last what it leaves there. If the host records which visible
        retrievals the answer cited, pass their part IDs as `cited_part_ids`.
        `changed` says that the application sent something else than it had
        sent before: a cache that this turn did not read is then its own doing,
        and no sign that the cache has stopped hitting. `place` is as for `replied`.
        """
        if self._pending is None or self._pending[0] is not turn.plan.request:
            raise ContractError("no prepared turn to complete")
        request, parts = self._pending
        source = Source(
            f"{request.run_id}:output",
            "output",
            request.run_index,
            answer,
            cited_part_ids=cited_part_ids,
        )
        if source.cited_part_ids:
            visible = {
                p.part_id
                for p in turn.parts
                if p.kind == "retrieval" and p.part_id not in turn.archived_ids
            }
            if not set(source.cited_part_ids) <= visible:
                raise ContractError(
                    "cited_part_ids must name visible retrievals in the answered request"
                )
        counters = _counters(usage)
        final = _counters(last_usage)
        spec = self.policy.spec
        if self.policy.agentic:
            # `replied` took the earlier calls one by one: what counts here is what the last one left.
            counters = final or counters
            counters["place"] = place
            if place is not None:
                counters["thought"] = _thought(last_usage or usage)
        elif counters and final:
            # The first call says what the turn found cached, the last what it leaves.
            left = final["input_tokens"]
            if final["cache_write_input_tokens"]:
                left = min(
                    left,
                    (final["cached_input_tokens"] or 0)
                    + final["cache_write_input_tokens"],
                )
            left = left // spec.cache_block_tokens * spec.cache_block_tokens
            cacheable = spec.cache_ttl_seconds > 0 and left >= spec.cache_min_tokens
            counters = {
                "input_tokens": final["input_tokens"],
                "cached_input_tokens": counters["cached_input_tokens"],
                "reusable_input_tokens": left if cacheable else 0,
            }
        if not counters:
            cached = turn.tokens // spec.cache_block_tokens * spec.cache_block_tokens
            cacheable = spec.cache_ttl_seconds > 0 and cached >= spec.cache_min_tokens
            counters = {"reusable_input_tokens": cached if cacheable else 0}
        if changed and not self.policy.agentic:
            counters["intentional_change"] = True
        self._engine.complete(
            turn.plan,
            source,
            ended_at=time.time() if at is None else at,
            **counters,
        )
        self._history.extend((*parts, source))
        self._run, self._pending = request.run_index, None
        self._opened = self._opening
        return self.next_ping_at

    @property
    def next_ping_at(self):
        """Epoch seconds at which the next keep-warm ping is due, or None."""
        return self._engine.next_ping_at

    def ping(self, *, at=None) -> Turn | None:
        """The request to send as a keep-warm ping, or None when it is no longer worth sending.

        Send it with the smallest output the provider allows, then call `ping_sent`. None also
        between two turns of which the second came with other instructions or tools than the
        first: what it left in the cache is then not known to be read by the turn after it.
        """
        if self._pending is None and not self.steady:
            return None
        if not self._run and not self.policy.agentic:
            return None
        view = self._engine.ping_view(
            run_id=f"{self.thread_id}:{self._run}",
            at=time.time() if at is None else at,
        )
        if view is None:
            return None
        return Turn(view.parts, view.archived_ids, view.tokens, "ping")

    def ping_sent(self, *, at, usage=None, completed_at=None) -> bool:
        """Record a ping sent at `at`. True when it refreshed the cache.

        Pass the ping's own usage. Without it the refresh cannot be confirmed
        and no further ping is planned for this wait.
        """
        counted = canonical_usage(usage) or {}
        return self._engine.acknowledge_ping(
            run_id=f"{self.thread_id}:{self._run}",
            at=at,
            completed_at=completed_at,
            output_tokens=counted.get("output"),
            **_counters(usage),
        )

    def reopen(self, reference: str, offset: int = 0, *, search=("retrieval",)) -> dict:
        """Resolve the model's `reopen` tool call against this conversation's archive.

        Returns the tool result as a dict. Words that are not a reference are
        looked for in the kinds of part `search` names, retrieved text by default:
        add `"input"` and `"output"` for a conversation whose questions hold its
        sources.
        """
        if self._pending is not None:
            request = self._pending[0]
        elif self._run:
            request = self._request(self._run + 1, ())
        else:
            raise ContractError("nothing to reopen before the first turn")
        arguments = {"reference": reference}
        if offset:
            arguments["offset"] = offset
        if not self.policy.agentic:
            return _reopen(request, arguments, search=tuple(search))
        return _reopen(
            request,
            arguments,
            search=tuple(search),
            within=self._engine.archived_ids,
            page=_AGENT_PAGE,
        )
