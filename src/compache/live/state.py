"""What is kept of a conversation, of the turn under way, and of one model call."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from ..quotes import Quotes
from .streams import Result

# How many results have to come back again and again before a model is taken to be going round.
_SEVERAL = 3


@dataclass(frozen=True)
class _Insert:
    """What the model fetched back while answering, as messages of ours in the conversation."""

    # Behind which of the application's messages it stands: its place, and what it is known by.
    at: int
    behind: str | None
    # The API its messages are written for.
    dialect: str
    messages: list
    # What it goes by in the policy's session, and the turn it was fetched in.
    names: tuple
    turn: int


@dataclass(frozen=True)
class _Point:
    """How a conversation stood when a request came, for another that goes on from there."""

    chain: str
    # Its session and the turn under way as they were then. Both are copied before they are used.
    session: Any
    pending: Any
    inserts: tuple
    reopens: bool
    # The model its requests named, and the size of what opens them.
    requested: str | None
    opens: tuple


@dataclass
class _Pending:
    """The turn that is being answered."""

    index: int
    started_at: float
    ended_at: float = 0.0
    turn: Any = None
    question: str = ""
    # What its tools have returned so far, each by a hash of its text.
    seen: list = field(default_factory=list)
    calls: int = 0
    # Requests of it that went out and have no reply yet, and when the last one went out.
    in_flight: int = 0
    sent_at: float = 0.0
    # Whether the latest of them has been answered, and the tool calls that answer made.
    answered: bool = False
    called: tuple = ()
    # Whether the latest was answered to the application's own request, with everything in view.
    whole: bool = False
    # Its calls one by one, for the record.
    steps: list = field(default_factory=list)
    # Bytes of text compache left out of its last request, less what it added, and what it held.
    left: int = 0
    held: int = 0
    # Whether its last request holds pictures or the like, whose tokens have no text, and how many
    # tokens of them were left out of it.
    media: bool = False
    left_more: int = 0
    # Whether anything was out of view in any of its requests.
    cut: bool = False
    # The message that will carry the reply, where that holds reasoning.
    place: int | None = None
    # Where in its last request a cache mark belongs: behind what stays as it is.
    marks: tuple = ()
    first_usage: Any = None
    last_usage: Any = None
    model: str | None = None
    asked: bool = False
    refs: list | None = None
    older: bool = False
    cited: tuple = ()
    # Parts the model fetched back while answering.
    reopened: list = field(default_factory=list)

    def copy(self) -> _Pending:
        """A copy for a conversation that goes on from this turn, with none of its requests in flight."""
        return replace(
            self,
            seen=list(self.seen),
            steps=list(self.steps),
            reopened=list(self.reopened),
            in_flight=0,
        )

    def goes_on_from(self, earlier: _Pending) -> None:
        """Take over what an earlier state of the same turn has counted."""
        for name in (
            "started_at",
            "calls",
            "steps",
            "first_usage",
            "last_usage",
            "cut",
        ):
            setattr(self, name, getattr(earlier, name))


class _Wanted:
    """What comes back into an agent's conversation after it went out of view.

    A model that works with more than stays in view may run its own tools again, and they return
    the same words. One result that comes again and again, as that of a test, is no sign of that.
    Several are.
    """

    def __init__(self):
        # By text: the latest result, and by result its text.
        self.latest: dict[int, str] = {}
        self.texts: dict[str, int] = {}
        # What came back, and what did so more than once.
        self.once: set[int] = set()
        self.twice: set[int] = set()

    def copy(self) -> _Wanted:
        made = _Wanted()
        made.latest, made.texts = dict(self.latest), dict(self.texts)
        made.once, made.twice = set(self.once), set(self.twice)
        return made

    def fetched(self, name: str) -> None:
        """A result was fetched back."""
        if name in self.texts:
            self.once.add(self.texts[name])

    def returned(self, name: str, text: str, gone) -> bool:
        """A tool returned `text` as result `name`. True where the model is going round.

        That is where, for several texts, a result that `gone` says is out of view came back
        more than once, returned again or fetched back.
        """
        said = hash(text)
        before = self.latest.get(said)
        self.latest[said], self.texts[name] = name, said
        if before is None or not gone(before):
            return False
        if said in self.once:
            self.twice.add(said)
        self.once.add(said)
        if len(self.twice) < _SEVERAL:
            return False
        self.twice.clear()
        return True


@dataclass
class _Conversation:
    """What is known of one conversation: its policy session, the turn under way, and its cache."""

    # The name its policy session and its parts go by, and the name it is recorded under.
    thread_id: str
    chain: str
    record_id: str = ""
    # The name its requests gave, where they gave one.
    named: str | None = None
    session: Any = None
    # The cache lifetime its requests ask for, where the policy was fitted for another than the default.
    lifetime: float | None = None
    # The same for its instructions and tools alone.
    header_lifetime: float | None = None
    # Whether it is planned under a cache that lives five minutes.
    five_minutes: bool = False
    # Whether it can only be planned under the default, and whether its session still has to be made anew for that.
    default_lifetime: bool = False
    stale: bool = False
    turns: int = 0
    pending: _Pending | None = None
    lock: Any = field(default_factory=threading.RLock)
    # What a ping is built from: the dialect, the latest request without its note, its answer (None
    # while its tools run), and how to send.
    last: tuple | None = None
    pings_off: bool = False
    # Whether the model has the `reopen` tool: from the first archived part on.
    reopens: bool = False
    # Whether its policy decides call by call.
    agentic: bool = False
    # The model its requests name.
    requested: str | None = None
    # The model it began with and the policy that gave it, where policies are learned.
    model: str | None = None
    policy: Any = None
    # Whether it is one of those the learner leaves as they are.
    left_alone: bool = False
    # What was fetched back and still stands in the conversation, in order.
    inserts: list = field(default_factory=list)
    # What was ever fetched back, and from where on. And what came back whichever way.
    fetched: set = field(default_factory=set)
    wanted: _Wanted = field(default_factory=_Wanted)
    # How it stood before its latest turn and at its latest request, for one that branches off there.
    base: _Point | None = None
    here: _Point | None = None
    # Whether another went on from where it stands, so that nothing is paid to keep it warm.
    superseded: bool = False
    # What went out of view with the request that is being made, and what goes first with the next cut.
    went: list = field(default_factory=list)
    holds: tuple | None = None
    # The lines its tools returned, where replies are read for what they quote.
    quotes: Quotes | None = None
    # Whether its requests carry what the model reasoned before.
    carries: bool = False
    # Whether the model binds its reasoning to what stood ahead of it. What the latest request held
    # that it reasoned on, as hashes, and the reasoning that was made behind something else and stays out.
    binds: bool = False
    sent_as: tuple | None = None
    planned: tuple | None = None
    unbound: set = field(default_factory=set)
    # The model its replies name.
    answered: str | None = None
    # How often a turn had to be asked again as the application wrote it.
    fell_back: int = 0
    system_bytes: int = 0
    tools_bytes: int = 0
    # The latest time this conversation has seen.
    at: float = float("-inf")
    # When a call that was made elsewhere really happened: its start while it is prepared, then its end.
    when: float | None = None
    # When this process last sent the conversation this one takes up again, whole.
    sent_whole: float | None = None
    # How much text its latest request held, in bytes.
    size: int = 0
    # Whether turns of it went out from other processes, as workers behind a load balancer or
    # functions send them, since this process last saw it. When its last request went out is then
    # not known here: its turn, and the earlier ones walked again, are decided by what is likely,
    # as every process decides where it does not know, so that each reaches what the others sent.
    shared: bool = False
    # How many turns of a conversation of this name this process had seen before this one was made,
    # or of this very conversation where it was let go for want of requests.
    seen: int = 0
    # The latest request the provider took, as its cache reads it (`wire.Prefix`): as the application
    # wrote it, and as it went out. And whether what the application wrote began with all that its
    # request before had left in the cache: only then is what a ping keeps warm read again. So it is
    # known apart for the request that opened its latest turn, which a user's return has to read, and
    # for the latest request that went on with a turn, as after a tool. None where none has shown it.
    written: Any = None
    taken: Any = None
    returned: bool | None = None
    within: bool | None = None
    # The turn whose first request has shown how it returned.
    judged: int = 0
    # Whether its application rewrote what its tools had returned, once it had sent it.
    rewrites: bool = False
    # Whether its application asks its latest question in other words once it has the answer, as
    # one that puts what it found into the question and keeps the question alone.
    asks_anew: bool = False


@dataclass
class _Call:
    """One model call on its way: the conversation it belongs to and the forms of its request."""

    conversation: _Conversation
    dialect: Any
    turns: list
    chains: list
    send: Callable[[Any], Result]
    body: Any
    plain: Any
    marked: Any
    outgoing: Any
    asked: bool = False
    carrier: str | None = None
    # Ask for the note in a request of its own, once the reply is in.
    apart: bool = False
    # Whether a note can be asked of this call at all.
    asks: bool = True
    # The turn it belongs to. Another may have begun by the time a stream has ended.
    pending: Any = None
    # What went out of it last, as long as the reply to that may hold reasoning.
    sent: Any = None
    # What reasoning had been given up before it and what had gone out, and the session, where that
    # gave up more for it.
    before: tuple = (frozenset(), None)
    kept: Any = None
    # The request as the application wrote it, as the provider's cache reads it, where its policy
    # sends pings. And the hashes of its pieces, for the same request as it goes out.
    wrote: Any = None
    known: dict | None = None


class _Kept:
    """How a conversation stood, to put it back after a request that must leave no trace."""

    def __init__(self, conversation):
        self.conversation = conversation
        self.fields = {
            name: getattr(conversation, name)
            for name in conversation.__dataclass_fields__
            if name != "lock"
        }
        self.fields.update(
            session=conversation.session.copy() if conversation.session else None,
            inserts=list(conversation.inserts),
            fetched=set(conversation.fetched),
            wanted=conversation.wanted.copy(),
            unbound=set(conversation.unbound),
            went=list(conversation.went),
        )
        pending = conversation.pending
        self.pending = None
        if pending is not None:
            self.pending = (
                pending,
                {
                    **vars(pending),
                    "seen": list(pending.seen),
                    "steps": list(pending.steps),
                    "reopened": list(pending.reopened),
                },
            )

    def restore(self, live) -> None:
        conversation = self.conversation
        now, before = conversation.chain, self.fields["chain"]
        for name, value in self.fields.items():
            setattr(conversation, name, value)
        if self.pending is not None:
            pending, fields = self.pending
            for name, value in fields.items():
                setattr(pending, name, value)
            conversation.pending = pending
        if now != before:
            # It was indexed where it went on to: back where it stood.
            conversation.chain = now
            live._index(conversation, before)


def _several(conversation: _Conversation) -> bool:
    """Whether several conversations may be under way where this one is.

    So it is with agents. A chat has one line, whatever its application
    renders anew from call to call.
    """
    return conversation.session is None or conversation.agentic


def _point(conversation, chain, pending=None) -> _Point | None:
    """How a conversation stands, for one that branches off. Only an agent's can be copied."""
    session = conversation.session
    if not (conversation.left_alone or (conversation.agentic and session)):
        return None
    return _Point(
        chain,
        session.copy() if session is not None else None,
        pending.copy() if pending is not None else None,
        tuple(conversation.inserts),
        conversation.reopens,
        conversation.requested,
        (conversation.system_bytes, conversation.tools_bytes),
    )


def _left_off(other: _Conversation) -> _Conversation:
    """A conversation like another, between its turns. Its lock is held."""
    made = replace(
        other,
        lock=threading.RLock(),
        session=other.session.copy(),
        inserts=list(other.inserts),
        fetched=set(other.fetched),
        wanted=other.wanted.copy(),
        unbound=set(other.unbound),
        went=[],
        quotes=None,
        last=None,
        base=None,
        here=None,
        when=None,
    )
    made.superseded, other.superseded = False, True
    return made
