"""Reasoning bound to what stood ahead of it: which models bind it, and finding it in a request
that no longer holds what it was made behind.
"""

from __future__ import annotations

from .. import wire
from ..models import binds_reasoning
from .state import _Call


def _binds(dialect, body, *models) -> bool:
    """Whether a model only takes its reasoning back behind what stood ahead of it when it was made."""
    if not hasattr(dialect, "reasoned"):
        return False
    asked = body.get("thinking")
    budget = isinstance(asked, dict) and asked.get("type") == "enabled"
    return any(binds_reasoning(name, budget) for name in models)


def _unbind(conversation, dialect, written, out) -> bool:
    """Find the reasoning in a request that was made behind something else than it holds now.

    The provider drops it, or refuses the request for it. Returns whether there
    is any. `written` is the request as the application wrote it, which its
    first reasoning was made behind.
    """
    if not conversation.binds:
        return False
    conversation.planned = now = wire.shape(out)
    before = conversation.sent_as or wire.shape(written)
    first = wire.changed(before, now)
    if first is None:
        # Nothing has. The reply to what went out last comes next, and it is bound to all of that.
        first = len(before)
    found = {dialect.reasoned(m) for m in dialect.said_so_far(out)[first:]}
    found -= {None, *conversation.unbound}
    conversation.unbound |= found
    return bool(found)


def _goes(call: _Call, body) -> None:
    """Remember what goes out: that is what the model reasons behind, if it does."""
    conversation = call.conversation
    if conversation.session or conversation.sent_as:
        call.sent = body
        planned = conversation.planned if conversation.binds else None
        if body is call.marked and planned is not None:
            conversation.sent_as, call.sent = planned, None


def _reasoned(call: _Call, reply) -> None:
    """Where a reply holds reasoning, keep the shape of the request it was made behind."""
    conversation = call.conversation
    if reply.reasons and call.sent is not None:
        # A gateway may have a name of its own for the model, which is known once it has replied.
        if conversation.binds or _binds(call.dialect, call.body, conversation.answered):
            conversation.sent_as, call.sent = wire.shape(call.sent), None


def _not_taken(call: _Call) -> None:
    """Nothing is reasoned behind a request that failed, and none is given up for it."""
    conversation = call.conversation
    conversation.unbound = set(call.before[0])
    conversation.sent_as = call.before[1]
    if call.kept is not None and conversation.session is not None:
        conversation.session = call.kept


def _bound(conversation, dialect, messages) -> list:
    """Messages without reasoning that was made behind something else."""
    if not conversation.unbound or not hasattr(dialect, "reasoned"):
        return messages
    return _bare(dialect, messages, conversation.unbound)


def _bare(dialect, messages, reasoned) -> list:
    """Messages without the reasoning that goes by those names."""
    places = [i for i, m in enumerate(messages) if dialect.reasoned(m) in reasoned]
    if not places:
        return messages
    return dialect.without_thoughts({"messages": messages}, places)[0]["messages"]
