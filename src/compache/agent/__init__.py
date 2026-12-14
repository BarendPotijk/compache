"""Policies for agents, whose turns are loops of many model calls.

A chatbot makes a call or two per message, and its history is decided on once
per message. An agent makes dozens, each one sending every tool result so far.
So here the unit is the call. Results are kept by age in rounds of tool calls:
the newest rounds always go out in full, older ones as a notice once that pays.

  - When the cache has expired, or a long request is billed dearer, leaving older
    results out is cheaper at once, and they go.
  - While it is alive, taking something out means writing what follows it
    again. That pays once what goes is large next to what stays behind it.
  - While a tool runs or a user is away, a ping keeps the cache if that costs
    less than losing it.
  - What opens every request, the instructions and the tools, may be cached for
    longer than the conversation behind it, since it stays the same from one
    conversation to the next.

How many rounds, how large, how many pings and which cache lifetimes is fitted
on recorded conversations. `Flow` holds what a conversation sends and what the
provider has cached of it. The fit, the replay and the runtime all run on it,
so what was priced is what happens.
"""

from .flow import (
    PING_LEAD_SECONDS as PING_LEAD_SECONDS,
    _LONGEST as _LONGEST,
    _MOST_OFF as _MOST_OFF,
    AgentRecipe as AgentRecipe,
    Call as Call,
    Talk as Talk,
    Flow as Flow,
)
from .calls import (
    LOOP_CALLS as LOOP_CALLS,
    _steps as _steps,
    calls_of as calls_of,
    is_agentic as is_agentic,
    _wanted as _wanted,
    _conversations as _conversations,
    _ages as _ages,
)
from .fit import (
    SCHEMA as SCHEMA,
    REOPEN_OUTPUT_TOKENS as REOPEN_OUTPUT_TOKENS,
    FLOOR as FLOOR,
    _LEAST_KNOWN as _LEAST_KNOWN,
    _ROUNDS as _ROUNDS,
    _RATIOS as _RATIOS,
    _TOOL_PINGS as _TOOL_PINGS,
    _USER_PINGS as _USER_PINGS,
    _priced as _priced,
    simulate as simulate,
    _cuts as _cuts,
    fit_agent as fit_agent,
    replay_agent as replay_agent,
    default_recipe as default_recipe,
    default_header as default_header,
    _count as _count,
    sentences as sentences,
)
from .engine import (
    AgentView as AgentView,
    AgentPlan as AgentPlan,
    AgentEngine as AgentEngine,
)

__all__ = [
    "SCHEMA",
    "AgentEngine",
    "AgentRecipe",
    "Call",
    "Flow",
    "calls_of",
    "default_header",
    "default_recipe",
    "fit_agent",
    "is_agentic",
    "replay_agent",
    "sentences",
    "simulate",
]
