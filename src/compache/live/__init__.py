"""compache in the request path.

`Live` sits between an application and its model provider and sees every model
call as the JSON that goes over the wire. For each call it can do three things:

- apply a fitted policy: replace archived parts by their notice, mark the
  conversation cacheable, answer the model's `reopen` calls unseen, and keep
  the cache warm with pings;
- record the conversation without keeping any of its text: sizes, times and the
  provider's usage, as `compache.record` describes;
- ask the model, on a sample of turns, which earlier parts its reply needed:
  in a short request of its own once the reply is in, or in the reply itself,
  where the note is taken out before the application sees it.

With no policy it changes nothing in the requests and only records. That is how
a workload is learned going forward when past traces cannot be read.

The application never has to notice. A request shape this module does not know
is passed through untouched. A request the provider refuses after it was
changed is sent again as the application wrote it. A note is taken out of a
reply whatever else goes wrong.

`compache.wrap` puts a `Live` inside a provider's SDK client and
`compache proxy` behind a base URL. `Live.exchange` is the one entry they share.
"""

from .core import Live, Shown
from .errors import STRICT, strict
from .state import _Conversation as _Conversation
from .streams import _LATER as _LATER
from .streams import Result
from .tool import _AGENT_TOOL as _AGENT_TOOL
from .tool import _REOPEN as _REOPEN
from .tool import _REOPEN_TOOL as _REOPEN_TOOL
from .turns import _segments as _segments

__all__ = ["STRICT", "Live", "Result", "Shown", "strict"]
