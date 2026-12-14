"""OpenAI Chat Completions, `POST …/chat/completions`."""

from __future__ import annotations

import json
from functools import partial
from typing import Any

from .hashing import _hashed
from .marks import (
    _CACHE,
    _content,
    _header_marked,
    _marked_at_end,
    _marked_before,
    _marked_if_room,
    _read,
    _with_boundaries,
    cache_mark,
)
from .shapes import (
    Reply,
    Scan,
    Slot,
    _REASONING,
    _arguments,
    _beside_text,
    _cost,
    _leading,
    _text_parts,
    instructs,
    put,
)
from .sse import TextStream, sse_bytes


# What is set for a request beside its model that its provider's cache goes by, as OpenAI names them.
# How much it may answer, whether it streams and how it samples are no part of what is cached.
_CHAT_SETTINGS = (
    "prompt_cache_key",
    "service_tier",
    "parallel_tool_calls",
    "response_format",
    "reasoning_effort",
    "reasoning",
    "verbosity",
)


def _named(part: Any) -> str | None:
    """The name that a piece of reasoning goes by, which may be that of a call."""
    return part.get("id") if isinstance(part, dict) else None


def _joined(held: Any, more: Any) -> Any:
    """Reasoning that arrives piece by piece: text, or a list of blocks of it."""
    if isinstance(more, str):
        return (held or "") + more
    if not isinstance(more, list):
        return more
    blocks = list(held or ())
    for piece in more:
        if not isinstance(piece, dict):
            blocks.append(piece)
            continue
        last = blocks[-1] if blocks and isinstance(blocks[-1], dict) else None
        same = (
            last is not None
            and last.get("type") == piece.get("type")
            and last.get("index") == piece.get("index")
            and ("index" in piece or not last.get("signature"))
        )
        if not same:
            blocks.append(dict(piece))
            continue
        merged = dict(last)
        for key, value in piece.items():
            if key in ("text", "summary", "thinking") and isinstance(value, str):
                merged[key] = (merged.get(key) or "") + value
            elif value is not None:
                merged[key] = value
        blocks[-1] = merged
    return blocks


class OpenAIChat:
    """`POST /chat/completions`, as OpenAI and every compatible gateway serve it."""

    name = "openai-chat"
    # What a block of text in a result is called, beside blocks of something else.
    text_block = "text"
    suffixes = ("/chat/completions",)

    # -- request -----------------------------------------------------------

    @staticmethod
    def scan(body: dict) -> Scan:
        scan = Scan(model=body.get("model"), stream=body.get("stream") is True)
        scan.tools = list(body.get("tools") or ())
        system, messages = [], body["messages"]
        for i, message in enumerate(messages):
            role, base = message.get("role"), ("messages", i, "content")
            found = _text_parts(message.get("content"), base, ("text", "refusal"))
            if role in ("system", "developer"):
                system += [text for _, text in found]
                continue
            kind = {"user": "input", "assistant": "output"}.get(role, "retrieval")
            answers = role == "function" or bool(message.get("tool_call_id"))
            more: dict = {}
            if answers:
                scan.results.append(message.get("tool_call_id"))
                found = found or [(base, "")]
                more = _beside_text(message.get("content"), base)
            scan.slots += [
                Slot(kind, path, text, i, i, answers=answers, **more)
                for path, text in found
            ]
            calls = message.get("tool_calls") or message.get("function_call")
            if role == "assistant" and any(message.get(k) for k in _REASONING):
                # A gateway may say the same in two of them. Enclosed, it is longer than it was.
                sizes = {k: len(json.dumps(message.get(k) or "")) for k in _REASONING}
                enclosed = max(sizes["reasoning_details"], sizes["thinking_blocks"])
                plain = max(sizes["reasoning_content"], sizes["reasoning"])
                scan.thoughts[i] = max(
                    16, enclosed // 6 if enclosed > 2 else plain // 4
                )
            if role == "assistant" and not calls and not any(text for _, text in found):
                scan.slots.append(Slot("output", base, "", i, i, closes=True))
        scan.system = "\n\n".join(system)
        scan.awaiting = bool(messages) and messages[-1].get("role") != "assistant"
        return scan

    @staticmethod
    def waits_for_tools(body: dict) -> bool:
        """Whether the last thing said is a tool call whose result has not come in."""
        said = [
            m
            for m in body.get("messages") or ()
            if m.get("role") not in ("system", "developer")
        ]
        return bool(said) and bool(
            said[-1].get("tool_calls") or said[-1].get("function_call")
        )

    @staticmethod
    def tool_names(body: dict) -> set:
        return {(t.get("function") or {}).get("name") for t in body.get("tools") or ()}

    @staticmethod
    def cached(body: dict, model: str | None = None) -> tuple:
        """What a cache goes by, in its order: what is set, the tools, then what is said.

        What is said comes as one piece to a message: what it was read from, how a cache reads
        it, and whether it only instructs. Then how many of those pieces are the instructions
        that open the request, and whether the provider has to be told what to cache.
        """
        named = body.get("model") or model
        settings = [named, *(body.get(key) for key in _CHAT_SETTINGS)]
        told = "claude" in str(named) or "anthropic" in str(named)
        if told:
            # Claude reads its conversation anew where the choice of tools changes.
            settings.append(body.get("tool_choice"))
        said = [
            (
                message,
                {**_read(message), "content": _content(message.get("content"))}
                if isinstance(message, dict)
                else message,
                instructs(message),
            )
            for message in body.get("messages") or ()
        ]
        return settings, body.get("tools") or (), said, _leading(said), told

    @staticmethod
    def _mark_last(body: dict, mark: dict) -> dict:
        """The request with a cache mark on the last piece of its last message."""
        if not body.get("messages"):
            return body
        at = len(body["messages"]) - 1
        content = body["messages"][at].get("content")
        if isinstance(content, str) and content:
            parts = [{"type": "text", "text": content, "cache_control": mark}]
        elif isinstance(content, list) and content and isinstance(content[-1], dict):
            parts = [*content[:-1], {**content[-1], "cache_control": mark}]
        else:
            return body
        return put(body, ("messages", at, "content"), parts)

    @classmethod
    def pinned(cls, body: dict) -> dict:
        """The request with a cache mark for the whole request put on its last piece instead.

        What is added after it then stays out of what is cached: a note must
        not be cached, because the next request will not carry it.
        """
        if "cache_control" not in body:
            return body
        rest = {k: v for k, v in body.items() if k != "cache_control"}
        return cls._mark_last(rest, body["cache_control"])

    @classmethod
    def with_note(cls, body: dict, text: str) -> dict:
        """The request with `text` at its end, for this request only."""
        body = cls.pinned(body)
        return {
            **body,
            "messages": [*body["messages"], {"role": "user", "content": text}],
        }

    @classmethod
    def with_cache_mark(
        cls,
        body: dict,
        beside: bool = False,
        told: dict | None = None,
        anew: bool = False,
    ) -> dict:
        """Mark the end of the conversation as cacheable, for a model that has to be told.

        `beside` says to do so behind marks the application set within its conversation too,
        and `told` learns where that was done. `anew` says that the application asks its
        latest question in other words next time: what stands before it is marked instead.
        """
        model = str(body.get("model") or "")
        if "claude" not in model and "anthropic" not in model:
            return body
        messages = body.get("messages") or ()
        lead = next(
            (at for at, m in enumerate(messages) if not instructs(m)), len(messages)
        )
        ahead = {"tools": body.get("tools"), "messages": messages[:lead]}
        said = {"messages": messages[lead:]}
        mark = cls._mark_last
        if anew:
            mark = partial(
                _marked_before, before=cls.before_question, mark_last=cls._mark_last
            )
        return _marked_at_end(body, ahead, said, mark, beside, told)

    @staticmethod
    def before_question(body: dict) -> dict | None:
        """The request without the question it ends on, and what follows that. None where nothing stands before it."""
        messages = body.get("messages") or ()
        at = max(
            (at for at, m in enumerate(messages) if m.get("role") == "user"),
            default=None,
        )
        if not at:
            return None
        return {**body, "messages": list(messages[:at])}

    @staticmethod
    def with_header_lifetime(body: dict, lifetime: float) -> dict:
        """The request with its instructions and tools cached for a lifetime of their own."""
        model = str(body.get("model") or "")
        if "claude" not in model and "anthropic" not in model:
            return body
        opening = 0
        for message in body["messages"]:
            if message.get("role") not in ("system", "developer"):
                break
            opening += 1

        def spot(body, mark):
            for i in range(opening):
                content = body["messages"][i].get("content")
                if isinstance(content, str) and content:
                    content = [{"type": "text", "text": content}]
                if isinstance(content, list) and content:
                    last = {**content[-1], "cache_control": mark}
                    return ("messages", i, "content"), [*content[:-1], last]
            return None

        def ahead(path):
            return path[0] == "tools" or (path[0] == "messages" and path[1] < opening)

        return _header_marked(body, cache_mark(lifetime), spot, ahead)

    @staticmethod
    def said_so_far(body: dict) -> list:
        """The conversation, as the list that grows with every request."""
        return body["messages"]

    @staticmethod
    def reasoned(message: dict) -> str | None:
        """What the reasoning in a message is known by. None where it holds none."""
        if message.get("role") != "assistant":
            return None
        found = {k: message[k] for k in _REASONING if message.get(k)}
        return _hashed(found) if found else None

    @staticmethod
    def without_thoughts(body: dict, places) -> tuple[dict, list]:
        """The request without the reasoning in some messages, and the places that are gone with it."""
        messages = list(body["messages"])
        for i in places:
            kept = {k: v for k, v in messages[i].items() if k not in _REASONING}
            messages[i] = kept
        return {**body, "messages": messages}, []

    @staticmethod
    def with_inserted(body: dict, at: int, extra: list) -> dict:
        """The request with messages of our own put in at place `at` of the conversation."""
        said = body["messages"]
        return {**body, "messages": [*said[:at], *extra, *said[at:]]}

    @staticmethod
    def with_boundaries(body: dict, places) -> dict:
        """The request with a cache mark ahead of each message at `places`, for a model that has to be told."""
        model = str(body.get("model") or "")
        if "claude" not in model and "anthropic" not in model:
            return body

        def pieces(message):
            content = message.get("content")
            if isinstance(content, str):
                return [{"type": "text", "text": content}] if content else None
            return content

        return _with_boundaries(body, places, pieces)

    @staticmethod
    def fetched(said: dict, results: dict) -> list:
        """Our own tool's calls in the reply `said` and their results, as messages of the conversation."""
        message = said["choices"][0]["message"]
        calls = [
            call
            for call in message.get("tool_calls") or ()
            if call.get("id") in results
        ]
        # What has a name or a signature is in the application's own message, and may be there once
        # only, unless it belongs to one of these calls.
        plain = ("reasoning_content", "reasoning")
        reasoned = {k: message[k] for k in plain if message.get(k)}
        named = [
            part
            for part in message.get("reasoning_details") or ()
            if isinstance(part, dict) and part.get("id") in results
        ]
        if named:
            reasoned["reasoning_details"] = named
        return [
            {"role": "assistant", "content": None, "tool_calls": calls, **reasoned},
            *(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": results[call["id"]],
                }
                for call in calls
            ),
        ]

    @staticmethod
    def again(body: dict, limit: int) -> dict | None:
        """The same request with next to no output, which reads what it left in the cache."""
        out = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
        key = (
            "max_completion_tokens" if "max_completion_tokens" in out else "max_tokens"
        )
        out[key] = limit
        return out

    @staticmethod
    def with_tool(body: dict, tool: dict, instructions: str = "") -> dict:
        """The request with one more tool, and how to use it at the end of the system prompt.

        Every dialect takes `tool` in this API's form, `{"type": "function", "function": ...}`.
        """
        if not instructions:
            return {**body, "tools": [*(body.get("tools") or ()), tool]}
        messages = list(body["messages"])
        for i, message in enumerate(messages):
            if message.get("role") in ("system", "developer"):
                content = message.get("content")
                if isinstance(content, str):
                    said = f"{content}\n\n{instructions}"
                else:
                    said = [*(content or ()), {"type": "text", "text": instructions}]
                messages[i] = {**message, "content": said}
                break
        else:
            messages.insert(0, {"role": "system", "content": instructions})
        return {
            **body,
            "tools": [*(body.get("tools") or ()), tool],
            "messages": messages,
        }

    @staticmethod
    def schema(body: dict) -> dict | None:
        fmt = body.get("response_format")
        if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
            found = (fmt.get("json_schema") or {}).get("schema")
            return found if isinstance(found, dict) else None
        return None

    @staticmethod
    def with_schema(body: dict, schema: dict) -> dict:
        return put(body, ("response_format", "json_schema", "schema"), schema)

    @staticmethod
    def without_schema(body: dict) -> dict:
        """The request free to answer in plain text."""
        return {k: v for k, v in body.items() if k != "response_format"}

    @staticmethod
    def after_tools(body: dict, said: dict, results: dict) -> dict:
        """The request that answers the tool calls of the reply `said`, with `results` by call ID."""
        message = said["choices"][0]["message"]
        turn = {
            "role": "assistant",
            "content": message.get("content"),
            "tool_calls": message["tool_calls"],
            # Some models only go on from their reasoning.
            **{k: message[k] for k in _REASONING if message.get(k)},
        }
        answers = [
            {"role": "tool", "tool_call_id": call_id, "content": text}
            for call_id, text in results.items()
        ]
        return {**body, "messages": [*body["messages"], turn, *answers]}

    @classmethod
    def follow_up(cls, body: dict, answer: str | None, text: str, limit: int) -> dict:
        """The conversation continued past its answer by one short user message.

        A keep-warm ping is this with a full stop and one token of output: it
        reads what the answer's request left in the cache and adds the answer,
        where the request has room for the mark that takes.
        """
        out = {
            k: v
            for k, v in body.items()
            if k not in ("stream", "stream_options", "cache_control")
        }
        # Without an answer the request ends on one already.
        added = [] if answer is None else [{"role": "assistant", "content": answer}]
        out["messages"] = [*body["messages"], *added]
        model = str(body.get("model") or "")
        if "claude" in model or "anthropic" in model:
            mark = body.get("cache_control") or _CACHE
            out = _marked_if_room(out, mark, cls._mark_last)
        out["messages"] = [*out["messages"], {"role": "user", "content": text}]
        key = (
            "max_completion_tokens" if "max_completion_tokens" in out else "max_tokens"
        )
        out[key] = limit
        return out

    # -- response ----------------------------------------------------------

    @staticmethod
    def reply(body: dict) -> Reply:
        message = body["choices"][0]["message"]
        reply = Reply(
            usage=body.get("usage"),
            model=body.get("model"),
            cost=_cost(body.get("usage")),
            cut=body["choices"][0].get("finish_reason") == "length",
        )
        reply.reasons = any(message.get(k) for k in _REASONING)
        if isinstance(message.get("content"), str):
            reply.text = message["content"]
            reply.paths = [("choices", 0, "message", "content")]
        for call in message.get("tool_calls") or ():
            function = call.get("function") or {}
            reply.calls.append(
                {
                    "id": call.get("id"),
                    "name": function.get("name"),
                    "arguments": _arguments(function.get("arguments")),
                }
            )
        return reply

    @staticmethod
    def without_tool(body: dict, name: str) -> dict:
        """A response without its calls of the tool `name`."""
        choice = body["choices"][0]
        message = dict(choice["message"])
        calls = message.pop("tool_calls", None) or ()
        kept = [c for c in calls if (c.get("function") or {}).get("name") != name]
        if kept:
            message["tool_calls"] = kept
        elif choice.get("finish_reason") == "tool_calls":
            choice = {**choice, "finish_reason": "stop"}
        gone = {c.get("id") for c in calls} - {c.get("id") for c in kept}
        if any(_named(part) in gone for part in message.get("reasoning_details") or ()):
            # What belongs to a call goes where that call is.
            message["reasoning_details"] = [
                part
                for part in message["reasoning_details"]
                if _named(part) not in gone
            ]
        return {
            **body,
            "choices": [{**choice, "message": message}, *body["choices"][1:]],
        }

    @staticmethod
    def prune(body: dict) -> dict:
        return body

    # -- streams -----------------------------------------------------------

    @staticmethod
    def stream_usage(data: dict) -> dict | None:
        return data.get("usage")

    class Stream(TextStream):
        """A chat-completions stream, with calls of one tool taken out and answered unseen."""

        def __init__(self, dialect, tool=None):
            super().__init__(dialect, tool)
            self._calls: dict[int, dict] = {}
            self._mine: set[int] = set()
            # Calls by the number the application sees: they count from nought.
            self._out: dict[int, int] = {}
            self._round = ""
            self._thought: dict = {}
            self._last: dict | None = None

        def feed(self, raw, name, data):
            if self.again:
                # The provider stopped for our tool. What ends this stream is not passed on.
                if isinstance(data, dict):
                    self._meter(data)
                return []
            if not isinstance(data, dict):
                self.over = self.over or b"[DONE]" in raw
                return [raw]
            self._meter(data)
            self.model = data.get("model") or self.model
            choices = data.get("choices") or ()
            if not choices:
                return [raw]
            self._last = data
            choice = choices[0]
            delta = dict(choice.get("delta") or {})
            changed = False
            for key in _REASONING:
                if delta.get(key):
                    self.reasons = True
                    self._thought[key] = _joined(self._thought.get(key), delta[key])
            fragments = delta.get("tool_calls") or ()
            for call in fragments:
                index, function = call.get("index", 0), call.get("function") or {}
                seen = self._calls.setdefault(
                    index, {"id": None, "name": None, "arguments": "", "more": {}}
                )
                named = ("index", "id", "type", "function")
                seen["more"].update({k: v for k, v in call.items() if k not in named})
                seen["id"] = call.get("id") or seen["id"]
                seen["name"] = function.get("name") or seen["name"]
                seen["arguments"] += function.get("arguments") or ""
                if self.tool is not None and seen["name"] == self.tool:
                    self._mine.add(index)
            if fragments:
                kept = []
                for call in fragments:
                    index = call.get("index", 0)
                    if index in self._mine:
                        continue
                    number = self._out.setdefault(index, len(self._out))
                    kept.append(call if number == index else {**call, "index": number})
                if kept != list(fragments):
                    changed = True
                    delta.pop("tool_calls")
                    if kept:
                        delta["tool_calls"] = kept
            mine = {self._calls[i]["id"] for i in self._mine}
            details = delta.get("reasoning_details")
            if isinstance(details, list) and any(_named(p) in mine for p in details):
                changed = True
                delta.pop("reasoning_details")
                others = [part for part in details if _named(part) not in mine]
                if others:
                    delta["reasoning_details"] = others
            if isinstance(delta.get("content"), str):
                self._shown += delta["content"]
                self._round += delta["content"]
            reason = choice.get("finish_reason")
            if reason is not None:
                self.finished = True
                calls = sorted(self._calls.items())
                self.calls = [c for i, c in calls if i not in self._mine]
                self.ours = [
                    {"id": c["id"], "arguments": _arguments(c["arguments"])}
                    for i, c in calls
                    if i in self._mine
                ]
                if self.ours and not self.calls:
                    self.again = True
                    return []
            if not changed:
                return [raw]
            if not delta and reason is None and "usage" not in data:
                return []
            event = {**data, "choices": [{**choice, "delta": delta}, *choices[1:]]}
            return [sse_bytes(name, event)]

        def end(self):
            if not self.again or self._last is None:
                return []
            # Our tool was called and no further round could follow: close the reply as it stands.
            choice = {"index": 0, "delta": {}, "finish_reason": "stop"}
            closing = {k: v for k, v in self._last.items() if k != "usage"}
            return [
                sse_bytes(None, {**closing, "choices": [choice]}),
                b"data: [DONE]\n\n",
            ]

        def next_round(self):
            super().next_round()
            self._calls, self._mine, self._round = {}, set(), ""
            self._out, self._thought = {}, {}

        @property
        def said(self) -> dict:
            calls = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                    **c["more"],
                }
                for _, c in sorted(self._calls.items())
            ]
            message: dict = {"role": "assistant", "content": self._round or None}
            message |= self._thought
            if calls:
                message["tool_calls"] = calls
            return {"choices": [{"message": message}]}
