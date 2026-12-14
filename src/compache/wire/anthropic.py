"""Anthropic Messages, `POST …/messages`, also on Google's Vertex AI."""

from __future__ import annotations

from functools import partial
from typing import Any

from .chat import OpenAIChat
from .hashing import _hashed
from .marks import (
    _CACHE,
    _header_marked,
    _marked_at_end,
    _marked_before,
    _marked_if_room,
    _read,
    _unmarked,
    _with_boundaries,
    cache_mark,
)
from .shapes import (
    LeftAlone,
    Reply,
    Scan,
    Slot,
    _BILLING,
    _arguments,
    _beside_text,
    _cost,
    _enclosed,
    _text_parts,
    instructs,
    put,
)
from .sse import TextStream, sse_bytes


class Anthropic:
    """`POST /messages`, the Anthropic Messages API, and the same on Google's Vertex AI."""

    name = "anthropic"
    text_block = "text"
    suffixes = ("/messages", ":rawPredict", ":streamRawPredict")

    @staticmethod
    def scan(body: dict) -> Scan:
        if body.get("thread"):
            # A message thread: the provider keeps the conversation, its tools and its marks, and
            # a request carries only what is new. Nothing here may be changed.
            raise LeftAlone("the conversation is kept by the provider")
        scan = Scan(model=body.get("model"), stream=body.get("stream") is True)
        scan.tools = list(body.get("tools") or ())
        system = [t for _, t in _text_parts(body.get("system"), ("system",))]
        messages = body["messages"]
        for i, message in enumerate(messages):
            content, base = message.get("content"), ("messages", i, "content")
            if message.get("role") == "system":
                # An instruction given in the middle of the conversation. Nobody said it.
                system += [t for _, t in _text_parts(content, base)]
                continue
            mine = "input" if message.get("role") == "user" else "output"
            if isinstance(content, str):
                scan.slots.append(
                    Slot(
                        mine, base, content, i, closes=mine == "output" and not content
                    )
                )
                continue
            said = called = False
            for j, block in enumerate(content or ()):
                if not isinstance(block, dict):
                    continue
                kind = str(block.get("type"))
                called = called or kind.endswith("tool_use")
                if mine == "output" and "thinking" in kind:
                    held = block.get("signature") or block.get("data") or ""
                    size = len(block.get("thinking") or "") // 4
                    size = max(size, _enclosed(held, 960, 2.3))
                    scan.thoughts[i] = scan.thoughts.get(i, 0) + size
                if kind == "text" and isinstance(block.get("text"), str):
                    scan.slots.append(Slot(mine, (*base, j, "text"), block["text"], i))
                    said = said or bool(block["text"])
                elif kind == "tool_result":
                    scan.results.append(block.get("tool_use_id"))
                    at, held = (*base, j, "content"), block.get("content")
                    more = _beside_text(held, at)
                    for path, text in _text_parts(held, at) or [(at, "")]:
                        scan.slots.append(
                            Slot(
                                "retrieval", path, text, i, (i, j), answers=True, **more
                            )
                        )
            if mine == "output" and not said and not called:
                scan.slots.append(Slot("output", base, "", i, closes=True))
        scan.system = "\n\n".join(system)
        spoken = [m for m in messages if m.get("role") != "system"]
        scan.awaiting = bool(spoken) and spoken[-1].get("role") == "user"
        return scan

    @classmethod
    def waits_for_tools(cls, body: dict) -> bool:
        at = cls._last_said(body)
        content = None if at is None else body["messages"][at].get("content")
        return isinstance(content, list) and any(
            str(b.get("type")).endswith("tool_use")
            for b in content
            if isinstance(b, dict)
        )

    @staticmethod
    def tool_names(body: dict) -> set:
        return {t.get("name") for t in body.get("tools") or ()}

    @staticmethod
    def cached(body: dict, model: str | None = None) -> tuple:
        """What the cache goes by: what is set, the tools, the instructions and the conversation block by block."""
        config = body.get("output_config")
        config = config if isinstance(config, dict) else {}
        settings = [
            body.get("model") or model,
            *(body.get(key) for key in ("thinking", "speed", "tool_choice")),
            *(config.get(key) for key in ("effort", "format")),
        ]
        system = body.get("system")
        if isinstance(system, str):
            system = [{"type": "text", "text": system}] if system else []
        system = [
            b
            for b in system or ()
            if not (isinstance(b, dict) and str(b.get("text")).startswith(_BILLING))
        ]
        # A tool that is only loaded once it is asked for is not in what the model reads yet.
        tools = [
            t
            for t in body.get("tools") or ()
            if not (isinstance(t, dict) and t.get("defer_loading"))
        ]
        said: list = [(block, _read(block), True) for block in system]
        for message in body.get("messages") or ():
            if not isinstance(message, dict):
                said.append((message, message, False))
                continue
            role, content = message.get("role"), message.get("content")
            aside = instructs(message)
            if isinstance(content, list):
                said += [(block, [role, _read(block)], aside) for block in content]
            elif isinstance(content, str):
                # A string is the one text block it holds.
                text = {"type": "text", "text": content}
                said.append((message, [role, text], aside))
            else:
                said.append((message, [role, content], aside))
        return settings, tools, said, len(system), True

    @staticmethod
    def _blocks(content: Any) -> list:
        if isinstance(content, str):
            return [{"type": "text", "text": content}] if content else []
        return list(content or ())

    @staticmethod
    def _last_said(body: dict) -> int | None:
        """Where the last message that somebody said is: an instruction may follow it."""
        said = [
            i
            for i, m in enumerate(body.get("messages") or ())
            if m.get("role") != "system"
        ]
        return said[-1] if said else None

    @classmethod
    def _mark_last(cls, body: dict, mark: dict) -> dict:
        at = cls._last_said(body)
        if at is None:
            return body
        blocks = cls._blocks(body["messages"][at].get("content"))
        if (
            not blocks
            or not isinstance(blocks[-1], dict)
            or "thinking" in blocks[-1].get("type", "")
        ):
            return body
        blocks[-1] = {**blocks[-1], "cache_control": mark}
        return put(body, ("messages", at, "content"), blocks)

    @classmethod
    def pinned(cls, body: dict) -> dict:
        """The request with a cache mark for the whole request put on its last block instead."""
        if "cache_control" not in body:
            return body
        rest = {k: v for k, v in body.items() if k != "cache_control"}
        return cls._mark_last(rest, body["cache_control"])

    @classmethod
    def with_note(cls, body: dict, text: str) -> dict:
        body = cls.pinned(body)
        at = cls._last_said(body)
        blocks = [
            *cls._blocks(body["messages"][at].get("content")),
            {"type": "text", "text": text},
        ]
        return put(body, ("messages", at, "content"), blocks)

    @classmethod
    def with_cache_mark(
        cls,
        body: dict,
        beside: bool = False,
        told: dict | None = None,
        anew: bool = False,
    ) -> dict:
        ahead = {"tools": body.get("tools"), "system": body.get("system")}
        said = {"messages": body.get("messages")}
        mark = cls._mark_last
        if anew:
            mark = partial(
                _marked_before, before=cls.before_question, mark_last=cls._mark_last
            )
        return _marked_at_end(body, ahead, said, mark, beside, told)

    @classmethod
    def before_question(cls, body: dict) -> dict | None:
        """The request without the question it ends on. None where nothing stands before it."""
        at = cls._last_said(body)
        messages = body.get("messages") or ()
        if not at or messages[at].get("role") != "user":
            return None
        return {**body, "messages": list(messages[:at])}

    said_so_far = OpenAIChat.said_so_far
    with_inserted = OpenAIChat.with_inserted

    @staticmethod
    def _thinks(block: Any) -> bool:
        return isinstance(block, dict) and "thinking" in str(block.get("type"))

    @classmethod
    def reasoned(cls, message: dict) -> str | None:
        content = message.get("content")
        if message.get("role") != "assistant" or not isinstance(content, list):
            return None
        found = [_unmarked(b) for b in content if cls._thinks(b)]
        return _hashed(found) if found else None

    @classmethod
    def without_thoughts(cls, body: dict, places) -> tuple[dict, list]:
        messages = list(body["messages"])
        for i in places:
            kept = [b for b in messages[i]["content"] if not cls._thinks(b)]
            # A message that held nothing else has to say something.
            kept = kept or [{"type": "text", "text": "\u2026"}]
            messages[i] = {**messages[i], "content": kept}
        return {**body, "messages": messages}, []

    @staticmethod
    def with_header_lifetime(body: dict, lifetime: float) -> dict:
        def spot(body, mark):
            system = body.get("system")
            if isinstance(system, str) and system:
                block = {"type": "text", "text": system, "cache_control": mark}
                return ("system",), [block]
            if isinstance(system, list) and system:
                return ("system", len(system) - 1, "cache_control"), mark
            tools = body.get("tools")
            if isinstance(tools, list) and tools:
                return ("tools", len(tools) - 1, "cache_control"), mark
            return None

        def ahead(path):
            return path[0] in ("tools", "system")

        return _header_marked(body, cache_mark(lifetime), spot, ahead)

    @classmethod
    def with_boundaries(cls, body: dict, places) -> dict:
        return _with_boundaries(body, places, lambda m: cls._blocks(m.get("content")))

    @staticmethod
    def fetched(said: dict, results: dict) -> list:
        calls = [
            {k: v for k, v in b.items() if k != "cache_control"}
            for b in said.get("content") or ()
            if b.get("type") == "tool_use" and b.get("id") in results
        ]
        answers = [
            {
                "type": "tool_result",
                "tool_use_id": call["id"],
                "content": results[call["id"]],
            }
            for call in calls
        ]
        return [
            {"role": "assistant", "content": calls},
            {"role": "user", "content": answers},
        ]

    @staticmethod
    def again(body: dict, limit: int) -> dict | None:
        thinking = body.get("thinking")
        if isinstance(thinking, dict) and thinking.get("budget_tokens"):
            # A thinking budget must fit under the output limit, so no short request is possible.
            return None
        out = {k: v for k, v in body.items() if k != "stream"}
        out["max_tokens"] = limit
        return out

    @staticmethod
    def with_tool(body: dict, tool: dict, instructions: str = "") -> dict:
        function = tool["function"]
        named = {
            "name": function["name"],
            "description": function["description"],
            "input_schema": function["parameters"],
        }
        if not instructions:
            return {**body, "tools": [*(body.get("tools") or ()), named]}
        system = body.get("system")
        if isinstance(system, list):
            said: Any = [*system, {"type": "text", "text": instructions}]
        else:
            said = f"{system}\n\n{instructions}" if system else instructions
        return {**body, "tools": [*(body.get("tools") or ()), named], "system": said}

    @staticmethod
    def schema(body: dict) -> dict | None:
        fmt = (body.get("output_config") or {}).get("format")
        if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
            return fmt.get("schema") if isinstance(fmt.get("schema"), dict) else None
        return None

    @staticmethod
    def with_schema(body: dict, schema: dict) -> dict:
        return put(body, ("output_config", "format", "schema"), schema)

    @staticmethod
    def without_schema(body: dict) -> dict:
        config = body.get("output_config")
        if not isinstance(config, dict) or "format" not in config:
            return body
        rest = {k: v for k, v in config.items() if k != "format"}
        out = {k: v for k, v in body.items() if k != "output_config"}
        return {**out, "output_config": rest} if rest else out

    @staticmethod
    def after_tools(body: dict, said: dict, results: dict) -> dict:
        answers = [
            {"type": "tool_result", "tool_use_id": call_id, "content": text}
            for call_id, text in results.items()
        ]
        turn = {"role": "assistant", "content": said["content"]}
        return {
            **body,
            "messages": [*body["messages"], turn, {"role": "user", "content": answers}],
        }

    @classmethod
    def follow_up(
        cls, body: dict, answer: str | None, text: str, limit: int
    ) -> dict | None:
        thinking = body.get("thinking")
        if isinstance(thinking, dict) and thinking.get("budget_tokens"):
            # A thinking budget must fit under the output limit, so no short request is possible.
            return None
        out = {k: v for k, v in body.items() if k not in ("stream", "cache_control")}
        # Without an answer the request ends on one already.
        added = [] if answer is None else [{"role": "assistant", "content": answer}]
        out["messages"] = [*body["messages"], *added]
        # The answer is the last thing worth caching: the short message after it is not.
        out = _marked_if_room(out, body.get("cache_control") or _CACHE, cls._mark_last)
        out["messages"] = [*out["messages"], {"role": "user", "content": text}]
        out["max_tokens"] = limit
        return out

    @staticmethod
    def reply(body: dict) -> Reply:
        reply = Reply(
            usage=body.get("usage"),
            model=body.get("model"),
            cost=_cost(body.get("usage")),
            cut=body.get("stop_reason") == "max_tokens",
        )
        texts = []
        for j, block in enumerate(body.get("content") or ()):
            if block.get("type") == "text":
                texts.append(block.get("text") or "")
                reply.paths.append(("content", j, "text"))
            elif block.get("type") == "tool_use":
                reply.calls.append(
                    {
                        "id": block.get("id"),
                        "name": block.get("name"),
                        "arguments": _arguments(block.get("input")),
                    }
                )
            elif "thinking" in str(block.get("type")):
                reply.reasons = True
        reply.text = "\n\n".join(texts)
        return reply

    @staticmethod
    def without_tool(body: dict, name: str) -> dict:
        kept = [
            b
            for b in body.get("content") or ()
            if not (b.get("type") == "tool_use" and b.get("name") == name)
        ]
        out = {**body, "content": kept}
        if body.get("stop_reason") == "tool_use" and not any(
            b.get("type") == "tool_use" for b in kept
        ):
            out["stop_reason"] = "end_turn"
        return out

    @staticmethod
    def prune(body: dict) -> dict:
        """A response without text blocks that are empty: a later request may not carry one."""
        content = body.get("content") or ()
        kept = [
            b for b in content if not (b.get("type") == "text" and not b.get("text"))
        ]
        return (
            body if len(kept) == len(content) or not kept else {**body, "content": kept}
        )

    @staticmethod
    def stream_usage(data: dict) -> dict | None:
        if data.get("type") == "message_start":
            return (data.get("message") or {}).get("usage")
        return data.get("usage") if data.get("type") == "message_delta" else None

    class Stream(TextStream):
        """A Messages stream. Blocks of one tool are taken out, and empty text blocks never start."""

        def __init__(self, dialect, tool=None):
            super().__init__(dialect, tool)
            self._blocks: dict[int, dict] = {}
            self._mine: set[int] = set()
            self._out: dict[int, int] = {}
            self._next = 0
            self._texts: list[str] = []
            self._rounds = 0

        @property
        def text(self) -> str:
            return "\n\n".join(self._texts)

        def _index(self, index: int) -> int:
            if index not in self._out:
                self._out[index] = self._next
                self._next += 1
            return self._out[index]

        def _text(self, index: int, shown: str) -> list[bytes]:
            """Events that show `shown` as text of block `index`, opening the block if this is its first."""
            if not shown:
                return []
            block, out = self._blocks[index], []
            if "at" not in block:
                block["at"] = len(self._texts)
                self._texts.append("")
                start = {
                    "type": "content_block_start",
                    "index": self._index(index),
                    "content_block": {"type": "text", "text": ""},
                }
                out.append(sse_bytes("content_block_start", start))
            self._texts[block["at"]] += shown
            block["shown"] = block.get("shown", "") + shown
            event = {
                "type": "content_block_delta",
                "index": self._index(index),
                "delta": {"type": "text_delta", "text": shown},
            }
            out.append(sse_bytes("content_block_delta", event))
            return out

        def feed(self, raw, name, data):
            if not isinstance(data, dict):
                return [raw]
            self._meter(data)
            kind = data.get("type")
            if self.again:
                return []
            if kind == "message_start":
                self.model = (data.get("message") or {}).get("model") or self.model
                return [] if self._rounds else [raw]
            index = data.get("index")
            if kind == "content_block_start":
                block = dict(data.get("content_block") or {})
                self.reasons = self.reasons or "thinking" in str(block.get("type"))
                self._blocks[index] = {
                    "block": block,
                    "json": "",
                    "type": block.get("type"),
                }
                if (
                    self.tool is not None
                    and block.get("type") == "tool_use"
                    and block.get("name") == self.tool
                ):
                    self._mine.add(index)
                    return []
                if block.get("type") == "text":
                    # Opened once it has something to show.
                    return self._text(index, block.get("text") or "")
                at = self._index(index)
                return (
                    [raw] if at == index else [sse_bytes(name, {**data, "index": at})]
                )
            if kind == "content_block_delta":
                block, delta = self._blocks.get(index), data.get("delta") or {}
                if block is None:
                    return [raw]
                if delta.get("type") == "input_json_delta":
                    block["json"] += delta.get("partial_json") or ""
                elif delta.get("type") == "thinking_delta":
                    block["block"]["thinking"] = block["block"].get("thinking", "") + (
                        delta.get("thinking") or ""
                    )
                elif delta.get("type") == "signature_delta":
                    block["block"]["signature"] = delta.get("signature")
                if index in self._mine:
                    return []
                if delta.get("type") == "text_delta":
                    return self._text(index, delta.get("text") or "")
                at = self._index(index)
                return (
                    [raw] if at == index else [sse_bytes(name, {**data, "index": at})]
                )
            if kind == "content_block_stop":
                block = self._blocks.get(index)
                if block is None:
                    return [raw]
                if index in self._mine:
                    return []
                if block["type"] == "text":
                    if "at" not in block:
                        # Nothing of it was shown, so it never opened.
                        return []
                    return [sse_bytes(name, {**data, "index": self._index(index)})]
                at = self._index(index)
                return (
                    [raw] if at == index else [sse_bytes(name, {**data, "index": at})]
                )
            if kind == "message_delta":
                self.finished = True
                tools = [
                    (i, b)
                    for i, b in sorted(self._blocks.items())
                    if b["type"] == "tool_use"
                ]
                self.calls = [
                    {
                        "id": b["block"].get("id"),
                        "name": b["block"].get("name"),
                        "arguments": _arguments(b["json"]),
                    }
                    for i, b in tools
                    if i not in self._mine
                ]
                self.ours = [
                    {"id": b["block"].get("id"), "arguments": _arguments(b["json"])}
                    for i, b in tools
                    if i in self._mine
                ]
                if self.ours and not self.calls:
                    self.again = True
                    self._ending = data
                    return []
                return [raw]
            self.over = self.over or kind == "message_stop"
            return [raw]

        def failed(self, status, error):
            said = {"type": "error", "error": {"type": "api_error", **error}}
            return [sse_bytes("error", said)]

        def end(self):
            if not self.again:
                return []
            closing = {
                **self._ending,
                "delta": {
                    **(self._ending.get("delta") or {}),
                    "stop_reason": "end_turn",
                },
            }
            return [
                sse_bytes("message_delta", closing),
                sse_bytes("message_stop", {"type": "message_stop"}),
            ]

        def next_round(self):
            super().next_round()
            self._blocks, self._mine, self._out = {}, set(), {}
            self._rounds += 1

        @property
        def said(self) -> dict:
            """What the model said in this round, as the content of an assistant message."""
            content = []
            for _, entry in sorted(self._blocks.items()):
                block = dict(entry["block"])
                if entry["type"] == "text":
                    if not entry.get("shown"):
                        continue
                    block["text"] = entry["shown"]
                elif str(entry["type"]).endswith("tool_use") and entry["json"]:
                    # The provider's own tools too, such as its web search.
                    block["input"] = _arguments(entry["json"])
                content.append(block)
            return {"content": content}
