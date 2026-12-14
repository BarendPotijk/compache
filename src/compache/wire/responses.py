"""OpenAI Responses, `POST …/responses`."""

from __future__ import annotations

from .marks import _read
from .shapes import (
    LeftAlone,
    Reply,
    Scan,
    Slot,
    _arguments,
    _beside_text,
    _cost,
    _enclosed,
    _leading,
    _text_parts,
    instructs,
    put,
)
from .sse import TextStream, sse_bytes


# What is set for a request beside its model that its provider's cache goes by, as OpenAI names them.
# How much it may answer, whether it streams and how it samples are no part of what is cached.
_RESPONSES_SETTINGS = (
    "prompt_cache_key",
    "service_tier",
    "parallel_tool_calls",
    "text",
)


# Calls that the application itself has to make. Others, such as a web search, the provider makes.
_CLIENT_CALLS = {
    "function_call",
    "custom_tool_call",
    "local_shell_call",
    "shell_call",
    "apply_patch_call",
    "computer_call",
}


class OpenAIResponses:
    """`POST /responses`, with the conversation sent in full on every request."""

    name = "openai-responses"
    text_block = "input_text"
    suffixes = ("/responses",)

    @staticmethod
    def _items(body: dict) -> list:
        items = body.get("input")
        return (
            [{"role": "user", "content": items}]
            if isinstance(items, str)
            else list(items or ())
        )

    @staticmethod
    def scan(body: dict) -> Scan:
        if body.get("previous_response_id") or body.get("conversation"):
            # The provider holds the history. There is nothing here to decide on.
            raise LeftAlone("the conversation is kept by the provider")
        scan = Scan(model=body.get("model"), stream=body.get("stream") is True)
        scan.tools = list(body.get("tools") or ())
        system = (
            [body["instructions"]] if isinstance(body.get("instructions"), str) else []
        )
        items = body.get("input")
        if isinstance(items, str):
            scan.slots.append(Slot("input", ("input",), items, 0))
            scan.system = "\n\n".join(system)
            return scan
        last = None
        for i, item in enumerate(items or ()):
            kind = item.get("type", "message")
            if kind == "message":
                role, base = item.get("role"), ("input", i, "content")
                found = _text_parts(
                    item.get("content"), base, ("input_text", "output_text", "text")
                )
                if role in ("system", "developer"):
                    system += [text for _, text in found]
                    continue
                mine = "input" if role == "user" else "output"
                scan.slots += [Slot(mine, path, text, i) for path, text in found]
                if mine == "output" and not any(text for _, text in found):
                    # Tool calls are items of their own here, so an empty message is an empty answer.
                    scan.slots.append(Slot("output", base, "", i, closes=True))
                last = role
            elif kind.endswith("_call_output"):
                # A function's, a custom tool's, a shell's: what it returned is under `output`.
                base = ("input", i, "output")
                scan.results.append(item.get("call_id"))
                found = _text_parts(
                    item.get("output"), base, ("input_text", "output_text", "text")
                )
                if kind == "shell_call_output" and isinstance(item.get("output"), list):
                    found = [
                        ((*base, j, "stdout"), part["stdout"])
                        for j, part in enumerate(item["output"])
                        if isinstance(part, dict)
                        and isinstance(part.get("stdout"), str)
                    ]
                more = {}
                if kind != "shell_call_output":
                    types = ("input_text", "output_text", "text")
                    more = _beside_text(item.get("output"), base, types)
                scan.slots += [
                    Slot("retrieval", path, text, i, i, answers=True, **more)
                    for path, text in found or [(base, "")]
                ]
                last = "tool"
            elif kind in _CLIENT_CALLS or (kind.endswith("_call") and last != "tool"):
                last = "call"
            elif kind == "reasoning":
                held = item.get("encrypted_content") or ""
                scan.thoughts[i] = _enclosed(held, 1850, 10)
            elif kind == "additional_tools":
                # Codex gives its tools this way, ahead of everything that is said.
                scan.tools += item.get("tools") or ()
            elif kind == "item_reference":
                # Part of the history is at the provider, and only its name is here.
                raise LeftAlone("the conversation is kept by the provider")
        scan.system = "\n\n".join(system)
        scan.awaiting = last in ("user", "tool")
        return scan

    @classmethod
    def waits_for_tools(cls, body: dict) -> bool:
        items = cls._items(body)
        return bool(items) and items[-1].get("type") in _CLIENT_CALLS

    @staticmethod
    def tool_names(body: dict) -> set:
        return {t.get("name") for t in body.get("tools") or ()}

    @classmethod
    def cached(cls, body: dict, model: str | None = None) -> tuple:
        """What the cache goes by: what is set, the tools, the instructions and the conversation item by item."""
        reasoning = body.get("reasoning")
        settings = [
            body.get("model") or model,
            *(body.get(key) for key in _RESPONSES_SETTINGS),
            reasoning.get("effort") if isinstance(reasoning, dict) else reasoning,
        ]
        instructions = body.get("instructions")
        said = [(instructions, instructions, True)] if instructions else []
        said += [(item, _read(item), instructs(item)) for item in cls._items(body)]
        return settings, body.get("tools") or (), said, _leading(said), False

    @classmethod
    def with_note(cls, body: dict, text: str) -> dict:
        return {**body, "input": [*cls._items(body), {"role": "user", "content": text}]}

    # OpenAI caches a request's start without being told: this, `with_header_lifetime` and
    # `with_boundaries` leave a request as it is.
    @staticmethod
    def with_cache_mark(
        body: dict,
        beside: bool = False,
        told: dict | None = None,
        anew: bool = False,
    ) -> dict:
        return body

    @staticmethod
    def with_header_lifetime(body: dict, lifetime: float) -> dict:
        return body

    @classmethod
    def said_so_far(cls, body: dict) -> list:
        return cls._items(body)

    @classmethod
    def without_thoughts(cls, body: dict, places) -> tuple[dict, list]:
        gone, kept, alone = sorted(places), [], False
        for i, item in enumerate(cls._items(body)):
            kind = item.get("type", "message")
            if kind == "reasoning":
                alone = i in gone
                if alone:
                    continue
            elif kind.endswith("_call") or item.get("role") == "assistant":
                # What was said after reasoning is only taken with it, under the name it was given then.
                if alone and "id" in item:
                    item = {k: v for k, v in item.items() if k != "id"}
            else:
                alone = False
            kept.append(item)
        return {**body, "input": kept}, gone

    @classmethod
    def with_inserted(cls, body: dict, at: int, extra: list) -> dict:
        said = cls._items(body)
        return {**body, "input": [*said[:at], *extra, *said[at:]]}

    @classmethod
    def without_calls(cls, body: dict, call_ids) -> dict:
        """The request without these tool calls and what they returned, whole items only.

        Reasoning that led to nothing that is left goes with them: the API takes reasoning
        only with what it led to. Nothing else is changed, so the reasoning after them stays.
        """
        gone = set(call_ids)

        def taken(item) -> bool:
            kind = str(item.get("type", "")) if isinstance(item, dict) else ""
            return item.get("call_id") in gone and kind.endswith(
                ("_call", "_call_output")
            )

        items = [item for item in cls._items(body) if not taken(item)]
        kept = []
        for k, item in enumerate(items):
            if isinstance(item, dict) and item.get("type") == "reasoning":
                after = items[k + 1] if k + 1 < len(items) else None
                kind = (
                    str(after.get("type", "message")) if isinstance(after, dict) else ""
                )
                leads = kind.endswith("_call") or (
                    kind == "message" and after.get("role") == "assistant"
                )
                if not leads:
                    continue
            kept.append(item)
        return {**body, "input": kept}

    @classmethod
    def with_cleared(cls, body: dict, text: str) -> dict:
        """The request with `text`, which says what was left out of it, as a developer message at its end."""
        said = {"type": "input_text", "text": text}
        last = {"type": "message", "role": "developer", "content": [said]}
        return {**body, "input": [*cls._items(body), last]}

    @staticmethod
    def with_boundaries(body: dict, places) -> dict:
        return body

    @staticmethod
    def fetched(said: dict, results: dict) -> list:
        # Without the IDs it was made under: nothing has to be looked up or paired with reasoning.
        calls = [
            {k: v for k, v in item.items() if k not in ("id", "status")}
            for item in said.get("output") or ()
            if item.get("type") == "function_call" and item.get("call_id") in results
        ]
        return [
            *calls,
            *(
                {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": results[call["call_id"]],
                }
                for call in calls
            ),
        ]

    @staticmethod
    def again(body: dict, limit: int) -> dict | None:
        out = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
        # The API takes no limit under sixteen tokens.
        out["max_output_tokens"] = max(16, limit)
        return out

    @staticmethod
    def with_tool(body: dict, tool: dict, instructions: str = "") -> dict:
        named = {"type": "function", **tool["function"]}
        out = {**body, "tools": [*(body.get("tools") or ()), named]}
        if instructions:
            said = body.get("instructions")
            out["instructions"] = f"{said}\n\n{instructions}" if said else instructions
        return out

    @staticmethod
    def schema(body: dict) -> dict | None:
        fmt = (body.get("text") or {}).get("format")
        if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
            return fmt.get("schema") if isinstance(fmt.get("schema"), dict) else None
        return None

    @staticmethod
    def with_schema(body: dict, schema: dict) -> dict:
        return put(body, ("text", "format", "schema"), schema)

    @staticmethod
    def without_schema(body: dict) -> dict:
        text = body.get("text")
        if not isinstance(text, dict) or "format" not in text:
            return body
        rest = {k: v for k, v in text.items() if k != "format"}
        out = {k: v for k, v in body.items() if k != "text"}
        return {**out, "text": rest} if rest else out

    @classmethod
    def after_tools(cls, body: dict, said: dict, results: dict) -> dict:
        answers = [
            {"type": "function_call_output", "call_id": call_id, "output": text}
            for call_id, text in results.items()
        ]
        output = list(said.get("output") or ())
        if body.get("store") is False:
            # Nothing of it is kept at the provider, so reasoning only goes back where it is enclosed.
            output = [
                item
                for item in output
                if item.get("type") != "reasoning" or item.get("encrypted_content")
            ]
        return {**body, "input": [*cls._items(body), *output, *answers]}

    @classmethod
    def follow_up(cls, body: dict, answer: str, text: str, limit: int) -> dict:
        out = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
        out["input"] = [
            *cls._items(body),
            {"role": "assistant", "content": answer},
            {"role": "user", "content": text},
        ]
        # The API takes no limit under sixteen tokens.
        out["max_output_tokens"] = max(16, limit)
        return out

    @classmethod
    def reply(cls, body: dict) -> Reply:
        reply = Reply(
            usage=body.get("usage"),
            model=body.get("model"),
            cost=_cost(body.get("usage")),
            cut=(body.get("incomplete_details") or {}).get("reason")
            == "max_output_tokens",
        )
        texts = []
        for i, item in enumerate(body.get("output") or ()):
            if item.get("type") == "message":
                for j, part in enumerate(item.get("content") or ()):
                    if part.get("type") == "output_text":
                        texts.append(part.get("text") or "")
                        reply.paths.append(("output", i, "content", j, "text"))
            elif item.get("type") in _CLIENT_CALLS:
                reply.calls.append(cls._call(item))
            elif item.get("type") == "reasoning":
                reply.reasons = True
        reply.text = "\n\n".join(texts)
        return reply

    @staticmethod
    def _call(item: dict) -> dict:
        if item.get("type") == "function_call":
            arguments = _arguments(item.get("arguments"))
        else:
            # What it is to do stands under a name of its own for every kind.
            known = ("type", "id", "call_id", "status", "name")
            arguments = {k: v for k, v in item.items() if k not in known}
        return {
            "id": item.get("call_id"),
            "name": item.get("name") or item.get("type"),
            "arguments": arguments,
        }

    @staticmethod
    def without_tool(body: dict, name: str) -> dict:
        kept: list = []
        thoughts: list = []
        led = False
        for item in body.get("output") or ():
            if item.get("type") == "reasoning":
                # Reasoning that led to our call and to nothing else goes with it.
                kept += [] if led else thoughts
                thoughts, led = [item], False
            elif item.get("type") == "function_call" and item.get("name") == name:
                led = True
            else:
                kept += [*thoughts, item]
                thoughts, led = [], False
        return {**body, "output": kept + ([] if led else thoughts)}

    @staticmethod
    def prune(body: dict) -> dict:
        return body

    @staticmethod
    def stream_usage(data: dict) -> dict | None:
        if data.get("type") in ("response.completed", "response.incomplete"):
            return (data.get("response") or {}).get("usage")
        return None

    class Stream(TextStream):
        """A Responses stream. Items of one tool are taken out, and the reply goes on without them.

        A reply's closing event repeats every item it held, so once one is taken
        out, that event is rebuilt from the items passed on. Reasoning is held
        back until it shows what it led to: an application may not be given
        reasoning without what followed it.
        """

        _ENDS = ("response.completed", "response.incomplete", "response.failed")

        def __init__(self, dialect, tool=None):
            super().__init__(dialect, tool)
            self._items: dict[int, dict] = {}
            self._mine: set[int] = set()
            self._out: dict[int, int] = {}
            self._held: list[tuple] = []
            # Whether what is held back led to a call of our tool.
            self._led = False
            self._passed: list[dict] = []
            self._next = self._number = self._rounds = 0
            self._edited = False
            self._ending: dict = {}
            self._begun: dict = {}
            # The piece of text that came last.
            self._piece: tuple | None = None

        def _pass(self, raw, name, data) -> bytes:
            """An event for the application: as it came, or numbered anew once something was left out."""
            number = self._number
            self._number += 1
            changed = {}
            if "sequence_number" in data and data["sequence_number"] != number:
                changed["sequence_number"] = number
            index = data.get("output_index")
            if index is not None:
                if index not in self._out:
                    self._out[index] = self._next
                    self._next += 1
                if self._out[index] != index:
                    changed["output_index"] = self._out[index]
            if data.get("type") == "response.output_item.done":
                self._passed.append(data.get("item") or {})
            if data.get("type") in self._ENDS and self._edited:
                whole = {**(data.get("response") or {}), "output": self._passed}
                changed["response"] = whole
            return sse_bytes(name, {**data, **changed}) if changed else raw

        def _release(self) -> list[bytes]:
            held, self._held, self._led = self._held, [], False
            return [self._pass(*event) for event in held]

        def feed(self, raw, name, data):
            if not isinstance(data, dict):
                return [] if self.again else [raw]
            self._meter(data)
            if self.again:
                return []
            kind, index = data.get("type"), data.get("output_index")
            if kind in (
                "response.created",
                "response.in_progress",
                "response.queued",
            ):
                self._begun = data.get("response") or {}
                self.model = self._begun.get("model") or self.model
                return [] if self._rounds else [self._pass(raw, name, data)]
            if kind == "response.output_item.added":
                item = data.get("item") or {}
                if (
                    self.tool is not None
                    and item.get("type") == "function_call"
                    and item.get("name") == self.tool
                ):
                    self._mine.add(index)
                    self._edited = self._led = True
                    return []
                if item.get("type") == "reasoning" and self._led:
                    # What came before it led to our call and to nothing else.
                    self._held, self._led = [], False
                return [*self._release(), self._pass(raw, name, data)]
            if kind == "response.output_item.done":
                item = data.get("item") or {}
                self._items[index] = item
                if index in self._mine:
                    return []
                if item.get("type") == "reasoning":
                    self.reasons = True
                    if self.tool is not None:
                        self._held.append((raw, name, data))
                        return []
                if item.get("type") in _CLIENT_CALLS:
                    self.calls.append(self.dialect._call(item))
            elif index in self._mine:
                return []
            if kind == "response.output_text.delta" and data.get("delta"):
                piece = (self._rounds, index, data.get("content_index"))
                if self._shown and piece != self._piece:
                    self._shown += "\n\n"
                self._piece = piece
                self._shown += data["delta"]
            if kind in self._ENDS:
                self.finished = kind != "response.failed"
                self.over = True
                self.ours = [
                    self.dialect._call(self._items[i])
                    for i in sorted(self._mine)
                    if i in self._items
                ]
                if self.ours and not self.calls and self.finished:
                    self.again, self._ending = True, data
                    # What led to our call is no part of what the application saw.
                    self._held = []
                    return []
                if self._led:
                    self._held = []
                return [*self._release(), self._pass(raw, name, data)]
            return [self._pass(raw, name, data)]

        def end(self):
            if not self.again:
                return []
            closing = {**self._ending, "type": "response.completed"}
            return [self._pass(b"", "response.completed", closing)]

        def failed(self, status, error):
            code = error.get("code") or error.get("type") or str(status)
            said = {"code": str(code), "message": str(error.get("message") or status)}
            whole = {**self._begun, "status": "failed", "error": said}
            whole["output"] = self._passed
            event = {"type": "response.failed", "response": whole}
            event["sequence_number"] = self._number
            return [sse_bytes("response.failed", event)]

        def next_round(self):
            super().next_round()
            self._items, self._mine, self._out = {}, set(), {}
            self._led = False
            self._rounds += 1

        @property
        def said(self) -> dict:
            return {"output": [item for _, item in sorted(self._items.items())]}
