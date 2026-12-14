"""Google Gemini, `POST …/models/<model>:generateContent`."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from .shapes import Reply, Scan, Slot, _arguments, put
from .sse import TextStream, sse_bytes


# What Gemini takes in place of a signature for a call that it did not make where it stands.
_UNSIGNED = "skip_thought_signature_validator"


class Gemini:
    """`POST …/models/<model>:generateContent` and its streaming twin."""

    name = "gemini"
    suffixes = (":generateContent", ":streamGenerateContent")

    @staticmethod
    def scan(body: dict) -> Scan:
        scan = Scan()
        instruction = (
            body.get("systemInstruction") or body.get("system_instruction") or {}
        )
        scan.system = "\n\n".join(
            p["text"]
            for p in instruction.get("parts") or ()
            if isinstance(p.get("text"), str)
        )
        scan.tools = list(body.get("tools") or ())
        contents = body["contents"]
        for i, content in enumerate(contents):
            mine = "output" if content.get("role") == "model" else "input"
            parts = content.get("parts") or ()
            if mine == "output" and not any(
                p.get("functionCall") or (p.get("text") and not p.get("thought"))
                for p in parts
            ):
                scan.slots.append(
                    Slot("output", ("contents", i, "parts"), "", i, closes=True)
                )
            for j, part in enumerate(parts):
                base = ("contents", i, "parts", j)
                if isinstance(part.get("text"), str) and not part.get("thought"):
                    scan.slots.append(Slot(mine, (*base, "text"), part["text"], i))
                elif isinstance(part.get("functionResponse"), dict):
                    answer = part["functionResponse"].get("response")
                    text = (
                        answer
                        if isinstance(answer, str)
                        else json.dumps(answer, ensure_ascii=False)
                    )
                    scan.results.append(part["functionResponse"].get("id"))
                    scan.slots.append(
                        Slot(
                            "retrieval",
                            (*base, "functionResponse", "response"),
                            text,
                            i,
                            answers=True,
                            stays=bool(part["functionResponse"].get("parts")),
                        )
                    )
        scan.awaiting = bool(contents) and contents[-1].get("role") != "model"
        return scan

    @staticmethod
    def waits_for_tools(body: dict) -> bool:
        contents = body.get("contents") or ()
        parts = (contents[-1].get("parts") or ()) if contents else ()
        return any("functionCall" in p or "function_call" in p for p in parts)

    @staticmethod
    def tool_names(body: dict) -> set:
        return {
            d.get("name")
            for t in body.get("tools") or ()
            for d in t.get("functionDeclarations")
            or t.get("function_declarations")
            or ()
        }

    @staticmethod
    def cached(body: dict, model: str | None = None) -> tuple:
        """What the cache goes by: what is set, the tools, the instructions and the conversation part by part."""
        settings = [
            model,
            body.get("cachedContent") or body.get("cached_content"),
            body.get("toolConfig") or body.get("tool_config"),
        ]
        instruction = body.get("systemInstruction") or body.get("system_instruction")
        said: list = [(instruction, instruction, True)] if instruction else []
        for content in body.get("contents") or ():
            parts = content.get("parts") if isinstance(content, dict) else None
            if isinstance(parts, list):
                said += [(part, [content.get("role"), part], False) for part in parts]
            else:
                said.append((content, content, False))
        return settings, body.get("tools") or (), said, int(bool(instruction)), False

    @staticmethod
    def text_value(path: tuple, text: str) -> Any:
        """What to write at `path` for replacement text: a tool's response stays an object."""
        return {"output": text} if path[-1] == "response" else text

    @staticmethod
    def with_note(body: dict, text: str) -> dict:
        at = len(body["contents"]) - 1
        parts = [*(body["contents"][at].get("parts") or ()), {"text": text}]
        return put(body, ("contents", at, "parts"), parts)

    # Gemini caches a request's start without being told and takes no cache marks: this,
    # `with_header_lifetime` and `with_boundaries` leave a request as it is.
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

    @staticmethod
    def without_thoughts(body: dict, places) -> tuple[dict, list]:
        # What a part carries of it has to stay with the part.
        return body, []

    @staticmethod
    def said_so_far(body: dict) -> list:
        return body["contents"]

    @staticmethod
    def with_inserted(body: dict, at: int, extra: list) -> dict:
        said = body["contents"]
        return {**body, "contents": [*said[:at], *extra, *said[at:]]}

    @staticmethod
    def with_boundaries(body: dict, places) -> dict:
        return body

    @classmethod
    def fetched(cls, said: dict, results: dict) -> list:
        parts = cls._parts(said)
        made = [(p, key) for p, key in cls._keyed(parts) if key in results]
        calls = [part for part, _ in made]
        if any(p.get("thoughtSignature") for p in parts) and calls:
            # The first call of a step has to carry one, and that may have been another's.
            calls[0] = {"thoughtSignature": _UNSIGNED, **calls[0]}
        return [
            {"role": "model", "parts": calls},
            {"role": "user", "parts": cls._answers(made, results)},
        ]

    @staticmethod
    def _keyed(parts) -> list[tuple]:
        """The parts that call a tool, each with what its call goes by: its ID, or its name and number."""
        found: list = []
        count: Counter = Counter()
        for part in parts:
            call = part.get("functionCall")
            if not isinstance(call, dict):
                continue
            name = call.get("name")
            count[name] += 1
            number = f"{name}:{count[name]}" if count[name] > 1 else name
            found.append((part, call.get("id") or number))
        return found

    @staticmethod
    def _answers(made, results: dict) -> list:
        answers = []
        for part, key in made:
            call = part["functionCall"]
            answer = {"name": call.get("name"), "response": {"output": results[key]}}
            if call.get("id"):
                answer["id"] = call["id"]
            answers.append({"functionResponse": answer})
        return answers

    @staticmethod
    def _signed(kept: list, gone: list) -> list:
        """Parts with the signature of what was taken out on the first call that stays, which must have one."""
        signs = [p["thoughtSignature"] for p in gone if p.get("thoughtSignature")]
        first = next((i for i, p in enumerate(kept) if p.get("functionCall")), None)
        if not signs or first is None or kept[first].get("thoughtSignature"):
            return kept
        signed = {**kept[first], "thoughtSignature": signs[0]}
        return [*kept[:first], signed, *kept[first + 1 :]]

    @classmethod
    def again(cls, body: dict, limit: int) -> dict | None:
        name, config = cls._config(body)
        return {**body, name: {**config, "maxOutputTokens": limit}}

    @staticmethod
    def with_tool(body: dict, tool: dict, instructions: str = "") -> dict:
        function = tool["function"]

        def plain(schema):
            # Gemini's schema dialect has no additionalProperties, length limits or minimum.
            if isinstance(schema, dict):
                dropped = ("additionalProperties", "minLength", "maxLength", "minimum")
                return {k: plain(v) for k, v in schema.items() if k not in dropped}
            return schema

        declared = {
            "name": function["name"],
            "description": function["description"],
            "parameters": plain(function["parameters"]),
        }
        tools = [*(body.get("tools") or ()), {"functionDeclarations": [declared]}]
        if not instructions:
            return {**body, "tools": tools}
        key = (
            "system_instruction"
            if "system_instruction" in body
            else "systemInstruction"
        )
        parts = [*((body.get(key) or {}).get("parts") or ()), {"text": instructions}]
        return {**body, "tools": tools, key: {**(body.get(key) or {}), "parts": parts}}

    @staticmethod
    def _config(body: dict) -> tuple[str, dict]:
        key = "generation_config" if "generation_config" in body else "generationConfig"
        return key, dict(body.get(key) or {})

    @classmethod
    def schema(cls, body: dict) -> dict | None:
        config = cls._config(body)[1]
        for key in (
            "responseJsonSchema",
            "response_json_schema",
            "responseSchema",
            "response_schema",
        ):
            if isinstance(config.get(key), dict):
                return config[key]
        return None

    @classmethod
    def with_schema(cls, body: dict, schema: dict) -> dict:
        name, config = cls._config(body)
        for key in (
            "responseJsonSchema",
            "response_json_schema",
            "responseSchema",
            "response_schema",
        ):
            if isinstance(config.get(key), dict):
                return {**body, name: {**config, key: schema}}
        return body

    @classmethod
    def without_schema(cls, body: dict) -> dict:
        name, config = cls._config(body)
        shaped = (
            "responseJsonSchema",
            "response_json_schema",
            "responseSchema",
            "response_schema",
            "responseMimeType",
            "response_mime_type",
        )
        if not any(key in config for key in shaped):
            return body
        return {**body, name: {k: v for k, v in config.items() if k not in shaped}}

    @classmethod
    def after_tools(cls, body: dict, said: dict, results: dict) -> dict:
        made = [(p, key) for p, key in cls._keyed(cls._parts(said)) if key in results]
        answers = cls._answers(made, results)
        turn = said["candidates"][0]["content"]
        return {
            **body,
            "contents": [*body["contents"], turn, {"role": "user", "parts": answers}],
        }

    @classmethod
    def follow_up(cls, body: dict, answer: str, text: str, limit: int) -> dict:
        name, config = cls._config(body)
        return {
            **body,
            "contents": [
                *body["contents"],
                {"role": "model", "parts": [{"text": answer}]},
                {"role": "user", "parts": [{"text": text}]},
            ],
            name: {**config, "maxOutputTokens": limit},
        }

    @staticmethod
    def _parts(body: dict) -> list:
        candidates = body.get("candidates") or ()
        return (
            list((candidates[0].get("content") or {}).get("parts") or ())
            if candidates
            else []
        )

    @classmethod
    def reply(cls, body: dict) -> Reply:
        candidates = body.get("candidates") or ({},)
        reply = Reply(
            usage=body.get("usageMetadata"),
            model=body.get("modelVersion"),
            cut=candidates[0].get("finishReason") == "MAX_TOKENS",
        )
        texts, parts = [], cls._parts(body)
        for j, part in enumerate(parts):
            if isinstance(part.get("text"), str) and not part.get("thought"):
                texts.append(part["text"])
                reply.paths.append(("candidates", 0, "content", "parts", j, "text"))
        for part, key in cls._keyed(parts):
            reply.calls.append(cls._call(part["functionCall"], key))
        reply.text = "\n\n".join(texts)
        return reply

    @staticmethod
    def _call(call: dict, key) -> dict:
        arguments = _arguments(call.get("args"))
        return {"id": key, "name": call.get("name"), "arguments": arguments}

    @classmethod
    def without_tool(cls, body: dict, name: str) -> dict:
        kept, gone = [], []
        for part in cls._parts(body):
            ours = (part.get("functionCall") or {}).get("name") == name
            (gone if ours else kept).append(part)
        path = ("candidates", 0, "content", "parts")
        return put(body, path, cls._signed(kept, gone))

    @staticmethod
    def prune(body: dict) -> dict:
        return body

    @staticmethod
    def stream_usage(data: dict) -> dict | None:
        return data.get("usageMetadata")

    class Stream(TextStream):
        """A Gemini stream, with calls of one tool taken out and answered unseen."""

        def __init__(self, dialect, tool=None):
            super().__init__(dialect, tool)
            self._round: list[dict] = []
            self._last: dict = {}
            # Parts that were taken out, until a call that stays carries their signature.
            self._gone: list[dict] = []

        def feed(self, raw, name, data):
            if not isinstance(data, dict):
                return [] if self.again else [raw]
            self._meter(data)
            self.model = data.get("modelVersion") or self.model
            if self.again:
                return []
            parts = self.dialect._parts(data)
            kept, mine = [], []
            for part in parts:
                call = (part.get("functionCall") or {}).get("name")
                ours = self.tool is not None and call == self.tool
                (mine if ours else kept).append(part)
                if isinstance(part.get("text"), str) and not part.get("thought"):
                    self._shown += part["text"]
            before = len(self.dialect._keyed(self._round))
            self._round += parts
            for part, key in self.dialect._keyed(self._round)[before:]:
                made = self.dialect._call(part["functionCall"], key)
                ours = self.tool is not None and made["name"] == self.tool
                (self.ours if ours else self.calls).append(made)
            candidates = data.get("candidates") or ()
            ends = bool(candidates and candidates[0].get("finishReason"))
            if ends:
                self.finished = True
                if self.ours and not self.calls:
                    self.again, self._last = True, data
                    return []
            self._gone += mine
            signed = self.dialect._signed(kept, self._gone)
            if any(part.get("functionCall") for part in kept):
                # Only the first call of a reply has to have one.
                self._gone = []
            if not mine and signed is kept:
                return [raw]
            if not kept and not ends:
                return []
            path = ("candidates", 0, "content", "parts")
            return [sse_bytes(name, put(data, path, signed))]

        def failed(self, status, error):
            said = {"code": status, "message": str(error.get("message") or status)}
            return [sse_bytes(None, {"error": {**said, **error}})]

        def end(self):
            if not self.again:
                return []
            path = ("candidates", 0, "content", "parts")
            return [sse_bytes(None, put(self._last, path, [{"text": ""}]))]

        def next_round(self):
            super().next_round()
            self._round, self._gone = [], []

        @property
        def said(self) -> dict:
            content = {"role": "model", "parts": self._round}
            return {"candidates": [{"content": content}]}
