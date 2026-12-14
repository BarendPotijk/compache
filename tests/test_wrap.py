"""compache inside the provider SDKs, run against a local stand-in for the provider.

These tests need the SDKs themselves and are skipped where they are not installed:
`pip install openai anthropic boto3 google-genai aiohttp langchain langchain-openai langgraph`.
"""

import asyncio
from contextvars import ContextVar
import gc
import importlib.util
import json
import tempfile
import time
import unittest
from unittest import mock

import compache
from compache.live import Live
from compache.record import load
from compache.wrap import async_http_client, thread, wrap
from fakes import NOTE_ASKED, FakeModel, noticed, serve
from test_live import (
    ChatApp,
    CLAUDE_SEARCH,
    SEARCH,
    SYSTEM,
    Clock,
    claude_looping,
    fitted,
    looping,
    passage,
)


def has(*modules) -> bool:
    try:
        return all(importlib.util.find_spec(m) is not None for m in modules)
    except ModuleNotFoundError:
        return False


class SdkCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = fitted()
        cls.started = 0

    def start(self, script, **options):
        """A stand-in provider, a `Live` on a clock of its own, and where its record goes."""
        type(self).started += 1
        self.model = FakeModel(script)
        self.url, stop = serve(self.model)
        self.addCleanup(stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.record = tmp.name
        self.clock = Clock(1_850_000_000.0 + self.started * 1e7)
        options.setdefault("sample", 1.0)
        self.live = Live(
            options.pop("policy", self.policy),
            record=tmp.name,
            clock=self.clock,
            **options,
        )
        return self.live

    def check(self, said, turns=4):
        """The policy was applied upstream, notes were taken, and nothing of either reached the application."""
        # A streamed reply is asked for its note once it is in.
        self.live.drain()
        sent = [json.dumps(b) for b in self.model.bodies]
        self.assertGreaterEqual(sum(map(noticed, sent)), turns - 1)
        self.assertTrue(any(NOTE_ASKED in s for s in sent))
        self.assertNotIn("refs", json.dumps(said, default=str))
        self.assertFalse(noticed(said))
        threads, labels = load(self.record)
        self.assertEqual([len(t["runs"]) for t in threads], [turns])
        self.assertEqual([row["run"] for row in labels], list(range(1, turns + 1)))
        self.assertEqual(self.live.stats["noted"], turns - 1)
        headers = {k.lower(): v for k, v in self.model.headers[-1].items()}
        self.assertNotIn("x-compache-thread", headers)
        return headers


@unittest.skipUnless(has("httpx"), "needs an HTTP transport")
class RequestContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_reopens_keep_the_originating_request_context(self):
        import httpx
        from fakes import NOTICE

        def script(request):
            if request["last"].startswith('{"status": "ok"'):
                return {"text": "Recovered."}
            match = NOTICE.search(json.dumps(request["body"]))
            if match:
                return {"tool": ("reopen", {"reference": match.group()})}
            return looping(request)

        request_id = ContextVar("gateway_request_id", default=None)
        policy = fitted()

        async def conversation(name, stream):
            clock = Clock()
            model = FakeModel(script, clock=clock)
            live = Live(policy, clock=clock)
            app = ChatApp(live, model, thread=name, name=policy.spec.model_id)
            for n in (1, 2):
                app.turn(f"Question {n}?", passage(n))
                clock.at += 3600

            seen = []

            class Events(httpx.AsyncByteStream):
                def __init__(self, pieces):
                    self.pieces = pieces

                async def __aiter__(self):
                    for piece in self.pieces:
                        yield piece

            async def upstream(request):
                seen.append(request_id.get())
                status, reply = model.handle(
                    request.url.path, json.loads(request.content)
                )
                if isinstance(reply, list):
                    return httpx.Response(
                        status,
                        headers={"content-type": "text/event-stream"},
                        stream=Events(reply),
                    )
                return httpx.Response(status, json=reply)

            body = {
                "model": app.name,
                "messages": [*app.messages, {"role": "user", "content": "Question 3?"}],
                "tools": app.tools,
                "stream": stream,
            }
            async with async_http_client(
                live, inner=httpx.MockTransport(upstream), pings=False
            ) as client:
                request = client.build_request(
                    "POST", "https://provider.test/v1/chat/completions", json=body
                )
                token = request_id.set(name)
                try:
                    with thread(name):
                        response = await client.send(request, stream=stream)
                finally:
                    request_id.reset(token)
                async with asyncio.TaskGroup() as group:
                    # The foreground turn owns the reopen even when another task consumes its stream.
                    group.create_task(response.aread())
                await response.aclose()
            self.assertEqual(seen, [name, name])
            self.assertEqual(live.stats["reopened"], 1)
            self.assertEqual(live.stats["physical_calls"], len(model.bodies))

        await asyncio.gather(
            conversation("json-request", False), conversation("stream-request", True)
        )


@unittest.skipUnless(has("openai"), "needs the OpenAI SDK")
class OpenAITests(SdkCase):
    def turn(self, client, messages, n, stream):
        messages.append({"role": "user", "content": f"Question {n}?"})
        while True:
            if not stream:
                reply = (
                    client.chat.completions.create(
                        model="claude-sonnet-5-5", messages=messages, tools=[SEARCH]
                    )
                    .choices[0]
                    .message
                )
                text, calls = reply.content, reply.tool_calls or []
                # Many applications append the SDK's own object.
                messages.append(
                    reply if calls else {"role": "assistant", "content": text}
                )
                found = [c.id for c in calls]
            else:
                text, calls = "", {}
                for chunk in client.chat.completions.create(
                    model="claude-sonnet-5-5",
                    messages=messages,
                    tools=[SEARCH],
                    stream=True,
                ):
                    for choice in chunk.choices:
                        text += choice.delta.content or ""
                        for call in choice.delta.tool_calls or ():
                            entry = calls.setdefault(
                                call.index, {"id": None, "name": None, "arguments": ""}
                            )
                            entry["id"] = call.id or entry["id"]
                            entry["name"] = call.function.name or entry["name"]
                            entry["arguments"] += call.function.arguments or ""
                message = {"role": "assistant", "content": text or None}
                if calls:
                    message["tool_calls"] = [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {
                                "name": c["name"],
                                "arguments": c["arguments"],
                            },
                        }
                        for c in calls.values()
                    ]
                messages.append(message)
                found = [c["id"] for c in calls.values()]
            if not found:
                return text
            for call_id in found:
                messages.append(
                    {"role": "tool", "tool_call_id": call_id, "content": passage(n)}
                )

    def test_chat_completions_whole_and_streamed(self):
        import openai

        for stream in (False, True):
            with self.subTest(stream=stream):
                live = self.start(looping)
                client = wrap(
                    openai.OpenAI(
                        api_key="key", base_url=self.url + "/v1", max_retries=0
                    ),
                    live=live,
                )
                self.assertIs(client.compache, live)
                messages = [{"role": "system", "content": SYSTEM}]
                answers = []
                with thread(f"openai-{stream}"):
                    for n in range(1, 5):
                        answers.append(self.turn(client, messages, n, stream))
                        self.clock.at += 3600
                self.assertEqual(answers, [f"Answer {n}." for n in range(1, 5)])
                headers = self.check(messages)
                self.assertEqual(headers["authorization"], "Bearer key")

    def test_a_parsed_reply_validates_as_the_application_s_own_model(self):
        import openai
        from pydantic import BaseModel, ConfigDict

        class Answer(BaseModel):
            model_config = ConfigDict(extra="forbid")
            answer: str
            sure: bool

        def structured(request):
            schema = request["body"]["response_format"]["json_schema"]["schema"]
            out = {"answer": f"Answer {request['n']}.", "sure": True}
            if "_refs" in schema["properties"]:
                out["_refs"] = ["Q1"] if "property" in request["last"] else []
            return {"text": json.dumps(out)}

        live = self.start(structured, policy=None, notes="inline")
        client = wrap(
            openai.OpenAI(api_key="key", base_url=self.url + "/v1", max_retries=0),
            live=live,
        )
        messages = [{"role": "system", "content": SYSTEM}]
        with thread("parse"):
            for n in range(1, 4):
                messages.append({"role": "user", "content": f"Question {n}?"})
                reply = (
                    client.chat.completions.parse(
                        model="gpt-6-luna", messages=messages, response_format=Answer
                    )
                    .choices[0]
                    .message
                )
                self.assertEqual(reply.parsed, Answer(answer=f"Answer {n}.", sure=True))
                messages.append({"role": "assistant", "content": reply.content})
        self.assertNotIn("_refs", json.dumps(messages))
        self.assertEqual(live.stats["noted"], 2)
        name = load(self.record)[0][0]["thread_id"]
        self.assertEqual(load(self.record)[1][1]["needs"], [[f"{name}:1:input"]])

    def test_the_responses_api(self):
        import openai

        def script(request):
            items = request["body"]["input"]
            n = sum(
                i.get("role") == "user" and NOTE_ASKED not in json.dumps(i)
                for i in items
            )
            results = [i for i in items[-2:] if i.get("type") == "function_call_output"]
            if results:
                return {"text": f"Answer {n}.", "refs": "{R1.1}" if n > 1 else "none"}
            if (
                NOTE_ASKED in json.dumps(items[-1])
                and items[-2].get("role") == "assistant"
            ):
                # A note asked of a finished answer, in a request of its own.
                return {"text": "", "refs": "{R1.1}" if n > 1 else "none"}
            return {"text": "", "tool": ("search_docs", {"query": f"q{n}"})}

        tool = {
            "type": "function",
            "name": "search_docs",
            "description": "Search.",
            "parameters": {"type": "object"},
        }
        live = self.start(script)
        client = wrap(
            openai.OpenAI(api_key="key", base_url=self.url + "/v1", max_retries=0),
            live=live,
        )
        items = []
        with thread("responses"):
            for n in range(1, 5):
                items.append({"role": "user", "content": f"Question {n}?"})
                while True:
                    response = client.responses.create(
                        model="claude-sonnet-5-5",
                        instructions=SYSTEM,
                        input=items,
                        tools=[tool],
                    )
                    items += [i.model_dump(exclude_none=True) for i in response.output]
                    calls = [i for i in response.output if i.type == "function_call"]
                    if not calls:
                        break
                    items += [
                        {
                            "type": "function_call_output",
                            "call_id": c.call_id,
                            "output": passage(n),
                        }
                        for c in calls
                    ]
                self.assertEqual(response.output_text, f"Answer {n}.")
                self.clock.at += 3600
        self.check(items)

    def test_an_async_stream_that_is_left_does_not_hold_up_the_loop(self):
        """Broken off, given up before it begins, or dropped: the loop that has to close it must not wait for it."""
        import threading

        from openai import AsyncOpenAI

        def slow(request):
            time.sleep(0.2)
            return {"text": "words of an answer " * 200}

        live = self.start(slow, sample=0.0)
        client = wrap(
            AsyncOpenAI(api_key="key", base_url=self.url + "/v1", max_retries=0),
            live=live,
        )

        async def ask(k):
            return await client.chat.completions.create(
                model="gpt-6-luna",
                messages=[{"role": "user", "content": f"Hello {k}"}],
                stream=True,
            )

        async def broken_off(k):
            async for _ in await ask(k):
                break

        async def given_up(k):
            try:
                await asyncio.wait_for(ask(k), 0.05)
            except asyncio.TimeoutError:
                pass

        async def dropped(k):
            await ask(k)

        async def work():
            for leave in (broken_off, given_up, dropped):
                await asyncio.gather(*(leave(k) for k in range(4)))
                gc.collect()
                await asyncio.sleep(0.3)
            gc.collect()
            await asyncio.sleep(0.2)

        worker = threading.Thread(target=lambda: asyncio.run(work()), daemon=True)
        worker.start()
        worker.join(30)
        self.assertFalse(worker.is_alive(), "the event loop stands still")

    def silent(self, seconds):
        """An async client of a provider that sends one piece and then nothing for a while."""
        import httpx

        made: list = []

        def piece(text):
            choice = {"index": 0, "delta": {"content": text}, "finish_reason": None}
            return f"data: {json.dumps({'choices': [choice]})}\n\n".encode()

        class Silent(httpx.AsyncByteStream):
            def __init__(self):
                self.closed = False
                made.append(self)

            async def __aiter__(self):
                yield piece("one")
                for _ in range(int(seconds / 0.02)):
                    if self.closed:
                        raise httpx.ReadError("closed")
                    await asyncio.sleep(0.02)
                yield piece("two")

            async def aclose(self):
                self.closed = True

        class Provider(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                kind = {"content-type": "text/event-stream"}
                return httpx.Response(200, headers=kind, stream=Silent())

        self.start(lambda request: {"text": "unused"}, sample=0.0)
        client = async_http_client(self.live, inner=Provider(), pings=False)
        body = {
            "model": "gpt-6-luna",
            "stream": True,
            "messages": [{"role": "user", "content": "Hi"}],
        }
        asked = client.build_request(
            "POST",
            "http://provider.test/v1/chat/completions",
            json=body,
            headers={"x-compache-thread": "t"},
        )
        return client, asked, made

    def in_flight(self):
        return [c.pending.in_flight for c in self.live.conversations() if c.pending]

    def test_a_read_that_is_cancelled_ends_the_stream(self):
        client, asked, made = self.silent(5)

        async def work():
            begun = time.monotonic()
            with self.assertRaises(asyncio.TimeoutError):
                response = await client.send(asked, stream=True)

                async def read():
                    try:
                        async for _ in response.aiter_bytes():
                            pass
                    finally:
                        await response.aclose()

                await asyncio.wait_for(read(), 0.3)
            for _ in range(100):
                if not any(self.in_flight()):
                    break
                await asyncio.sleep(0.02)
            return time.monotonic() - begun

        self.assertLess(asyncio.run(work()), 3)
        self.assertTrue(made[0].closed)
        self.assertEqual(self.in_flight(), [0])

    def test_a_stream_left_to_a_loop_that_no_longer_runs_is_no_open_turn(self):
        client, asked, _ = self.silent(0)

        async def broken_off():
            # Read one piece through the transport itself, so httpx leaves no generator for the
            # loop to close.
            response = await client._transport.handle_async_request(asked)
            await response.stream.__aiter__().__anext__()

        with mock.patch("compache.wrap._CLOSING_SECONDS", 0.2):
            loop = asyncio.new_event_loop()
            self.addCleanup(loop.close)
            loop.run_until_complete(broken_off())
            gc.collect()
            until = time.monotonic() + 5
            while any(self.in_flight()) and time.monotonic() < until:
                time.sleep(0.02)
            self.assertEqual(self.in_flight(), [0])
            # What was left for it to do is done once it runs again.
            loop.run_until_complete(asyncio.sleep(0.2))
            loop.run_until_complete(loop.shutdown_asyncgens())

    def test_an_async_client_streams_through_it(self):
        import openai

        live = self.start(looping)

        async def run():
            client = wrap(
                openai.AsyncOpenAI(
                    api_key="key", base_url=self.url + "/v1", max_retries=0
                ),
                live=live,
            )
            messages = [{"role": "system", "content": SYSTEM}]
            with thread("async"):
                for n in range(1, 5):
                    messages.append({"role": "user", "content": f"Question {n}?"})
                    while True:
                        text, calls = "", {}
                        stream = await client.chat.completions.create(
                            model="claude-sonnet-5-5",
                            messages=messages,
                            tools=[SEARCH],
                            stream=True,
                        )
                        async for chunk in stream:
                            for choice in chunk.choices:
                                text += choice.delta.content or ""
                                for call in choice.delta.tool_calls or ():
                                    entry = calls.setdefault(
                                        call.index,
                                        {"id": None, "name": None, "arguments": ""},
                                    )
                                    entry["id"] = call.id or entry["id"]
                                    entry["name"] = call.function.name or entry["name"]
                                    entry["arguments"] += call.function.arguments or ""
                        message = {"role": "assistant", "content": text or None}
                        if calls:
                            message["tool_calls"] = [
                                {
                                    "id": c["id"],
                                    "type": "function",
                                    "function": {
                                        "name": c["name"],
                                        "arguments": c["arguments"],
                                    },
                                }
                                for c in calls.values()
                            ]
                        messages.append(message)
                        if not calls:
                            break
                        for c in calls.values():
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": c["id"],
                                    "content": passage(n),
                                }
                            )
                    self.clock.at += 3600
            # The notes of streamed replies are asked through the same client: wait for them.
            await asyncio.get_running_loop().run_in_executor(None, live.drain)
            await client.close()
            return messages

        messages = asyncio.run(run())
        self.assertEqual(messages[-1]["content"], "Answer 4.")
        self.check(messages)


@unittest.skipUnless(has("anthropic"), "needs the Anthropic SDK")
class AnthropicTests(SdkCase):
    def test_messages_whole_and_through_the_stream_helper(self):
        import anthropic

        for helper in (False, True):
            with self.subTest(stream=helper):
                live = self.start(claude_looping)
                client = wrap(
                    anthropic.Anthropic(
                        api_key="key", base_url=self.url, max_retries=0
                    ),
                    live=live,
                )
                messages, shown = [], ""
                with thread(f"claude-{helper}"):
                    for n in range(1, 5):
                        messages.append({"role": "user", "content": f"Question {n}?"})
                        while True:
                            request = dict(
                                model="claude-sonnet-5-5",
                                max_tokens=512,
                                system=SYSTEM,
                                tools=[CLAUDE_SEARCH],
                                messages=messages,
                            )
                            if helper:
                                with client.messages.stream(**request) as stream:
                                    shown += "".join(stream.text_stream)
                                    response = stream.get_final_message()
                            else:
                                response = client.messages.create(**request)
                            messages.append(
                                {"role": "assistant", "content": response.content}
                            )
                            if response.stop_reason != "tool_use":
                                break
                            results = [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": b.id,
                                    "content": passage(n),
                                }
                                for b in response.content
                                if b.type == "tool_use"
                            ]
                            messages.append({"role": "user", "content": results})
                        self.assertEqual(response.content[-1].text, f"Answer {n}.")
                        self.clock.at += 3600
                self.assertNotIn("refs", shown)
                said = [
                    m
                    if isinstance(m["content"], (str, list))
                    and not hasattr(m["content"][0], "model_dump")
                    else [b.model_dump() for b in m["content"]]
                    for m in messages
                ]
                self.check(said)


@unittest.skipUnless(has("google.genai"), "needs the Google GenAI SDK")
class GeminiTests(SdkCase):
    def test_generate_content_whole_and_streamed(self):
        from google import genai
        from google.genai import types

        def script(request):
            contents = request["body"]["contents"]
            n = sum(
                c.get("role") == "user" and "text" in c["parts"][0] for c in contents
            )
            if any("functionResponse" in p for p in contents[-1]["parts"]):
                return {"text": f"Answer {n}.", "refs": "{R1.1}" if n > 1 else "none"}
            asked = NOTE_ASKED in str(contents[-1]["parts"][0].get("text"))
            if asked and contents[-2].get("role") == "model":
                # A note asked of a finished answer, in a request of its own: it is not a turn.
                return {"text": "", "refs": "{R1.1}" if n > 2 else "none"}
            return {"text": "", "tool": ("search_docs", {"query": f"q{n}"})}

        declared = types.FunctionDeclaration(
            name="search_docs",
            description="Search.",
            parameters={"type": "OBJECT", "properties": {}},
        )
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM,
            tools=[types.Tool(function_declarations=[declared])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        )
        for stream in (False, True):
            with self.subTest(stream=stream):
                live = self.start(script)
                client = wrap(
                    genai.Client(
                        api_key="key", http_options=types.HttpOptions(base_url=self.url)
                    ),
                    live=live,
                )
                contents = []
                with thread(f"gemini-{stream}"):
                    for n in range(1, 5):
                        contents.append(
                            types.Content(
                                role="user", parts=[types.Part(text=f"Question {n}?")]
                            )
                        )
                        while True:
                            if stream:
                                parts = []
                                for chunk in client.models.generate_content_stream(
                                    model="gemini-2.5-flash-lite",
                                    contents=contents,
                                    config=config,
                                ):
                                    parts += chunk.candidates[0].content.parts or []
                                text = "".join(p.text or "" for p in parts)
                                calls = [p for p in parts if p.function_call]
                                said = types.Content(
                                    role="model",
                                    parts=([types.Part(text=text)] if text else [])
                                    + calls,
                                )
                            else:
                                said = (
                                    client.models.generate_content(
                                        model="gemini-2.5-flash-lite",
                                        contents=contents,
                                        config=config,
                                    )
                                    .candidates[0]
                                    .content
                                )
                                text = "".join(p.text or "" for p in said.parts)
                                calls = [p for p in said.parts if p.function_call]
                            contents.append(said)
                            if not calls:
                                break
                            answers = [
                                types.Part.from_function_response(
                                    name=p.function_call.name,
                                    response={"result": passage(n)},
                                )
                                for p in calls
                            ]
                            contents.append(types.Content(role="user", parts=answers))
                        self.assertEqual(text, f"Answer {n}.")
                        self.clock.at += 3600
                self.check([c.model_dump(exclude_none=True) for c in contents])


@unittest.skipUnless(
    has("langchain", "langchain_openai", "langgraph"), "needs LangChain"
)
class LangChainTests(SdkCase):
    def test_an_agent_is_named_by_its_thread_and_served_by_the_same_client(self):
        from langchain.agents import create_agent
        from langchain_core.tools import tool
        from langchain_openai import ChatOpenAI
        from langgraph.checkpoint.memory import InMemorySaver

        turn = {"n": 0}

        @tool
        def search_docs(query: str) -> str:
            """Search the documents."""
            return passage(turn["n"])

        for mode in ("invoke", "stream"):
            with self.subTest(mode=mode):
                live = self.start(looping)
                chat = ChatOpenAI(
                    model="claude-sonnet-5-5",
                    api_key="key",
                    base_url=self.url + "/v1",
                    max_retries=0,
                    stream_usage=True,
                    **compache.langchain.clients(live),
                )
                agent = create_agent(
                    chat,
                    [search_docs],
                    system_prompt=SYSTEM,
                    middleware=[compache.langchain.middleware()],
                    checkpointer=InMemorySaver(),
                )
                config = {"configurable": {"thread_id": f"agent-{mode}"}}
                answers = []
                for n in range(1, 5):
                    turn["n"] = n
                    asked = {
                        "messages": [{"role": "user", "content": f"Question {n}?"}]
                    }
                    if mode == "invoke":
                        answers.append(
                            agent.invoke(asked, config)["messages"][-1].content
                        )
                    else:
                        text = ""
                        for chunk, _ in agent.stream(
                            asked, config, stream_mode="messages"
                        ):
                            if chunk.type == "AIMessageChunk" and isinstance(
                                chunk.content, str
                            ):
                                text += chunk.content
                        answers.append(text)
                    self.clock.at += 3600
                self.assertEqual(answers, [f"Answer {n}." for n in range(1, 5)])
                self.check(answers)
                # `check` found one thread: the graph's thread ID named the conversation. Nor does
                # the graph's own state hold a note.
                state = agent.get_state(config).values["messages"]
                self.assertNotIn("refs", json.dumps([m.content for m in state]))


@unittest.skipUnless(
    has("anthropic", "botocore"), "needs the Anthropic SDK and botocore"
)
class SignedTests(unittest.TestCase):
    """A request signed over its body (AWS SigV4) goes out as it was signed, or not at all."""

    def test_a_signed_request_goes_out_as_the_sdk_signed_it(self):
        import anthropic

        made = getattr(anthropic, "AnthropicAWS", None)
        if made is None:
            self.skipTest("this Anthropic SDK has no client for Claude on AWS")
        import inspect

        sent = []
        for wrapped in (False, True):
            model = FakeModel()
            url, stop = serve(model)
            self.addCleanup(stop)
            given = {
                "aws_access_key": "AKIAEXAMPLE",
                "aws_secret_key": "secret",
                "aws_region": "us-east-1",
                "base_url": url,
                "workspace_id": "wrkspc_1",
            }
            known = inspect.signature(made.__init__).parameters
            client = made(**{k: v for k, v in given.items() if k in known})
            live = Live(fitted())
            if wrapped:
                client = wrap(client, live=live)
            client.messages.create(
                model="claude-sonnet-5-5",
                max_tokens=16,
                system=SYSTEM,
                messages=[{"role": "user", "content": "Hello"}],
            )
            headers = {k.lower(): v for k, v in model.headers[-1].items()}
            self.assertTrue(headers["authorization"].startswith("AWS4-HMAC-SHA256"))
            sent.append(model.bodies[-1])
        self.assertEqual(sent[0], sent[1])
        self.assertNotIn("cache_control", json.dumps(sent[1]))
        self.assertEqual(live.stats["passed_through"], 1)


@unittest.skipUnless(
    has("google.genai", "aiohttp"), "needs the Google GenAI SDK and aiohttp"
)
class GeminiAsyncTests(SdkCase):
    def test_async_calls_come_through_where_aiohttp_is_installed(self):
        from google import genai
        from google.genai import types

        live = self.start(lambda request: {"text": "Fine."}, sample=0.0)
        client = wrap(
            genai.Client(
                api_key="key", http_options=types.HttpOptions(base_url=self.url)
            ),
            live=live,
        )

        async def run():
            await client.aio.models.generate_content(
                model="gemini-2.5-flash-lite", contents="Hello"
            )
            async for _ in await client.aio.models.generate_content_stream(
                model="gemini-2.5-flash-lite", contents="Hello again"
            ):
                pass

            await client.aio.aclose()

        asyncio.run(run())
        self.assertEqual(len(self.model.bodies), 2)
        self.assertEqual(live.stats["calls"], 2)


@unittest.skipUnless(has("openai"), "needs the OpenAI SDK")
class CancelTests(unittest.TestCase):
    def test_a_call_the_application_gives_up_on_is_given_up_upstream(self):
        import select
        import socket
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        from openai import AsyncOpenAI

        seen = {"hung_up": threading.Event(), "finished": threading.Event()}

        class Slow(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                end = time.time() + 5
                while time.time() < end:
                    ready, _, _ = select.select([self.connection], [], [], 0.05)
                    if ready:
                        try:
                            peeked = self.connection.recv(1, socket.MSG_PEEK)
                        except OSError:
                            peeked = b""
                        if not peeked:
                            seen["hung_up"].set()
                            self.close_connection = True
                            return
                seen["finished"].set()
                self.send_response(500)
                self.send_header("Content-Length", "0")
                self.end_headers()

        class Server(ThreadingHTTPServer):
            daemon_threads = True

        server = Server(("127.0.0.1", 0), Slow)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        client = wrap(
            AsyncOpenAI(
                api_key="key",
                base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                max_retries=0,
            ),
            fitted(),
        )

        async def run():
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(
                    client.chat.completions.create(
                        model="claude-sonnet-5-5",
                        messages=[{"role": "user", "content": "Hello"}],
                    ),
                    0.3,
                )
            await client.close()

        asyncio.run(run())
        self.assertTrue(seen["hung_up"].wait(3))
        self.assertFalse(seen["finished"].is_set())


class WrapAgainTests(unittest.TestCase):
    """A client that carries compache already, wrapped again, is handed to the new `Live`."""

    def provider(self):
        model = FakeModel(lambda request: {"text": "Fine."})
        url, stop = serve(model)
        self.addCleanup(stop)
        return model, url

    @unittest.skipUnless(has("openai"), "needs the OpenAI SDK")
    def test_a_client_wrapped_again_has_only_the_new_live_in_its_path(self):
        import openai

        model, url = self.provider()
        first, second = Live(), Live()
        client = openai.OpenAI(api_key="key", base_url=url + "/v1", max_retries=0)
        client = wrap(wrap(client, live=first), live=second)
        client.chat.completions.create(
            model="gpt-6-luna", messages=[{"role": "user", "content": "Hello"}]
        )
        self.assertEqual(len(model.bodies), 1)
        self.assertEqual((first.stats["calls"], second.stats["calls"]), (0, 1))

    @unittest.skipUnless(has("google.genai"), "needs the Google GenAI SDK")
    def test_a_gemini_client_wrapped_twice_has_only_the_second_live_in_its_path(self):
        from google import genai
        from google.genai import types

        model, url = self.provider()
        first, second = Live(), Live()
        client = genai.Client(
            api_key="key", http_options=types.HttpOptions(base_url=url)
        )
        # The GenAI client is changed in place: wrapping it twice is wrapping it again.
        wrap(client, live=first)
        wrap(client, live=second)
        client.models.generate_content(model="gemini-2.5-flash-lite", contents="Hello")

        async def run():
            await client.aio.models.generate_content(
                model="gemini-2.5-flash-lite", contents="Hello again"
            )
            await client.aio.aclose()

        asyncio.run(run())
        self.assertEqual(len(model.bodies), 2)
        self.assertEqual((first.stats["calls"], second.stats["calls"]), (0, 2))


class ForkTests(unittest.TestCase):
    def test_a_forked_worker_starts_its_pings_again(self):
        from compache import wrap as _unused  # noqa: F401
        import sys

        from test_agent_live import policy

        module = sys.modules["compache.wrap"]
        live = Live(policy(rounds=2, tool_pings=3))
        self.assertTrue(live.policy.max_pings)
        module.start_pings(live)
        before, workers = live.pinger, module._workers
        self.addCleanup(lambda: live.pinger and live.pinger.stop())
        # A fork leaves the child the objects of the parent's threads, not the threads.
        before.stop()
        before._thread.join(3)
        self.assertFalse(before._thread.is_alive())
        module._forked()
        self.assertIsNot(live.pinger, before)
        self.assertTrue(live.pinger._thread.is_alive())
        self.assertIsNot(module._workers, workers)


if __name__ == "__main__":
    unittest.main()
