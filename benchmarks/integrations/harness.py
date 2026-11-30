"""Play a kind of user through an integration, against a stand-in provider that bills by the real one's rules.

The stand-in is the test suite's `FakeModel`: it answers the four wire formats
and meters a prompt cache. Here it is given a script that plays the model of a
recorded conversation, the provider's prices, and a clock that the run moves, so
that half an hour between two messages takes no time.

    user = load("law")
    policy = fit(user)
    alone = play(user, "anthropic")                  # the application as it is
    ours = play(user, "anthropic", policy=policy)    # the same, with compache in it
    saving = 1 - ours.dollars / alone.dollars

What a model needs is played too. A turn that needs an earlier part which is no
longer in its request calls `reopen` for it, as a model does, and that call is
on the bill.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import compache
from compache.live import Live
from compache.models import cache_lifetimes, model_spec, pricing
from compache.wrap import thread, wrap

HERE = Path(__file__).resolve().parent
if str(HERE.parents[1] / "tests") not in sys.path:
    sys.path.append(str(HERE.parents[1] / "tests"))

from fakes import NOTICE, FakeModel, serve  # noqa: E402

MODEL = "claude-sonnet-5-5"
USERS = ("law", "finance", "coding")
# How long a run goes on after a conversation's last message: pings for a user who never returns are paid for.
LINGER = 2 * 3600
# What a tool call costs in output tokens, as the package prices a fetch.
CALL_TOKENS = 32
START = 1_900_000_000.0
_WORDS = (
    "the party shall deliver notice within thirty days of the closing date and "
    "revenue for the period rose against the prior year as stated in the filing "
)


def load(name: str) -> dict:
    return json.loads((HERE / "users" / f"{name}.json").read_text("utf-8"))


def tag(conversation: str, part: str) -> str:
    """A word of its own for one part: what a model would quote to fetch it back."""
    if re.fullmatch(r"r\d+", part):
        # A turn with one result: that one.
        part += ".1"
    return f"ref-{conversation}-{part.replace('.', '-')}"


def words(name: str, tokens: int) -> str:
    """Text of so many tokens that opens with a part's own word."""
    size = max(len(name) + 1, 4 * tokens)
    body = _WORDS * (size // len(_WORDS) + 1)
    return f"{name} {body}"[:size]


def header(user: dict) -> str:
    """The instructions that open every request of this kind of user."""
    return words("Answer from what your tools return.", user["header_tokens"])


# -- fitting ---------------------------------------------------------------------


def threads(user: dict, part: str = "train") -> tuple[list[dict], list[dict]]:
    """Conversations as threads by size, and their needs as labels, for `compache.fit`."""
    made, labels = [], []
    for conversation in user[part]:
        name, runs = conversation["id"], []
        for n, turn in enumerate(conversation["turns"], 1):
            at = START + turn["at"]
            runs.append(
                {
                    "started_at": at,
                    "ended_at": at + turn["took"],
                    "input": {"bytes": 4 * turn["question"]},
                    "retrievals": [{"bytes": 4 * size} for size in turn["results"]],
                    "output": {"bytes": 4 * turn["answer"]},
                    "calls": len(turn["results"]) + 1,
                }
            )
            needs = turn["needs"]
            if needs is not None:
                needs = [[_part_id(name, ref) for ref in way] for way in needs]
            labels.append({"thread_id": name, "run": n, "needs": needs})
        made.append({"thread_id": name, "provenance": "sizes only", "runs": runs})
    return made, labels


def _part_id(conversation: str, ref: str) -> str:
    kind, turn, which = re.fullmatch(r"([qra])(\d+)(?:\.(\d+))?", ref).groups()
    if kind == "r":
        return f"{conversation}:{turn}:retrieval:{which or 1}"
    return f"{conversation}:{turn}:{'input' if kind == 'q' else 'output'}"


def fit(user: dict, model: str = MODEL) -> compache.Policy:
    """The policy fitted on this kind of user's training conversations."""
    made, labels = threads(user)
    return compache.fit(made, labels, model=model, system_prompt=header(user))


# -- the stand-in provider ---------------------------------------------------------


class _Entries(dict):
    """Cache entries that live as long as the request that wrote or read them asked for."""

    extra = 0.0

    def __setitem__(self, key, at):
        super().__setitem__(key, at + self.extra)


@dataclass
class Bill:
    calls: int = 0
    fresh: int = 0
    written: int = 0
    written_long: int = 0
    read: int = 0
    output: int = 0
    pings: int = 0
    ping_read: int = 0
    trimmed: int = 0
    fetches: int = 0
    missing: int = 0
    largest: int = 0
    dollars: float = 0.0
    per_turn: dict = field(default_factory=dict)


class Provider(FakeModel):
    """The model of recorded conversations, behind a prompt cache with the provider's lifetimes and prices."""

    def __init__(self, user: dict, clock, model: str = MODEL):
        super().__init__(self._play, clock=clock)
        self.spec, self.price = model_spec(model), pricing(model)
        self.longer = {s.cache_ttl_seconds: s for s in cache_lifetimes(model)}
        self.ttl = self.spec.cache_ttl_seconds
        self._cache = _Entries()
        self.plans = {
            c["id"]: c["turns"] for part in ("train", "test") for c in user[part]
        }
        self.clock_, self.step = clock, 0.0
        self.bill = Bill()
        self._asked: set = set()
        self._made: dict = {}
        self._turn, self._ping = None, False

    # -- what the model says ---------------------------------------------------

    def _play(self, request) -> dict:
        texts = request["texts"]
        if self._ping or request["last"].strip() == ".":
            # A keep-warm ping: next to no output, and it is nobody's turn.
            self._made = {"output": 1, "ping": True}
            return {"text": "."}
        at = max(
            (i for i, said in enumerate(texts) if re.match(r"ref-[\w-]+-q\d+ ", said)),
            default=None,
        )
        if at is None:
            raise AssertionError("a request without a question of a known conversation")
        name, n = re.match(r"ref-([\w-]+)-q(\d+) ", texts[at]).groups()
        turn, n = self.plans[name][int(n) - 1], int(n)
        self._turn = (name, n)
        after = texts[at + 1 :]
        # A result of this turn, as it came or as the notice that stands for it by now.
        seen = sum(
            f"ref-{name}-r{n}-" in said[:240] or bool(NOTICE.search(said[:240]))
            for said in after
            if '"status"' not in said[:40]
        )
        self.clock_.at += self.step
        if seen < len(turn["results"]):
            self._made = {"output": 1 + CALL_TOKENS}
            return {"text": "", "tool": ("run_tool", {"step": seen + 1})}
        held = "\n".join(texts)
        ways = [
            [ref for ref in way if tag(name, ref) + " " not in held]
            for way in turn["needs"] or ()
        ]
        if ways and all(ways) and (name, n) not in self._asked:
            # Nothing it could answer from is in the request: it fetches the nearest way back.
            self._asked.add((name, n))
            missing = min(ways, key=len)
            self.bill.fetches += 1
            self._made = {"output": 1 + CALL_TOKENS * len(missing)}
            return {
                "text": "",
                "tools": [("reopen", {"reference": tag(name, ref)}) for ref in missing],
            }
        if ways and all(ways):
            self.bill.missing += 1
        answer = words(tag(name, f"a{n}"), turn["answer"])
        self._made = {"output": max(1, len(answer) // 4)}
        return {"text": answer}

    # -- what it bills -----------------------------------------------------------

    def handle(self, path, body, headers=None):
        # A request that may say next to nothing is a ping. The Responses API takes no limit below 16.
        config = body.get("generationConfig") or {}
        self._ping = (
            1
            in (
                body.get("max_tokens"),
                body.get("max_completion_tokens"),
                config.get("maxOutputTokens"),
            )
            or body.get("max_output_tokens") == 16
        )
        if "maxOutputTokens" in config:
            # One cache behind every API, keyed on tools, instructions and conversation, as Anthropic's
            # and OpenAI's are: how much a reply may say is not part of the key.
            kept = {k: v for k, v in config.items() if k != "maxOutputTokens"}
            body = {**body, "generationConfig": kept}
        # Entries live as long as this request's cache marks ask: the default, or a longer one.
        sent = json.dumps(body)
        self.bill.trimmed += bool(NOTICE.search(sent))
        asked = re.search(r'"ttl": ?"(\d+)([mh])"', sent)
        lifetime = self.ttl
        if asked:
            lifetime = int(asked.group(1)) * (3600 if asked.group(2) == "h" else 60)
        self._cache.extra = lifetime - self.ttl
        self._made, self._meter_ = {}, None
        reply = super().handle(path, body, headers)
        if self._meter_ is not None and self._made:
            self._charge(self._meter_, self._made, lifetime)
        return reply

    def _meter(self, head, blocks, marked, marks=None):
        self._meter_ = super()._meter(head, blocks, marked, marks)
        return self._meter_

    def _charge(self, meter, made, lifetime) -> None:
        bill, spec = self.bill, self.spec
        writes = self.longer.get(lifetime, spec).write_multiplier
        read, written = meter["read"], meter["write"]
        fresh = meter["total"] - read - written
        per_token = self.price["input_price_per_million"] / 1e6
        cost = per_token * (
            fresh
            + written * writes
            + read * spec.read_multiplier
            + made["output"] * spec.output_multiplier
        )
        bill.calls += 1
        bill.fresh, bill.read, bill.output = (
            bill.fresh + fresh,
            bill.read + read,
            bill.output + made["output"],
        )
        if lifetime > self.ttl:
            bill.written_long += written
        else:
            bill.written += written
        if made.get("ping"):
            bill.pings, bill.ping_read = bill.pings + 1, bill.ping_read + read
        bill.largest = max(bill.largest, meter["total"])
        bill.dollars += cost
        if self._turn is not None:
            bill.per_turn[self._turn] = bill.per_turn.get(self._turn, 0.0) + cost


# -- an application ----------------------------------------------------------------


class Clock:
    def __init__(self, at=START):
        self.at = at

    def __call__(self):
        return self.at


TOOL = {
    "name": "run_tool",
    "description": "Search the documents, read a file or run a command.",
    "parameters": {
        "type": "object",
        "properties": {"step": {"type": "integer"}},
        "required": ["step"],
    },
}


class Direct:
    """An application with a transport of its own: Chat Completions bodies through `Live.exchange`."""

    name = "A transport of your own, `Live.exchange`"

    def __init__(self, provider, url, live, system, cache):
        self.provider, self.live, self.cache = provider, live, cache
        self.system = system
        self.conversation = None

    def open(self, name: str) -> None:
        self.conversation = name
        self.messages = [{"role": "system", "content": self.system}]

    def call(self) -> dict:
        body = {
            "model": MODEL,
            "messages": json.loads(json.dumps(self.messages)),
            "tools": [{"type": "function", "function": TOOL}],
            **({"cache_control": self.cache} if self.cache else {}),
        }
        send = self.provider.send("/v1/chat/completions")
        if self.live is None:
            return send(body).json["choices"][0]["message"]
        result = self.live.exchange(
            "/v1/chat/completions", body, send, thread=self.conversation
        )
        return result.json["choices"][0]["message"]

    def turn(self, question: str, results: list[str]) -> str:
        self.messages.append({"role": "user", "content": question})
        results = iter(results)
        while True:
            message = self.call()
            if not message.get("tool_calls"):
                self.messages.append(
                    {"role": "assistant", "content": message["content"]}
                )
                return message["content"]
            self.messages.append(message)
            for call in message["tool_calls"]:
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": next(results),
                    }
                )

    def close(self) -> None:
        pass

    def seen(self):
        return self.messages


class _Wrapped:
    """An application on a provider's SDK, its client wrapped with `compache.wrap`."""

    def __init__(self, provider, url, live, system, cache):
        self.live, self.system, self.cache = live, system, cache
        client = self.client(url)
        if live is not None:
            client = wrap(client, live=live, pings=False)
        self.sdk, self.conversation = client, None

    def open(self, name: str) -> None:
        self.conversation, self.history = name, []

    def turn(self, question: str, results: list[str]) -> str:
        with thread(self.conversation if self.live is not None else None):
            return self.ask(question, iter(results))

    def close(self) -> None:
        closing = getattr(self.sdk, "close", None)
        if callable(closing):
            closing()

    def seen(self):
        return self.history


class AnthropicSDK(_Wrapped):
    name = "Anthropic SDK"

    def client(self, url):
        import anthropic

        return anthropic.Anthropic(api_key="key", base_url=url, max_retries=0)

    def ask(self, question, results):
        tool = {
            "name": TOOL["name"],
            "description": TOOL["description"],
            "input_schema": TOOL["parameters"],
        }
        self.history.append({"role": "user", "content": question})
        while True:
            response = self.sdk.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=self.system,
                tools=[tool],
                messages=self.history,
                extra_body={"cache_control": self.cache},
            )
            said = [block.model_dump(exclude_none=True) for block in response.content]
            self.history.append({"role": "assistant", "content": said})
            if response.stop_reason != "tool_use":
                return said[-1]["text"]
            self.history.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": block["id"],
                            "content": next(results),
                        }
                        for block in said
                        if block["type"] == "tool_use"
                    ],
                }
            )


class OpenAIChat(_Wrapped):
    name = "OpenAI SDK, Chat Completions"

    def client(self, url):
        import openai

        return openai.OpenAI(api_key="key", base_url=url + "/v1", max_retries=0)

    def open(self, name):
        super().open(name)
        self.history.append({"role": "system", "content": self.system})

    def ask(self, question, results):
        self.history.append({"role": "user", "content": question})
        while True:
            message = (
                self.sdk.chat.completions.create(
                    model=MODEL,
                    messages=self.history,
                    tools=[{"type": "function", "function": TOOL}],
                    extra_body={"cache_control": self.cache},
                )
                .choices[0]
                .message
            )
            self.history.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                return message.content
            for call in message.tool_calls:
                self.history.append(
                    {"role": "tool", "tool_call_id": call.id, "content": next(results)}
                )


class OpenAIResponses(_Wrapped):
    name = "OpenAI SDK, Responses"

    client = OpenAIChat.client

    def ask(self, question, results):
        self.history.append({"role": "user", "content": question})
        while True:
            response = self.sdk.responses.create(
                model=MODEL,
                instructions=self.system,
                input=self.history,
                tools=[{"type": "function", **TOOL}],
                store=False,
            )
            self.history += [i.model_dump(exclude_none=True) for i in response.output]
            calls = [i for i in response.output if i.type == "function_call"]
            if not calls:
                return response.output_text
            self.history += [
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": next(results),
                }
                for call in calls
            ]


class GoogleGenAI(_Wrapped):
    name = "Google GenAI SDK"

    def client(self, url):
        from google import genai
        from google.genai import types

        self.types = types
        declared = types.FunctionDeclaration(
            name=TOOL["name"],
            description=TOOL["description"],
            parameters={
                "type": "OBJECT",
                "properties": {"step": {"type": "INTEGER"}},
            },
        )
        self.config = types.GenerateContentConfig(
            system_instruction=self.system,
            tools=[types.Tool(function_declarations=[declared])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        )
        return genai.Client(api_key="key", http_options=types.HttpOptions(base_url=url))

    def ask(self, question, results):
        types = self.types
        self.history.append(
            types.Content(role="user", parts=[types.Part(text=question)])
        )
        while True:
            said = (
                self.sdk.models.generate_content(
                    model=MODEL, contents=self.history, config=self.config
                )
                .candidates[0]
                .content
            )
            self.history.append(said)
            calls = [part for part in said.parts if part.function_call]
            if not calls:
                return "".join(part.text or "" for part in said.parts)
            self.history.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=part.function_call.name,
                            response={"result": next(results)},
                        )
                        for part in calls
                    ],
                )
            )

    def close(self):
        pass


class LiteLLM(_Wrapped):
    name = "LiteLLM"

    def __init__(self, provider, url, live, system, cache):
        import litellm

        import compache.litellm

        litellm.suppress_debug_info = True
        self.litellm, self.url = litellm, url + "/v1"
        self.live, self.system, self.cache = live, system, cache
        self.sdk, self.conversation = None, None
        self.saved = (litellm.client_session, litellm.aclient_session)
        self._forget()
        if live is not None:
            compache.litellm.install(live, pings=False)

    def _forget(self):
        # LiteLLM keeps the clients it made: one made in another run would carry that run's `Live`.
        cache = getattr(self.litellm, "in_memory_llm_clients_cache", None)
        for name in ("flush_cache", "clear"):
            if callable(getattr(cache, name, None)):
                getattr(cache, name)()
                break

    def open(self, name):
        self.conversation = name
        self.history = [{"role": "system", "content": self.system}]

    def ask(self, question, results):
        self.history.append({"role": "user", "content": question})
        while True:
            message = (
                self.litellm.completion(
                    model="openai/" + MODEL,
                    api_base=self.url,
                    api_key="key",
                    messages=list(self.history),
                    tools=[{"type": "function", "function": TOOL}],
                    extra_body={"cache_control": self.cache},
                )
                .choices[0]
                .message
            )
            self.history.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                return message.content
            for call in message.tool_calls:
                self.history.append(
                    {"role": "tool", "tool_call_id": call.id, "content": next(results)}
                )

    def close(self):
        self.litellm.client_session, self.litellm.aclient_session = self.saved
        self._forget()


class LangChainAgent:
    """A LangChain agent on `ChatOpenAI`, with compache's clients and middleware."""

    name = "LangChain agent"

    def __init__(self, provider, url, live, system, cache):
        from langchain.agents import create_agent
        from langchain_core.tools import tool
        from langchain_openai import ChatOpenAI
        from langgraph.checkpoint.memory import InMemorySaver

        import compache.langchain

        self.results = iter(())

        @tool
        def run_tool(step: int) -> str:
            """Search the documents, read a file or run a command."""
            return next(self.results)

        chat = ChatOpenAI(
            model=MODEL,
            api_key="key",
            base_url=url + "/v1",
            max_retries=0,
            stream_usage=True,
            extra_body={"cache_control": cache},
            **({} if live is None else compache.langchain.clients(live, pings=False)),
        )
        self.agent = create_agent(
            chat,
            [run_tool],
            system_prompt=system,
            middleware=[] if live is None else [compache.langchain.middleware()],
            checkpointer=InMemorySaver(),
        )

    def open(self, name: str) -> None:
        self.config = {"configurable": {"thread_id": name}, "recursion_limit": 100}

    def turn(self, question: str, results: list[str]) -> str:
        self.results = iter(results)
        asked = {"messages": [{"role": "user", "content": question}]}
        return self.agent.invoke(asked, self.config)["messages"][-1].content

    def close(self) -> None:
        pass

    def seen(self):
        state = self.agent.get_state(self.config).values["messages"]
        return [[m.content, getattr(m, "tool_calls", None)] for m in state]


class Proxy:
    """An agent or an application that is pointed at `compache proxy` by its base URL, on Anthropic's Messages API."""

    name = "`compache proxy`, as `compache wrap` starts it"

    def __init__(self, provider, url, live, system, cache):
        import threading

        from compache.proxy import serve as serve_proxy

        self.system, self.cache, self.url, self.server = system, cache, url, None
        if live is not None:
            self.server = serve_proxy(live, port=0, upstream=url)
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
            self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def open(self, name: str) -> None:
        self.conversation, self.history = name, []

    def call(self) -> dict:
        import urllib.request

        body = {
            "model": MODEL,
            "max_tokens": 1024,
            "system": self.system,
            "tools": [
                {
                    "name": TOOL["name"],
                    "description": TOOL["description"],
                    "input_schema": TOOL["parameters"],
                }
            ],
            "messages": self.history,
            "cache_control": self.cache,
        }
        request = urllib.request.Request(
            self.url + "/v1/messages",
            data=json.dumps(body).encode(),
            headers={
                "content-type": "application/json",
                "x-api-key": "key",
                "anthropic-version": "2023-06-01",
                "x-compache-thread": self.conversation,
            },
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())

    def turn(self, question: str, results: list[str]) -> str:
        self.history.append({"role": "user", "content": question})
        results = iter(results)
        while True:
            reply = self.call()
            self.history.append({"role": "assistant", "content": reply["content"]})
            if reply["stop_reason"] != "tool_use":
                return reply["content"][-1]["text"]
            self.history.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": block["id"],
                            "content": next(results),
                        }
                        for block in reply["content"]
                        if block["type"] == "tool_use"
                    ],
                }
            )

    def close(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()

    def seen(self):
        return self.history


# The integrations, in the order of the table. Each needs its own package, which a run may not have.
APPS = {
    "anthropic": AnthropicSDK,
    "openai-chat": OpenAIChat,
    "openai-responses": OpenAIResponses,
    "google-genai": GoogleGenAI,
    "langchain": LangChainAgent,
    "litellm": LiteLLM,
    "proxy": Proxy,
    "direct": Direct,
}
NEEDS = {
    "anthropic": ("anthropic",),
    "openai-chat": ("openai",),
    "openai-responses": ("openai",),
    "google-genai": ("google.genai",),
    "langchain": ("langchain", "langchain_openai", "langgraph"),
    "litellm": ("litellm",),
    "proxy": (),
    "direct": (),
}


def available(app: str) -> bool:
    """Whether the packages of an integration are installed."""
    import importlib.util

    try:
        return all(importlib.util.find_spec(m) is not None for m in NEEDS[app])
    except ModuleNotFoundError:
        return False


# -- a run ---------------------------------------------------------------------------


def _idle(live, clock, until: float) -> None:
    """Let time pass to `until`, with the keep-warm pings that fall due on the way."""
    while live is not None:
        due = live.next_ping_at()
        if due is None or due > until:
            break
        clock.at = max(clock.at, due)
        if not live.tick(clock.at):
            break
    clock.at = max(clock.at, until)


def play(user: dict, app: str, *, policy=None, cache=None, part="test") -> Bill:
    """The bill of this kind of user's held-out conversations through one integration.

    `policy` puts compache in the application's path. `cache` is the cache mark
    the application itself sets on its requests, where its API takes one.
    """
    clock = Clock()
    provider = Provider(user, clock)
    url, stop = serve(provider)
    live = None if policy is None else Live(policy, clock=clock)
    cache = {"type": "ephemeral"} if cache is None else cache
    made = APPS[app](provider, url, live, header(user), cache)
    try:
        for conversation in user[part]:
            name, start = conversation["id"], clock.at + 86_400
            clock.at = start
            made.open(name)
            for n, turn in enumerate(conversation["turns"], 1):
                _idle(live, clock, start + turn["at"])
                provider.step = turn["took"] / (len(turn["results"]) + 1)
                answer = made.turn(
                    words(tag(name, f"q{n}"), turn["question"]),
                    [
                        words(tag(name, f"r{n}.{k}"), size)
                        for k, size in enumerate(turn["results"], 1)
                    ],
                )
                if not (answer or "").startswith(tag(name, f"a{n}") + " "):
                    raise AssertionError(
                        f"{app}, {name}, turn {n}: the application got {answer!r:.80}"
                    )
            held = json.dumps(made.seen(), default=str)
            if NOTICE.search(held) or '"reopen"' in held:
                raise AssertionError(
                    f"{app}, {name}: the application was shown a notice or a fetch"
                )
            _idle(live, clock, clock.at + LINGER)
    finally:
        made.close()
        stop()
    return provider.bill
