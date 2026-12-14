"""compache in the request path: what goes to the provider, what comes back, what is kept."""

import copy
import gc
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import compache
from compache import notes, wire
from compache.live import STRICT, Live, Result
from compache.record import load, load_calls
from compache.wrap import start_pings
from fakes import NOTE_ASKED, NOTICE, FakeModel, noticed, read_stream, unmarked

SYSTEM = "Answer from the documents you search."
SEARCH = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": "Search the documents.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
    },
}


def passage(n):
    return f"Clause {n:03d} of the agreement. " + "wording " * 600


class Clock:
    """Time moved by hand: a call returns `at`."""

    def __init__(self, at=1_790_000_000.0):
        self.at = at

    def __call__(self):
        return self.at


def looping(request):
    """A model that searches first and answers once it has a result."""
    messages = request["body"]["messages"]
    last = messages[-1]
    n = sum(
        m["role"] == "user" for m in messages if NOTE_ASKED not in str(m.get("content"))
    )
    if (
        NOTE_ASKED in str(last.get("content"))
        and messages[-2]["role"] == "assistant"
        and not messages[-2].get("tool_calls")
    ):
        # A note asked of a finished answer, in a request of its own.
        return {"text": "", "refs": "{R1.1}" if n > 1 else "none"}
    if last["role"] == "tool" or (
        last["role"] == "user"
        and NOTE_ASKED in str(last.get("content"))
        and request["body"]["messages"][-2]["role"] == "tool"
    ):
        return {"text": f"Answer {n}.", "refs": "{R1.1}" if n > 1 else "none"}
    return {"text": "", "tool": ("search_docs", {"query": f"q{n}"})}


class ChatApp:
    """An application with a chat-completions tool loop that keeps its own message list."""

    def __init__(
        self, live, model, *, thread=None, stream=False, name="gpt-6-luna", tools=True
    ):
        self.live, self.model, self.thread, self.stream, self.name = (
            live,
            model,
            thread,
            stream,
            name,
        )
        self.tools = [SEARCH] if tools else None
        self.messages = [{"role": "system", "content": SYSTEM}]
        self.seen = []

    def call(self):
        body = {"model": self.name, "messages": copy.deepcopy(self.messages)}
        if self.tools:
            body["tools"] = self.tools
        if self.stream:
            body["stream"] = True
        before = json.dumps(body)
        result = self.live.exchange(
            "/v1/chat/completions", body, self.model.send(), thread=self.thread
        )
        assert json.dumps(body) == before, (
            "the application's request was changed in place"
        )
        if self.stream:
            got = read_stream(result.events)
            message = {"role": "assistant", "content": got["text"] or None}
            if got["calls"]:
                message["tool_calls"] = [
                    {"id": f"call_{i}", "type": "function", "function": c}
                    for i, c in enumerate(got["calls"])
                ]
            self.seen.append(got)
            return message
        self.seen.append(result.json)
        return result.json["choices"][0]["message"]

    def turn(self, question, found=None):
        self.messages.append({"role": "user", "content": question})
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
                    {"role": "tool", "tool_call_id": call["id"], "content": found}
                )


def fitted(model="claude-sonnet-5-5"):
    """A policy that keeps retrieved text for one turn, under a cache that lives five minutes."""
    threads, labels = [], []
    for i in range(5):
        runs = []
        for n in range(1, 10):
            at = 1_780_000_000 + n * 3600
            runs.append(
                {
                    "started_at": at,
                    "ended_at": at + 6,
                    "input": "What does the next section say?",
                    "retrievals": [passage(n)],
                    "output": "It says the supplier carries the cost.",
                }
            )
            needs = [[f"t{i}:{n - 1}:retrieval:1"]] if n > 1 else []
            labels.append({"thread_id": f"t{i}", "run": n, "needs": needs})
        threads.append({"thread_id": f"t{i}", "runs": runs})
    return compache.fit(
        threads,
        labels,
        model=model,
        system_prompt=SYSTEM,
        share_headers=False,
        lifetimes=(),
    )


class ObserveTests(unittest.TestCase):
    def test_without_a_policy_requests_pass_unchanged_and_a_record_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock, model = Clock(), FakeModel(looping)
            live = Live(record=tmp, clock=clock)
            app = ChatApp(live, model, thread="conversation-7")
            for n in range(1, 5):
                self.assertEqual(app.turn(f"Question {n}?", passage(n)), f"Answer {n}.")
                clock.at += 120
            # Every request reached the provider exactly as the application wrote it.
            self.assertEqual(len(model.bodies), 8)
            self.assertEqual(model.bodies[-1]["messages"], app.messages[:-1])
            self.assertEqual(live.stats["turns"], 4)
            threads, labels = load(tmp)
            self.assertEqual(len(threads), 1)
            runs = threads[0]["runs"]
            self.assertEqual([r["calls"] for r in runs], [2, 2, 2, 2])
            self.assertEqual(runs[2]["input"], {"bytes": len("Question 3?")})
            self.assertEqual(runs[2]["retrievals"], [{"bytes": len(passage(3))}])
            self.assertEqual(runs[2]["output"], {"bytes": len("Answer 3.")})
            self.assertEqual(threads[0]["system_bytes"], len(SYSTEM))
            # The usage of a turn: the last call's input and what the first call found cached.
            first, second = runs[0]["usage"], runs[1]["usage"]
            self.assertEqual(first["cache_read"], 0)
            self.assertGreater(second["cache_read"], 1000)
            self.assertGreater(second["input"], second["cache_read"])
            self.assertEqual([c["kind"] for c in load_calls(tmp)], ["answer"] * 8)
            written = (Path(tmp) / "turns.jsonl").read_text()
            for word in ("Clause", "Question", "Answer", "conversation-7"):
                self.assertNotIn(word, written)
            # Only the first turn is labelled: no reply was asked for a note.
            self.assertEqual(
                labels, [{"thread_id": threads[0]["thread_id"], "run": 1, "needs": []}]
            )

    def test_a_conversation_is_recognized_by_what_it_has_said(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = FakeModel(looping)
            live = Live(record=tmp, clock=Clock())
            one, two = ChatApp(live, model), ChatApp(live, model)
            # Two conversations that open alike, taking turns.
            for n in range(1, 4):
                one.turn("Hello?", passage(n))
                two.turn("Hello?", passage(n + 10))
            threads, _ = load(tmp)
            self.assertEqual(sorted(len(t["runs"]) for t in threads), [3, 3])
            sizes = sorted(t["runs"][1]["retrievals"][0]["bytes"] for t in threads)
            self.assertEqual(sizes, [len(passage(2)), len(passage(12))])

    def test_what_is_not_a_conversation_goes_through_untouched(self):
        live = Live()
        seen = []

        def send(body):
            seen.append(body)
            return Result(200, json={"ok": True})

        for path, body in (
            ("/v1/embeddings", {"input": "x"}),
            ("/v1/chat/completions", {"messages": "not a list"}),
            (
                "/v1/chat/completions",
                {"messages": [{"role": "assistant", "content": "prefill"}]},
            ),
            ("/v1/chat/completions", b"raw"),
            ("/v1/responses", {"previous_response_id": "r1", "input": "next"}),
        ):
            # In production, that is: the tests themselves run strict.
            with mock.patch.dict(os.environ, {STRICT: ""}):
                self.assertEqual(live.exchange(path, body, send).json, {"ok": True})
            self.assertIs(seen[-1], body)
        self.assertEqual(live.stats["passed_through"], 5)
        # Only the one that could not be read counts as an error. The others are left alone
        # by design: no API of a model, nothing asked, no JSON, a conversation kept elsewhere.
        self.assertEqual(live.stats["errors"], 1)

    def test_a_fit_from_the_record_of_live_traffic(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock, model = Clock(), FakeModel(looping)
            live = Live(record=tmp, clock=clock, sample=1.0)
            for i in range(4):
                app = ChatApp(live, model, thread=f"user-{i}", name="claude-sonnet-5-5")
                for n in range(1, 9):
                    app.turn(f"Question {n}?", passage(n))
                    live.drain()
                    clock.at += 3600
            self.assertEqual((live.stats["asked"], live.stats["noted"]), (28, 28))
            policy = compache.fit(tmp, lifetimes=())
            summary = policy.summary
            self.assertEqual(
                (summary["threads"], summary["turns"], summary["labelled_turns"]),
                (4, 32, 32),
            )
            self.assertEqual(summary["model"], "claude-sonnet-5-5")
            # Every later turn named the first turn's retrieved text, and the fit kept it in view.
            self.assertIsNotNone(summary["keep"])
            self.assertEqual(summary["coverage"], 1.0)


class NoteTests(unittest.TestCase):
    def app(self, tmp, script=looping, **options):
        """An application whose replies carry the note themselves."""
        clock, model = Clock(), FakeModel(script)
        options.setdefault("notes", "inline")
        live = Live(record=tmp, clock=clock, sample=1.0, **options)
        return live, model, ChatApp(live, model, thread="t")

    def test_a_sampled_reply_is_asked_and_the_note_never_reaches_the_application(self):
        with tempfile.TemporaryDirectory() as tmp:
            live, model, app = self.app(tmp)
            self.assertEqual(app.turn("Question 1?", passage(1)), "Answer 1.")
            # A first turn has nothing earlier to name, so nothing is asked.
            self.assertFalse(any(NOTE_ASKED in json.dumps(b) for b in model.bodies))
            self.assertEqual(app.turn("Question 2?", passage(2)), "Answer 2.")
            asked = model.bodies[-1]["messages"]
            self.assertEqual(asked[:-1], app.messages[:-1])
            self.assertIn(NOTE_ASKED, asked[-1]["content"])
            self.assertIn("{R1.1} Clause 001 of the agreement.", asked[-1]["content"])
            self.assertIn("{R2.1} Clause 002", asked[-1]["content"])
            # What the application got back holds no trace of it.
            self.assertNotIn("refs", json.dumps(app.seen))
            self.assertNotIn(NOTE_ASKED, json.dumps(app.messages))
            threads, labels = load(tmp)
            name = threads[0]["thread_id"]
            self.assertEqual(
                labels[1],
                {"thread_id": name, "run": 2, "needs": [[f"{name}:1:retrieval:1"]]},
            )
            self.assertEqual(
                threads[0]["runs"][1]["cited_part_ids"], [f"{name}:1:retrieval:1"]
            )
            self.assertEqual(live.stats["noted"], 1)

    def test_only_the_sampled_share_is_asked(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock, model = Clock(), FakeModel(looping)
            live = Live(record=tmp, clock=clock, sample=0.25, notes="inline")
            for i in range(40):
                app = ChatApp(live, model, thread=f"t{i}")
                for n in range(1, 4):
                    app.turn(f"Question {n}?", passage(n))
            asked = live.stats["asked"]
            self.assertTrue(8 <= asked <= 32, asked)
            self.assertEqual(asked, live.stats["noted"])
            self.assertEqual(
                len([row for row in load(tmp)[1] if row["run"] > 1]), asked
            )

    def test_a_streamed_reply_is_asked_apart_and_streams_as_the_provider_sent_it(self):
        def script(request):
            if NOTE_ASKED in request["last"]:
                return {"text": "<!-- refs: {R1.1} -->"}
            return looping(request)

        with tempfile.TemporaryDirectory() as tmp:
            clock, model = Clock(), FakeModel(script)
            live = Live(record=tmp, clock=clock, sample=1.0)
            app = ChatApp(live, model, thread="t", stream=True)
            app.turn("Question 1?", passage(1))
            self.assertEqual(app.turn("Question 2?", passage(2)), "Answer 2.")
            live.drain()
            # What has been shown cannot be taken back, so nothing was added to the requests
            # that stream: every one went out as the application wrote it.
            streamed = [b for b in model.bodies if b.get("stream")]
            self.assertEqual(len(streamed), 4)
            self.assertNotIn(NOTE_ASKED, json.dumps(streamed))
            # The streams are byte for byte what the provider sends without compache.
            direct = ChatApp(Live(), FakeModel(looping), stream=True)
            direct.turn("Question 1?", passage(1))
            direct.turn("Question 2?", passage(2))
            self.assertEqual(
                [got["raw"] for got in app.seen], [got["raw"] for got in direct.seen]
            )
            # The note was asked once the reply was in, in a request of its own.
            asked = model.bodies[-1]
            self.assertNotIn("stream", asked)
            self.assertIn(NOTE_ASKED, asked["messages"][-1]["content"])
            self.assertEqual(
                load(tmp)[1][1]["needs"][0],
                [f"{load(tmp)[0][0]['thread_id']}:1:retrieval:1"],
            )

    def test_a_label_in_the_visible_reply_makes_the_question_be_asked_again_plainly(
        self,
    ):
        def leaky(request):
            made = looping(request)
            if made.get("refs") and NOTE_ASKED in request["last"]:
                made["text"] = "As {R1.1} says: " + made["text"]
            return made

        with tempfile.TemporaryDirectory() as tmp:
            live, model, app = self.app(tmp, leaky)
            app.turn("Question 1?", passage(1))
            self.assertEqual(app.turn("Question 2?", passage(2)), "Answer 2.")
            self.assertEqual(
                (live.stats["leaked"], live.stats["retried"], live.stats["noted"]),
                (1, 1, 0),
            )
            self.assertNotIn(NOTE_ASKED, json.dumps(model.bodies[-1]))
            self.assertEqual(
                [c["kind"] for c in load_calls(tmp)][-2:], ["answer", "retry"]
            )
            self.assertEqual(len(load(tmp)[1]), 1)

    def test_a_reply_the_note_spoiled_is_asked_again_without_it(self):
        spoiled = {
            # The output limit ended it: the note took room the answer may have needed.
            "cut short": {"text": "Answer 2 was going to", "cut": True},
            # Nothing is left once the note is out.
            "only a note": {"text": "<!-- refs: {R1.1} -->"},
            "nothing at all": {"text": ""},
        }
        for name, made in spoiled.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:

                def script(request, made=made):
                    answering = request["body"]["messages"][-2]["role"] == "tool"
                    if NOTE_ASKED in request["last"] and answering:
                        return dict(made)
                    return looping(request)

                live, model, app = self.app(tmp, script)
                app.turn("Question 1?", passage(1))
                self.assertEqual(app.turn("Question 2?", passage(2)), "Answer 2.")
                self.assertEqual((live.stats["retried"], live.stats["noted"]), (1, 0))
                self.assertEqual(live.stats["fell_back"], 0)
                self.assertNotIn(NOTE_ASKED, json.dumps(model.bodies[-1]))
                self.assertEqual(
                    [c["kind"] for c in load_calls(tmp)][-2:], ["answer", "retry"]
                )
                # The turn was asked and not answered, so it carries no label.
                self.assertEqual([row["run"] for row in load(tmp)[1]], [1])

    def test_a_request_refused_with_the_note_is_sent_again_without_it(self):
        def strict(request):
            if NOTE_ASKED in request["last"]:
                return {"status": 400, "error": "unexpected message"}
            return looping(request)

        with tempfile.TemporaryDirectory() as tmp:
            live, model, app = self.app(tmp, strict)
            for n in range(1, 7):
                self.assertEqual(app.turn(f"Question {n}?", passage(n)), f"Answer {n}.")
            # Three refusals, and notes are switched off for good.
            self.assertEqual(live.stats["retried"], 3)
            self.assertEqual(sum(NOTE_ASKED in json.dumps(b) for b in model.bodies), 3)
            self.assertEqual(live.stats["turns"], 6)

    def test_a_reply_that_ignores_the_request_is_simply_not_labelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            live, model, app = self.app(
                tmp, lambda request: {"text": "Fine."} if True else None
            )
            app.tools = None
            app.turn("Question 1?")
            self.assertEqual(app.turn("Question 2?"), "Fine.")
            self.assertEqual((live.stats["asked"], live.stats["noted"]), (1, 0))
            self.assertEqual([row["run"] for row in load(tmp)[1]], [1])

    def test_a_json_reply_carries_the_labels_in_a_property_of_its_own(self):
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        seen = []

        def structured(request):
            given = request["body"]["response_format"]["json_schema"]["schema"]
            seen.append(list(given["properties"]))
            answer = {"answer": f"Answer {len(seen)}."}
            if notes.KEY in given["properties"]:
                answer[notes.KEY] = ["Q1"] if "property" in request["last"] else []
            return {"text": json.dumps(answer)}

        with tempfile.TemporaryDirectory() as tmp:
            live, model, app = self.app(tmp, structured)
            app.tools = None
            body = {
                "model": "gpt-6-luna",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "a", "schema": schema},
                },
            }

            def ask(question):
                app.messages.append({"role": "user", "content": question})
                request = {**body, "messages": copy.deepcopy(app.messages)}
                result = live.exchange(
                    "/v1/chat/completions", request, model.send(), thread="t"
                )
                text = result.json["choices"][0]["message"]["content"]
                app.messages.append({"role": "assistant", "content": text})
                return text

            self.assertEqual(ask("Question 1?"), '{"answer": "Answer 1."}')
            self.assertEqual(ask("Question 2?"), '{"answer": "Answer 2."}')
            # The schema is the same on every turn, asked or not, so the provider caches one.
            self.assertEqual(seen, [["answer", notes.KEY]] * 2)
            self.assertEqual(schema["required"], ["answer"])
            name = load(tmp)[0][0]["thread_id"]
            self.assertEqual(load(tmp)[1][1]["needs"], [[f"{name}:1:input"]])

            # A reply whose labels cannot be cut out is asked again with the application's own schema.
            def clumsy(request):
                given = request["body"]["response_format"]["json_schema"]["schema"]
                if notes.KEY in given["properties"]:
                    return {"text": '{"answer": "A", "_refs": ["Q1"]', "cut": True}
                return {"text": '{"answer": "whole"}'}

            model.script = clumsy
            self.assertEqual(ask("Question 2b?"), '{"answer": "whole"}')
            self.assertEqual(live.stats["retried"], 1)
            live.stats["retried"] = 0

            # A provider that refuses the wider schema gets the application's own from then on.
            def refusing(request):
                given = request["body"]["response_format"]["json_schema"]["schema"]
                if notes.KEY in given["properties"]:
                    return {"status": 400, "error": "schema not supported"}
                return {"text": '{"answer": "ok"}'}

            model.script = refusing
            self.assertEqual(ask("Question 3?"), '{"answer": "ok"}')
            self.assertEqual(ask("Question 4?"), '{"answer": "ok"}')
            self.assertEqual(live.stats["retried"], 1)


CLAUDE_SEARCH = {
    "name": "search_docs",
    "description": "Search the documents.",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
}


def claude_looping(request):
    """The same model on the Messages API: search first, answer once there is a result."""
    messages = request["body"]["messages"]
    last = messages[-1]["content"]
    n = sum(
        m["role"] == "user"
        and (isinstance(m["content"], str) or m["content"][0]["type"] == "text")
        for m in messages
    )
    if isinstance(last, list) and last[0]["type"] == "tool_result":
        return {"text": f"Answer {n}.", "refs": "{R1.1}" if n > 1 else "none"}
    if isinstance(last, str) and NOTE_ASKED in last:
        # A note asked of a finished answer, in a request of its own: it is not a turn.
        return {"text": "", "refs": "{R1.1}" if n > 2 else "none"}
    return {"text": "I will search.", "tool": ("search_docs", {"query": f"q{n}"})}


class ClaudeApp:
    """An application on the Messages API, with the tool loop of Anthropic's guide."""

    def __init__(self, live, model, *, thread=None, stream=False):
        self.live, self.model, self.thread, self.stream = live, model, thread, stream
        self.system, self.tools = SYSTEM, [CLAUDE_SEARCH]
        self.messages = []
        self.seen = []

    def call(self):
        body = {
            "model": "claude-sonnet-5-5",
            "max_tokens": 1024,
            "system": self.system,
            "tools": self.tools,
            "messages": copy.deepcopy(self.messages),
        }
        if self.stream:
            body["stream"] = True
        before = json.dumps(body)
        result = self.live.exchange(
            "/v1/messages", body, self.model.send("/v1/messages"), thread=self.thread
        )
        assert json.dumps(body) == before, (
            "the application's request was changed in place"
        )
        if not self.stream:
            self.seen.append(result.json)
            return result.json["content"], result.json["stop_reason"]
        got = read_stream(result.events)
        self.seen.append(got)
        content = [{"type": "text", "text": got["text"]}] if got["text"] else []
        for i, call in enumerate(got["calls"]):
            content.append(
                {
                    "type": "tool_use",
                    "id": f"toolu_{len(self.seen)}_{i}",
                    "name": call["name"],
                    "input": json.loads(call["arguments"] or "{}"),
                }
            )
        return content, got["ended"]

    def turn(self, question, found=None):
        self.messages.append({"role": "user", "content": question})
        while True:
            content, stop = self.call()
            if stop != "tool_use":
                # Kept as the SDK hands it over: a list of blocks.
                self.messages.append({"role": "assistant", "content": content})
                return "".join(b["text"] for b in content if b["type"] == "text")
            self.messages.append({"role": "assistant", "content": content})
            results = [
                {"type": "tool_result", "tool_use_id": b["id"], "content": found}
                for b in content
                if b["type"] == "tool_use"
            ]
            self.messages.append({"role": "user", "content": results})


def gone(body) -> list[bool]:
    """For each tool result of a request, whether its place holds a notice."""
    found = []
    for message in body["messages"]:
        content = message.get("content")
        if message.get("role") == "tool":
            found.append(noticed(content))
        elif isinstance(content, list):
            found += [noticed(b) for b in content if b.get("type") == "tool_result"]
    return found


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = fitted()
        cls.runs = 0

    def start(self, app=ChatApp, script=None, gap=3600, **options):
        """A conversation under the policy, on a clock of its own."""
        type(self).runs += 1
        self.clock = Clock(1_790_000_000.0 + self.runs * 1e7)
        self.model = FakeModel(
            script or (looping if app is ChatApp else claude_looping), clock=self.clock
        )
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.live = Live(self.policy, record=self.tmp.name, clock=self.clock, **options)
        more = {"name": "claude-sonnet-5-5"} if app is ChatApp else {}
        self.gap = gap
        return app(self.live, self.model, thread=f"thread-{self.runs}", **more)

    def play(self, app, turns):
        for n in range(1, turns + 1):
            self.assertEqual(app.turn(f"Question {n}?", passage(n)), f"Answer {n}.")
            self.clock.at += self.gap

    def test_archived_parts_reach_the_provider_as_notices_and_the_application_keeps_its_own(
        self,
    ):
        for kind in (ChatApp, ClaudeApp):
            with self.subTest(app=kind.__name__):
                app = self.start(kind)
                self.play(app, 4)
                # Retrieved text stays for one turn. From the third turn the first is a notice.
                self.assertEqual(
                    [gone(b) for b in self.model.bodies[::2]],
                    [[], [False], [True, False], [True, True, False]],
                )
                self.assertEqual(gone({"messages": app.messages}), [False] * 4)
                sent = json.dumps(self.model.bodies[-1])
                self.assertIn('reopen(\\"ctx:', sent)
                self.assertNotIn("Clause 001", sent)
                self.assertIn("Clause 004", sent)
                # The tool to fetch a part back comes with the first notice, and stays.
                offered = []
                for body in self.model.bodies:
                    names = [
                        t.get("name") or t["function"]["name"] for t in body["tools"]
                    ]
                    self.assertEqual(
                        names,
                        ["search_docs", "reopen"] if noticed(body) else ["search_docs"],
                    )
                    offered.append("reopen" in names)
                self.assertEqual(offered, [False] * 4 + [True] * 4)
                # The record says which parts went out as a notice, by label, and holds the sizes
                # of what was said, not of what was sent.
                last = load_calls(self.tmp.name)[-1]
                self.assertEqual(
                    (last["turn"], last["archived"]), (4, ["R1.1", "R2.1"])
                )
                runs = load(self.tmp.name)[0][0]["runs"]
                self.assertEqual(runs[0]["retrievals"], [{"bytes": len(passage(1))}])

    def test_a_question_after_a_tool_of_the_client_s_opens_a_turn(self):
        """An answer that ends on a tool the application shows something with, and asks nothing after."""

        def script(request):
            last = request["body"]["messages"][-1]
            if last["role"] == "tool":
                return {"text": "Here it is.", "tool": ("show_chart", {})}
            return {"text": "", "tool": ("search_docs", {"query": "q"})}

        app = self.start(script=script)
        for n in range(1, 5):
            app.messages.append({"role": "user", "content": f"Question {n}?"})
            for found in (passage(n), "shown"):
                message = app.call()
                (call,) = message["tool_calls"]
                shown = {"role": "tool", "tool_call_id": call["id"], "content": found}
                app.messages += [message, shown]
            self.clock.at += self.gap
        self.assertEqual(self.live.stats["turns"], 3)
        self.assertIn('reopen(\\"ctx:', json.dumps(self.model.bodies[-1]))
        self.assertNotIn("Clause 001", json.dumps(self.model.bodies[-1]))

    def test_a_tool_result_in_several_pieces_is_one_part(self):
        clock = Clock(1_990_000_000.0)
        model = FakeModel(
            lambda request: {"text": f"Answer {request['n']}."}, clock=clock
        )
        live = Live(self.policy, clock=clock)
        messages = [{"role": "system", "content": SYSTEM}]
        for n in range(1, 4):
            call = {
                "id": f"c{n}",
                "type": "function",
                "function": {"name": "search_docs", "arguments": "{}"},
            }
            found = [
                {"type": "text", "text": passage(n)},
                {"type": "text", "text": f"Second piece {n}. " * 80},
            ]
            messages += [
                {"role": "user", "content": f"Question {n}?"},
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": f"c{n}", "content": found},
            ]
            body = {
                "model": "claude-sonnet-5-5",
                "messages": copy.deepcopy(messages),
                "tools": [SEARCH],
            }
            reply = live.exchange(
                "/v1/chat/completions", body, model.send(), thread="pieces"
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": reply.json["choices"][0]["message"]["content"],
                }
            )
            clock.at += 3600
        first = model.bodies[-1]["messages"][3]["content"]
        # The first piece carries the notice and the second a stand-in, so the message keeps its shape.
        self.assertIn('reopen("ctx:', first[0]["text"])
        self.assertEqual(first[1]["text"], "…")
        self.assertEqual(len(model.bodies[-1]["messages"][-1]["content"]), 2)

    def test_the_end_of_the_conversation_is_marked_cacheable_and_a_warm_cache_is_left_alone(
        self,
    ):
        for kind in (ChatApp, ClaudeApp):
            with self.subTest(app=kind.__name__):
                app = self.start(kind, gap=60)
                self.play(app, 4)
                for body in self.model.bodies:
                    marks = ["cache_control" in json.dumps(m) for m in body["messages"]]
                    self.assertEqual(marks, [False] * (len(marks) - 1) + [True])
                # Users are back within the cache's lifetime: a cut would rewrite what is cached, so none is made.
                self.assertEqual(sum(map(sum, map(gone, self.model.bodies))), 0)
                reads = [c["usage"]["cache_read"] for c in load_calls(self.tmp.name)]
                self.assertEqual(reads[0], 0)
                # From the second turn on every call reads what the one before it left.
                self.assertTrue(all(read > 300 for read in reads[2:]), reads)
                # Nothing was archived, so the model was never handed the tool to fetch it back.
                self.assertNotIn("reopen", json.dumps(self.model.bodies))

    def test_a_new_process_takes_the_cache_to_have_expired(self):
        app = self.start(gap=5)
        self.play(app, 4)
        # Users were back while the cache was warm, so nothing was cut.
        self.assertEqual(sum(map(sum, map(gone, self.model.bodies))), 0)
        # After a deploy, on the command line or in a function, a process meets a conversation in
        # the middle. It cannot know that the cache is warm, and a cut is made at once.
        before = len(self.model.bodies)
        app.live = Live(compache.Policy(self.policy.artifact), clock=self.clock)
        app.turn("Question 5?", passage(5))
        self.assertEqual(gone(self.model.bodies[before]), [True, True, True, False])
        # From there it knows what it sent: the next turn sends the same start and reads it from the cache.
        self.clock.at += 5
        app.turn("Question 6?", passage(6))
        self.assertEqual(
            gone(self.model.bodies[-1]), [True, True, True, False, False, False]
        )
        answered, returned = (reply["usage"] for reply in app.seen[-3:-1])
        self.assertGreater(
            returned["prompt_tokens_details"]["cached_tokens"],
            0.9 * answered["prompt_tokens"],
        )

    def test_a_turn_asked_again_finds_the_cache_as_this_process_left_it(self):
        app = self.start(gap=5)
        self.play(app, 5)
        # The user asks the last turn again: the same history, and a cache that is seconds old.
        app.messages = app.messages[
            : app.messages.index({"role": "user", "content": "Question 5?"})
        ]
        before = len(self.model.bodies)
        app.turn("Question 5, put differently?", passage(5))
        self.assertEqual(gone(self.model.bodies[before]), [False] * 4)
        self.assertGreater(
            app.seen[-2]["usage"]["prompt_tokens_details"]["cached_tokens"], 1000
        )
        # Where the request was already trimmed, what is cached is not the whole history anyway.
        app = self.start()
        self.play(app, 5)
        app.messages = app.messages[
            : app.messages.index({"role": "user", "content": "Question 5?"})
        ]
        before = len(self.model.bodies)
        app.turn("Question 5, put differently?", passage(5))
        self.assertEqual(gone(self.model.bodies[before]), [True, True, True, False])

    def test_instructions_inside_a_conversation_do_not_hide_it(self):
        """A harness may end every request on an instruction of its own, as Claude Code does."""

        def script(request):
            said = [m for m in request["body"]["messages"] if m["role"] != "system"]
            return claude_looping({**request, "body": {"messages": said}})

        app = self.start(ClaudeApp, script)
        send = app.live.exchange

        def told(path, body, *args, **options):
            note = {"role": "system", "content": f"The time is {self.clock.at}."}
            return send(
                path, {**body, "messages": [*body["messages"], note]}, *args, **options
            )

        app.live.exchange = told
        self.play(app, 4)
        self.assertEqual(
            [gone(b) for b in self.model.bodies[::2]],
            [[], [False], [True, False], [True, True, False]],
        )
        self.assertEqual(self.live.stats["passed_through"], 0)
        self.assertEqual(self.live.stats["turns"], 4)

    def test_a_model_without_a_cache_to_mark_gets_no_mark(self):
        app = self.start(ChatApp)
        app.name = "gpt-6-luna"
        self.play(app, 2)
        self.assertNotIn("cache_control", json.dumps(self.model.bodies))

    @staticmethod
    def reopening(base):
        """A model that, where a request holds a notice, fetches that part back with `reopen` before it answers."""

        def script(request):
            made = base(request)
            sent = json.dumps(request["body"])
            if request["last"].startswith('{"status": "ok"'):
                # The archived text came back: answer the question.
                return {
                    "text": made["text"]
                    if not made.get("tool")
                    else f"Answer {request['n']}."
                }
            if noticed(sent) and made.get("tool"):
                handle = NOTICE.search(sent).group()
                return {"text": made["text"], "tool": ("reopen", {"reference": handle})}
            return made

        return script

    def test_the_model_fetches_an_archived_part_back_without_the_application_seeing_it(
        self,
    ):
        for kind, base in ((ChatApp, looping), (ClaudeApp, claude_looping)):
            for stream in (False, True):
                with self.subTest(app=kind.__name__, stream=stream):
                    app = self.start(kind, self.reopening(base))
                    app.stream = stream
                    for n in (1, 2):
                        app.turn(f"Question {n}?", passage(n))
                        self.clock.at += 3600
                    before = len(self.model.bodies)
                    answer = app.turn("Question 3?", passage(3))
                    self.assertTrue(answer.endswith("."), answer)
                    self.assertEqual(self.live.stats["reopened"], 1)
                    self.assertEqual(
                        self.live.stats["physical_calls"], len(self.model.bodies)
                    )
                    # The provider was asked once more, with the original text as the tool's result.
                    first, second = self.model.bodies[before:]
                    self.assertNotIn("Clause 001 of the agreement", json.dumps(first))
                    self.assertIn("Clause 001 of the agreement", json.dumps(second))
                    self.assertIn("reopen", json.dumps(second["messages"][-2]))
                    # The model is shown the text, not the names parts go by in here.
                    self.assertNotIn(app.thread, json.dumps(second))
                    # The application made one call and saw one answer, with no tool call in it.
                    seen = app.seen[-1]
                    shown = seen["raw"].decode() if "raw" in seen else json.dumps(seen)
                    self.assertNotIn("reopen", shown)
                    self.assertNotIn("tool_use", shown.replace("tool_use_id", ""))
                    self.assertNotIn(
                        "tool_calls", shown.replace('"tool_calls": null', "")
                    )
                    self.assertNotIn("reopen", json.dumps(app.messages))
                    self.assertEqual(
                        [c["kind"] for c in load_calls(self.tmp.name)][-2:],
                        ["answer", "reopen"],
                    )
                    # The conversation goes on as one.
                    self.clock.at += 3600
                    app.turn("Question 4?", passage(4))
                    self.assertEqual(len(load(self.tmp.name)[0][0]["runs"]), 4)

    def test_a_part_the_reply_fetched_back_counts_as_one_it_relied_on(self):
        def script(request):
            texts = [t for t in request["texts"] if NOTE_ASKED not in t]
            if texts[-1].startswith('{"status": "ok"'):
                # The archived text came back. The note still says the reply needed nothing.
                return {"text": "Answer 3.\n<!-- refs: none -->"}
            sent = json.dumps(request["body"])
            if noticed(sent) and texts[-1].endswith("?"):
                return {"tool": ("reopen", {"reference": NOTICE.search(sent).group()})}
            return looping(request)

        app = self.start(ChatApp, script, sample=1.0, notes="inline")
        for n in (1, 2, 3):
            app.turn(f"Question {n}?", passage(n))
            self.clock.at += 3600
        self.assertEqual(self.live.stats["reopened"], 1)
        _, labels = load(self.tmp.name)
        third = next(row for row in labels if row["run"] == 3)
        self.assertEqual(len(third["needs"]), 1)
        self.assertRegex(third["needs"][0][0], r":1:retrieval:1$")

    def test_a_search_that_finds_nothing_says_what_to_try(self):
        seen = []

        def script(request):
            texts = [t for t in request["texts"] if NOTE_ASKED not in t]
            if texts[-1].startswith('{"status"'):
                seen.append(json.loads(texts[-1]))
                return {"text": "Answer."}
            if noticed(json.dumps(request["body"])) and texts[-1].endswith("?"):
                return {"tool": ("reopen", {"reference": "gearbox oil"})}
            return looping(request)

        app = self.start(ChatApp, script)
        for n in (1, 2, 3):
            app.turn(f"Question {n}?", passage(n))
            self.clock.at += 3600
        self.assertEqual(seen[0]["status"], "not_found")
        self.assertIn("other or fewer distinctive words", seen[0]["hint"])

    @staticmethod
    def never_done(times):
        """A model that, for the first `times` questions asked where a notice stands, calls `reopen` until a request comes without one."""
        left = [times]

        def script(request):
            body = request["body"]
            last = [
                m for m in body["messages"] if NOTE_ASKED not in str(m.get("content"))
            ][-1]
            sent = json.dumps(body)
            if noticed(sent) and "reopen" in json.dumps(body.get("tools")):
                # A cache mark turns the question's text into a list of one text block.
                said = last.get("content")
                said = (
                    said
                    if isinstance(said, str)
                    else "".join(p.get("text", "") for p in said or ())
                )
                asked = last["role"] == "user" and said.endswith("?")
                if asked and left[0]:
                    left[0] -= 1
                    left.append("fetching")
                if left[-1] == "fetching":
                    return {
                        "tool": ("reopen", {"reference": NOTICE.search(sent).group()})
                    }
            if left[-1] == "fetching":
                # The request came as the application wrote it: nothing to fetch any more.
                left.append("done")
            return looping(request)

        return script

    def test_a_model_that_goes_on_fetching_is_asked_as_the_application_wrote_it(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                app = self.start(ChatApp, self.never_done(1))
                app.stream = stream
                self.play(app, 4)
                # Three fetches were answered. The fourth made it send the application's own request.
                self.assertEqual(self.live.stats["reopened"], 3)
                self.assertEqual(self.live.stats["fell_back"], 1)
                self.assertEqual(self.live.stats["stood_down"], 0)
                written = [b for b in self.model.bodies if not noticed(b)]
                self.assertNotIn("reopen", json.dumps(written))
                self.assertNotIn("reopen", json.dumps(app.messages))
                kinds = [c["kind"] for c in load_calls(self.tmp.name) if c["turn"] == 3]
                self.assertEqual(
                    kinds, ["answer", "reopen", "reopen", "reopen", "retry", "answer"]
                )
                # The policy goes on being applied to the turns after it.
                self.assertTrue(noticed(self.model.bodies[-1]))

    def test_a_conversation_that_needs_this_twice_is_left_alone(self):
        app = self.start(ChatApp, self.never_done(2))
        self.play(app, 5)
        self.assertEqual(self.live.stats["fell_back"], 2)
        self.assertEqual(self.live.stats["stood_down"], 1)
        # From then on its requests go out as the application writes them.
        self.assertFalse(noticed(self.model.bodies[-1]))
        self.assertEqual(len(load(self.tmp.name)[0][0]["runs"]), 5)

    def test_an_empty_reply_to_a_changed_request_is_asked_again_as_written(self):
        def script(request):
            made = looping(request)
            if noticed(json.dumps(request["body"])) and not made.get("tool"):
                return {"text": ""}
            return made

        app = self.start(ChatApp, script)
        self.play(app, 3)
        self.assertEqual(self.live.stats["fell_back"], 1)
        self.assertEqual(self.live.stats["stood_down"], 0)

    def test_an_empty_reply_under_a_widened_schema_is_asked_as_written(self):
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        }

        def script(request):
            given = request["body"]["response_format"]["json_schema"]["schema"]
            # Nothing comes back for a request with the wider schema, which carries no note here.
            return (
                {"text": ""}
                if notes.KEY in given["properties"]
                else {"text": '{"answer": "ok"}'}
            )

        clock = Clock(1_975_000_000.0)
        model = FakeModel(script, clock=clock)
        live = Live(
            record=self.tmp_dir(),
            clock=clock,
            sample=0.01,
            notes="inline",
            salt="never",
        )
        body = {
            "model": "gpt-6-luna",
            "messages": [{"role": "user", "content": "Question 1?"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "a", "schema": schema},
            },
        }
        result = live.exchange("/v1/chat/completions", body, model.send(), thread="w")
        # A first turn is never asked, so the schema was only widened: the empty reply was not
        # the note's doing, and the application's own request went out instead.
        self.assertEqual(
            result.json["choices"][0]["message"]["content"], '{"answer": "ok"}'
        )
        self.assertEqual(model.bodies[-1], body)
        self.assertEqual(live.stats["fell_back"], 1)

    def test_an_answer_that_says_nothing_still_ends_its_turn(self):
        def script(request):
            made = looping(request)
            return {"text": ""} if made["text"] == "Answer 2." else made

        clock = Clock(1_985_000_000.0)
        model = FakeModel(script, clock=clock)
        live = Live(record=self.tmp_dir(), clock=clock)
        app = ChatApp(live, model)
        said = [app.turn(f"Question {n}?", passage(n)) or "" for n in (1, 2, 3)]
        self.assertEqual(said, ["Answer 1.", "", "Answer 3."])
        # It is one conversation of three turns, recognized by what it has said, silence included.
        self.assertEqual(live.stats["turns"], 3)
        threads, _ = load(live.recorder.path)
        self.assertEqual([len(t["runs"]) for t in threads], [3])

    def tmp_dir(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return tmp.name

    def test_a_request_the_provider_refuses_with_the_policy_goes_out_as_the_application_wrote_it(
        self,
    ):
        def strict(request):
            if "reopen" in json.dumps(request["body"].get("tools")):
                return {"status": 400, "error": "unknown tool"}
            return looping(request)

        app = self.start(ChatApp, strict)
        self.play(app, 3)
        self.assertEqual(self.live.stats["policy_refused"], 1)
        # One refusal, and from then on this conversation is only recorded.
        self.assertEqual(len(self.model.bodies), 7)
        self.assertEqual(self.live.stats["physical_calls"], 7)
        self.assertEqual(self.model.bodies[-1]["messages"], app.messages[:-1])
        self.assertEqual(len(load(self.tmp.name)[0][0]["runs"]), 3)


class PingTests(unittest.TestCase):
    def test_a_due_ping_reads_the_cache_and_adds_the_answer(self):
        threads = []
        for i in range(4):
            runs = []
            for n in range(1, 7):
                at = 1_780_000_000 + n * 400
                runs.append(
                    {
                        "started_at": at,
                        "ended_at": at + 5,
                        "input": "Next?",
                        "retrievals": [passage(n)],
                        "output": "Done.",
                    }
                )
            threads.append({"thread_id": f"p{i}", "runs": runs})
        policy = compache.fit(
            threads,
            model="claude-sonnet-5-5",
            system_prompt=SYSTEM,
            share_headers=False,
            lifetimes=(),
        )
        self.assertGreater(policy.max_pings, 0)
        for kind in (ChatApp, ClaudeApp):
            with self.subTest(app=kind.__name__), tempfile.TemporaryDirectory() as tmp:
                clock = Clock(1_795_000_000.0 + (kind is ClaudeApp) * 1e6)
                model = FakeModel(
                    looping if kind is ChatApp else claude_looping, clock=clock
                )
                live = Live(policy, record=tmp, clock=clock)
                app = kind(
                    live,
                    model,
                    thread=f"ping-{kind.__name__}",
                    **({"name": "claude-sonnet-5-5"} if kind is ChatApp else {}),
                )
                app.turn("Question 1?", passage(1))
                due = live.next_ping_at()
                self.assertIsNotNone(due)
                self.assertEqual(live.tick(), 0)
                clock.at = due
                self.assertEqual(live.tick(), 1)
                ping = model.bodies[-1]
                self.assertEqual(ping["max_tokens"], 1)
                self.assertNotIn("stream", ping)
                last = ping["messages"][-1]
                self.assertEqual((last["role"], last["content"]), ("user", "."))
                self.assertIn("Answer 1.", json.dumps(ping["messages"][-2]))
                self.assertIn("cache_control", json.dumps(ping["messages"][-2]))
                call = load_calls(tmp)[-1]
                self.assertEqual(call["kind"], "ping")
                # It read what the answer's request had left, and wrote the answer after it.
                self.assertGreater(call["usage"]["cache_read"], 1000)
                self.assertLess(call["usage"]["cache_write"], 100)
                # The user returns after the first lifetime would have lapsed, and finds the cache warm.
                clock.at += 200
                app.turn("Question 2?", passage(2))
                first = [c for c in load_calls(tmp) if c["turn"] == 2][0]
                self.assertGreater(first["usage"]["cache_read"], 1000)
                self.assertEqual(live.stats["pings"], 1)
                self.assertEqual(live.stats["physical_calls"], len(model.bodies))
        # One thread sends a Live's pings, however many clients share it.
        shared = Live(policy)
        start_pings(shared)
        first = shared.pinger
        self.addCleanup(first.stop)
        start_pings(shared)
        self.assertIs(shared.pinger, first)
        for quiet in (Live(), Live(fitted())):
            start_pings(quiet)
            self.assertIsNone(quiet.pinger)

    def test_a_conversation_stood_down_while_the_next_ping_is_looked_for_is_passed_over(
        self,
    ):
        clock = Clock(1_955_000_000.0)
        live = Live(pinging(), clock=clock)
        app = ClaudeApp(live, FakeModel(claude_looping, clock=clock), thread="t")
        app.turn("Question 1?", passage(1))
        self.assertIsNotNone(live.next_ping_at())
        may_ping = Live._may_ping

        def then_stood_down(conversation):
            # A request in another thread stands the conversation down right after the check.
            found = may_ping(conversation)
            conversation.session = None
            return found

        with mock.patch.object(Live, "_may_ping", staticmethod(then_stood_down)):
            self.assertIsNone(live.next_ping_at())


def wire_marks(body) -> list:
    """Where a request's cache marks stand."""
    return wire._marks(body)


def pinging():
    """A policy for users who are back after the cache would have expired: one ping keeps it."""
    threads = []
    for i in range(4):
        runs = []
        for n in range(1, 7):
            at = 1_780_000_000 + n * 400
            runs.append(
                {
                    "started_at": at,
                    "ended_at": at + 5,
                    "input": "Next?",
                    "retrievals": [passage(n)],
                    "output": "Done.",
                }
            )
        threads.append({"thread_id": f"p{i}", "runs": runs})
    return compache.fit(
        threads,
        model="claude-sonnet-5-5",
        system_prompt=SYSTEM,
        share_headers=False,
        lifetimes=(),
    )


class StableCacheTests(unittest.TestCase):
    """A ping goes out only where the request after it will read what it kept warm.

    Every request is hashed as the provider's cache reads it. An application whose request
    begins with all that its request before had left in the cache sends its conversation again
    as it stood, and its cache holds.
    """

    @classmethod
    def setUpClass(cls):
        cls.policy = pinging()

    def setUp(self):
        self.assertEqual(self.policy.max_pings, 1)
        self.clock = Clock(1_840_000_000.0)
        self.model = FakeModel(claude_looping, clock=self.clock)
        self.live = Live(self.policy, clock=self.clock)

    def app(self, thread, **more):
        app = ClaudeApp(self.live, self.model, thread=thread)
        vars(app).update(more)
        return app

    def away(self, seconds=400) -> int:
        """Let a user be away for a while. Returns how many pings went out meanwhile."""
        sent, until = len(self.model.bodies), self.clock.at + seconds
        for _ in range(10):
            due = self.live.next_ping_at()
            if due is None or due > until:
                break
            self.clock.at = max(self.clock.at, due)
            self.live.tick()
        self.clock.at = until
        return len(self.model.bodies) - sent

    def test_instructions_that_change_with_every_turn_get_no_ping(self):
        app, sent = self.app("clock"), []
        with self.assertLogs("compache", "WARNING") as logged:
            for n in range(1, 4):
                app.system = f"{SYSTEM} It is {self.clock.at:.0f} now."
                app.turn(f"Question {n}?", passage(n))
                sent.append(self.away())
        # After its first turn nothing had shown yet that its instructions change, so its cache
        # counted as holding and got its ping.
        self.assertEqual(sent, [1, 0, 0])
        self.assertEqual(self.live.stats["pings"], 1)
        self.assertEqual(self.live.stats["pings_held"], 2)
        told = [line for line in logged.output if "held back" in line]
        self.assertEqual(len(told), 1, "said once")
        self.assertIn("the instructions changed", told[0])
        # From the turn on that begins as the one before it, its pings are back.
        for n in range(4, 6):
            app.turn(f"Question {n}?", passage(n))
            sent.append(self.away())
        self.assertEqual(sent[3:], [1, 1])
        self.assertEqual(self.live.stats["pings_held"], 2)
        # And the turn after a ping reads what it kept.
        usage = app.seen[-2]["usage"]
        self.assertGreater(usage["cache_read_input_tokens"], 1000)

    def test_a_tool_list_that_changes_once_costs_the_pings_of_one_wait(self):
        app, sent = self.app("tools"), []
        with self.assertLogs("compache", "WARNING") as logged:
            for n in range(1, 6):
                if n == 3:
                    app.tools = [
                        CLAUDE_SEARCH,
                        {**CLAUDE_SEARCH, "name": "search_more"},
                    ]
                app.turn(f"Question {n}?", passage(n))
                sent.append(self.away())
        self.assertEqual(sent, [1, 1, 0, 1, 1])
        self.assertEqual(self.live.stats["pings_held"], 1)
        self.assertIn("the tools changed", logged.output[0])

    def test_a_new_conversation_goes_by_those_that_opened_as_it_does(self):
        other = [{**CLAUDE_SEARCH, "name": "look_up"}]
        steady = self.app("steady-1")
        for n in range(1, 3):
            steady.turn(f"Question {n}?", passage(n))
            self.assertEqual(self.away(), 1)
        shifting = self.app("shifting-1", tools=other)
        with self.assertLogs("compache", "WARNING"):
            for n in range(1, 3):
                shifting.system = f"{SYSTEM} It is {self.clock.at:.0f} now."
                shifting.turn(f"Question {n}?", passage(n + 10))
                self.away()
        held = self.live.stats["pings_held"]
        self.assertEqual(held, 1)
        # One that opens as the steady one did has its ping from its first turn on.
        again = self.app("steady-2")
        again.turn("Question 1?", passage(21))
        self.assertEqual(self.away(), 1)
        # One with the tools of the other, and instructions never seen, has none.
        late = self.app("shifting-2", tools=other, system=f"{SYSTEM} It is later now.")
        late.turn("Question 1?", passage(31))
        self.assertEqual(self.away(), 0)
        self.assertEqual(self.live.stats["pings_held"], held + 1)
        # One that opens like nothing before goes by the last that was seen of its model.
        new = self.app(
            "new", tools=[{**CLAUDE_SEARCH, "name": "find"}], system="Answer."
        )
        new.turn("Question 1?", passage(41))
        self.assertEqual(self.away(), 0)
        # And by itself as soon as it has shown how it returns.
        new.turn("Question 2?", passage(42))
        self.assertEqual(self.away(), 1)

    def test_a_ping_goes_out_only_as_the_request_before_it_went_out(self):
        app = self.app("as-sent")
        app.turn("Question 1?", passage(1))
        (conversation,) = self.live.conversations()
        dialect, plain, answer, send = conversation.last
        conversation.last = dialect, {**plain, "system": "Other words."}, answer, send
        with self.assertLogs("compache", "WARNING") as logged:
            self.assertEqual(self.away(), 0)
        self.assertIn("did not begin as the request it follows", logged.output[0])
        self.assertEqual(self.live.stats["pings_held"], 1)
        # The next turn is none the worse for it.
        app.turn("Question 2?", passage(2))
        self.assertEqual(self.away(), 1)

    def test_where_only_the_instructions_are_marked_the_conversation_is_cached_too(
        self,
    ):
        mark = {"type": "ephemeral"}
        app = self.app(
            "marked", system=[{"type": "text", "text": SYSTEM, "cache_control": mark}]
        )
        for n in range(1, 4):
            app.turn(f"Question {n}?", passage(n))
            self.assertEqual(self.away(), 1)
        self.assertEqual(self.live.stats["pings_held"], 0)
        # Its own mark is as it was, and a return reads what the ping before it kept.
        sent = self.model.bodies[-2]
        self.assertEqual(sent["system"][0]["cache_control"], mark)
        self.assertIn("cache_control", sent["messages"][-1]["content"][-1])
        self.assertGreater(app.seen[-2]["usage"]["cache_read_input_tokens"], 1000)
        # And it is held to what it sent like any other.
        with self.assertLogs("compache", "WARNING") as logged:
            app.system = [{**app.system[0], "text": f"{SYSTEM} Be brief."}]
            app.turn("Question 4?", passage(4))
            self.assertEqual(self.away(), 0)
        self.assertIn("the instructions changed", logged.output[0])

    def test_where_marks_leave_no_room_no_ping_writes_the_conversation(self):
        mark = {"type": "ephemeral"}
        block = {"type": "text", "text": SYSTEM, "cache_control": mark}
        app = self.app(
            "full",
            system=[block, block, block],
            tools=[{**CLAUDE_SEARCH, "cache_control": mark}],
        )
        with self.assertLogs("compache", "WARNING") as logged:
            for n in range(1, 4):
                app.turn(f"Question {n}?", passage(n))
                self.assertEqual(self.away(), 0)
        self.assertIn("leave no room for one more", logged.output[0])
        self.assertEqual(self.live.stats["pings_held"], 3)
        # What its own marks hold is cached, and nothing of the conversation ever is.
        written = [reply["usage"]["cache_creation_input_tokens"] for reply in app.seen]
        self.assertEqual(max(written), written[0])
        self.assertLess(written[0], 200)
        self.assertEqual(len(wire_marks(self.model.bodies[-1])), 4)

    def test_an_application_that_uses_all_four_marks_has_its_pings_with_those(self):
        """One of them within its conversation: that is cached its way, and a ping adds none."""
        mark = {"type": "ephemeral"}
        block = {"type": "text", "text": SYSTEM, "cache_control": mark}
        app = self.app("four", system=[block, block, block])
        for n in range(1, 4):
            # Its fourth mark moves on to the question it asks now.
            app.messages = unmarked(app.messages)
            question = {"type": "text", "text": f"Question {n}?", "cache_control": mark}
            app.turn([question], passage(n))
            self.assertEqual(self.away(), 1)
            self.assertEqual(len(wire_marks(self.model.bodies[-1])), 4)
        self.assertEqual(self.model.refused, 0)
        self.assertEqual(self.live.stats["pings_held"], 0)
        # A return reads what the ping before it kept.
        self.assertGreater(app.seen[-2]["usage"]["cache_read_input_tokens"], 1000)

    def test_an_application_that_marks_its_conversation_is_held_to_what_it_marked(
        self,
    ):
        """One that marks its question, and cuts down what a tool returned once it has gone on."""

        def searching_twice(request):
            found = 0
            for message in reversed(request["body"]["messages"]):
                content = message["content"]
                if isinstance(content, str) or content[0]["type"] == "text":
                    break
                found += message["role"] == "user"
            if found < 2:
                return {"text": "", "tool": ("search_docs", {"query": f"q{found}"})}
            return {"text": "Answer."}

        self.model.script = searching_twice
        mark = {"type": "ephemeral"}
        app = self.app("own")
        question = {
            "type": "text",
            "text": f"Question? {passage(0)}",
            "cache_control": mark,
        }
        app.messages.append({"role": "user", "content": [question]})
        while True:
            content, stop = app.call()
            app.messages.append({"role": "assistant", "content": content})
            if stop != "tool_use":
                break
            for message in app.messages:
                for block in message["content"]:
                    if block["type"] == "tool_result":
                        block["content"] = block["content"][:200]
            calls = [block for block in content if block["type"] == "tool_use"]
            found = passage(len(app.messages))
            results = [
                {"type": "tool_result", "tool_use_id": call["id"], "content": found}
                for call in calls
            ]
            app.messages.append({"role": "user", "content": results})
        self.assertEqual(len(self.model.bodies), 3)
        # Its requests leave with its own mark, which holds them up to its question. Ours goes
        # behind it once, before it has shown that it rewrites what its tools returned, and
        # not after.
        own = ("messages", 0, "content", 0)
        first, second, third = map(wire_marks, self.model.bodies)
        self.assertEqual((first, third), ([own], [own]))
        self.assertEqual(second, [own, ("messages", 2, "content", 0)])
        (conversation,) = self.live.conversations()
        self.assertTrue(conversation.rewrites)
        # What it changed stood behind its own mark: it is held to what that holds.
        self.assertTrue(conversation.within)
        with self.assertNoLogs("compache", "WARNING"):
            self.assertEqual(self.away(), 1)
        self.assertEqual(self.live.stats["pings"], 1)
        self.assertEqual(self.live.stats["pings_held"], 0)

    def test_the_stand_in_caches_what_instructions_and_tools_are_marked_up_to(self):
        """As Anthropic's API does: a mark on them holds what opens the request for every conversation."""
        mark = {"type": "ephemeral"}
        send = self.model.send("/v1/messages")
        system = [{"type": "text", "text": "Keep to the agreement. " * 300}]

        def usage(question, system, tools=(), end=False):
            said = {"type": "text", "text": question * 50}
            if end:
                said["cache_control"] = mark
            body = {
                "model": "claude-sonnet-5-5",
                "max_tokens": 10,
                "system": system,
                "tools": list(tools),
                "messages": [{"role": "user", "content": [said]}],
            }
            got = send(body).json["usage"]
            return [
                got[key]
                for key in (
                    "cache_read_input_tokens",
                    "cache_creation_input_tokens",
                    "input_tokens",
                )
            ]

        # Nothing marked, nothing cached.
        self.assertEqual(usage("One. ", system)[:2], [0, 0])
        marked = [{**system[0], "cache_control": mark}]
        read, wrote, fresh = usage("Two. ", marked)
        self.assertEqual(read, 0)
        self.assertGreater(wrote, 1000)
        self.assertLess(fresh, 100)
        # Another conversation behind the same instructions reads them, and pays for the rest.
        read, nothing, fresh = usage("Three. ", marked)
        self.assertEqual((read, nothing), (wrote, 0))
        self.assertLess(fresh, 100)
        # With the end marked too, the rest is written behind what is read.
        read, more, nothing = usage("Four. ", marked, end=True)
        self.assertEqual((read, nothing), (wrote, 0))
        self.assertGreater(more, 50)
        # A mark on the last tool holds the tools, which come first: not the instructions behind them.
        described = {**CLAUDE_SEARCH, "description": "Search the documents. " * 100}
        tools = [{**described, "cache_control": mark}]
        self.assertEqual(usage("Five. ", system, tools)[0], 0)
        read = usage("Six. ", system, tools)[0]
        self.assertGreater(read, 200)
        self.assertLess(read, wrote)

    def test_marks_are_counted_one_by_one_where_a_message_holds_several(self):
        """Claude over Chat Completions: the instructions are a message, which may hold four."""
        mark = {"type": "ephemeral"}
        block = {"type": "text", "text": SYSTEM, "cache_control": mark}
        for held, pings in ((1, 1), (3, 1), (4, 0)):
            with self.subTest(marks=held):
                model = self.model = FakeModel(looping, clock=self.clock)
                live = self.live = Live(self.policy, clock=self.clock)
                app = ChatApp(live, model, thread="chat", name="claude-sonnet-5-5")
                app.messages = [{"role": "system", "content": [block] * held}]
                said = self.assertNoLogs if pings else self.assertLogs
                with said("compache", "WARNING") as logged:
                    for n in range(1, 4):
                        app.turn(f"Question {n}?", passage(n))
                        self.assertEqual(self.away(), pings)
                self.assertEqual(live.stats["pings_held"], 3 * (1 - pings))
                sent = json.dumps(model.bodies[-1]["messages"][1:])
                self.assertEqual(sent.count('"cache_control"'), pings)
                self.assertEqual(model.bodies[-1]["messages"][0], app.messages[0])
                if pings:
                    self.assertGreater(live.tokens["cache_read"], 1000)
                else:
                    self.assertEqual(len(logged.output), 1)
                    self.assertIn("leave no room for one more", logged.output[0])

    def test_a_ping_asks_for_the_schema_its_request_went_out_with(self):
        """A note may ride in a reply as a property of the application's own JSON schema."""
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        asked = {"name": "answer", "strict": True, "schema": schema}

        def script(request):
            wanted = request["body"]["response_format"]["json_schema"]["schema"]
            said = {key: "none" for key in wanted["properties"]}
            return {"text": json.dumps({**said, "answer": f"Answer {request['n']}."})}

        model = FakeModel(script, clock=self.clock)
        with tempfile.TemporaryDirectory() as tmp:
            live = Live(
                self.policy, record=tmp, sample=1.0, notes="inline", clock=self.clock
            )
            self.live, self.model = live, model
            messages = [{"role": "system", "content": SYSTEM}]
            for n in range(1, 4):
                messages.append(
                    {"role": "user", "content": f"Question {n}? {passage(n)}"}
                )
                body = {
                    "model": "gpt-6-luna",
                    "messages": list(messages),
                    "response_format": {"type": "json_schema", "json_schema": asked},
                }
                reply = live.exchange(
                    "/v1/chat/completions", body, model.send(), thread="schema"
                ).json
                said = reply["choices"][0]["message"]["content"]
                self.assertEqual(list(json.loads(said)), ["answer"])
                messages.append({"role": "assistant", "content": said})
                sent = model.bodies[-1]["response_format"]
                self.assertNotEqual(sent, body["response_format"])
                self.assertEqual(self.away(), 1)
                self.assertEqual(model.bodies[-1]["response_format"], sent)
            self.assertEqual(live.stats["pings_held"], 0)
            self.assertGreater(live.tokens["cache_read"], 1000)

    def test_a_conversation_whose_ping_was_held_back_is_let_go_like_any_other(self):
        app = self.app("left")
        with self.assertLogs("compache", "WARNING"):
            for n in range(1, 3):
                app.system = f"{SYSTEM} It is {self.clock.at:.0f} now."
                app.turn(f"Question {n}?", passage(n))
                self.away()
        self.assertEqual(self.live.stats["pings_held"], 1)
        self.assertIsNone(self.live.next_ping_at())
        self.assertEqual(self.live._warm, {})
        # Nobody goes on with it for hours: the next request of another finds it gone.
        self.clock.at += 3 * 3600
        self.app("other").turn("Question 1?", passage(9))
        self.assertEqual({c.named for c in self.live.conversations()}, {"other"})

    def test_a_policy_without_pings_hashes_nothing(self):
        live = Live(fitted(), clock=self.clock)
        app = ClaudeApp(live, self.model, thread="quiet")
        app.turn("Question 1?", passage(1))
        (conversation,) = live.conversations()
        self.assertIsNone(conversation.written)
        self.assertIsNone(live.next_ping_at())


def steady():
    """A policy for users who are back before the cache expires: nothing is cut and no ping is sent."""
    threads = []
    for i in range(4):
        runs = []
        for n in range(1, 7):
            at = 1_780_000_000 + n * 60
            runs.append(
                {
                    "started_at": at,
                    "ended_at": at + 5,
                    "input": "Next?",
                    "retrievals": [passage(n)],
                    "output": "Done.",
                }
            )
        threads.append({"thread_id": f"s{i}", "runs": runs})
    return compache.fit(
        threads,
        model="claude-sonnet-5-5",
        system_prompt=SYSTEM,
        share_headers=False,
        lifetimes=(),
    )


class OwnWayTests(unittest.TestCase):
    """An application that marks its conversation itself, and where a mark of ours goes behind its own.

    What stands behind its last mark may be there for one request only, so its way is kept.
    What a turn's tools returned is sent again with the next call: while they run the end is
    marked too, where that is read even if the call is the turn's last.
    """

    MARK = {"type": "ephemeral"}

    @classmethod
    def setUpClass(cls):
        cls.steady, cls.pinging = steady(), pinging()

    def setUp(self):
        self.assertEqual((self.steady.max_pings, self.pinging.max_pings), (0, 1))
        self.clock = Clock(1_840_000_000.0)
        self.model = FakeModel(claude_looping, clock=self.clock)

    def asks(self, app, n, found=None, forgets=False):
        """A turn of an application that marks the question it asks, and no other any more."""
        app.messages = unmarked(app.messages)
        if forgets:
            # What its tools returned is gone once a turn is answered.
            app.messages = [
                message
                for message in app.messages
                if {block["type"] for block in message["content"]} == {"text"}
            ]
        asked = {"type": "text", "text": f"Question {n}?", "cache_control": self.MARK}
        before = len(self.model.bodies)
        app.turn([asked], found or passage(n))
        return self.model.bodies[before:]

    def places(self, body) -> list:
        """Which messages of a request hold a cache mark, counted from its end."""
        return [path[1] - len(body["messages"]) for path in wire_marks(body)]

    def away(self, live, seconds=400) -> int:
        sent, until = len(self.model.bodies), self.clock.at + seconds
        for _ in range(10):
            due = live.next_ping_at()
            if due is None or due > until:
                break
            self.clock.at = max(self.clock.at, due)
            live.tick()
        self.clock.at = until
        return len(self.model.bodies) - sent

    def test_while_a_turn_s_tools_run_the_end_is_marked_behind_its_own(self):
        live = Live(self.steady, clock=self.clock)
        app = ClaudeApp(live, self.model, thread="asks")
        with self.assertLogs("compache", "WARNING") as logged:
            opened, went_on = zip(*(self.asks(app, n) for n in range(1, 5)))
        # Its question stands at the end of the request that opens a turn, with its own mark.
        self.assertEqual([self.places(body) for body in opened], [[-1]] * 4)
        # In its first turn nothing says that it keeps what its tools returned, and no ping
        # would read it. From then on its conversation shows that it does.
        self.assertEqual(
            [self.places(body) for body in went_on],
            [[-3], [-3, -1], [-3, -1], [-3, -1]],
        )
        for body in went_on[1:]:
            ours = body["messages"][-1]["content"][-1]["cache_control"]
            self.assertEqual(ours, {"type": "ephemeral"})
            self.assertEqual(
                body["messages"][-3]["content"][0]["cache_control"], self.MARK
            )
        self.assertEqual(self.model.refused, 0)
        # So the next turn reads what the tools returned, and only writes what was said since.
        wrote = [
            reply["usage"]["cache_creation_input_tokens"] for reply in app.seen[::2]
        ]
        self.assertGreater(wrote[1], 1000)
        self.assertLess(max(wrote[2:]), 100)
        # The one return that found nothing of the turn before it is said once.
        self.assertEqual(len(logged.output), 1)
        self.assertIn("on_time_cache_miss", logged.output[0])

    def test_with_a_policy_that_pings_it_is_marked_from_the_first_turn_on(self):
        """The ping after a turn then reads what its tools returned, and does not write it."""
        live = Live(self.pinging, clock=self.clock)
        app = ClaudeApp(live, self.model, thread="asks")
        for n in range(1, 4):
            opened, went_on = self.asks(app, n)
            self.assertEqual(
                (self.places(opened), self.places(went_on)), ([-1], [-3, -1])
            )
            written = live.tokens["cache_write"]
            self.assertEqual(self.away(live), 1)
            self.assertLess(live.tokens["cache_write"] - written, 100)
        self.assertEqual((live.stats["pings"], live.stats["pings_held"]), (3, 0))
        self.assertEqual(self.model.refused, 0)

    def test_one_that_forgets_what_its_tools_returned_keeps_its_own_way(self):
        live = Live(self.steady, clock=self.clock)
        app = ClaudeApp(live, self.model, thread="forgets")
        for n in range(1, 5):
            opened, went_on = self.asks(app, n, forgets=True)
            self.assertEqual((self.places(opened), self.places(went_on)), ([-1], [-3]))
            self.assertEqual(went_on["messages"], app.messages[:-1])

    def test_a_name_keeps_what_its_application_was_seen_to_rewrite(self):
        """One that cuts down what its tools returned once it has gone on, over two turns.

        Its history changes in the middle of a turn, so the turn goes on as a conversation met
        anew. Under the same name it is known to rewrite what its tools return.
        """
        live = Live(self.pinging, clock=self.clock)
        self.model.script = lambda request: (
            {"text": "", "tool": ("search_docs", {"query": "q"})}
            if sum(m["role"] == "user" for m in request["body"]["messages"]) % 3
            else {"text": "Answer."}
        )
        app = ClaudeApp(live, self.model, thread="cuts")
        marks = []
        for n in range(1, 3):
            app.messages = unmarked(app.messages)
            asked = {
                "type": "text",
                "text": f"Question {n}?",
                "cache_control": self.MARK,
            }
            app.messages.append({"role": "user", "content": [asked]})
            while True:
                content, stop = app.call()
                marks.append(len(wire_marks(self.model.bodies[-1])))
                app.messages.append({"role": "assistant", "content": content})
                if stop != "tool_use":
                    break
                for message in app.messages:
                    for block in message["content"]:
                        if block["type"] == "tool_result":
                            block["content"] = block["content"][:200]
                calls = [b for b in content if b["type"] == "tool_use"]
                results = [
                    {
                        "type": "tool_result",
                        "tool_use_id": b["id"],
                        "content": passage(n),
                    }
                    for b in calls
                ]
                app.messages.append({"role": "user", "content": results})
            self.assertEqual(self.away(live), 1)
        # One mark of ours behind its own, before it was seen to rewrite: none after that.
        self.assertEqual(marks, [1, 2, 1, 1, 1, 1])
        self.assertGreater(len(live.conversations()), 1)
        self.assertTrue(all(c.rewrites for c in live.conversations()))
        # It rewrote what its tools returned, not the question it asked.
        self.assertFalse(any(c.asks_anew for c in live.conversations()))
        self.assertEqual((live.stats["pings"], live.stats["pings_held"]), (2, 0))

    def test_what_it_adds_to_a_question_for_one_request_is_not_marked(self):
        """One that attaches what it found to its question, and keeps the question alone."""
        live = Live(self.pinging, clock=self.clock)
        self.model.script = lambda request: {"text": "It says thirty days. " * 400}
        said, pings, read = [], [], []
        with self.assertLogs("compache", "WARNING") as logged:
            for n in range(1, 6):
                found = {"type": "text", "media_type": "text/plain", "data": passage(n)}
                asked = {"type": "text", "text": f"Question {n}?"}
                held = copy.deepcopy(said)
                if held:
                    # Its own mark stands on what it sends again: all up to its last answer.
                    held[-1]["content"][-1]["cache_control"] = self.MARK
                attached = [{"type": "document", "source": found}, asked]
                body = {
                    "model": "claude-sonnet-5-5",
                    "max_tokens": 1024,
                    "system": SYSTEM,
                    "messages": [*held, {"role": "user", "content": attached}],
                }
                send = self.model.send("/v1/messages")
                reply = live.exchange("/v1/messages", body, send, thread="attaches")
                read.append(reply.json["usage"]["cache_read_input_tokens"])
                if held:
                    # Its request leaves as it wrote it: nothing is marked behind its own mark.
                    self.assertEqual(
                        self.model.bodies[-1]["messages"], body["messages"]
                    )
                said.append({"role": "user", "content": [asked]})
                said.append({"role": "assistant", "content": reply.json["content"]})
                pings.append(self.away(live))
        # Its first request holds no mark of its own, and so gets ours at its end.
        self.assertEqual(self.places(self.model.bodies[0]), [-1])
        # What it attached is gone from its next request, which is said once. From then on its
        # pings go by what its own mark holds, which it does send again, and is read.
        self.assertEqual(pings, [1, 0, 1, 1, 1])
        self.assertEqual(len(logged.output), 1)
        self.assertIn("an earlier message changed", logged.output[0])
        self.assertGreater(min(read[3:]), 1000)
        self.assertEqual(len(live.conversations()), 1)


class AsksAnewTests(unittest.TestCase):
    """An application that puts what it found into its latest question, and keeps the question alone.

    Its next request asks the question in other words, so the end of this one is never sent
    again. What stands before the question is, and that is what is marked and kept warm.
    """

    MARK = {"type": "ephemeral"}

    @classmethod
    def setUpClass(cls):
        cls.steady, cls.pinging = steady(), pinging()

    def setUp(self):
        self.clock = Clock(1_840_000_000.0)

        def answering(request):
            if request["last"].strip() == ".":
                # A ping asks for one token of output.
                return {"text": "."}
            return {"text": "It says the supplier carries the cost. " * 20}

        self.model = FakeModel(answering, clock=self.clock)

    def chat(self, live, thread="anew", turns=4, marks=True, away=400):
        """Its turns, each a request and what pings followed it."""
        said, played = [], []
        system = [{"type": "text", "text": f"{SYSTEM} " + "Keep to it. " * 300}]
        if marks:
            system[0]["cache_control"] = self.MARK
        for n in range(1, turns + 1):
            asked = f"Question {n}?"
            body = {
                "model": "claude-sonnet-5-5",
                "max_tokens": 1024,
                "system": system,
                "messages": [
                    *copy.deepcopy(said),
                    {"role": "user", "content": f"{passage(n)}\n\n{asked}"},
                ],
            }
            if live is None:
                reply = self.model.send("/v1/messages")(body).json
            else:
                send = self.model.send("/v1/messages")
                reply = live.exchange("/v1/messages", body, send, thread=thread).json
            sent = len(self.model.bodies)
            said += [
                {"role": "user", "content": asked},
                {"role": "assistant", "content": reply["content"]},
            ]
            until = self.clock.at + away
            for _ in range(10):
                due = None if live is None else live.next_ping_at()
                if due is None or due > until:
                    break
                self.clock.at = max(self.clock.at, due)
                live.tick()
            self.clock.at = until
            played.append((self.model.bodies[sent - 1], self.model.bodies[sent:]))
        return played

    def test_what_stands_before_a_question_asked_anew_is_marked_and_kept_warm(self):
        for thread in ("anew", None):
            with self.subTest(thread=thread):
                self.setUp()
                live = Live(self.pinging, clock=self.clock)
                played = self.chat(live, thread)
                (first, _), *rest = played
                # Its first request ends on a question nothing has shown to be asked anew.
                self.assertEqual(wire_marks(first)[-1][1], len(first["messages"]) - 1)
                for request, pings in rest:
                    # From then on ours stands on the answer before the question.
                    at = len(request["messages"]) - 2
                    self.assertEqual(wire_marks(request)[-1][:2], ("messages", at))
                    self.assertEqual(len(pings), 1)
                    (ping,) = pings
                    # The ping keeps that warm, and leaves out the question with what was found.
                    self.assertEqual(len(ping["messages"]), at + 2)
                    self.assertEqual(
                        ping["messages"][-1], {"role": "user", "content": "."}
                    )
                    self.assertNotIn("Clause", json.dumps(ping["messages"]))
                    self.assertEqual(wire_marks(ping)[-1][:2], ("messages", at))
                self.assertTrue(
                    all(c.asks_anew for c in live.conversations() if c.turns > 1)
                )
                # And the provider is taken to hold its request up to there, not its question.
                latest = max(live.conversations(), key=lambda c: c.at)
                request, _ = played[-1]
                whole = wire.prefix(wire.Anthropic, request, "claude-sonnet-5-5")
                self.assertEqual(latest.written.kept, len(whole.hashes) - 1)
                self.assertEqual(self.model.refused, 0)
                self.assertEqual(live.stats["pings_held"], 0)

    def test_it_costs_less_than_the_application_alone(self):
        """With users back after the cache expired and pings, and back before it without them."""
        usage = []
        real = self.model.messages

        def metered(body, path="/v1/messages", headers=None):
            status, reply = real(body, path, headers)
            usage.append(reply["usage"])
            return status, reply

        def cost():
            return sum(
                u["input_tokens"]
                + 1.25 * u["cache_creation_input_tokens"]
                + 0.1 * u["cache_read_input_tokens"]
                + 5 * u["output_tokens"]
                for u in usage
            )

        self.model.messages = metered
        for policy, away in ((self.pinging, 400), (self.steady, 60)):
            for marks in (True, False):
                with self.subTest(pings=policy.max_pings, marks=marks):
                    usage.clear()
                    self.chat(None, marks=marks, turns=6, away=away)
                    alone = cost()
                    usage.clear()
                    live = Live(policy, clock=self.clock)
                    self.chat(live, marks=marks, turns=6, away=away)
                    self.assertLess(cost(), 0.9 * alone)

    def test_while_its_tools_run_the_question_comes_again_and_is_marked(self):
        """Within a turn its requests send the question as it asked it."""

        def searching(request):
            last = request["body"]["messages"][-1]["content"]
            if request["last"].strip() == ".":
                return {"text": "."}
            if isinstance(last, list) and last[0]["type"] == "tool_result":
                return {"text": "It says the supplier carries the cost. " * 20}
            return {"text": "", "tool": ("search_docs", {"query": "q"})}

        self.model.script = searching
        live = Live(self.pinging, clock=self.clock)
        said = []
        for n in range(1, 4):
            asked = f"Question {n}?"
            turn = [{"role": "user", "content": f"{passage(n)}\n\n{asked}"}]
            while True:
                body = {
                    "model": "claude-sonnet-5-5",
                    "max_tokens": 1024,
                    "system": SYSTEM,
                    "tools": [CLAUDE_SEARCH],
                    "messages": copy.deepcopy([*said, *turn]),
                }
                send = self.model.send("/v1/messages")
                reply = live.exchange("/v1/messages", body, send, thread="tools").json
                sent = self.model.bodies[-1]
                turn.append({"role": "assistant", "content": reply["content"]})
                if reply["stop_reason"] != "tool_use":
                    break
                (call,) = [b for b in reply["content"] if b["type"] == "tool_use"]
                result = {"type": "tool_result", "tool_use_id": call["id"]}
                turn.append({"role": "user", "content": [{**result, "content": "x"}]})
                if n > 1:
                    # The request that opens it is marked before the question.
                    self.assertEqual(wire_marks(sent)[-1][1], len(sent["messages"]) - 2)
            if n > 1:
                # The one that goes on with it, at its end.
                self.assertEqual(wire_marks(sent)[-1][1], len(sent["messages"]) - 1)
            said += [{"role": "user", "content": asked}, turn[-1]]
            self.clock.at += 60
        self.assertTrue(all(c.asks_anew for c in live.conversations() if c.turns > 1))

    def test_without_pings_what_stands_before_it_is_marked_all_the_same(self):
        live = Live(self.steady, clock=self.clock)
        played = self.chat(live, away=60)
        for request, pings in played[1:]:
            self.assertEqual(pings, [])
            at = len(request["messages"]) - 2
            self.assertEqual(wire_marks(request)[-1][:2], ("messages", at))

    def test_a_chat_that_keeps_its_questions_as_asked_is_not_taken_for_one(self):
        live = Live(self.pinging, clock=self.clock)
        app = ClaudeApp(live, self.model, thread="kept")
        for n in range(1, 4):
            app.turn(f"Question {n}?", passage(n))
            self.assertEqual(
                wire_marks(self.model.bodies[-1])[-1][1],
                len(self.model.bodies[-1]["messages"]) - 1,
            )
        self.assertFalse(any(c.asks_anew for c in live.conversations()))


class LifetimeTests(unittest.TestCase):
    """A policy fitted for another cache lifetime than the provider's default asks for it."""

    @staticmethod
    def fit(gap):
        threads, labels = [], []
        for i in range(5):
            runs = []
            for n in range(1, 10):
                at = 1_780_000_000 + n * gap
                runs.append(
                    {
                        "started_at": at,
                        "ended_at": at + 6,
                        "input": "What does the next section say?",
                        "retrievals": [passage(n)],
                        "output": "It says the supplier carries the cost.",
                    }
                )
                needs = [[f"t{i}:{n - 1}:retrieval:1"]] if n > 1 else []
                labels.append({"thread_id": f"t{i}", "run": n, "needs": needs})
            threads.append({"thread_id": f"t{i}", "runs": runs})
        return compache.fit(
            threads,
            labels,
            model="claude-sonnet-5-5",
            system_prompt=SYSTEM,
            share_headers=False,
        )

    @classmethod
    def setUpClass(cls):
        cls.policy = cls.fit(1500)
        cls.started = 0

    def live(self, **options):
        type(self).started += 1
        self.clock = Clock(1_810_000_000.0 + self.started * 1e7)
        self.model = FakeModel(claude_looping, clock=self.clock, ttl=3600)
        fresh = compache.Policy(json.loads(json.dumps(self.policy.artifact)))
        return Live(fresh, clock=self.clock, **options)

    def marks(self, body):
        """Every cache mark in a request, wherever it is."""
        found = []

        def walk(value):
            if isinstance(value, dict):
                if "cache_control" in value:
                    found.append(value["cache_control"])
                for inner in value.values():
                    walk(inner)
            elif isinstance(value, list):
                for inner in value:
                    walk(inner)

        walk(body)
        return found

    def test_requests_ask_for_it(self):
        self.assertEqual(self.policy.cache_lifetime, 3600)
        app = ClaudeApp(self.live(), self.model, thread="lasting")
        for n in range(1, 5):
            app.turn(f"Question {n}?", passage(n))
            self.clock.at += 1500
        hour = {"type": "ephemeral", "ttl": "1h"}
        for body in self.model.bodies:
            self.assertEqual(self.marks(body), [hour])
        # Users are back after 25 minutes and read what the turn before left.
        usage = app.seen[-2]["usage"]
        self.assertGreater(usage["cache_read_input_tokens"], 300)

    def test_the_application_s_own_marks_ask_for_it_too(self):
        # An entry that lives longer may not follow one that lives shorter, so all marks agree.
        live = self.live()
        sent = []

        def send(payload):
            sent.append(payload)
            return self.model.send("/v1/messages")(payload)

        body = {
            "model": "claude-sonnet-5-5",
            "max_tokens": 64,
            "system": [
                {"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": [{"role": "user", "content": "Question 1?"}],
        }
        before = json.dumps(body)
        live.exchange("/v1/messages", body, send, thread="own")
        self.assertEqual(json.dumps(body), before)
        # Its own on its instructions, and ours on the conversation behind them.
        hour = {"type": "ephemeral", "ttl": "1h"}
        self.assertEqual(self.marks(sent[0]), [hour, hour])
        self.assertIn("cache_control", sent[0]["messages"][-1]["content"][-1])

    def test_a_provider_that_refuses_it_is_asked_for_its_default(self):
        def refusing(request):
            if '"ttl"' in json.dumps(request["body"]):
                return {"status": 400, "error": "not supported here"}
            return claude_looping(request)

        # One that keeps retrieved text for a turn, under one-hour entries.
        cut = fitted().artifact
        lasting = compache.Policy(
            {
                **cut,
                "model_spec": self.policy.artifact["model_spec"],
                "standard_spec": cut["model_spec"],
            }
        )
        live = self.live()
        live.policy, self.model.script = lasting, refusing
        app = ClaudeApp(live, self.model, thread="refused")
        with self.assertLogs("compache.live", "WARNING") as said:
            self.assertEqual(app.turn("Question 1?", passage(1)), "Answer 1.")
        self.assertIn("3600 seconds are refused", said.output[0])
        # The same request again, under the default. The policy goes on, and nothing is pinged on
        # the lifetime that was refused.
        self.assertEqual(
            [self.marks(b) for b in self.model.bodies[:2]],
            [[{"type": "ephemeral", "ttl": "1h"}], [{"type": "ephemeral"}]],
        )
        self.assertIsNone(live.next_ping_at())
        # From the next turn on it is planned on the default, as is every other conversation.
        before = len(self.model.bodies)
        for n in range(2, 5):
            self.clock.at += 400
            app.turn(f"Question {n}?", passage(n))
        self.assertNotIn('"ttl"', json.dumps(self.model.bodies[before:]))
        archived = json.dumps(self.model.bodies[-1]).count("You read this in full.")
        self.assertGreater(archived, 0)
        self.assertIsNone(live.policy.cache_lifetime)
        self.assertEqual(live.policy.recipe, lasting.recipe)
        other = ClaudeApp(live, self.model, thread="other")
        other.turn("Question 1?", passage(1))
        stats = {k: live.stats[k] for k in ("retried", "policy_refused", "stood_down")}
        self.assertEqual(stats, {"retried": 1, "policy_refused": 0, "stood_down": 0})

    def test_a_refusal_for_another_reason_changes_no_lifetime(self):
        live = self.live()
        sent = []

        def send(payload):
            sent.append(payload)
            if "cache_control" in json.dumps(payload):
                # What was refused is said back, the lifetime in it.
                return Result(422, raw=json.dumps({"input": payload}).encode())
            return self.model.send("/v1/messages")(payload)

        body = {
            "model": "claude-sonnet-5-5",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Question 1?"}],
        }
        reply = live.exchange("/v1/messages", body, send, thread="refused")
        self.assertEqual((reply.status, len(sent)), (200, 3))
        self.assertIs(sent[-1], body)
        self.assertEqual(live.stats["policy_refused"], 1)
        self.assertEqual(live.policy.cache_lifetime, 3600)

    def test_an_error_that_is_no_answer_changes_no_lifetime(self):
        live = self.live()
        statuses = iter((400, 529))

        def send(payload):
            return Result(next(statuses), json={"error": {"message": "busy"}})

        body = {
            "model": "claude-sonnet-5-5",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Question 1?"}],
        }
        # What the second try says goes to the application, which tries again or not.
        reply = live.exchange("/v1/messages", body, send, thread="busy")
        self.assertEqual(reply.status, 529)
        self.assertEqual(live.policy.cache_lifetime, 3600)
        self.assertEqual(live.stats["stood_down"], 0)

    def test_a_note_and_a_lifetime_may_both_be_refused(self):
        def refusing(request):
            said = json.dumps(request["body"])
            if '"ttl"' in said or NOTE_ASKED in said:
                return {"status": 400, "error": "not supported here"}
            return {"text": "Answer 2."}

        body = {
            "model": "claude-sonnet-5-5",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "Question 1?"},
                {"role": "assistant", "content": "Answer 1."},
                {"role": "user", "content": "Question 2?"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            live = self.live(record=tmp, sample=1.0, notes="inline")
            self.model.script = refusing
            send = self.model.send("/v1/messages")
            reply = live.exchange("/v1/messages", body, send, thread="both")
        self.assertEqual(reply.status, 200)
        # Lifetime and note, then each without the other, then neither: still the policy's request.
        tried = [json.dumps(b) for b in self.model.bodies]
        self.assertEqual(
            [('"ttl"' in said, NOTE_ASKED in said) for said in tried],
            [(True, True), (False, True), (True, False), (False, False)],
        )
        self.assertIsNone(live.policy.cache_lifetime)
        self.assertEqual(live.stats["policy_refused"], 0)

    def test_where_a_request_cannot_ask_for_it_the_default_is_planned(self):
        # Nothing marks a request of the Responses API, so nothing in it can ask for a lifetime.
        live = self.live()
        self.model.script = None
        body = {"model": "claude-sonnet-5-5", "input": "Question 1?"}
        send = self.model.send("/v1/responses")
        live.exchange("/v1/responses", body, send, thread="unmarked")
        conversation = live._latest["unmarked"]
        self.assertIsNone(conversation.session.policy.cache_lifetime)
        self.assertEqual(conversation.session.policy.recipe, self.policy.recipe)
        # The next conversation may be able to.
        self.model.script = claude_looping
        self.assertEqual(live.policy.cache_lifetime, 3600)
        ClaudeApp(live, self.model, thread="marked").turn("Question 1?", passage(1))
        self.assertEqual(live._latest["marked"].session.policy.cache_lifetime, 3600)

    def test_a_policy_for_the_default_caches_the_conversation_for_it(self):
        # An application that asks for an hour by itself, on what its users share and on the conversation.
        hour = {"type": "ephemeral", "ttl": "1h"}
        body = {
            "model": "claude-sonnet-5-5",
            "max_tokens": 64,
            "system": [{"type": "text", "text": SYSTEM, "cache_control": hour}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Question 1?", "cache_control": hour}
                    ],
                }
            ],
        }
        for policy, asked in (
            (self.policy, [hour, hour]),
            (self.policy.at_default_lifetime(), [hour, {"type": "ephemeral"}]),
        ):
            live = self.live()
            live.policy = policy
            live.exchange(
                "/v1/messages", body, self.model.send("/v1/messages"), thread="own"
            )
            self.assertEqual(self.marks(self.model.bodies[0]), asked)

    def test_pings_ask_for_it(self):
        # Users back after 70 minutes, just past the hour: one ping before it is over keeps the cache.
        late = self.fit(4200)
        self.assertEqual((late.cache_lifetime, late.max_pings), (3600, 1))
        live = self.live()
        live.policy = late
        app = ClaudeApp(live, self.model, thread="pinged")
        for n in range(1, 4):
            app.turn(f"Question {n}?", passage(n))
            due = live.next_ping_at()
            # Due shortly before the hour is over, not before the five minutes are.
            self.assertGreater(due, self.clock.at + 3000)
            self.assertLess(due, self.clock.at + 3600)
            self.clock.at = due
            self.assertEqual(live.tick(), 1)
            ping = self.model.bodies[-1]
            self.assertEqual(ping["max_tokens"], 1)
            self.assertEqual(self.marks(ping), [{"type": "ephemeral", "ttl": "1h"}])
            self.clock.at += 700
        # The first call of a turn reads what the ping before it left.
        self.assertGreater(app.seen[-2]["usage"]["cache_read_input_tokens"], 300)

    def test_a_ping_that_waited_for_others_is_judged_by_when_it_goes_out(self):
        live = self.live()
        live.policy = self.fit(4200)
        answer = self.model.send

        def slow(path):
            send = answer(path)

            def taking_its_time(body):
                reply = send(body)
                if body.get("max_tokens") == 1:
                    # The provider takes a minute and a half to answer a ping.
                    self.clock.at += 90
                return reply

            return taking_its_time

        self.model.send = slow
        for k in range(3):
            app = ClaudeApp(live, self.model, thread=f"waiting-{k}")
            app.turn("Question 1?", passage(k + 1))
        # All three fall due at once, 45 seconds before the hour is over.
        self.clock.at = live.next_ping_at()
        # The first is in time. By then the others' caches have expired: a ping would
        # write them again at the price of a write, and keeps nothing warm.
        read = live.tokens["cache_read"]
        self.assertEqual(live.tick(), 1)
        self.assertEqual(live.stats["pings"], 1)
        self.assertIsNone(live.next_ping_at())
        # And the one that went out read what it was sent to keep.
        self.assertGreater(live.tokens["cache_read"] - read, 300)

    def test_without_a_policy_nothing_asks_for_anything(self):
        clock = Clock(1_820_000_000.0)
        model = FakeModel(claude_looping, clock=clock)
        app = ClaudeApp(Live(clock=clock), model, thread="plain")
        app.turn("Question 1?", passage(1))
        self.assertEqual([self.marks(b) for b in model.bodies], [[], []])


class SharedPolicyTests(unittest.TestCase):
    def test_one_policy_in_a_live_of_its_own_for_every_request(self):
        """As a server does that wraps a client in each request it handles."""
        chosen, clock, said = fitted("gpt-6-luna"), Clock(1_800_000_000.0), []
        model = FakeModel(clock=clock)
        for k in range(5):
            said.append({"role": "user", "content": f"Question {k}"})
            live = Live(chosen, clock=clock)
            body = {"model": "gpt-6-luna", "messages": said}
            answered = live.exchange(
                "/v1/chat/completions", body, model.send(), thread="t"
            )
            said.append(answered.json["choices"][0]["message"])
            clock.at += 10
            self.assertEqual(live.stats["stood_down"], 0)

    def test_nothing_is_left_of_sessions_that_are_over(self):
        chosen = fitted("claude-sonnet-5-5")
        usage = {"input_tokens": 100, "output_tokens": 10}
        for n in range(40):
            session = chosen.session("t")
            turn = session.prepare("What now?", [passage(1)], at=1.79e9 + 10 * n)
            session.complete(turn, "This.", at=1.79e9 + 10 * n + 1, usage=usage)
        del session, turn
        gc.collect()
        chosen.session("t").prepare("What now?", [passage(1)], at=1.8e9)
        (count,) = chosen._checker._db.execute(
            "SELECT COUNT(*) FROM compache_cache_guard_v1"
        ).fetchone()
        self.assertLessEqual(count, 1)


class ApartTests(unittest.TestCase):
    def test_a_note_asked_apart_leaves_the_reply_s_request_untouched(self):
        def script(request):
            if NOTE_ASKED in request["last"]:
                return {"text": "<!-- refs: {R1.1} {A1} -->"}
            return looping(request)

        with tempfile.TemporaryDirectory() as tmp:
            model = FakeModel(script)
            live = Live(record=tmp, clock=Clock(), sample=1.0, notes="apart")
            app = ChatApp(live, model, thread="t")
            app.turn("Question 1?", passage(1))
            self.assertEqual(app.turn("Question 2?", passage(2)), "Answer 2.")
            live.drain()
            # The two calls of the turn went out exactly as the application wrote them.
            first, second, asked = model.bodies[-3:]
            self.assertEqual(second["messages"], app.messages[:-1])
            self.assertNotIn(NOTE_ASKED, json.dumps([first, second]))
            # Then one short request of its own: the conversation, the answer, and the question.
            self.assertEqual(asked["messages"][:-2], app.messages[:-1])
            self.assertEqual(
                asked["messages"][-2], {"role": "assistant", "content": "Answer 2."}
            )
            self.assertIn(NOTE_ASKED, asked["messages"][-1]["content"])
            # Room for a model that reasons before it writes its one line.
            self.assertEqual(asked["max_tokens"], 2048)
            name = load(tmp)[0][0]["thread_id"]
            self.assertEqual(
                load(tmp)[1][1]["needs"],
                [[f"{name}:1:retrieval:1", f"{name}:1:output"]],
            )
            self.assertEqual(
                [c["kind"] for c in load_calls(tmp)][-3:], ["answer", "answer", "note"]
            )
            self.assertEqual((live.stats["asked"], live.stats["noted"]), (1, 1))

    def test_an_answer_under_a_schema_is_asked_in_plain_text(self):
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        }

        def script(request):
            if NOTE_ASKED in request["last"]:
                return {"text": "<!-- refs: {Q1} -->"}
            return {"text": '{"answer": "ok"}'}

        with tempfile.TemporaryDirectory() as tmp:
            model = FakeModel(script)
            live = Live(record=tmp, clock=Clock(), sample=1.0)
            messages = []
            for n in (1, 2):
                messages.append({"role": "user", "content": f"Question {n}?"})
                body = {
                    "model": "gpt-6-luna",
                    "messages": list(messages),
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "a", "schema": schema},
                    },
                }
                at = len(model.bodies)
                result = live.exchange(
                    "/v1/chat/completions", body, model.send(), thread="s"
                )
                # The application's request, and its schema, went out as written.
                self.assertEqual(model.bodies[at], body)
                said = result.json["choices"][0]["message"]["content"]
                self.assertEqual(said, '{"answer": "ok"}')
                messages.append({"role": "assistant", "content": said})
                live.drain()
            asked = model.bodies[-1]
            self.assertNotIn("response_format", asked)
            self.assertIn(NOTE_ASKED, asked["messages"][-1]["content"])
            name = load(tmp)[0][0]["thread_id"]
            self.assertEqual(load(tmp)[1][1]["needs"], [[f"{name}:1:input"]])

    def test_a_streamed_reply_of_the_responses_api_is_asked_apart_too(self):
        def script(request):
            if NOTE_ASKED in request["last"]:
                return {"text": "<!-- refs: {Q1} -->"}
            return {"text": f"Answer {request['n']}."}

        with tempfile.TemporaryDirectory() as tmp:
            model = FakeModel(script)
            live = Live(record=tmp, clock=Clock(), sample=1.0)
            items = []
            for n in (1, 2):
                items.append({"role": "user", "content": f"Question {n}?"})
                body = {"model": "gpt-6-luna", "input": list(items), "stream": True}
                result = live.exchange(
                    "/v1/responses", body, model.send("/v1/responses"), thread="r"
                )
                raw = b"".join(result.events)
                # Nothing is put in a reply that streams.
                self.assertNotIn(b"refs", raw)
                self.assertIn(b"response.completed", raw)
                items.append(
                    {"role": "assistant", "content": f"Answer {len(model.bodies)}."}
                )
            live.drain()
            self.assertEqual(live.stats["noted"], 1)
            self.assertNotIn(NOTE_ASKED, json.dumps(model.bodies[:2]))
            self.assertIn(NOTE_ASKED, json.dumps(model.bodies[2]))

    def test_a_path_that_always_streams_is_a_stream_too(self):
        path = "/v1beta/models/gemini-3.5-flash-lite:streamGenerateContent"

        def script(request):
            if NOTE_ASKED in request["last"]:
                return {"text": "<!-- refs: {Q1} -->"}
            return {"text": f"Answer {request['n']}."}

        with tempfile.TemporaryDirectory() as tmp:
            clock = Clock(1_970_000_000.0)
            model = FakeModel(script, clock=clock)
            live = Live(fitted(), record=tmp, clock=clock, sample=1.0)
            contents = []
            for n in (1, 2, 3):
                contents.append(
                    {
                        "role": "user",
                        "parts": [{"text": passage(n) + f" Question {n}?"}],
                    }
                )
                body, at = {"contents": list(contents)}, len(model.bodies)
                result = live.exchange(path, body, model.send(path), thread="g")
                raw = b"".join(result.events)
                # Nothing is added to what streams: no note, and no tool that could not be answered.
                self.assertNotIn(b"refs", raw)
                self.assertNotIn(NOTE_ASKED, json.dumps(model.bodies[at]))
                self.assertNotIn("reopen", json.dumps(model.bodies[at]))
                said = "".join(
                    part.get("text", "")
                    for line in raw.decode().split("\n\n")
                    if line.startswith("data: ")
                    for part in json.loads(line[6:])["candidates"][0]["content"][
                        "parts"
                    ]
                )
                contents.append({"role": "model", "parts": [{"text": said}]})
                live.drain()
                clock.at += 3600
            # The notes were asked apart, and read from the stream this path always answers with.
            self.assertEqual((live.stats["asked"], live.stats["noted"]), (2, 2))
            self.assertEqual(
                [c["kind"] for c in load_calls(tmp)],
                ["answer", "answer", "note", "answer", "note"],
            )
            self.assertEqual(live.stats["turns"], 3)

    def test_a_policy_that_keeps_cited_text_says_so_when_nothing_is_asked(self):
        artifact = json.loads(json.dumps(fitted().artifact))
        for row in artifact["recipes"]:
            row["recipe"]["cited_answer_runs"] = 1
        policy = compache.Policy(artifact)
        with self.assertLogs("compache.live", "WARNING") as logged:
            Live(policy)
        self.assertIn("no reply is asked what it cited", logged.output[0])
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertNoLogs("compache.live", "WARNING"),
        ):
            Live(policy, record=tmp, sample=0.1)
            Live(fitted())

    def test_notes_without_a_record_are_refused(self):
        with self.assertRaisesRegex(ValueError, "record"):
            Live(sample=0.5)
        with self.assertRaises(ValueError):
            Live(notes="sometimes")


class ObservedTests(unittest.TestCase):
    """A call that something else made, such as LiteLLM: there is nothing to change, only books to keep."""

    def turns(self, live, count, *, ask=None, at=None):
        messages = []
        start = 1_900_000_000.0
        for n in range(1, count + 1):
            messages.append({"role": "user", "content": f"Question {n}?"})
            body = {"model": "claude-sonnet-5-5", "messages": list(messages)}
            reply = {
                "model": "claude-sonnet-5-5",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": f"Answer {n}."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 100 * n,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {
                        "cached_tokens": 60,
                        "cache_write_tokens": 5,
                    },
                    "cost": 0.001 * n,
                },
            }
            begin = start + 600 * n
            live.observe(
                "/v1/chat/completions",
                body,
                reply,
                thread="talk",
                at=(begin, begin + 4.0),
                ask=ask,
            )
            messages.append({"role": "assistant", "content": f"Answer {n}."})
        live.drain()

    def test_an_observed_call_is_recorded_at_the_time_it_happened(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = Live(record=tmp, clock=Clock(1_950_000_000.0))
            self.turns(live, 3)
            threads, labels = load(tmp)
            self.assertEqual([len(t["runs"]) for t in threads], [3])
            # The call's own times, not the time it was told: the gap between turns is real.
            runs = threads[0]["runs"]
            self.assertAlmostEqual(
                runs[1]["started_at"] - runs[0]["ended_at"], 596.0, delta=0.01
            )
            self.assertAlmostEqual(
                runs[0]["ended_at"] - runs[0]["started_at"], 4.0, delta=0.01
            )
            self.assertEqual(
                runs[2]["usage"],
                {"input": 300, "output": 10, "cache_read": 60, "cache_write": 5},
            )
            calls = load_calls(tmp)
            self.assertEqual(sum(c["cost"] for c in calls), 0.006)
            self.assertEqual([c["kind"] for c in calls], ["answer"] * 3)

    def test_notes_are_asked_only_when_something_can_ask_them(self):
        def ask(body):
            self.asked.append(body)
            return Result(
                200, json={"choices": [{"message": {"content": "<!-- refs: {Q1} -->"}}]}
            )

        with tempfile.TemporaryDirectory() as tmp:
            self.asked = []
            live = Live(record=tmp, sample=1.0, clock=Clock(1_951_000_000.0))
            self.turns(live, 2)
            # No way to ask: not one request was made, and none is counted as refused.
            self.assertEqual((live.stats["asked"], live.stats["noted"]), (0, 0))
            self.assertFalse(live._notes_off)
            live = Live(record=tmp + "/b", sample=1.0, clock=Clock(1_952_000_000.0))
            self.turns(live, 2, ask=ask)
            self.assertEqual(len(self.asked), 1)
            self.assertEqual((live.stats["asked"], live.stats["noted"]), (1, 1))
            self.assertIn("<!-- refs:", json.dumps(self.asked[0]["messages"][-1]))
            name = load(tmp + "/b")[0][0]["thread_id"]
            self.assertEqual(load(tmp + "/b")[1][1]["needs"], [[f"{name}:1:input"]])

    def test_a_note_in_the_reply_is_not_possible_once_the_call_was_made(self):
        def ask(body):
            self.asked.append(body)
            return Result(
                200, json={"choices": [{"message": {"content": "<!-- refs: {Q1} -->"}}]}
            )

        with tempfile.TemporaryDirectory() as tmp:
            self.asked = []
            live = Live(
                record=tmp, sample=1.0, notes="inline", clock=Clock(1_953_000_000.0)
            )
            self.turns(live, 2, ask=ask)
            # One request of its own, after the second reply: the call itself is not made again.
            self.assertEqual(len(self.asked), 1)
            self.assertIn("Answer 2.", json.dumps(self.asked[0]["messages"][-2]))
            answers = [c for c in load_calls(tmp) if c["kind"] == "answer"]
            self.assertEqual([c["usage"]["input"] for c in answers], [100, 200])

    def test_a_policy_has_nothing_to_change_in_an_observed_call(self):
        live = Live(fitted())
        with self.assertRaisesRegex(ValueError, "already made"):
            live.observe("/v1/chat/completions", {"messages": []}, {})


class FailureTests(unittest.TestCase):
    """What goes wrong in here lets a request pass unchanged, and is counted and logged."""

    PATH = "/v1/chat/completions"
    BODY = {
        "model": "gpt-6-luna",
        "messages": [{"role": "user", "content": "Question 1?"}],
    }

    def setUp(self):
        self.model, self.live = FakeModel(), Live()
        self.broken = mock.patch.object(
            wire.OpenAIChat, "scan", side_effect=KeyError("a fault in here")
        )

    def test_what_is_no_turn_of_a_conversation_passes_without_a_word(self):
        sent = []

        def send(body):
            sent.append(body)
            return Result(200, json={})

        # A path of no API that is known here, and a request that asks nothing.
        embedded = {"input": "words"}
        asks_nothing = {"model": "gpt-6-luna", "messages": []}
        with self.assertNoLogs("compache", level="DEBUG"):
            self.live.exchange("/v1/embeddings", embedded, send)
            self.live.exchange(self.PATH, asks_nothing, send)
        self.assertEqual(sent, [embedded, asks_nothing])
        stats = self.live.stats
        self.assertEqual((stats["passed_through"], stats["errors"]), (2, 0))

    def test_an_error_is_counted_and_logged_and_the_request_passes_as_written(self):
        with mock.patch.dict(os.environ, {STRICT: ""}), self.broken:
            with self.assertLogs("compache.live", level="DEBUG") as logged:
                replies = [
                    self.live.exchange(self.PATH, self.BODY, self.model.send())
                    for _ in range(2)
                ]
        self.assertEqual([reply.status for reply in replies], [200, 200])
        self.assertEqual(self.model.bodies, [self.BODY, self.BODY])
        stats = self.live.stats
        self.assertEqual((stats["passed_through"], stats["errors"]), (2, 2))
        # A warning with its traceback the first time, and no more than a debug line after.
        self.assertEqual([r.levelname for r in logged.records], ["WARNING", "DEBUG"])
        self.assertIsInstance(logged.records[0].exc_info[1], KeyError)

    def test_under_strict_the_error_is_raised_instead(self):
        with mock.patch.dict(os.environ, {STRICT: "1"}), self.broken:
            with self.assertRaisesRegex(KeyError, "a fault in here"):
                self.live.exchange(self.PATH, self.BODY, self.model.send())
        self.assertEqual(self.model.bodies, [])
        # Counted all the same, as a proxy that answers 502 for it shows in its metrics.
        self.assertEqual(self.live.stats["errors"], 1)

    def test_only_a_yes_is_strict(self):
        said = {"1": True, "true": True, "Yes": True, "on": True}
        said |= {"": False, "0": False, "false": False, "no": False}
        for value, raised in said.items():
            with self.subTest(value), self.broken:
                with mock.patch.dict(os.environ, {STRICT: value}):
                    send = FakeModel().send()
                    if raised:
                        with self.assertRaises(KeyError):
                            Live().exchange(self.PATH, self.BODY, send)
                    else:
                        reply = Live().exchange(self.PATH, self.BODY, send)
                        self.assertEqual(reply.status, 200)

    def test_another_fault_of_the_same_kind_is_a_warning_again(self):
        def one(body):
            raise KeyError("one fault")

        def another(body):
            raise KeyError("another fault")

        with mock.patch.dict(os.environ, {STRICT: ""}):
            with self.assertLogs("compache.live", level="DEBUG") as logged:
                for scan in (one, one, another):
                    with mock.patch.object(wire.OpenAIChat, "scan", scan):
                        self.live.exchange(self.PATH, self.BODY, self.model.send())
        # Told apart by where they were raised, not by what kind of error they are.
        levels = [record.levelname for record in logged.records]
        self.assertEqual(levels, ["WARNING", "DEBUG", "WARNING"])

    def test_every_place_a_request_may_pass_unchanged_counts_it(self):
        unprepared = mock.patch.object(
            Live, "_prepare", side_effect=KeyError("a fault in here")
        )
        warming = {**self.BODY, "max_tokens": 1}
        places = {
            "read": (self.broken, self.BODY, False),
            "prepared": (unprepared, self.BODY, False),
            "prepared to warm the cache": (unprepared, warming, False),
            "read for a host that sends it": (self.broken, self.BODY, True),
            "prepared for a host that sends it": (unprepared, self.BODY, True),
        }
        for place, (fault, body, viewed) in places.items():
            model, live = FakeModel(), Live()

            def go(live=live, model=model, body=body, viewed=viewed):
                if viewed:
                    return live.view(self.PATH, body, thread="t")
                return live.exchange(self.PATH, body, model.send())

            with self.subTest(place), fault:
                with mock.patch.dict(os.environ, {STRICT: ""}):
                    with self.assertLogs("compache.live", level="WARNING"):
                        found = go()
                # As the application wrote it, whichever way it goes out.
                self.assertEqual(
                    found if viewed else model.bodies, body if viewed else [body]
                )
                self.assertEqual(live.stats["errors"], 1)
                with mock.patch.dict(os.environ, {STRICT: "1"}):
                    with self.assertRaises(KeyError):
                        go()
                self.assertEqual(live.stats["errors"], 2)

    def test_a_fault_in_applying_the_policy_is_counted_or_raised(self):
        policy = compache.default_policy("gpt-6-luna", agent=True)
        # A fault of any kind, also one that the session below reports as a broken contract.
        for fault in (KeyError("a fault in here"), compache.ContractError("no turn")):
            unapplied = mock.patch.object(Live, "_apply", side_effect=fault)
            model, live = FakeModel(), Live(policy)
            with self.subTest(type(fault).__name__), unapplied:
                with mock.patch.dict(os.environ, {STRICT: ""}):
                    with self.assertLogs("compache.live", level="DEBUG") as logged:
                        for name in ("one", "another"):
                            send = model.send()
                            reply = live.exchange(
                                self.PATH, self.BODY, send, thread=name
                            )
                            self.assertEqual(reply.status, 200)
                # Both went out as the application wrote them.
                self.assertEqual(model.bodies, [self.BODY, self.BODY])
                stats = live.stats
                self.assertEqual((stats["errors"], stats["stood_down"]), (2, 2))
                # A conversation loses its policy once, and each one that does is a warning.
                levels = [record.levelname for record in logged.records]
                self.assertEqual(levels, ["WARNING", "WARNING"])
                strict = Live(policy)
                with mock.patch.dict(os.environ, {STRICT: "1"}):
                    with self.assertRaises(type(fault)):
                        strict.exchange(self.PATH, self.BODY, model.send(), thread="t")
                self.assertEqual(strict.stats["errors"], 1)

    def test_a_request_that_fits_under_no_cut_is_refused_by_design(self):
        from compache.optimizer.session import WorkloadAdmissionError

        policy = compache.default_policy("gpt-6-luna", agent=True)
        too_large = WorkloadAdmissionError({}, 1000, "infeasible")
        model, live = FakeModel(), Live(policy)
        # No error, and not raised under strict, which the tests run with.
        with mock.patch.object(Live, "_apply", side_effect=too_large):
            with self.assertLogs("compache.live", level="WARNING") as logged:
                reply = live.exchange(self.PATH, self.BODY, model.send(), thread="t")
        self.assertEqual((reply.status, model.bodies), (200, [self.BODY]))
        stats = live.stats
        self.assertEqual((stats["errors"], stats["stood_down"]), (0, 1))
        self.assertIsNone(logged.records[0].exc_info)

    def test_a_fault_in_taking_an_answer_counts_and_the_policy_steps_aside(self):
        policy = compache.default_policy("gpt-6-luna", agent=True)
        untaken = mock.patch(
            "compache.api.Session.complete", side_effect=KeyError("a fault in here")
        )
        # The provider has answered by then: the answer is the application's, strict or not.
        for value in ("", "1"):
            model, live = FakeModel(), Live(policy)
            with self.subTest(strict=value), untaken:
                with mock.patch.dict(os.environ, {STRICT: value}):
                    with self.assertLogs("compache.live", level="WARNING"):
                        send = model.send()
                        reply = live.exchange(self.PATH, self.BODY, send, thread="t")
                self.assertEqual(reply.status, 200)
                stats = live.stats
                self.assertEqual((stats["errors"], stats["stood_down"]), (1, 1))
                self.assertEqual(stats["turns"], 1)

    def test_a_conversation_kept_by_the_provider_is_concluded_without_a_word(self):
        kept = {"previous_response_id": "r1", "input": "next"}
        with self.assertNoLogs("compache", level="DEBUG"):
            self.live.conclude("/v1/responses", kept, thread="t")

    def test_a_turn_closed_on_a_path_of_no_known_api_passes_without_a_word(self):
        said = {"input": "words"}
        with self.assertNoLogs("compache", level="DEBUG"):
            self.live.conclude("/v1/embeddings", said, thread="t")


class ClockTests(unittest.TestCase):
    def test_a_clock_that_stands_still_or_steps_back_does_not_stop_the_policy(self):
        policy = fitted()
        clock = Clock(1_999_000_000.0)
        model = FakeModel(looping, clock=clock)
        live = Live(policy, clock=clock)
        app = ChatApp(live, model, thread="still", name="claude-sonnet-5-5")
        for n in range(1, 5):
            app.turn(f"Question {n}?", passage(n))
            clock.at -= 0.5
        # The policy went on being applied: it never stood down.
        self.assertEqual(live.stats["stood_down"], 0)
        self.assertEqual(live.stats["policy_refused"], 0)
        self.assertEqual(live.stats["turns"], 4)


class NoticeTests(unittest.TestCase):
    def test_a_notice_says_its_part_was_seen_in_full_and_is_as_long_as_it_counts(self):
        # A model that finds only a reference where the text was takes what it wrote from that
        # text for made up. Live, it fetched everything back, or took right answers back.
        from compache.optimizer.parts import NOTICE_BYTES, Source, placeholder

        for kind, seen in (
            ("input", "read"),
            ("retrieval", "read"),
            ("output", "said"),
        ):
            shown = placeholder("thread", Source(f"thread:1:{kind}", kind, 1, "text"))
            self.assertEqual(len(shown.encode()), NOTICE_BYTES)
            self.assertTrue(
                shown.startswith(
                    f'[You {seen} this in full. Cleared since: reopen("ctx:'
                )
            )


class SweepTests(unittest.TestCase):
    """What is kept of conversations stays bounded, in time and in size."""

    def conversation(self, live, name, clock, size=2000, viewed=False):
        messages = [{"role": "user", "content": f"{name}: " + "word " * size}]
        body = {"model": "claude-sonnet-5-5", "messages": messages}
        if viewed:
            live.view("/v1/chat/completions", body, thread=name)
        else:
            live.exchange("/v1/chat/completions", body, FakeModel().send(), thread=name)

    def test_a_conversation_nobody_goes_on_with_is_let_go(self):
        for viewed in (False, True):
            with self.subTest(viewed=viewed):
                clock = Clock(1_950_000_000.0)
                live = Live(fitted(), clock=clock)
                self.conversation(live, "old", clock, viewed=viewed)
                clock.at += 3 * 3600
                self.conversation(live, "new", clock, viewed=viewed)
                named = {c.named for c in live.conversations()}
                self.assertEqual(named, {"new"})
                self.assertNotIn("old", live._latest)

    def test_a_name_is_forgotten_with_its_conversations(self):
        clock = Clock(1_950_000_000.0)
        live = Live(fitted(), clock=clock)
        self.conversation(live, "old", clock)
        clock.at += 2 * 3600 + 60
        self.conversation(live, "kept", clock)
        clock.at += 60
        self.conversation(live, "new", clock)
        # Counted while a conversation of it is known, and no longer.
        self.assertEqual(live._names, {"kept": 1, "new": 1})

    @staticmethod
    def slow():
        """A policy fitted on users back after some twenty minutes: one-hour entries, retrieved text for a turn."""
        threads, labels, pace = [], [], random.Random(4)
        for i in range(6):
            runs, at = [], 1_780_000_000.0
            for n in range(1, 13):
                runs.append(
                    {
                        "started_at": at,
                        "ended_at": at + 6,
                        "input": "What does the next section say?",
                        "retrievals": [passage(n)],
                        "output": "It says the supplier carries the cost.",
                    }
                )
                needs = [[f"t{i}:{n - 1}:retrieval:1"]] if n > 1 else []
                labels.append({"thread_id": f"t{i}", "run": n, "needs": needs})
                at += 6 + 1200 * pace.lognormvariate(0, 0.6)
            threads.append({"thread_id": f"t{i}", "runs": runs})
        return compache.fit(
            threads,
            labels,
            model="claude-sonnet-5-5",
            system_prompt=SYSTEM,
            share_headers=False,
        )

    def back(self, policy, thread, away):
        """Four turns a minute apart, and one after `away` seconds: which results its first request cleared."""
        clock = Clock(1_965_000_000.0)
        live = Live(policy, clock=clock)
        model = FakeModel(claude_looping, clock=clock)
        app = ClaudeApp(live, model, thread=thread)
        for n in range(1, 5):
            app.turn(f"Question {n}?", passage(n))
            clock.at += 60
        clock.at += away
        sent = len(model.bodies)
        app.turn("Question 5?", passage(5))
        return live, gone(model.bodies[sent])

    def test_one_that_was_let_go_is_cut_when_it_comes_back_as_any_cold_return(self):
        policy = self.slow()
        # Its users are often back while a one-hour entry lives: where it is not known when a
        # conversation was last sent, as for one met in the middle, it is kept whole.
        self.assertIn("one-hour", policy.describe())
        for thread in ("law", None):
            with self.subTest(thread=thread):
                _, cold = self.back(policy, thread, 5400)
                live, later = self.back(policy, thread, 3 * 3600)
                self.assertTrue(any(cold))
                # It was let go and met again: it is this process's own, behind an expired cache.
                self.assertEqual(later, cold)
                self.assertEqual(len(live._let_go), 0)

    def test_one_that_went_on_elsewhere_since_it_was_let_go_is_not_taken_as_its_own(
        self,
    ):
        clock = Clock(1_970_000_000.0)
        live = Live(fitted(), clock=clock)
        app = ClaudeApp(live, FakeModel(claude_looping, clock=clock), thread="law")
        for n in range(1, 4):
            app.turn(f"Question {n}?", passage(n))
            clock.at += 60
        clock.at += 3 * 3600
        # Another process answered a turn meanwhile.
        app.messages += [
            {"role": "user", "content": "Question 4?"},
            {"role": "assistant", "content": [{"type": "text", "text": "Elsewhere."}]},
        ]
        app.turn("Question 5?", passage(5))
        self.assertEqual(len(live._let_go), 1)
        (conversation,) = live.conversations()
        self.assertEqual(conversation.seen, 0)

    def test_one_whose_pings_are_over_is_not_kept_for_them(self):
        clock = Clock(1_955_000_000.0)
        live = Live(pinging(), clock=clock)
        app = ClaudeApp(live, FakeModel(claude_looping, clock=clock), thread="failed")
        app.turn("Question 1?", passage(1))
        (conversation,) = live.conversations()
        self.assertIsNotNone(live.next_ping_at())
        # Its ping failed, and nobody comes back to it.
        conversation.pings_off = True
        self.assertIsNone(live.next_ping_at())
        clock.at += 3 * 3600
        self.conversation(live, "new", clock)
        self.assertEqual({c.named for c in live.conversations()}, {"new"})
        self.assertNotIn(id(conversation), live._warm)

    def test_the_oldest_go_first_where_they_hold_too_much(self):
        clock = Clock(1_960_000_000.0)
        live = Live(fitted(), clock=clock, max_bytes=30_000)
        for k in range(6):
            self.conversation(live, f"c{k}", clock, size=2000)
            clock.at += 61
        named = sorted(c.named for c in live.conversations())
        self.assertLess(len(named), 6)
        self.assertIn("c5", named)
        self.assertNotIn("c0", named)
        self.assertLessEqual(sum(c.size for c in live.conversations()), 30_000 + 12_000)
        # Let go for room, not for time: where they stood is not kept, their caches may live.
        self.assertEqual(len(live._let_go), 0)


class SharedTests(unittest.TestCase):
    """Workers behind a load balancer, or functions, take turns of one conversation."""

    @staticmethod
    def quick(gap=30.0, chats=10, turns=10):
        """A policy fitted on users who come back within the cache's lifetime."""
        threads, labels = [], []
        for c in range(chats):
            at, runs = 1_700_000_000.0, []
            for t in range(turns):
                runs.append(
                    {
                        "started_at": at,
                        "ended_at": at + 6,
                        "input": f"Chat {c}, question {t}?",
                        "retrievals": [passage(t)],
                        "output": "It says the supplier carries the cost.",
                    }
                )
                labels.append({"thread_id": f"t{c}", "run": t + 1, "needs": []})
                at += 6 + gap
            threads.append({"thread_id": f"t{c}", "runs": runs})
        return compache.fit(
            threads, labels, model="claude-sonnet-5-5", lifetimes=(), ping_counts=(0,)
        )

    def play(self, policy, workers, gap=30.0, turns=10):
        clock = Clock(1_970_000_000.0)
        model = FakeModel(looping, clock=clock)
        lives = [Live(policy, clock=clock) for _ in range(workers)]
        apps = [
            ChatApp(live, model, thread="shared", name="claude-sonnet-5-5")
            for live in lives
        ]
        messages = []
        for n in range(1, turns + 1):
            app = apps[(n - 1) % workers]
            app.messages = messages
            app.turn(f"Question {n}?", passage(n))
            messages = app.messages
            clock.at += gap
        return sum(
            reply["usage"]["prompt_tokens_details"]["cached_tokens"]
            for app in apps
            for reply in app.seen
        ), model

    def test_workers_that_take_turns_read_what_the_others_left(self):
        policy = self.quick()
        alone, _ = self.play(policy, 1)
        shared, model = self.play(policy, 3)
        # Each worker reaches the requests the others sent, so the cache is read as with one.
        self.assertGreaterEqual(shared, 0.98 * alone)

    def test_how_likely_the_cache_is_alive_follows_the_fitted_returns(self):
        from compache.optimizer.distribution import alive_chance

        for policy, low, high in ((self.quick(), 0.95, 1.0), (fitted(), 0.0, 0.05)):
            policy.session("x")
            compiled = policy._compiled
            found = alive_chance(compiled.forecast, policy.spec, 3)
            self.assertGreaterEqual(found, low)
            self.assertLessEqual(found, high)


if __name__ == "__main__":
    unittest.main()
