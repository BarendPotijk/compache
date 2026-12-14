"""Provider request and response shapes, as compache reads and rewrites them."""

import copy
import json
import unittest

from compache import wire
from compache.live import _segments
from compache.optimizer.recovery import REOPEN_INSTRUCTIONS, REOPEN_TOOL

PASSAGE = "The warranty covers parts and labour for two years."

CHAT = {
    "model": "gpt-6-luna",
    "tools": [
        {"type": "function", "function": {"name": "search_docs", "parameters": {}}}
    ],
    "messages": [
        {"role": "system", "content": "Answer from the documents."},
        {"role": "user", "content": "How long is the warranty?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search_docs", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": PASSAGE},
        {"role": "assistant", "content": "Two years."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "And claims?"},
                {"type": "image_url", "image_url": {}},
            ],
        },
    ],
}
CLAUDE = {
    "model": "claude-sonnet-5-5",
    "max_tokens": 512,
    "system": [{"type": "text", "text": "Answer from the documents."}],
    "tools": [{"name": "search_docs", "input_schema": {}}],
    "messages": [
        {"role": "user", "content": "How long is the warranty?"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Search first.", "signature": "s"},
                {"type": "text", "text": "I will search."},
                {"type": "tool_use", "id": "t1", "name": "search_docs", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": PASSAGE}
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "Two years."}]},
        {
            "role": "user",
            "content": [{"type": "text", "text": "And claims?"}],
        },
    ],
}
RESPONSES = {
    "model": "gpt-6-luna",
    "instructions": "Answer from the documents.",
    "tools": [{"type": "function", "name": "search_docs", "parameters": {}}],
    "input": [
        {"role": "user", "content": "How long is the warranty?"},
        {"type": "reasoning", "id": "rs1", "summary": []},
        {
            "type": "function_call",
            "call_id": "c1",
            "name": "search_docs",
            "arguments": "{}",
        },
        {"type": "function_call_output", "call_id": "c1", "output": PASSAGE},
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Two years."}],
        },
        {"role": "user", "content": [{"type": "input_text", "text": "And claims?"}]},
    ],
}
GEMINI = {
    "systemInstruction": {"parts": [{"text": "Answer from the documents."}]},
    "tools": [{"functionDeclarations": [{"name": "search_docs"}]}],
    "contents": [
        {"role": "user", "parts": [{"text": "How long is the warranty?"}]},
        {
            "role": "model",
            "parts": [
                {
                    "functionCall": {"name": "search_docs", "args": {}},
                    "thoughtSignature": "s",
                }
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "name": "search_docs",
                        "response": {"result": PASSAGE},
                    }
                }
            ],
        },
        {"role": "model", "parts": [{"text": "Two years."}]},
        {"role": "user", "parts": [{"text": "And claims?"}]},
    ],
}
BODIES = {
    "/v1/chat/completions": CHAT,
    "/v1/messages": CLAUDE,
    "/v1/responses": RESPONSES,
    "/v1beta/models/gemini-2.5-flash-lite:generateContent": GEMINI,
}


class DialectTests(unittest.TestCase):
    """The four APIs are read and written through one set of names."""

    EVERY = {"openai-chat", "anthropic", "openai-responses", "gemini"}
    # What only some APIs have. Whoever uses one of these asks first whether it is there.
    ONLY_SOME = {
        # Messages that carry the reasoning they were written with, and a question that
        # can be asked anew behind what was found for it.
        "reasoned": {"openai-chat", "anthropic"},
        "before_question": {"openai-chat", "anthropic"},
        "pinned": {"openai-chat", "anthropic"},
        # Items that can be left out whole, with one line to say so.
        "without_calls": {"openai-responses"},
        "with_cleared": {"openai-responses"},
        # How a block of text is named, and how a text is written where it is not a string.
        "text_block": {"openai-chat", "anthropic", "openai-responses"},
        "text_value": {"gemini"},
    }

    def test_every_api_has_what_the_others_have(self):
        has = {
            dialect.name: {name for name in vars(dialect) if not name.startswith("_")}
            for dialect in wire.DIALECTS
        }
        self.assertEqual(set(has), self.EVERY)
        for name in sorted(set.union(*has.values())):
            with self.subTest(name):
                among = {api for api, names in has.items() if name in names}
                # A name that one API lacks is an AttributeError on a live request, and only
                # there. It belongs to all of them, or in the list above.
                self.assertEqual(among, self.ONLY_SOME.get(name, self.EVERY))


class ScanTests(unittest.TestCase):
    def test_every_api_is_read_as_the_same_conversation(self):
        for path, body in BODIES.items():
            with self.subTest(path=path):
                dialect = wire.dialect_for(path)
                scan = dialect.scan(body)
                self.assertEqual(scan.system, "Answer from the documents.")
                self.assertEqual(len(scan.tools), 1)
                self.assertTrue(scan.awaiting)
                first, second = _segments(scan.slots)
                self.assertEqual(first.question, "How long is the warranty?")
                self.assertIn(PASSAGE, first.retrievals[0].text)
                self.assertTrue(first.answer.endswith("Two years."))
                self.assertEqual(second.question, "And claims?")
                self.assertEqual((second.retrievals, second.outputs), ([], []))
                self.assertIn("search_docs", dialect.tool_names(body))

    def test_an_answer_that_says_nothing_still_ends_its_turn(self):
        def emptied(body, key, index, value):
            changed = copy.deepcopy(body)
            changed[key][index] = value
            return changed

        silent = {
            "/v1/chat/completions": [
                emptied(CHAT, "messages", 4, {"role": "assistant", "content": content})
                for content in ("", None, [])
            ],
            "/v1/messages": [
                emptied(
                    CLAUDE, "messages", 3, {"role": "assistant", "content": content}
                )
                for content in (
                    "",
                    [],
                    [{"type": "thinking", "thinking": "Hm.", "signature": "s"}],
                )
            ],
            "/v1/responses": [
                emptied(
                    RESPONSES,
                    "input",
                    4,
                    {"type": "message", "role": "assistant", "content": content},
                )
                for content in ([], [{"type": "output_text", "text": ""}])
            ],
            "/v1beta/models/m:generateContent": [
                emptied(GEMINI, "contents", 3, {"role": "model", "parts": parts})
                for parts in ([], [{"text": ""}], [{"text": "Hm.", "thought": True}])
            ],
        }
        for path, bodies in silent.items():
            for body in bodies:
                with self.subTest(path=path, body=body):
                    first, second = _segments(wire.dialect_for(path).scan(body).slots)
                    self.assertNotIn("Two years.", first.answer)
                    self.assertEqual(
                        (first.outputs[-1].text, first.outputs[-1].closes), ("", True)
                    )
                    self.assertEqual(second.question, "And claims?")

    def test_the_path_says_which_api_it_is(self):
        self.assertIs(wire.dialect_for("/api/v1/chat/completions?x=1"), wire.OpenAIChat)
        self.assertIs(wire.dialect_for("/v1/messages/"), wire.Anthropic)
        self.assertIs(
            wire.dialect_for("/v1beta/models/m:streamGenerateContent?alt=sse"),
            wire.Gemini,
        )
        for other in ("/v1/embeddings", "/v1/messages/count_tokens", "/v1/models", "/"):
            self.assertIsNone(wire.dialect_for(other))

    def test_a_request_that_does_not_end_on_the_user_is_not_awaiting_an_answer(self):
        prefilled = {
            **CLAUDE,
            "messages": [*CLAUDE["messages"], {"role": "assistant", "content": "The"}],
        }
        self.assertFalse(wire.Anthropic.scan(prefilled).awaiting)
        stored = [
            {"role": "user", "content": "First?"},
            {"type": "item_reference", "id": "msg_1"},
            {"role": "user", "content": "Next?"},
        ]
        for kept in (
            {"previous_response_id": "r1", "input": "next"},
            {"input": stored},
        ):
            # Kept by the provider: left alone by design, which is no error.
            with self.assertRaises(wire.LeftAlone):
                wire.OpenAIResponses.scan(kept)

    def test_an_instruction_inside_a_conversation_is_nobody_s_turn(self):
        # As Claude Code sends it: after the user's message, with the cache mark of the request.
        told = {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "Today is Tuesday.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
        body = {**CLAUDE, "messages": [*CLAUDE["messages"], told]}
        before, after = wire.Anthropic.scan(CLAUDE), wire.Anthropic.scan(body)
        self.assertEqual(before.slots, after.slots)
        self.assertEqual(before.awaiting, after.awaiting)
        self.assertIn("Today is Tuesday.", after.system)
        if not after.awaiting:
            body = {
                **body,
                "messages": [
                    *body["messages"],
                    {"role": "user", "content": "Go on."},
                    told,
                ],
            }
        noted = wire.Anthropic.with_note(body, "[ask]")
        self.assertEqual(noted["messages"][-1], told)
        self.assertIn("[ask]", json.dumps(noted["messages"][-2]))
        # Without a mark of the application's, the last thing said is marked: the instruction may
        # be another one on the next request. A note added to it comes after the mark.
        plain = {"role": "system", "content": "Today is Tuesday."}
        asked = {
            "model": "claude-sonnet-5-5",
            "messages": [{"role": "user", "content": "Question?"}, plain],
        }
        marked = wire.Anthropic.with_cache_mark(asked)
        self.assertEqual(marked["messages"][1], plain)
        self.assertIn("cache_control", marked["messages"][0]["content"][-1])
        for pinned in (
            wire.Anthropic.with_note(marked, "[ask]"),
            wire.Anthropic.with_note(
                {**asked, "cache_control": {"type": "ephemeral"}}, "[ask]"
            ),
        ):
            self.assertEqual(
                ["cache_control" in b for b in pinned["messages"][0]["content"]],
                [True, False],
            )

    def test_every_cache_mark_asks_for_the_lifetime(self):
        mark = {"type": "ephemeral"}
        # Where an application may have put marks, and where the same words mean something of its own.
        body = {
            "model": "claude-sonnet-5-5",
            "cache_control": mark,
            "system": [{"type": "text", "text": "Rules.", "cache_control": mark}],
            "tools": [
                {
                    "name": "f",
                    "input_schema": {
                        "properties": {"cache_control": {"type": "string"}}
                    },
                    "cache_control": {**mark, "ttl": "5m"},
                }
            ],
            "messages": [
                {"role": "user", "content": "Question?"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "c",
                            "name": "f",
                            "input": {"cache_control": {"type": "ephemeral"}},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "c",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "Found.",
                                    "cache_control": mark,
                                }
                            ],
                        }
                    ],
                },
            ],
        }
        before = copy.deepcopy(body)
        asked = wire.with_lifetime(body, 3600)
        self.assertEqual(body, before)
        hour = {"type": "ephemeral", "ttl": "1h"}
        self.assertEqual(asked["cache_control"], hour)
        self.assertEqual(asked["system"][0]["cache_control"], hour)
        self.assertEqual(asked["tools"][0]["cache_control"], hour)
        self.assertEqual(
            asked["messages"][2]["content"][0]["content"][0]["cache_control"], hour
        )
        # The application's own words are left alone, and what did not change is the same object.
        self.assertEqual(
            asked["tools"][0]["input_schema"], body["tools"][0]["input_schema"]
        )
        self.assertIs(asked["messages"][1], body["messages"][1])
        self.assertIs(wire.with_lifetime(asked, 3600), asked)
        self.assertEqual(
            wire.without_lifetime(asked)["tools"][0]["cache_control"], mark
        )
        # What is marked ahead of the conversation keeps the lifetime it has.
        lowered = wire.with_default_lifetime(asked)
        self.assertEqual(
            (lowered["cache_control"], lowered["system"], lowered["tools"]),
            (mark, asked["system"], asked["tools"]),
        )
        self.assertNotIn('"ttl"', json.dumps(lowered["messages"]))
        self.assertEqual(wire.cache_mark(), mark)
        with self.assertRaises(ValueError):
            wire.cache_mark(60)

    def test_a_mark_is_looked_for_where_one_can_stand(self):
        mark, hour = {"type": "ephemeral"}, {"type": "ephemeral", "ttl": "1h"}
        # In the Responses API the conversation itself is called `input`.
        body = {
            "model": "anthropic/claude-haiku-5.5",
            "cache_control": mark,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Where?", "cache_control": mark}
                    ],
                },
                {
                    "type": "function_call_output",
                    "call_id": "c",
                    "output": [
                        {"type": "input_text", "text": "Here.", "cache_control": mark}
                    ],
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "f", "cache_control": mark, "parameters": {}},
                }
            ],
        }
        asked = wire.with_lifetime(body, 3600)
        self.assertEqual(
            [
                asked["cache_control"],
                asked["input"][0]["content"][0]["cache_control"],
                asked["input"][1]["output"][0]["cache_control"],
                asked["tools"][0]["function"]["cache_control"],
            ],
            [hour] * 4,
        )
        # In a document of several pieces as well.
        source = {
            "type": "content",
            "content": [{"type": "text", "text": "Page.", "cache_control": mark}],
        }
        body = {
            "model": "claude-sonnet-5-5",
            "messages": [
                {"role": "user", "content": [{"type": "document", "source": source}]}
            ],
        }
        self.assertTrue(wire.has_cache_mark(body))
        self.assertEqual(
            wire.with_lifetime(body, 3600)["messages"][0]["content"][0]["source"][
                "content"
            ][0]["cache_control"],
            hour,
        )
        # A schema that has a field of that name carries no mark, whatever the field says.
        schema = {"type": "object", "properties": {"cache_control": dict(mark)}}
        for where in (
            {"output_config": {"format": {"type": "json_schema", "schema": schema}}},
            {"response_format": {"json_schema": {"schema": schema}}},
            {"tools": [{"name": "f", "input_schema": schema}]},
        ):
            plain = {
                "model": "claude-sonnet-5-5",
                "messages": [{"role": "user", "content": "Question?"}],
                **where,
            }
            self.assertIs(wire.with_lifetime(plain, 3600), plain)
            # So the conversation still gets one.
            marked = wire.Anthropic.with_cache_mark(plain)
            self.assertEqual(
                marked["messages"][-1]["content"][-1]["cache_control"], mark
            )

    def test_a_request_that_waits_for_a_tool_says_so(self):
        call = {
            "id": "c",
            "type": "function",
            "function": {"name": "f", "arguments": "{}"},
        }
        waiting = {
            wire.OpenAIChat: {
                "messages": [
                    {"role": "assistant", "content": "Wait.", "tool_calls": [call]}
                ]
            },
            wire.Anthropic: {
                "messages": [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "Wait."},
                            {"type": "tool_use", "id": "c", "name": "f", "input": {}},
                        ],
                    }
                ]
            },
            wire.OpenAIResponses: {
                "input": [
                    {
                        "type": "function_call",
                        "call_id": "c",
                        "name": "f",
                        "arguments": "{}",
                    }
                ]
            },
            wire.Gemini: {
                "contents": [
                    {
                        "role": "model",
                        "parts": [
                            {"text": "Wait."},
                            {"functionCall": {"name": "f", "args": {}}},
                        ],
                    }
                ]
            },
        }
        for dialect, body in waiting.items():
            with self.subTest(dialect=dialect.name):
                self.assertTrue(dialect.waits_for_tools(body))
                key = next(iter(body))
                said = {
                    "role": "user",
                    "content": "Go on.",
                    "parts": [{"text": "Go on."}],
                }
                self.assertFalse(dialect.waits_for_tools({key: [*body[key], said]}))
                self.assertFalse(dialect.waits_for_tools({key: []}))

    def test_replacing_text_copies_only_what_changes(self):
        for path, body in BODIES.items():
            with self.subTest(path=path):
                dialect, before = wire.dialect_for(path), copy.deepcopy(body)
                slot = next(
                    s for s in dialect.scan(body).slots if s.kind == "retrieval"
                )
                changed = wire.set_text(dialect, body, slot.path, "[notice]")
                self.assertEqual(body, before)
                self.assertNotIn(PASSAGE, json.dumps(changed))
                self.assertIn("[notice]", json.dumps(changed))
                again = next(
                    s for s in dialect.scan(changed).slots if s.kind == "retrieval"
                )
                self.assertIn("[notice]", again.text)
                # Everything but the changed message is the very same object.
                key = (
                    "messages"
                    if "messages" in body
                    else "input"
                    if "input" in body
                    else "contents"
                )
                same = sum(a is b for a, b in zip(body[key], changed[key]))
                self.assertEqual(same, len(body[key]) - 1)
                self.assertIs(changed["tools"], body["tools"])


class VolumeTests(unittest.TestCase):
    def test_what_is_reasoned_is_counted_by_itself(self):
        said = {"role": "assistant", "content": [{"type": "text", "text": "Hello."}]}
        plain = wire.volume([said])
        block = {"type": "thinking", "thinking": "a thought " * 50, "signature": "s"}
        with_it = {**said, "content": [block, *said["content"]]}
        self.assertLess(wire.volume([with_it]) - plain, 20)
        for name in ("reasoning_content", "reasoning"):
            self.assertEqual(wire.volume([{**said, name: "a thought " * 50}]), plain)
        details = [{"type": "reasoning.text", "text": "a thought " * 50}]
        self.assertEqual(wire.volume([{**said, "reasoning_details": details}]), plain)
        item = {"type": "reasoning", "summary": [{"text": "a thought " * 50}]}
        self.assertEqual(wire.volume([said, item]), plain)


def _cache_marks(body) -> int:
    """Every cache mark in a request, at any depth."""
    return json.dumps(body).count('"cache_control"')


_MARK = {"type": "ephemeral"}


def _searched(call: str) -> list:
    """A call of the search tool, and its result with a cache mark on the text inside it."""
    used = {"type": "tool_use", "id": call, "name": "search_docs", "input": {}}
    text = {"type": "text", "text": PASSAGE, "cache_control": _MARK}
    result = {"type": "tool_result", "tool_use_id": call, "content": [text]}
    return [
        {"role": "assistant", "content": [used]},
        {"role": "user", "content": [result]},
    ]


_ANSWERED = {
    "role": "assistant",
    "content": [{"type": "text", "text": "Two years.", "cache_control": _MARK}],
}
# Four cache marks each, two of them inside tool results: one with a mark ahead of the
# conversation, one with none there.
_MARKED_WITHIN_RESULTS = {
    "one ahead": {
        **CLAUDE,
        "system": [
            {
                "type": "text",
                "text": "Answer from the documents.",
                "cache_control": _MARK,
            }
        ],
        "messages": [
            {"role": "user", "content": "How long is the warranty?"},
            *_searched("t1"),
            *_searched("t2"),
            _ANSWERED,
            {"role": "user", "content": "And claims?"},
        ],
    },
    "none ahead": {
        **CLAUDE,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "How long is the warranty?",
                        "cache_control": _MARK,
                    }
                ],
            },
            *_searched("t1"),
            *_searched("t2"),
            _ANSWERED,
            {"role": "user", "content": "And claims?"},
        ],
    },
}
# Every way a dialect adds a cache mark of its own.
_MARK_STEPS = {
    "boundaries": lambda body, dialect=wire.Anthropic: dialect.with_boundaries(
        body, [3]
    ),
    "header": lambda body, dialect=wire.Anthropic: dialect.with_header_lifetime(
        body, 3600
    ),
    "end": lambda body, dialect=wire.Anthropic: dialect.with_cache_mark(
        body, beside=True
    ),
    "anew": lambda body, dialect=wire.Anthropic: dialect.with_cache_mark(
        body, anew=True
    ),
    "ping": lambda body, dialect=wire.Anthropic: dialect.follow_up(
        body, "Thirty days.", ".", 1
    ),
}


class RewriteTests(unittest.TestCase):
    def test_a_note_goes_last_and_the_cache_mark_before_it(self):
        marked = wire.Anthropic.with_cache_mark(CLAUDE)
        noted = wire.Anthropic.with_note(marked, "NOTE")
        last = noted["messages"][-1]["content"]
        self.assertEqual([b.get("text") for b in last], ["And claims?", "NOTE"])
        self.assertEqual(["cache_control" in b for b in last], [True, False])
        self.assertNotIn("cache_control", json.dumps(CLAUDE))
        # An application that marks only what opens its requests gets ours on its conversation,
        # and keeps its own as they are.
        mark = {"type": "ephemeral", "ttl": "1h"}
        own = {
            **CLAUDE,
            "system": [{"type": "text", "text": "x", "cache_control": mark}],
            "tools": [{**CLAUDE["tools"][0], "cache_control": mark}],
        }
        ended = wire.Anthropic.with_cache_mark(own)
        self.assertEqual(
            wire._marks(ended),
            [("tools", 0), ("system", 0), ("messages", 4, "content", 0)],
        )
        self.assertEqual(
            (ended["system"], ended["tools"]), (own["system"], own["tools"])
        )
        self.assertEqual(
            ended["messages"][-1]["content"][0]["cache_control"], {"type": "ephemeral"}
        )
        # One that marks its conversation itself is left as it is, wherever its mark stands.
        within = copy.deepcopy(own)
        within["messages"][2]["content"][0]["cache_control"] = mark
        self.assertIs(wire.Anthropic.with_cache_mark(within), within)
        deep = copy.deepcopy(CLAUDE)
        deep["messages"][2]["content"][0]["content"] = [
            {"type": "text", "text": PASSAGE, "cache_control": mark}
        ]
        self.assertIs(wire.Anthropic.with_cache_mark(deep), deep)
        # So is one with a mark for the whole request, and one whose marks leave no room.
        whole = {**own, "cache_control": mark}
        self.assertIs(wire.Anthropic.with_cache_mark(whole), whole)
        block = {"type": "text", "text": "y", "cache_control": mark}
        full = {**own, "system": [*own["system"], block, block]}
        self.assertIs(wire.Anthropic.with_cache_mark(full), full)
        # Chat Completions: only a model that has to be told is told.
        self.assertIs(wire.OpenAIChat.with_cache_mark(CHAT), CHAT)
        claude = wire.OpenAIChat.with_cache_mark(
            {**CHAT, "model": "anthropic/claude-haiku-5.5"}
        )
        self.assertEqual(
            claude["messages"][-1]["content"][0],
            {"type": "text", "text": "And claims?"},
        )
        self.assertIn("cache_control", claude["messages"][-1]["content"][-1])
        text = {
            **CHAT,
            "model": "claude",
            "messages": [{"role": "user", "content": "Hi"}],
        }
        self.assertEqual(
            wire.OpenAIChat.with_cache_mark(text)["messages"][0]["content"],
            [{"type": "text", "text": "Hi", "cache_control": {"type": "ephemeral"}}],
        )
        # There the instructions are the messages that open the conversation.
        system = [{"type": "text", "text": "Answer.", "cache_control": mark}]
        led = {
            **CHAT,
            "model": "anthropic/claude-haiku-5.5",
            "messages": [{"role": "system", "content": system}, *CHAT["messages"][1:]],
        }
        ended = wire.OpenAIChat.with_cache_mark(led)
        self.assertEqual(ended["messages"][0], led["messages"][0])
        self.assertIn("cache_control", ended["messages"][-1]["content"][-1])
        said = copy.deepcopy(led)
        said["messages"][1]["content"] = [
            {"type": "text", "text": "How long?", "cache_control": mark}
        ]
        self.assertIs(wire.OpenAIChat.with_cache_mark(said), said)
        self.assertEqual(
            wire.OpenAIChat.with_note(CHAT, "NOTE")["messages"][-1],
            {"role": "user", "content": "NOTE"},
        )
        self.assertEqual(
            wire.OpenAIResponses.with_note(RESPONSES, "NOTE")["input"][-1]["content"],
            "NOTE",
        )
        self.assertEqual(
            wire.Gemini.with_note(GEMINI, "NOTE")["contents"][-1]["parts"][-1],
            {"text": "NOTE"},
        )

    def test_a_note_is_never_inside_what_a_request_asks_to_cache(self):
        # A mark for the whole request would cache the note with it. The next request has no
        # note, so nothing it wrote could be read: the mark is put before the note instead.
        whole = {**CLAUDE, "cache_control": {"type": "ephemeral", "ttl": "1h"}}
        noted = wire.Anthropic.with_note(whole, "NOTE")
        self.assertNotIn("cache_control", noted)
        last = noted["messages"][-1]["content"]
        self.assertEqual(last[0]["cache_control"], {"type": "ephemeral", "ttl": "1h"})
        self.assertEqual(last[1], {"type": "text", "text": "NOTE"})
        self.assertIn("cache_control", whole)
        chat = wire.OpenAIChat.with_note(
            {**CHAT, "cache_control": {"type": "ephemeral"}}, "NOTE"
        )
        self.assertNotIn("cache_control", chat)
        self.assertIn("cache_control", chat["messages"][-2]["content"][-1])
        self.assertEqual(chat["messages"][-1], {"role": "user", "content": "NOTE"})
        # The same holds for a ping: the answer is marked, the full stop after it is not.
        ping = wire.Anthropic.follow_up(whole, "Thirty days.", ".", 1)
        self.assertNotIn("cache_control", ping)
        self.assertEqual(
            ping["messages"][-2]["content"][0]["cache_control"]["ttl"], "1h"
        )

    def test_the_tool_to_fetch_a_part_back_is_added_in_each_api_s_own_form(self):
        for path, body in BODIES.items():
            with self.subTest(path=path):
                dialect = wire.dialect_for(path)
                out = dialect.with_tool(body, REOPEN_TOOL, REOPEN_INSTRUCTIONS)
                self.assertIn("reopen", dialect.tool_names(out))
                self.assertIn("search_docs", dialect.tool_names(out))
                scan = dialect.scan(out)
                self.assertTrue(scan.system.startswith("Answer from the documents."))
                self.assertTrue(scan.system.endswith(REOPEN_INSTRUCTIONS))
                self.assertEqual(len(body["tools"]), 1)
        bare = wire.OpenAIChat.with_tool(
            {"messages": [{"role": "user", "content": "Hi"}]}, REOPEN_TOOL, "HOW"
        )
        self.assertEqual(bare["messages"][0], {"role": "system", "content": "HOW"})
        gemini = wire.Gemini.with_tool(GEMINI, REOPEN_TOOL, "HOW")
        self.assertNotIn("additionalProperties", json.dumps(gemini["tools"]))

    def test_a_ping_is_the_conversation_plus_its_answer_and_one_token(self):
        ping = wire.Anthropic.follow_up(CLAUDE, "Thirty days.", ".", 1)
        self.assertEqual(ping["max_tokens"], 1)
        self.assertEqual(ping["messages"][-1], {"role": "user", "content": "."})
        self.assertEqual(
            ping["messages"][-2]["content"],
            [
                {
                    "type": "text",
                    "text": "Thirty days.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        )
        self.assertEqual(len(CLAUDE["messages"]), 5)
        # A thinking budget has to fit under the output limit, so there is no short request to send.
        self.assertIsNone(
            wire.Anthropic.follow_up(
                {**CLAUDE, "thinking": {"type": "enabled", "budget_tokens": 2000}},
                "x",
                ".",
                1,
            )
        )
        chat = wire.OpenAIChat.follow_up(
            {**CHAT, "stream": True, "max_completion_tokens": 900}, "x", ".", 1
        )
        self.assertEqual(
            (chat["max_completion_tokens"], "stream" in chat, "max_tokens" in chat),
            (1, False, False),
        )
        self.assertEqual(
            wire.OpenAIResponses.follow_up(RESPONSES, "x", ".", 1)["max_output_tokens"],
            16,
        )
        gemini = wire.Gemini.follow_up(GEMINI, "x", ".", 1)
        self.assertEqual(gemini["generationConfig"], {"maxOutputTokens": 1})
        self.assertEqual(
            gemini["contents"][-2], {"role": "model", "parts": [{"text": "x"}]}
        )

    def test_behind_an_application_s_marks_within_its_conversation_ours_goes_where_told(
        self,
    ):
        mark = {"type": "ephemeral", "ttl": "1h"}
        asked = {"type": "text", "text": "How long is the warranty?"}
        own = copy.deepcopy(CLAUDE)
        own["messages"][0]["content"] = [{**asked, "cache_control": mark}]
        # Its own way of caching its conversation is kept, unless the end is said to be read.
        self.assertIs(wire.Anthropic.with_cache_mark(own), own)
        ended = wire.Anthropic.with_cache_mark(own, beside=True)
        self.assertEqual(
            wire._marks(ended),
            [("messages", 0, "content", 0), ("messages", 4, "content", 0)],
        )
        self.assertEqual(ended["messages"][:4], own["messages"][:4])
        last = ended["messages"][4]["content"][0]
        self.assertEqual(last["cache_control"], {"type": "ephemeral"})
        # Not where its own mark stands in the last message already,
        there = copy.deepcopy(own)
        there["messages"][4]["content"][0]["cache_control"] = mark
        self.assertIs(wire.Anthropic.with_cache_mark(there, beside=True), there)
        # nor where its marks leave no room, nor behind a mark for the whole request.
        block = {"type": "text", "text": "More.", "cache_control": mark}
        full = {**own, "system": [block, block, block]}
        self.assertIs(wire.Anthropic.with_cache_mark(full, beside=True), full)
        self.assertEqual(
            len(
                wire._marks(
                    wire.Anthropic.with_cache_mark(
                        {**full, "system": [block, block]}, beside=True
                    )
                )
            ),
            4,
        )
        whole = {**own, "cache_control": mark}
        self.assertIs(wire.Anthropic.with_cache_mark(whole, beside=True), whole)
        # A request without marks within its conversation gets ours either way.
        for beside in (False, True):
            ended = wire.Anthropic.with_cache_mark(CLAUDE, beside=beside)
            self.assertEqual(wire._marks(ended), [("messages", 4, "content", 0)])
        # Chat Completions for Claude: the same, and a mark may stand on a message itself.
        chat = copy.deepcopy(CHAT)
        chat["model"] = "anthropic/claude-haiku-5.5"
        chat["messages"][1]["content"] = [{**asked, "cache_control": mark}]
        self.assertIs(wire.OpenAIChat.with_cache_mark(chat), chat)
        ended = wire.OpenAIChat.with_cache_mark(chat, beside=True)
        self.assertEqual(ended["messages"][:5], chat["messages"][:5])
        self.assertEqual(
            [("cache_control" in part) for part in ended["messages"][5]["content"]],
            [False, True],
        )
        there = copy.deepcopy(chat)
        there["messages"][5]["cache_control"] = mark
        self.assertIs(wire.OpenAIChat.with_cache_mark(there, beside=True), there)
        # A provider that caches by itself is told nothing.
        for dialect, body in (
            (wire.OpenAIChat, CHAT),
            (wire.OpenAIResponses, RESPONSES),
            (wire.Gemini, GEMINI),
        ):
            self.assertIs(dialect.with_cache_mark(body, beside=True), body)

    def test_what_stands_before_the_question_is_marked_where_it_is_asked_anew(self):
        """The next request asks this question in other words: what stands before it comes again."""
        mark = {"type": "ephemeral", "ttl": "1h"}
        head = wire.Anthropic.before_question(CLAUDE)
        self.assertEqual(head["messages"], CLAUDE["messages"][:4])
        marked = wire.Anthropic.with_cache_mark(CLAUDE, anew=True)
        self.assertEqual(wire._marks(marked), [("messages", 3, "content", 0)])
        self.assertEqual(marked["messages"][4], CLAUDE["messages"][4])
        self.assertEqual(marked["messages"][:3], CLAUDE["messages"][:3])
        # Its own mark in the conversation is its own way; nothing stands before a first question.
        own = copy.deepcopy(CLAUDE)
        own["messages"][3]["content"][0]["cache_control"] = mark
        self.assertIs(wire.Anthropic.with_cache_mark(own, anew=True), own)
        first = {**CLAUDE, "messages": CLAUDE["messages"][:1]}
        self.assertIsNone(wire.Anthropic.before_question(first))
        # A request that ends on what the assistant began to say asks no question.
        begun = {**CLAUDE, "messages": CLAUDE["messages"][:4]}
        self.assertIsNone(wire.Anthropic.before_question(begun))
        self.assertIs(wire.Anthropic.with_cache_mark(first, anew=True), first)
        # A ping that follows what stands before it ends on that answer, marked, and a full stop.
        ping = wire.Anthropic.follow_up(head, None, ".", 1)
        self.assertEqual(ping["messages"][:3], CLAUDE["messages"][:3])
        self.assertEqual(wire._marks(ping), [("messages", 3, "content", 0)])
        self.assertEqual(ping["messages"][4], {"role": "user", "content": "."})
        self.assertEqual(ping["max_tokens"], 1)
        # Chat Completions for Claude: the instructions open it, and what follows the question goes too.
        chat = copy.deepcopy(CHAT)
        chat["model"] = "anthropic/claude-haiku-5.5"
        chat["messages"].append({"role": "system", "content": "Answer briefly."})
        head = wire.OpenAIChat.before_question(chat)
        self.assertEqual(head["messages"], chat["messages"][:5])
        marked = wire.OpenAIChat.with_cache_mark(chat, anew=True)
        self.assertEqual(
            [("cache_control" in json.dumps(m)) for m in marked["messages"]],
            [False, False, False, False, True, False, False],
        )
        self.assertEqual(marked["messages"][5:], chat["messages"][5:])
        ping = wire.OpenAIChat.follow_up(head, None, ".", 1)
        self.assertEqual(ping["messages"][-1], {"role": "user", "content": "."})
        self.assertIn("cache_control", json.dumps(ping["messages"][-2]))
        # Nothing stands before a first question without instructions.
        alone = {**chat, "messages": [{"role": "user", "content": "Hi"}]}
        self.assertIsNone(wire.OpenAIChat.before_question(alone))
        # A model that caches by itself is told nothing.
        self.assertIs(wire.OpenAIChat.with_cache_mark(CHAT, anew=True), CHAT)

    def test_a_ping_marks_its_answer_only_where_the_request_has_room(self):
        """A request takes four cache marks, and an application may use them all."""
        mark = {"type": "ephemeral", "ttl": "1h"}
        block = {"type": "text", "text": "More.", "cache_control": mark}
        for own in range(5):
            with self.subTest(marks=own):
                claude = copy.deepcopy(CLAUDE)
                claude["system"] = [*claude["system"], *[block] * max(0, own - 1)]
                if own:
                    claude["messages"][2]["content"][0]["cache_control"] = mark
                ping = wire.Anthropic.follow_up(claude, "Thirty days.", ".", 1)
                self.assertEqual(len(wire._marks(ping)), min(own + 1, 4))
                answer = ping["messages"][-2]["content"]
                if own < 4:
                    self.assertEqual(answer[0]["cache_control"], {"type": "ephemeral"})
                else:
                    self.assertEqual(answer, "Thirty days.")
                # What the application marked is as it was.
                self.assertEqual(ping["system"], claude["system"])
                self.assertEqual(ping["messages"][:-2], claude["messages"])
                chat = copy.deepcopy(CHAT)
                chat["model"] = "anthropic/claude-haiku-5.5"
                chat["messages"][0]["content"] = [block] * own or "Answer."
                ping = wire.OpenAIChat.follow_up(chat, "Thirty days.", ".", 1)
                said = json.dumps(ping).count('"cache_control"')
                self.assertEqual(said, min(own + 1, 4))
                self.assertEqual(ping["messages"][:-2], chat["messages"])

    def test_a_request_never_leaves_with_more_than_four_cache_marks_counting_those_in_tool_results(
        self,
    ):
        """A mark on a block inside a tool result counts toward the four a request takes."""
        for name, body in _MARKED_WITHIN_RESULTS.items():
            self.assertEqual(_cache_marks(body), 4)
            for step, made in _MARK_STEPS.items():
                with self.subTest(body=name, step=step):
                    self.assertLessEqual(_cache_marks(made(body)), 4)
            with self.subTest(body=name, step="all"):
                for made in _MARK_STEPS.values():
                    body = made(body)
                self.assertLessEqual(_cache_marks(body), 4)

    def test_a_request_one_cache_mark_short_of_the_limit_is_filled_to_it_and_no_further(
        self,
    ):
        three = copy.deepcopy(_MARKED_WITHIN_RESULTS["none ahead"])
        del three["messages"][5]["content"][0]["cache_control"]
        chat = copy.deepcopy(CHAT)
        chat["model"] = "anthropic/claude-haiku-5.5"
        block = {
            "type": "text",
            "text": "More.",
            "cache_control": {"type": "ephemeral"},
        }
        chat["messages"][0]["content"] = [block] * 3
        for dialect, body in ((wire.Anthropic, three), (wire.OpenAIChat, chat)):
            with self.subTest(dialect=dialect.name):
                self.assertEqual(_cache_marks(body), 3)
                for step in ("boundaries", "header", "end", "ping"):
                    body = _MARK_STEPS[step](body, dialect)
                    self.assertIn(_cache_marks(body), (3, 4))
                self.assertEqual(_cache_marks(body), 4)

    def test_a_ping_after_a_streamed_request_carries_no_stream_options(self):
        """A request that does not stream may not say how to stream, as the first one did."""
        streamed = {"stream": True, "stream_options": {"include_usage": True}}
        for dialect, body in (
            (wire.OpenAIChat, CHAT),
            (wire.OpenAIResponses, RESPONSES),
            (wire.Anthropic, {**CLAUDE, "stream": True}),
        ):
            body = {**streamed, **body} if dialect is not wire.Anthropic else body
            for made in (
                dialect.again(body, 1),
                dialect.follow_up(body, "Two years.", ".", 1),
            ):
                with self.subTest(dialect=dialect.name):
                    self.assertNotIn("stream", made)
                    self.assertNotIn("stream_options", made)

    def test_a_schema_is_found_and_replaced_where_each_api_keeps_it(self):
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
        wider = {"type": "object", "properties": {"answer": {}, "more": {}}}
        cases = {
            wire.OpenAIChat: {
                **CHAT,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "a", "schema": schema},
                },
            },
            wire.Anthropic: {
                **CLAUDE,
                "output_config": {"format": {"type": "json_schema", "schema": schema}},
            },
            wire.OpenAIResponses: {
                **RESPONSES,
                "text": {
                    "format": {"type": "json_schema", "name": "a", "schema": schema}
                },
            },
            wire.Gemini: {
                **GEMINI,
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": schema,
                },
            },
        }
        for dialect, body in cases.items():
            with self.subTest(dialect=dialect.name):
                self.assertEqual(dialect.schema(body), schema)
                self.assertEqual(
                    dialect.schema(dialect.with_schema(body, wider)), wider
                )
                self.assertEqual(dialect.schema(body), schema)
        self.assertIsNone(
            wire.OpenAIChat.schema({**CHAT, "response_format": {"type": "json_object"}})
        )
        self.assertIsNone(wire.Anthropic.schema(CLAUDE))


class ReplyTests(unittest.TestCase):
    def test_a_reply_is_read_the_same_from_each_api(self):
        replies = {
            wire.OpenAIChat: {
                "model": "m",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Thirty days.",
                            "tool_calls": [
                                {
                                    "id": "c9",
                                    "function": {
                                        "name": "reopen",
                                        "arguments": '{"reference": "ctx:1"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3, "cost": 0.002},
            },
            wire.Anthropic: {
                "model": "m",
                "content": [
                    {"type": "text", "text": "Thirty days."},
                    {
                        "type": "tool_use",
                        "id": "c9",
                        "name": "reopen",
                        "input": {"reference": "ctx:1"},
                    },
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 10, "output_tokens": 3},
            },
            wire.OpenAIResponses: {
                "model": "m",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Thirty days."}],
                    },
                    {
                        "type": "function_call",
                        "call_id": "c9",
                        "name": "reopen",
                        "arguments": '{"reference": "ctx:1"}',
                    },
                ],
                "usage": {"input_tokens": 10, "output_tokens": 3},
            },
            wire.Gemini: {
                "modelVersion": "m",
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Thirty days."},
                                {
                                    "functionCall": {
                                        "id": "c9",
                                        "name": "reopen",
                                        "args": {"reference": "ctx:1"},
                                    }
                                },
                            ],
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 3},
            },
        }
        for dialect, body in replies.items():
            with self.subTest(dialect=dialect.name):
                reply = dialect.reply(body)
                self.assertEqual((reply.text, reply.model), ("Thirty days.", "m"))
                self.assertEqual(
                    reply.calls,
                    [
                        {
                            "id": "c9",
                            "name": "reopen",
                            "arguments": {"reference": "ctx:1"},
                        }
                    ],
                )
                self.assertEqual(wire.get(body, reply.paths[0]), "Thirty days.")
                self.assertIsNotNone(reply.usage)
                without = dialect.without_tool(body, "reopen")
                self.assertEqual(dialect.reply(without).calls, [])
                self.assertEqual(dialect.reply(without).text, "Thirty days.")
                self.assertEqual(len(dialect.reply(body).calls), 1)
        self.assertEqual(wire.OpenAIChat.reply(replies[wire.OpenAIChat]).cost, 0.002)
        chat = wire.OpenAIChat.without_tool(replies[wire.OpenAIChat], "reopen")
        self.assertEqual(chat["choices"][0]["finish_reason"], "stop")
        claude = wire.Anthropic.without_tool(replies[wire.Anthropic], "reopen")
        self.assertEqual(claude["stop_reason"], "end_turn")

    def test_a_reply_the_output_limit_ended_says_so(self):
        cut = {
            "/v1/chat/completions": {
                "choices": [{"message": {"content": "A"}, "finish_reason": "length"}]
            },
            "/v1/messages": {
                "content": [{"type": "text", "text": "A"}],
                "stop_reason": "max_tokens",
            },
            "/v1/responses": {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
            },
            "/v1beta/models/m:generateContent": {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "A"}]},
                        "finishReason": "MAX_TOKENS",
                    }
                ]
            },
        }
        whole = {
            "/v1/chat/completions": {
                "choices": [{"message": {"content": "A"}, "finish_reason": "stop"}]
            },
            "/v1/messages": {
                "content": [{"type": "text", "text": "A"}],
                "stop_reason": "end_turn",
            },
            "/v1/responses": {"status": "completed", "output": []},
            "/v1beta/models/m:generateContent": {
                "candidates": [
                    {"content": {"parts": [{"text": "A"}]}, "finishReason": "STOP"}
                ]
            },
        }
        for path in cut:
            with self.subTest(path=path):
                dialect = wire.dialect_for(path)
                self.assertTrue(dialect.reply(cut[path]).cut)
                self.assertFalse(dialect.reply(whole[path]).cut)

    def test_a_text_block_left_empty_is_dropped(self):
        body = {
            "content": [
                {"type": "text", "text": "Thirty days."},
                {"type": "text", "text": ""},
            ]
        }
        self.assertEqual(
            wire.Anthropic.prune(body)["content"],
            [{"type": "text", "text": "Thirty days."}],
        )
        only = {"content": [{"type": "text", "text": ""}]}
        self.assertIs(wire.Anthropic.prune(only), only)

    def test_server_sent_events_are_split_wherever_the_bytes_were_cut(self):
        raw = (
            b'event: a\ndata: {"n": 1}\n\n'
            b": keep-alive\n\n"
            b'data: {"n": 2}\r\n\r\n'
            b"data: [DONE]\n\n"
        )
        whole = list(wire.sse_events([raw]))
        self.assertEqual(
            [(name, data) for _, name, data in whole],
            [("a", {"n": 1}), (None, None), (None, {"n": 2}), (None, None)],
        )
        self.assertEqual(b"".join(r for r, _, _ in whole), raw)
        for size in (1, 3, 7, 50):
            pieces = [raw[i : i + size] for i in range(0, len(raw), size)]
            self.assertEqual(
                [(n, d) for _, n, d in wire.sse_events(pieces)],
                [(n, d) for _, n, d in whole],
            )
        self.assertEqual(
            list(wire.sse_events([wire.sse_bytes("x", {"k": 1})]))[0][1:],
            ("x", {"k": 1}),
        )


# Where the conversation of each API's request is kept, to make one that goes on from another.
SAID = {
    "/v1/chat/completions": "messages",
    "/v1/messages": "messages",
    "/v1/responses": "input",
    "/v1beta/models/gemini-2.5-flash-lite:generateContent": "contents",
}


def hashed(path, body, ours=None, **more):
    """A request as its provider's cache reads it, by `wire.prefix`.

    `ours` says whether a cache mark of ours stands at its end. By default one does wherever
    `with_cache_mark` would add it.
    """
    dialect = wire.dialect_for(path)
    if ours is None:
        ours = dialect.with_cache_mark(body) is not body
    return wire.prefix(dialect, body, wire.model_of(path), ours=ours, **more)


class PrefixTests(unittest.TestCase):
    """A request as the provider's cache reads it: what a request after it has to begin with."""

    def test_a_request_that_goes_on_begins_with_all_that_the_one_before_left(self):
        for path, body in BODIES.items():
            with self.subTest(path=path):
                key = SAID[path]
                before = hashed(path, {**body, key: body[key][:-2]})
                now = hashed(path, body)
                self.assertTrue(now.begins_with(before))
                self.assertFalse(before.begins_with(now))
                self.assertEqual(now.shared(before), len(before.hashes))
                self.assertEqual(now.opened(), before.opened())
                # One word of the first thing said is another conversation from there on.
                at = next(i for i, m in enumerate(body[key]) if m["role"] == "user")
                first = body[key][at]
                piece = "parts" if key == "contents" else "content"
                said = first[piece]
                other = (
                    [{"text": "How long is the guarantee?"}]
                    if piece == "parts"
                    else "How long is the guarantee?"
                )
                self.assertNotEqual(said, other)
                rest = [*body[key][:at], {**first, piece: other}, *body[key][at + 1 :]]
                changed = hashed(path, {**body, key: rest})
                self.assertFalse(changed.begins_with(before))
                self.assertEqual(changed.parted(before), "an earlier message")
                self.assertEqual(changed.opened(), before.opened())

    def test_what_opens_a_request_is_told_apart(self):
        before = hashed("/v1/messages", {**CLAUDE, "messages": CLAUDE["messages"][:1]})
        for change, what in (
            ({"model": "claude-haiku-5-5"}, "the model or what is set for it"),
            ({"thinking": {"type": "adaptive"}}, "the model or what is set for it"),
            ({"tool_choice": {"type": "none"}}, "the model or what is set for it"),
            ({"output_config": {"effort": "low"}}, "the model or what is set for it"),
            ({"tools": [{"name": "search", "input_schema": {}}]}, "the tools"),
            ({"tools": [*CLAUDE["tools"], {"name": "more"}]}, "the tools"),
            ({"tools": []}, "the tools"),
            ({"system": "Answer from the documents!"}, "the instructions"),
            (
                {"system": [*CLAUDE["system"], {"type": "text", "text": "Briefly."}]},
                "the instructions",
            ),
        ):
            with self.subTest(change=change):
                now = hashed("/v1/messages", {**CLAUDE, **change})
                self.assertFalse(now.begins_with(before))
                self.assertEqual(now.parted(before), what)
        # The hashes of what opens it: all of it, without the instructions, the settings alone.
        other = hashed("/v1/messages", {**CLAUDE, "system": "Something else."})
        self.assertNotEqual(other.opened()[0], before.opened()[0])
        self.assertEqual(other.opened()[1:], before.opened()[1:])
        # Messages that only instruct open a request as instructions do.
        system = {"role": "system", "content": "Answer from the documents, briefly."}
        briefly = {**CHAT, "messages": [system, *CHAT["messages"][1:]]}
        briefly = hashed("/v1/chat/completions", briefly)
        self.assertEqual(
            briefly.parted(hashed("/v1/chat/completions", CHAT)), "the instructions"
        )
        for path, change in (
            ("/v1/chat/completions", {"response_format": {"type": "json_object"}}),
            ("/v1/chat/completions", {"prompt_cache_key": "another"}),
            ("/v1/responses", {"reasoning": {"effort": "high"}}),
            ("/v1/responses", {"instructions": "Answer briefly."}),
            ("/v1/responses", {"text": {"verbosity": "low"}}),
            (list(BODIES)[3], {"cachedContent": "cachedContents/1"}),
            (list(BODIES)[3], {"systemInstruction": {"parts": [{"text": "Briefly."}]}}),
        ):
            with self.subTest(path=path, change=change):
                body = BODIES[path]
                self.assertFalse(
                    hashed(path, {**body, **change}).begins_with(hashed(path, body))
                )

    def test_what_a_cache_does_not_go_by_is_no_change(self):
        before = hashed("/v1/messages", CLAUDE)
        mark = {"type": "ephemeral", "ttl": "1h"}
        marked = copy.deepcopy(CLAUDE)
        marked["system"][0]["cache_control"] = mark
        marked["tools"][0]["cache_control"] = mark
        marked["messages"][2]["content"][0]["cache_control"] = mark
        marked["messages"][0]["content"] = [
            {"type": "text", "text": CLAUDE["messages"][0]["content"]}
        ]
        marked["system"] = [
            {
                "type": "text",
                "text": "x-anthropic-billing-header: cc_version=2.1; cch=0a1;",
            },
            *marked["system"],
        ]
        marked["tools"].append(
            {"name": "later", "input_schema": {}, "defer_loading": True}
        )
        marked.update(
            max_tokens=1, stream=True, metadata={"user_id": "u"}, temperature=0
        )
        now = hashed("/v1/messages", marked)
        self.assertEqual(list(now.hashes), list(before.hashes))
        self.assertEqual(now.opens, before.opens)
        # The same keys in another order are another request to a cache.
        ordered = copy.deepcopy(CLAUDE)
        ordered["messages"][1]["content"][2]["input"] = {"query": "a", "limit": 3}
        swapped = copy.deepcopy(CLAUDE)
        swapped["messages"][1]["content"][2]["input"] = {"limit": 3, "query": "a"}
        self.assertFalse(
            hashed("/v1/messages", swapped).begins_with(hashed("/v1/messages", ordered))
        )
        # A word, a number, a list and an object that say the same are four things.
        told = [wire._told(value) for value in ("1", 1, None, [1], ["1"], {"a": "1"})]
        self.assertEqual(len(set(told)), len(told))
        chat = copy.deepcopy(CHAT)
        chat["messages"][1]["content"] = [
            {
                "type": "text",
                "text": CHAT["messages"][1]["content"],
                "prompt_cache_breakpoint": {"mode": "explicit"},
            }
        ]
        self.assertEqual(
            list(hashed("/v1/chat/completions", {**chat, "max_tokens": 1}).hashes),
            list(hashed("/v1/chat/completions", CHAT).hashes),
        )

    def test_what_the_provider_holds_ends_at_the_last_mark_where_it_has_to_be_told(
        self,
    ):
        mark = {"type": "ephemeral"}
        # As it goes out, a request without a mark leaves nothing in the cache.
        sent = hashed("/v1/messages", CLAUDE, ours=False)
        self.assertEqual((sent.kept, sent.conversation), (0, False))
        # As an application wrote it, a mark of ours will stand at its end: all of it.
        plain = hashed("/v1/messages", CLAUDE)
        self.assertEqual(plain.kept, len(plain.hashes))
        self.assertTrue(plain.conversation)
        # So it will where the application marks only what opens its request.
        ahead = copy.deepcopy(CLAUDE)
        ahead["system"][0]["cache_control"] = mark
        ahead["tools"][0]["cache_control"] = mark
        ours = hashed("/v1/messages", ahead)
        self.assertEqual(ours.kept, len(ours.hashes))
        ahead = hashed("/v1/messages", ahead, ours=False)
        self.assertEqual(ahead.kept, ahead.opens[-1])
        self.assertFalse(ahead.conversation)
        # What is rewritten behind the last mark is not in the cache, and so no change to it.
        rewritten = {
            **CLAUDE,
            "messages": [{"role": "user", "content": "Something else."}],
        }
        self.assertTrue(hashed("/v1/messages", rewritten).begins_with(ahead))
        self.assertFalse(hashed("/v1/messages", rewritten).begins_with(plain))
        self.assertFalse(hashed("/v1/messages", rewritten).begins_with(ours))
        # A mark within the conversation is the application's own way of caching it: up to there.
        inside = copy.deepcopy(CLAUDE)
        inside["messages"][2]["content"][0]["cache_control"] = mark
        inside = hashed("/v1/messages", inside)
        self.assertEqual(inside.kept, inside.opens[-1] + 5)
        # The word with nothing behind it is no mark, on a piece or on the request.
        empty = copy.deepcopy(CLAUDE)
        empty["messages"][2]["content"][0]["cache_control"] = None
        empty["cache_control"] = None
        self.assertEqual(hashed("/v1/messages", empty, ours=False).kept, 0)
        empty = hashed("/v1/messages", empty)
        self.assertEqual(empty.kept, len(empty.hashes))
        # Four marks ahead of the conversation leave no room for ours.
        full = copy.deepcopy(CLAUDE)
        block = {"type": "text", "text": "More.", "cache_control": mark}
        full["system"] = [{**full["system"][0], "cache_control": mark}, block, block]
        full["tools"][0]["cache_control"] = mark
        full = hashed("/v1/messages", full)
        self.assertEqual((full.kept, full.conversation), (full.opens[-1], False))
        # One mark for the whole request stands on its last piece, whatever else is marked.
        whole = copy.deepcopy(CLAUDE)
        whole["system"][0]["cache_control"] = mark
        for own in (True, False):
            held = hashed("/v1/messages", {**whole, "cache_control": mark}, ours=own)
            self.assertEqual(held.kept, len(held.hashes))
        # A provider that caches by itself holds all of it, whatever is marked.
        chat = copy.deepcopy(CHAT)
        chat["messages"][0]["content"] = [
            {"type": "text", "text": "Answer.", "cache_control": mark}
        ]
        alone = hashed("/v1/chat/completions", chat, ours=False)
        self.assertEqual(alone.kept, len(alone.hashes))
        claude = {**chat, "model": "claude-sonnet-5-5"}
        sent = hashed("/v1/chat/completions", claude, ours=False)
        self.assertEqual((sent.kept, sent.conversation), (sent.opens[-1], False))
        written = hashed("/v1/chat/completions", claude)
        self.assertEqual(written.kept, len(written.hashes))

    def test_what_stands_at_the_end_for_one_request_only_does_not_have_to_come_again(
        self,
    ):
        for path, body in BODIES.items():
            with self.subTest(path=path):
                dialect = wire.dialect_for(path)
                noted = dialect.with_note(body, "Which parts did you need?")
                plain, asked = hashed(path, body), hashed(path, noted, tail=1)
                self.assertEqual(len(asked.hashes), len(plain.hashes) + 1)
                self.assertEqual(asked.kept, plain.kept)
                follow = dialect.follow_up(
                    body, "They are handled in ten days.", ".", 1
                )
                self.assertTrue(hashed(path, follow).begins_with(asked))
                self.assertTrue(hashed(path, dialect.again(body, 1)).begins_with(asked))
        # An instruction at the end may be there for this request only, and so may a list of ours.
        listed = wire.OpenAIResponses.with_cleared(RESPONSES, "Cleared: ctx:1")
        listed = hashed("/v1/responses", listed)
        self.assertEqual(listed.kept, len(listed.hashes) - 1)
        later = {
            **CLAUDE,
            "messages": [
                *CLAUDE["messages"],
                {"role": "system", "content": "Be brief."},
            ],
        }
        later = hashed("/v1/messages", later)
        self.assertEqual(later.kept, len(later.hashes) - 1)
        # What opens a request is held whatever follows it.
        opening = {**CHAT, "messages": CHAT["messages"][:1]}
        opening = hashed("/v1/chat/completions", opening)
        self.assertEqual((opening.kept, opening.opens), (3, (1, 2, 3)))

    def test_a_request_read_twice_hashes_each_piece_once(self):
        known: dict = {}
        first = hashed("/v1/messages", CLAUDE, known=known)
        marked = wire.Anthropic.with_cache_mark(CLAUDE)
        seen = []
        told = wire.hashing._told

        def counting(value):
            seen.append(value)
            return told(value)

        wire.hashing._told = counting
        try:
            second = hashed("/v1/messages", marked, known=known)
        finally:
            wire.hashing._told = told
        self.assertEqual(list(second.hashes), list(first.hashes))
        # Its settings, and the one block that a mark made anew.
        self.assertEqual(len([value for value in seen if isinstance(value, list)]), 2)


if __name__ == "__main__":
    unittest.main()
