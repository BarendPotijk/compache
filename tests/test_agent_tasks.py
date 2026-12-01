"""Fit, record and apply a tool-aware policy inside a single parent turn."""

import json
import tempfile
import unittest
from pathlib import Path

from fakes import FakeModel
from test_agent_live import Agent, Chat, Claude, Clock, Codex, policy, result, worker

import compache
from compache import agent
from compache.agent_tools import tool_group
from compache.record import load, load_calls, thread_name

FIXTURE = Path(__file__).resolve().parents[1] / "benchmarks" / "agent_tasks"


class AgentTaskTests(unittest.TestCase):
    def test_child_traffic_during_a_delegation_does_not_refresh_the_parent(self):
        class ReviewTools(Claude):
            def body(self, stream):
                body = super().body(stream)
                body["tools"].append(
                    {
                        "name": "delegate_review",
                        "input_schema": {"type": "object", "properties": {}},
                    }
                )
                return body

        def delegate(request, count):
            if count == 0 and any("Parent audit" in t for t in request["texts"]):
                return {
                    "text": "Delegate.",
                    "tool": ("delegate_review", {"area": "tests"}),
                }

        for cap in (0, 1):
            with self.subTest(cap=cap), tempfile.TemporaryDirectory() as folder:
                artifact = dict(policy(rounds=None).artifact)
                artifact["recipe"] = {
                    **artifact["recipe"],
                    "pings_by_tool": [[tool_group(["delegate_review"]), cap]],
                }
                clock = Clock()
                model = FakeModel(worker(1, delegate), clock=clock)
                live = compache.Live(
                    compache.Policy(artifact), record=folder, clock=clock
                )
                parent = Agent(live, ReviewTools(), model, thread="parent")
                child = Agent(live, ReviewTools(), model, thread="child")
                parent.shape.ask("Parent audit " + "private parent evidence " * 600)
                _, calls = parent.call()
                self.assertEqual(calls[0][1], "delegate_review")
                clock.at += 175
                self.assertEqual(child.run("Check child material"), "All done.")
                clock.at += 82
                self.assertEqual(live.tick(), cap)
                clock.at += 130
                parent.shape.answer([(calls[0][0], result(1))])
                self.assertEqual(parent.call()[0], "All done.")
                rows = [
                    r
                    for r in load_calls(folder)
                    if r["thread"] == thread_name("parent")
                ]
                self.assertEqual(
                    [r["kind"] for r in rows], ["answer"] + ["ping"] * cap + ["answer"]
                )
                read = rows[-1]["usage"]["cache_read"]
                if cap:
                    self.assertGreater(read, 3000)
                else:
                    self.assertEqual(read, 0)

    def test_batch_identity_is_order_invariant_and_requires_all_names(self):
        self.assertEqual(tool_group(["search", "read"]), tool_group(["read", "search"]))
        self.assertNotEqual(tool_group(["read"]), tool_group(["read", "read"]))
        self.assertIsNone(tool_group(["read", None]))

    def test_proxy_and_record_use_the_same_batch_on_streaming_tool_calls(self):
        group = tool_group(["read"])
        artifact = dict(policy(tool_pings=0).artifact)
        artifact["recipe"] = {**artifact["recipe"], "pings_by_tool": [[group, 1]]}
        for dialect in (Chat, Claude, Codex):
            with self.subTest(dialect=dialect), tempfile.TemporaryDirectory() as folder:
                clock = Clock()
                live = compache.Live(
                    compache.Policy(artifact), record=folder, clock=clock
                )
                model = FakeModel(worker(1), clock=clock)
                app = Agent(live, dialect(), model, stream=True)
                app.shape.ask("Complete the review")
                _, calls = app.call()
                self.assertEqual(len(calls), 1)
                clock.at += 256
                self.assertEqual(live.tick(), 1)
                clock.at += 130
                app.shape.answer([(calls[0][0], result(1))])
                app.call()
                rows, _ = load(folder)
                (thread,) = compache.load_threads(rows)
                dispatched, final = thread.runs[0].steps
                self.assertEqual(dispatched.tool_group, group)
                self.assertIsNone(final.tool_group)
                self.assertNotIn('"read"', (Path(folder) / "turns.jsonl").read_text())

    def test_session_can_cut_around_older_evidence_and_age_it_out_later(self):
        artifact = dict(policy(1, 0).artifact)
        artifact["recipe"] = {
            **artifact["recipe"],
            "keep_by_tool": [[tool_group(["spec"]), 3]],
        }
        session = compache.Policy(artifact).session("parent")
        turn = session.prepare("Audit", at=0)
        for i, tool in enumerate(("spec", "read", "read", "read"), 1):
            session.replied(turn, calls=[{}], tool_names=[tool], at=i * 10)
            turn = session.extend(
                turn, [{"part_id": f"r{i}", "text": "data " * 1200}], at=i * 10 + 1
            )
            if i == 3:
                self.assertEqual(turn.archived_ids, {"r2"})
        self.assertEqual(turn.archived_ids, {"r1", "r2", "r3"})
        self.assertIn("data", str(session.reopen("r1")))

    def test_parent_timer_uses_its_own_prefix_and_stops_at_expiry(self):
        keep = policy(tool_pings=1)
        parent, child = (keep.session(name) for name in ("parent", "worker"))
        first = parent.prepare("Audit", ["Parent evidence" * 100], at=0)
        parent.replied(first, calls=[{}], tool_names=["delegate"], at=4)
        sub = child.prepare("Investigate", ["Child evidence" * 100], at=200)
        child.replied(sub, calls=[{}], at=203)
        self.assertEqual(parent.next_ping_at, 255)
        self.assertEqual(child.next_ping_at, 455)
        self.assertEqual(parent.ping(at=255).parts, first.parts)
        self.assertIsNone(child.ping(at=255))
        self.assertFalse(child.ping_sent(at=255, usage={"input_tokens": 500}))
        self.assertEqual(child.next_ping_at, 455)
        self.assertFalse(child.ping_sent(at=455, usage={"input_tokens": 500}))
        self.assertIsNone(child.next_ping_at)
        self.assertIsNone(parent.ping(at=300))
        self.assertIsNone(parent.next_ping_at)
        # A long model generation is distinct from a long tool wait.
        later = parent.extend(first, ["returned"], at=400)
        parent.replied(later, calls=[{}], at=701)
        self.assertIsNone(parent.next_ping_at)

    def test_fit_round_trip_and_whole_task_holdout(self):
        train = FIXTURE / "train.jsonl"
        fitted = compache.fit(train, lifetimes=[])
        history = compache.load_threads(train)
        self.assertLess(len({t.task_id for t in history}), len(history))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policy.json"
            fitted.save(path)
            fitted = compache.Policy.load(path)
        self.assertTrue(fitted.recipe.keep_by_tool)
        self.assertTrue(fitted.recipe.pings_by_tool)
        self.assertGreaterEqual(fitted.summary["coverage"], fitted.min_retention)
        # Even a new worker ID cannot cross the task split.
        sibling = {
            "thread_id": "unseen-worker",
            "task_id": history[0].task_id,
            "runs": [{"started_at": 1, "input": "test", "output": "done"}],
        }
        with self.assertRaisesRegex(compache.ContractError, "training task"):
            compache.replay(fitted, [sibling])
        report = compache.replay(fitted, FIXTURE / "heldout.jsonl")
        self.assertGreater(report["cuts"], 0)
        self.assertGreater(report["pings"], 0)
        self.assertGreater(report["relying_calls"], 0)

    def test_legacy_record_and_unknown_batch_use_the_pooled_policy(self):
        data = json.loads((FIXTURE / "train.jsonl").read_text().splitlines()[0])
        for step in data["runs"][0]["steps"]:
            step.pop("tool_names", None)
        (thread,) = compache.load_threads([data])
        self.assertTrue(
            all(c.tool_group is None for c in agent.calls_of(thread, policy().spec))
        )
        self.assertEqual(policy(tool_pings=2).recipe.wait_cap(tool_group(["new"])), 2)
