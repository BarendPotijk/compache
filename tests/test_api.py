"""The top-level API: fit, replay, a live session, the price sheet and the profile."""

import json
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

import compache
from compache.errors import ContractError
from compache.models import cache_lifetimes, model_spec, pricing
from compache.optimizer.contracts import ModelSpec
from compache.learn import seconds
from compache.threads import Thread, recorded, write_threads

from helpers import labels_for, thread

ANSWER = "An observed final answer. " * 60


def threads(gap=400, count=4, n=6):
    out = []
    for i in range(count):
        data = thread(tid=f"t{i}", n=n, gap=gap).to_dict()
        for run in data["runs"]:
            run["output"]["text"] = ANSWER
        out.append(Thread.from_dict(data))
    return out


def labels(sample):
    # Every later turn needs the first retrieved document.
    return [row for t in sample for row in labels_for(t, need_old=True)]


SPEC = ModelSpec(
    "test",
    context_tokens=100_000,
    cache_ttl_seconds=300,
    cache_min_tokens=16,
    cache_block_tokens=8,
)


def fitted():
    sample = threads()
    return compache.fit(
        sample,
        labels(sample),
        model=SPEC,
        system_prompt="Answer from the supplied notes.",
        folds=2,
        share_headers=False,
    )


class FitTests(unittest.TestCase):
    def test_fit_reports_the_decision_and_saves_a_small_policy(self):
        policy = fitted()
        summary = policy.summary
        self.assertEqual(
            (summary["threads"], summary["turns"], summary["labelled_turns"]),
            (4, 24, 24),
        )
        self.assertEqual(summary["keep"]["answers"], 0)
        self.assertIsNone(summary["keep"]["retrieved"])
        self.assertGreater(summary["max_pings"], 0)
        self.assertGreater(summary["saving"], 0.3)
        self.assertEqual(
            summary["cost_per_1000_turns"]["unit"], "input-token equivalents"
        )
        text = policy.describe()
        self.assertIn(
            "Keep all questions, no earlier answers and all retrieved text.", text
        )
        self.assertIn("keep-warm ping", text)
        self.assertIn("cheaper than keeping everything", text)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "policy.json"
            policy.save(path)
            self.assertLess(path.stat().st_size, 50_000)
            again = compache.Policy.load(path)
            self.assertEqual(again.summary, summary)
            self.assertEqual(again.recipe, policy.recipe)

    def test_custom_retention_reaches_the_calculator_and_survives_loading(self):
        sample = threads()
        policy = compache.fit(sample, labels(sample), model=SPEC, min_retention=0.95)
        self.assertEqual(
            policy.artifact["workload"]["scenario"]["retentionRequirement"], 0.95
        )
        self.assertGreaterEqual(policy.summary["coverage"], 0.95)
        self.assertEqual(
            compache.Policy(json.loads(json.dumps(policy.artifact))).min_retention, 0.95
        )
        calculator = compache.profile(sample, model=SPEC, policy=policy)["calculator"]
        self.assertEqual(calculator["scenario"]["retentionRequirement"], 0.95)
        with self.assertRaisesRegex(ContractError, "min_retention"):
            compache.fit(sample, model=SPEC, min_retention=1.01)
        with self.assertRaisesRegex(ContractError, "min_retention"):
            compache.fit(sample, model=SPEC, min_retention=0.95, tradeoff_floor=0.6)
        # Earlier chat artifacts could explicitly allow a lower minimum.
        legacy = {
            **policy.artifact,
            "retention_floor": 0.95,
            "recipe_selection": {"tradeoff_floor": 0.8},
        }
        self.assertEqual(compache.Policy(legacy).min_retention, 0.8)

    def test_threads_read_minutes_after_they_ended_fit_too(self):
        # A read time stored less than a day after every thread ended is passed over: nobody can yet
        # have been seen to stay away for a day, so the threads are taken to be over, as a record's are.
        sample = threads()
        ended = max(seconds(t.runs[-1].ended_at) for t in sample)

        def fit(**said):
            return compache.fit(
                sample, labels(sample), model=SPEC, folds=2, share_headers=False, **said
            )

        def read(after):
            at = datetime.fromtimestamp(ended + after, timezone.utc).isoformat()
            return mock.patch(
                "compache.api.recorded",
                lambda rows: {**recorded(rows), "observed_until": at},
            )

        with read(after=60):
            soon = fit()
        self.assertEqual(soon.recipe, fit().recipe)
        self.assertEqual(soon.summary, fit().summary)
        # An `observed_until` passed in is used as given, and a read time a day or more later is used.
        at = datetime.fromtimestamp(ended + 60, timezone.utc).isoformat()
        with self.assertRaisesRegex(ContractError, "fully observed"):
            fit(observed_until=at)
        with read(after=90_000):
            fit()

    def test_the_cache_lifetime_is_fitted_where_a_model_has_several(self):
        sample = threads(gap=1500)
        policy = compache.fit(
            sample,
            labels(sample),
            model="claude-sonnet-5-5",
            system_prompt="Answer from the supplied notes.",
            folds=2,
            share_headers=False,
        )
        self.assertEqual(policy.cache_lifetime, 3600)
        self.assertEqual(policy.summary["cache_lifetime_seconds"], 3600)
        self.assertEqual(policy.cache_control, {"type": "ephemeral", "ttl": "1h"})
        self.assertIn("Ask for one-hour cache entries.", policy.describe())
        self.assertIn("Caching alone, at its best, would cost $", policy.describe())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.json"
            policy.save(path)
            self.assertEqual(compache.Policy.load(path).cache_lifetime, 3600)
        # Users back in seconds, or a model with one lifetime: the provider's default, asked for nothing.
        quick = threads(gap=40)
        for other in (
            compache.fit(quick, labels(quick), model="claude-sonnet-5-5", folds=2),
            compache.fit(sample, labels(sample), model="gpt-6-luna", folds=2),
            compache.fit(sample, labels(sample), model=SPEC, folds=2),
        ):
            self.assertIsNone(other.cache_lifetime)
            self.assertEqual(other.cache_control, {"type": "ephemeral"})
            self.assertNotIn("cache entries", other.describe())

    def test_the_lifetime_is_fitted_for_what_conversations_share_too(self):
        # Users who come once, 20 minutes apart. Behind a long system prompt they read each other's cache.
        start = 1_780_000_000
        sample = [
            {
                "thread_id": f"t{i}",
                "runs": [
                    {
                        "started_at": start + i * 1200 + n * 60,
                        "ended_at": start + i * 1200 + n * 60 + 5,
                        "input": "Where is it?",
                        "output": "On the second floor.",
                    }
                    for n in range(2)
                ],
            }
            for i in range(8)
        ]
        shared = "Rules of the house. " * 4000
        for share, lifetime in ((True, 3600), (False, None)):
            policy = compache.fit(
                sample,
                model="claude-sonnet-5-5",
                system_prompt=shared,
                share_headers=share,
                folds=2,
            )
            self.assertEqual(policy.cache_lifetime, lifetime)

    def test_a_lifetime_is_one_that_a_request_can_ask_for(self):
        sample = threads(gap=1500)
        spec = model_spec("claude-sonnet-5-5")
        with self.assertRaisesRegex(ContractError, "7200 seconds"):
            compache.fit(
                sample,
                labels(sample),
                model="claude-sonnet-5-5",
                folds=2,
                lifetimes=[replace(spec, cache_ttl_seconds=7200, write_multiplier=2.5)],
            )
        policy = compache.fit(
            sample, labels(sample), model="claude-sonnet-5-5", folds=2
        )
        default = policy.at_default_lifetime()
        self.assertEqual((policy.cache_lifetime, default.cache_lifetime), (3600, None))
        self.assertEqual(default.spec, spec)
        self.assertEqual(
            (default.recipe, default.max_pings), (policy.recipe, policy.max_pings)
        )
        self.assertIs(default.at_default_lifetime(), default)
        # A policy that says what it would do anyway asks for nothing.
        same = compache.Policy({**default.artifact, "standard_spec": spec.to_dict()})
        self.assertIsNone(same.cache_lifetime)
        self.assertEqual(same.cache_control, {"type": "ephemeral"})

    def test_a_replay_prices_keeping_everything_as_an_application_does_by_itself(self):
        def fit(**options):
            return compache.fit(
                train,
                labels(train),
                model="claude-sonnet-5-5",
                folds=2,
                share_headers=False,
                **options,
            )

        train, unseen = threads(gap=1500), threads(gap=1400, count=3)
        for i, t in enumerate(unseen):
            unseen[i] = Thread.from_dict(
                json.loads(json.dumps(t.to_dict()).replace(t.thread_id, f"u{i}"))
            )
        lasting, standard = fit(), fit(lifetimes=())
        self.assertEqual(
            (lasting.cache_lifetime, standard.cache_lifetime), (3600, None)
        )
        one, two = (
            compache.replay(p, unseen, share_headers=False) for p in (lasting, standard)
        )
        self.assertEqual(one["keep_everything_cost"], two["keep_everything_cost"])
        self.assertLess(one["replayed_cost"], two["replayed_cost"])

    def test_without_labels_only_the_pings_are_fitted(self):
        policy = compache.fit(threads(), model="claude-sonnet-5-5", folds=2)
        self.assertIsNone(policy.recipe)
        self.assertIn("without labels only the caching is fitted", policy.describe())
        costs = policy.summary["cost_per_1000_turns"]
        self.assertEqual(costs["unit"], "USD")
        self.assertLess(costs["policy"], costs["keep_everything"])
        self.assertIn("$", policy.describe())
        # The recorded model name does not matter: the threads are priced on the sheet given.
        self.assertEqual(policy.spec.model_id, "claude-sonnet-5-5")

    def test_files_chat_logs_and_simple_labels(self):
        chats, rows = [], []
        for i in range(4):
            messages = [{"role": "system", "content": "Answer from the handbook."}]
            for k in range(5):
                start = 1_767_600_000 + i * 100_000 + k * 400
                messages += [
                    {"role": "user", "content": f"Question {k}?", "at": start},
                    {"role": "retrieval", "content": f"Passage {k}. " + "y " * 900},
                    {"role": "assistant", "content": ANSWER, "at": start + 20},
                ]
                if k:
                    rows.append(
                        {
                            "thread_id": f"c{i}",
                            "run": k + 1,
                            "needs": [[f"c{i}:1:retrieval:1"]],
                        }
                    )
            chats.append({"thread_id": f"c{i}", "messages": messages})
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "threads.jsonl").write_text(
                "".join(json.dumps(c) + "\n" for c in chats)
            )
            (base / "labels.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            policy = compache.fit(
                base / "threads.jsonl", base / "labels.jsonl", model=SPEC, folds=2
            )
        self.assertEqual(
            policy.artifact["header"]["system_prompt"], "Answer from the handbook."
        )
        self.assertEqual(policy.summary["labelled_turns"], 16)
        self.assertEqual(policy.summary["coverage"], 1.0)
        self.assertEqual(policy.recipe.output_runs, 0)

    def test_several_model_calls_in_a_turn_are_priced(self):
        once = threads()
        looped = []
        for thread_ in once:
            data = thread_.to_dict()
            for run in data["runs"]:
                run["calls"] = 4
            looped.append(data)
        plain = compache.fit(once, model=SPEC, folds=2, share_headers=False)
        loops = compache.fit(looped, model=SPEC, folds=2, share_headers=False)
        cost = lambda policy: policy.artifact["solve"]["keep_everything_cost"]  # noqa: E731
        # Three further calls a turn each read the turn's request from the cache.
        self.assertGreater(cost(loops), cost(plain))
        self.assertEqual(
            loops.artifact["demand"]["by_position"]["1"]["calls_per_run"], [4] * 4
        )
        self.assertEqual(
            plain.artifact["demand"]["by_position"]["1"]["calls_per_run"], [None] * 4
        )
        held = thread(tid="held", n=6, gap=400).to_dict()
        for run in held["runs"]:
            run["calls"] = 4
        report = compache.replay(loops, [held])
        self.assertEqual(report["detail"]["baseline"]["foreground_calls"], 24)
        self.assertGreater(report["detail"]["baseline"]["repeat_input_tokens"], 0)

    def test_source_protection_is_fitted_only_where_it_pays(self):
        def example(tid, needs_history):
            runs, rows = [], []
            for i in range(7):
                at = 1767600000 + i * 2400
                source_id = f"{tid}/lookup/{i}"
                runs.append(
                    {
                        "started_at": at,
                        "input": "Next question",
                        "retrievals": [
                            {"part_id": source_id, "text": "fact " * 1500},
                            {"text": "noise " * 1500},
                        ],
                        "output": "Observed answer.",
                        "cited_part_ids": [source_id]
                        if i == 0 or not needs_history
                        else [],
                    }
                )
                rows.append(
                    {
                        "thread_id": tid,
                        "run": i + 1,
                        "needs": [[f"{tid}/lookup/0"]] if i and needs_history else [],
                    }
                )
            return {"thread_id": tid, "runs": runs}, rows

        for needs_history in (False, True):
            group = [example(str(i), needs_history) for i in range(4)]
            policy = compache.fit(
                [t for t, _ in group],
                [label for _, rows in group for label in rows],
                model=SPEC,
                share_headers=False,
            )
            held, rows = example("held", needs_history)
            self.assertIsNotNone(policy.recipe)
            self.assertEqual(policy.recipe.cited_answer_runs != 0, needs_history)
            arm = compache.replay(policy, [held], rows)["detail"]["candidate"]
            self.assertTrue(arm["complete"])
            self.assertEqual(arm["historical_retained"], 6 if needs_history else 0)

    def test_too_little_data_is_refused(self):
        with self.assertRaises(compache.ContractError):
            compache.fit(threads(count=1), model=SPEC)
        # No threads at all, as from an empty file, is refused the same way.
        for none in ([], None):
            with self.assertRaisesRegex(compache.ContractError, "no threads"):
                compache.fit(none, model=SPEC)
            with self.assertRaisesRegex(compache.ContractError, "no threads"):
                compache.replay(fitted(), none)
            with self.assertRaisesRegex(compache.ContractError, "no threads"):
                compache.profile(none, model=SPEC)
        with self.assertRaises(compache.ContractError):
            compache.Policy({"schema_version": "other"})


class ReplayTests(unittest.TestCase):
    def test_overflow_uses_each_arms_completed_turns_and_matched_costs(self):
        sample = threads()
        policy = compache.fit(
            sample, [r for t in sample for r in labels_for(t)], model=SPEC
        )
        held = thread(tid="held", n=32, gap=3600, body_size=2500)
        # Narrow the context window so the baseline fills it during the replay.
        from dataclasses import replace

        policy.artifact["model_spec"] = replace(SPEC, context_tokens=12_000).to_dict()
        report = compache.replay(policy, [held], labels_for(held, need_old=True))
        self.assertEqual(report["planned_turns"], 32)
        self.assertEqual(report["turns"], report["policy_turns"])
        self.assertEqual(report["policy_turns"], 32)
        self.assertLess(report["baseline_turns"], 32)
        self.assertIsNone(report["saving"])
        self.assertAlmostEqual(
            report["cost_per_1000_turns"]["policy"], report["policy_cost"] * 1000 / 32
        )
        matched = report["common_prefix"]
        self.assertEqual(matched["turns"], report["baseline_turns"])
        answers = [
            r for r in report["detail"]["candidate"]["ledger"] if r["role"] == "answer"
        ]
        self.assertGreater(report["recovery_cost"], 0)
        self.assertEqual(
            report["recovery_cost"], sum(r["projected_recovery_cost"] for r in answers)
        )
        self.assertEqual(
            report["coverage"], sum(r["historical_retained"] for r in answers) / 31
        )
        self.assertEqual(report["coverage_by_thread"]["held"]["required"], 31)
        paired = [
            r
            for r in report["detail"]["candidate"]["ledger"]
            if r["run_index"] <= matched["turns"]
        ]
        self.assertAlmostEqual(
            matched["cost_per_1000_turns"]["policy"],
            sum(
                r["cost_input_equivalents"] + r.get("projected_recovery_cost", 0)
                for r in paired
            )
            * 1000
            / matched["turns"],
        )
        too_large = thread(tid="oversized", n=1, body_size=50000)
        empty = compache.replay(policy, [too_large])
        self.assertEqual(empty["common_prefix"]["turns"], 0)
        self.assertIsNone(empty["cost_per_1000_turns"]["policy"])

    def test_deferred_cuts_keep_sources_that_an_every_turn_cut_would_lose(self):
        def needing(sample, back):
            """Labels in which every turn needs the text retrieved `back` turns earlier."""
            rows = labels_for(sample)
            for label, earlier in zip(rows[back:], sample.runs):
                source = earlier.retrievals[0]
                req = label["task_requirements"][0]
                req["historical_context_needed"] = "yes"
                req["alternatives"] = [
                    {"sources": [{"part_id": source.part_id, "quote": source.text}]}
                ]
            return rows

        train = threads(gap=400)
        policy = compache.fit(
            train, [r for t in train for r in needing(t, 1)], model=SPEC
        )
        # Retrieved text stays for one turn. A turn that needs it from two turns back is out of luck.
        self.assertEqual(policy.recipe.retrieval_runs, 1)
        # The user is back within the cache's lifetime every time but once, before the fifth turn.
        data = thread(tid="held", n=8, gap=40).to_dict()
        for run in data["runs"][4:]:
            for holder in (run, run["generation"]):
                for key in ("started_at", "ended_at"):
                    late = datetime.fromisoformat(holder[key]) + timedelta(seconds=400)
                    holder[key] = late.isoformat()
        held = Thread.from_dict(data)
        report = compache.replay(policy, [held], needing(held, 2))
        answers = [
            r for r in report["detail"]["candidate"]["ledger"] if r["role"] == "answer"
        ]
        # The cut waits for the return that finds the cache cold, and only that turn misses its source.
        self.assertEqual(
            [r["action"] for r in answers], ["keep"] * 4 + ["cut-0"] + ["keep"] * 3
        )
        self.assertEqual(
            [r["historical_retained"] for r in answers[2:]], [1, 1, 0, 1, 1, 1]
        )
        self.assertGreater(report["coverage"], 0)
        self.assertLess(report["coverage"], 1)
        self.assertTrue(
            all(
                r["projected_recovery_cost"] == 0
                for r in answers
                if r["historical_retained"]
            )
        )
        self.assertAlmostEqual(
            report["recovery_cost"], sum(r["projected_recovery_cost"] for r in answers)
        )

    def test_replay_prices_unseen_threads(self):
        policy = fitted()
        held = [Thread.from_dict(thread(tid="held", n=6, gap=400).to_dict())]
        report = compache.replay(policy, held, labels(held), share_headers=False)
        self.assertEqual((report["threads"], report["turns"]), (1, 6))
        self.assertTrue(report["complete"])
        self.assertGreater(report["saving"], 0)
        self.assertEqual((report["needs_history"], report["coverage"]), (5, 1.0))
        self.assertGreater(report["pings"], 0)
        self.assertAlmostEqual(
            report["policy_cost"], report["replayed_cost"] + report["recovery_cost"]
        )
        self.assertIn("candidate", report["detail"])
        # The replay shares headers the way the fit did, and needs no labels to count tokens.
        self.assertFalse(policy.artifact["header"]["share_headers"])
        unlabelled = compache.replay(policy, held)
        self.assertEqual(unlabelled["replayed_cost"], report["replayed_cost"])
        self.assertEqual(
            (unlabelled["coverage"], unlabelled["needs_history"]), (None, None)
        )
        self.assertEqual(unlabelled["tokens_kept"], report["tokens_kept"])
        with self.assertRaisesRegex(compache.ContractError, "training thread"):
            compache.replay(policy, threads()[:1])


class SessionTests(unittest.TestCase):
    def test_a_conversation_under_the_policy(self):
        policy = fitted()
        session = policy.session("live")
        at, turns = 1_000_000.0, []
        for k in range(1, 5):
            turn = session.prepare(
                f"Describe item {k}.", [f"Unique document {k}. " + "x " * 1000], at=at
            )
            turns.append(turn)
            usage = {
                "input_tokens": 12,
                "output_tokens": 300,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": turn.tokens - 12,
            }
            due = session.complete(turn, ANSWER, at=at + 30, usage=usage)
            self.assertEqual(due, session.next_ping_at)
            self.assertIsNotNone(due)
            self.assertIsNone(session.ping(at=due - 5))
            ping = session.ping(at=due)
            self.assertEqual(ping.action, "ping")
            self.assertEqual(ping.parts[-1].kind, "output")
            read = {
                "input_tokens": 8,
                "output_tokens": 1,
                "cache_read_input_tokens": ping.tokens - 8,
                "cache_creation_input_tokens": 0,
            }
            self.assertTrue(session.ping_sent(at=due, usage=read))
            at += 400
        first, last = turns[0], turns[-1]
        self.assertEqual((first.action, len(first.archived_ids)), ("keep", 0))
        self.assertEqual([m["role"] for m in first.messages], ["user", "user"])
        # Earlier answers are archived: their place holds a notice with a handle.
        self.assertEqual(last.action, "cut")
        self.assertEqual(
            last.archived_ids, {"live:1:output", "live:2:output", "live:3:output"}
        )
        archived = next(p for p in last.parts if p.part_id == "live:1:output")
        self.assertIn("ctx:", archived.text)
        self.assertNotIn("observed", archived.text)
        self.assertEqual(last.messages[2]["role"], "assistant")
        self.assertLess(last.tokens, 4 * 530 + 3 * 400)
        reopened = session.reopen("live:1:output")
        self.assertEqual(reopened["status"], "ok")
        self.assertTrue(reopened["text"].startswith("An observed final answer."))
        self.assertEqual(session.reopen("no such thing")["status"], "not_found")

    def test_no_ping_follows_a_turn_that_opened_with_other_instructions(self):
        """A session never sees a request. It goes by the instructions and tools it is told of."""

        def played(changed):
            session = fitted().session("own")
            at, said, dues = 1_000_000.0, "Be brief.", []
            for k in range(1, 6):
                # The third turn comes with other instructions, and the ones after it keep those.
                said = "Be brief. Today is Tuesday." if k >= 3 else said
                turn = session.prepare(
                    f"Describe item {k}.",
                    [f"Unique document {k}. " + "x " * 1000],
                    at=at,
                    system_prompt=said,
                )
                read = 0 if k in (1, 3) else turn.tokens - 600
                usage = {
                    "input_tokens": 12,
                    "output_tokens": 300,
                    "cache_read_input_tokens": read,
                    "cache_creation_input_tokens": turn.tokens - 12 - read,
                }
                due = session.complete(
                    turn, ANSWER, at=at + 30, usage=usage, changed=changed and k == 3
                )
                ping = session.ping(at=due) if due is not None else None
                dues.append((due is not None, ping is not None))
                if ping is not None:
                    kept = {
                        "input_tokens": 8,
                        "output_tokens": 1,
                        "cache_read_input_tokens": ping.tokens - 8,
                        "cache_creation_input_tokens": 0,
                    }
                    session.ping_sent(at=due, usage=kept)
                at += 400
            return dues

        # Told that the application changed its request, the session holds one wait's ping back.
        self.assertEqual(
            played(True),
            [(True, True), (True, True), (True, False), (True, True), (True, True)],
        )
        # Not told, it takes a cache that was not read for one that fails, and plans no more.
        self.assertEqual(
            played(False),
            [
                (True, True),
                (True, True),
                (False, False),
                (False, False),
                (False, False),
            ],
        )

    def test_conversations_that_open_at_the_same_moment_all_get_the_policy(self):
        policy = compache.Policy(fitted().artifact)
        made = compache.policy.CacheBreakChecker

        def slow(*args, **kwargs):
            # Long enough for every other thread to arrive while the policy is being set up.
            time.sleep(0.05)
            return made(*args, **kwargs)

        failures = []

        def open_one(i):
            try:
                session = policy.session(f"at-once-{i}")
                session.prepare(
                    "Describe item 1.", ["A document. " + "x " * 500], at=1e6
                )
            except Exception as error:
                failures.append(error)

        with mock.patch("compache.policy.CacheBreakChecker", slow):
            workers = [threading.Thread(target=open_one, args=(i,)) for i in range(8)]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join()
        self.assertEqual(failures, [])

    def test_session_accepts_source_ids_after_the_answer(self):
        session = fitted().session("with-tools")
        turn = session.prepare("Total?", [{"part_id": "row-xyz", "text": "12"}], at=1)
        with self.assertRaises(compache.ContractError):
            session.complete(turn, "12", cited_part_ids=["unknown"], at=2)
        session.complete(turn, "12", cited_part_ids=["row-xyz"], at=2)
        follow = session.prepare("And tax?", at=3)
        answer = next(p for p in follow.plan.request.parts if p.kind == "output")
        self.assertEqual(answer.cited_part_ids, ("row-xyz",))
        self.assertFalse(any("cited_part_ids" in m for m in follow.messages))

    def test_a_tool_loop_adds_what_it_retrieved_during_the_turn(self):
        session = fitted().session("loop")
        at, left, turns = 1_000_000.0, 0, []
        for k in range(1, 5):
            asked = session.prepare(f"Describe item {k}.", at=at)
            # The first call asks for a tool, and its result joins the turn.
            turn = session.extend(asked, [f"Unique document {k}. " + "x " * 1000])
            self.assertEqual(turn.parts[-1].part_id, f"loop:{k}:retrieval:1")
            self.assertEqual(turn.archived_ids, asked.archived_ids)
            self.assertGreater(turn.tokens, asked.tokens + 400)
            with self.assertRaisesRegex(compache.ContractError, "no prepared turn"):
                session.complete(asked, ANSWER, at=at + 30)
            first = {
                "input_tokens": asked.tokens - left,
                "output_tokens": 20,
                "cache_read_input_tokens": left,
                "cache_creation_input_tokens": 0,
            }
            last = {
                "input_tokens": 8,
                "output_tokens": 300,
                "cache_read_input_tokens": asked.tokens,
                "cache_creation_input_tokens": turn.tokens - asked.tokens,
            }
            left = turn.tokens
            due = session.complete(
                turn, ANSWER, at=at + 30, usage=first, last_usage=last
            )
            # The ping keeps warm what the last call left: the tool result and the answer too.
            ping = session.ping(at=due)
            self.assertEqual(
                [p.part_id for p in ping.parts[-3:]],
                [f"loop:{k}:input", f"loop:{k}:retrieval:1", f"loop:{k}:output"],
            )
            turns.append(turn)
            at += 400
        # Later turns carry the earlier tool results as retrieved text of their turns.
        kinds = [(p.run_index, p.kind) for p in turns[-1].plan.request.parts]
        self.assertEqual(
            kinds[:4], [(1, "input"), (1, "retrieval"), (1, "output"), (2, "input")]
        )
        self.assertEqual(turns[-1].action, "cut")
        self.assertEqual(
            turns[-1].archived_ids, {"loop:1:output", "loop:2:output", "loop:3:output"}
        )
        with self.assertRaises(compache.ContractError):
            session.extend(turns[-1], ["Too late."])

    def test_retry_missing_usage_and_misuse(self):
        policy = fitted()
        session = policy.session("other", system_prompt="A different prompt.")
        with self.assertRaises(compache.ContractError):
            session.reopen("anything")
        self.assertIsNone(session.ping(at=5.0))
        first = session.prepare(
            "Describe item 1.", ["Unique document 1. " + "x " * 1000], at=10.0
        )
        retry = session.prepare(
            "Describe item 1.",
            [{"text": "Unique document 1. " + "x " * 1000, "document_id": "doc-1"}],
            at=11.0,
        )
        self.assertEqual(
            [p.part_id for p in retry.parts], [p.part_id for p in first.parts]
        )
        self.assertEqual(retry.parts[1].document_id, "doc-1")
        # Without usage the request counts as cached, so a ping is still planned.
        self.assertIsNotNone(session.complete(retry, ANSWER, at=41.0))
        with self.assertRaisesRegex(compache.ContractError, "no prepared turn"):
            session.complete(retry, ANSWER, at=50.0)
        with self.assertRaises(compache.ContractError):
            session.prepare(
                "Question without text for a passage.", [{"document_id": "x"}], at=500.0
            )

    def test_what_only_an_agent_s_session_does_leaves_a_chat_s_as_it_is(self):
        session, other = fitted().session("one"), fitted().session("two")
        self.assertIsNone(session.copy())
        self.assertIsNone(session.follows(other))
        self.assertIsNone(session.thought(0, 100))
        self.assertIsNone(session.carries([0]))
        self.assertEqual(session.without([0]), [])
        turn = session.prepare("Describe item 1.", ["A document. " * 100], at=10.0)
        with self.assertRaisesRegex(compache.ContractError, "call by call"):
            session.elsewhere(turn, ANSWER)
        # The turn is still there to be answered.
        self.assertIsNotNone(session.complete(turn, ANSWER, at=20.0))

    def test_an_answer_given_elsewhere_needs_a_prepared_turn(self):
        session = compache.default_policy("claude-sonnet-5-5", agent=True).session("t")
        turn = session.prepare("Describe item 1.", ["A document. " * 100], at=10.0)
        session.elsewhere(turn, ANSWER)
        with self.assertRaisesRegex(compache.ContractError, "no prepared turn"):
            session.elsewhere(turn, ANSWER)


class ModelTests(unittest.TestCase):
    def test_known_models_and_their_names(self):
        self.assertIn("claude-sonnet-5-5", compache.known_models())
        spec = model_spec("claude-sonnet-5-5")
        self.assertEqual(
            (spec.read_multiplier, spec.write_multiplier, spec.output_multiplier),
            (0.05, 1.25, 5.0),
        )
        self.assertEqual(
            (spec.cache_ttl_seconds, spec.cache_min_tokens, spec.context_tokens),
            (300, 512, 1_000_000),
        )
        self.assertEqual(model_spec("sonnet"), spec)
        self.assertEqual(model_spec("anthropic/claude-sonnet-5-5-20261001"), spec)
        # A gateway writes the version with a dot.
        self.assertEqual(model_spec("anthropic/claude-sonnet-5.5"), spec)
        self.assertEqual(model_spec("openai/gpt-5-6-terra").model_id, "gpt-5.6-terra")
        luna = model_spec("gpt-6-luna")
        self.assertEqual(
            (luna.context_tokens, luna.long_input_threshold, luna.long_input_factor),
            (922_000, 272_000, 2.0),
        )
        self.assertEqual(pricing("opus")["input_price_per_million"], 4.0)
        self.assertIsNone(pricing("model.json"))

    def test_every_model_on_the_sheet_reads(self):
        for name in compache.known_models():
            spec = model_spec(name)
            self.assertEqual(spec.model_id, name)
            self.assertLess(0, spec.read_multiplier)
            self.assertLess(spec.read_multiplier, 1)
            self.assertLess(1, spec.output_multiplier)
            # Claude can be asked for a longer cache, at a higher price to write.
            longer = cache_lifetimes(name)
            self.assertEqual(
                [(s.cache_ttl_seconds, s.write_multiplier) for s in longer],
                [(3600, 2.0)] if name.startswith("claude-") else [],
                name,
            )

    def test_one_more_version_number_is_another_model(self):
        # The sheet has "claude-opus-5" and "claude-opus-5-6", at different prices.
        self.assertEqual(model_spec("claude-opus-5-20260201").model_id, "claude-opus-5")
        self.assertEqual(model_spec("claude-opus-5@20260201").model_id, "claude-opus-5")
        self.assertEqual(
            model_spec("anthropic/claude-opus-5.6").model_id, "claude-opus-5-6"
        )
        self.assertEqual(model_spec("openai/gpt-6-3-astra").model_id, "gpt-6.3-astra")
        self.assertEqual(model_spec("gpt-6-sol-2026-09-01").model_id, "gpt-6-sol")
        for name, newest in (
            ("claude-opus-5-7", "claude-opus-5-6"),
            ("anthropic/claude-sonnet-6", "claude-sonnet-5-6"),
            ("gpt-6.4-astra", "gpt-6.3-astra"),
        ):
            with self.assertRaisesRegex(
                compache.ContractError,
                f"no price sheet for model '{name}'.* is {newest}:",
            ):
                model_spec(name)
            self.assertIsNone(pricing(name))
        with self.assertRaisesRegex(
            compache.ContractError, "'no-such-model'. `compache models` lists"
        ):
            model_spec("no-such-model")

    def test_custom_specs(self):
        self.assertIs(model_spec(SPEC), SPEC)
        self.assertEqual(model_spec(SPEC.to_dict()), SPEC)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            path.write_text(json.dumps(SPEC.to_dict()))
            self.assertEqual(model_spec(str(path)), SPEC)
            self.assertEqual(model_spec(path), SPEC)
        partial = model_spec(
            {
                "model_id": "mine",
                "context_tokens": 200_000,
                "long_input_threshold": 100_000,
                "long_input_factor": 2.0,
            }
        )
        self.assertEqual(
            (partial.schema_version, partial.write_multiplier),
            ("compache-model-spec-v2", 1.25),
        )
        for bad in (
            "no-such-model",
            "",
            None,
            5,
            {"model_id": "x", "price": 1},
            {"context_tokens": 5},
        ):
            with self.subTest(bad=bad), self.assertRaises(compache.ContractError):
                model_spec(bad)


class ProfileTests(unittest.TestCase):
    def test_profile_measures_the_workload_and_links_the_calculator(self):
        sample = threads(gap=400)
        result = compache.profile(
            sample, labels(sample), model="claude-sonnet-5-5", system_prompt="x" * 400
        )
        measured, scenario = result["measured"], result["calculator"]["scenario"]
        self.assertEqual((measured["threads"], measured["turns"]), (4, 24))
        lengths = measured["turns_per_thread"]
        self.assertEqual(
            (lengths["median"], lengths["p95"], lengths["law"]), (6, 6, "lognormal")
        )
        self.assertEqual(
            (
                measured["labelled_turns"],
                measured["assessed_turns"],
                measured["turns_needing_history"],
            ),
            (24, 20, 20),
        )
        self.assertEqual(scenario["plannedTurns"], 6)
        self.assertEqual(scenario["systemTokens"], 100)
        self.assertAlmostEqual(scenario["gapMedianMinutes"], 370 / 60, places=2)
        # Each later turn needs the first document: one to five turns back.
        self.assertEqual(scenario["retrievalDependencyProbability"], 1.0)
        self.assertEqual(
            (
                scenario["retrievalDependencyTurnsBack"],
                scenario["retrievalDependencyTurnsBackP95"],
            ),
            (3, 5),
        )
        self.assertEqual(scenario["inputDependencyProbability"], 0.0)
        self.assertEqual(
            scenario["tokenMedian"], measured["tokens_per_turn"]["retrieval"]["median"]
        )
        self.assertEqual(result["calculator"]["model"], "sonnet")
        query = parse_qs(urlsplit(result["link"]).fragment)
        self.assertEqual(query["v"], ["8"])
        self.assertEqual(query["model"], ["sonnet"])
        self.assertEqual(query["source"], ["4 threads, 24 turns"])
        # Every measured setting by name, and nothing else.
        named = set(query) - {"v", "model", "source"}
        self.assertEqual(named, set(scenario))
        for key, value in scenario.items():
            self.assertEqual(query[key], [str(value)], key)

    def test_profile_of_a_priced_model_the_calculator_has_no_preset_for(self):
        result = compache.profile(threads(count=2), model="claude-sonnet-5-6")
        scenario = result["calculator"]["scenario"]
        self.assertEqual(result["calculator"]["model"], "custom")
        self.assertEqual(
            [scenario["model"][k] for k in ("inputRate", "cachedRate", "outputRate")],
            [2.0, 0.1, 10.0],
        )
        self.assertEqual(
            (scenario["ttlMinutes"], scenario["longTtlMinutes"], scenario["anthropic"]),
            (5, 60, True),
        )
        self.assertIn("Claude Sonnet 5.6 at its list prices", " ".join(result["notes"]))
        luna = compache.profile(threads(count=2), model="gpt-5.6-luna")
        self.assertNotIn("anthropic", luna["calculator"]["scenario"])

    def test_profile_without_labels_or_price_sheet(self):
        result = compache.profile(threads(count=2), model=SPEC)
        scenario = result["calculator"]["scenario"]
        self.assertNotIn("retrievalDependencyProbability", scenario)
        self.assertEqual(result["calculator"]["model"], "custom")
        self.assertEqual(scenario["model"]["cachedRate"], SPEC.read_multiplier)
        self.assertEqual(scenario["ttlMinutes"], 5)
        self.assertEqual(len(result["notes"]), 2)
        query = parse_qs(urlsplit(result["link"]).fragment)
        self.assertEqual(
            query["model.cachedRate"], [str(scenario["model"]["cachedRate"])]
        )
        self.assertNotIn("scenario", query)

    def test_profile_reads_files(self):
        sample = threads(count=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "threads.jsonl.gz"
            write_threads(sample, path)
            result = compache.profile(path, model="gpt-6-luna")
        self.assertEqual(result["source"]["turns"], 12)
        self.assertEqual(result["calculator"]["model"], "luna")


if __name__ == "__main__":
    unittest.main()
