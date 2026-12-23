"""The command line: fit, replay, profile, check, packets, pull, models and the version."""

import io
import json
import os
import tempfile
import tomllib
import unittest
from importlib import metadata
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import compache
from compache.cli import main
from compache.threads import Thread, write_threads

from helpers import labels_for, thread
from test_api import SPEC, labels, threads


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        status = main([str(a) for a in args])
    return status, out.getvalue(), err.getvalue()


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        sample = threads()
        write_threads(sample, self.base / "threads.jsonl")
        (self.base / "labels.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in labels(sample))
        )
        held = [Thread.from_dict(thread(tid="held", n=6, gap=400).to_dict())]
        write_threads(held, self.base / "held.jsonl")
        (self.base / "held-labels.jsonl").write_text(
            "".join(
                json.dumps(row) + "\n"
                for t in held
                for row in labels_for(t, need_old=True)
            )
        )
        (self.base / "model.json").write_text(json.dumps(SPEC.to_dict()))
        (self.base / "system.txt").write_text("Answer from the supplied notes.")

    def tearDown(self):
        self.tmp.cleanup()

    def test_fit_then_replay(self):
        base = self.base
        status, out, _ = run(
            "fit",
            base / "threads.jsonl",
            "--labels",
            base / "labels.jsonl",
            "--model",
            base / "model.json",
            "--system-prompt",
            base / "system.txt",
            "--min-retention",
            "0.95",
            "-o",
            base / "policy.json",
        )
        self.assertEqual(status, 0)
        self.assertIn("Fitted on 4 threads, 24 turns (24 labelled) for test.", out)
        self.assertIn(
            "Keep all questions, no earlier answers and all retrieved text.", out
        )
        self.assertIn(f"Wrote {base / 'policy.json'}", out)
        policy = json.loads((base / "policy.json").read_text())
        self.assertEqual(
            policy["header"]["system_prompt"], "Answer from the supplied notes."
        )
        status, out, _ = run(
            "replay",
            base / "held.jsonl",
            "--policy",
            base / "policy.json",
            "--labels",
            base / "held-labels.jsonl",
            "-o",
            base / "report.json",
        )
        self.assertEqual(status, 0)
        self.assertIn("1 threads, 6 turns.", out)
        self.assertIn("Minimum training retention: 95.00%", out)
        self.assertIn("Observed training retention: 100.00%", out)
        self.assertIn("per 1,000 turns with the policy", out)
        self.assertIn(
            "On held-out threads, 100.00% of the 5 labelled needs for earlier context are in view.",
            out,
        )
        self.assertIn(
            "candidate", json.loads((base / "report.json").read_text())["detail"]
        )
        status, out, _ = run(
            "replay", base / "held.jsonl", "--policy", base / "policy.json", "--json"
        )
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(out)["turns"], 6)

    def test_fit_with_a_known_model_prints_dollars(self):
        status, out, _ = run(
            "fit",
            self.base / "threads.jsonl",
            "--model",
            "claude-sonnet-5-5",
            "-o",
            self.base / "p.json",
            "--json",
        )
        self.assertEqual(status, 0)
        result = json.loads(out)
        self.assertEqual(result["cost_per_1000_turns"]["unit"], "USD")
        self.assertIsNone(result["keep"])

    def test_profile_prints_a_calculator_link(self):
        status, out, _ = run(
            "profile",
            self.base / "threads.jsonl",
            "--labels",
            self.base / "labels.jsonl",
            "--model",
            "sonnet",
            "-o",
            self.base / "profile.json",
        )
        self.assertEqual(status, 0)
        self.assertIn("4 threads, 24 turns.", out)
        self.assertIn(
            "earlier retrieved text: 100% of turns, median 3 back (95th percentile 5).",
            out,
        )
        self.assertIn(
            "https://barendpotijk.github.io/compache/#v=8&model=sonnet&inputTokens=",
            out,
        )
        saved = json.loads((self.base / "profile.json").read_text())
        self.assertEqual(saved["schema_version"], "compache-profile-v1")
        self.assertEqual(saved["calculator"]["scenario"]["plannedTurns"], 6)

    def test_check_validates_threads_and_labels(self):
        status, out, _ = run(
            "check", self.base / "threads.jsonl", "--labels", self.base / "labels.jsonl"
        )
        self.assertEqual(status, 0)
        self.assertTrue(out.startswith("Valid.\n4 threads, 24 turns."))
        self.assertIn(
            "Labels: 24 turns. Of the 20 assessed after a thread's first turn, 100% need earlier context.",
            out,
        )
        bad = self.base / "bad-labels.jsonl"
        bad.write_text(
            json.dumps({"thread_id": "t0", "run": 2, "needs": [["t0-r2-out"]]}) + "\n"
        )
        status, out, err = run("check", self.base / "threads.jsonl", "--labels", bad)
        self.assertEqual((status, out), (1, ""))
        self.assertIn("error: invalid label for t0-r2", err)
        status, _, err = run("check", self.base / "missing.jsonl")
        self.assertEqual(status, 1)
        self.assertIn("error:", err)

    def test_packets_sample_runs_to_label(self):
        status, out, _ = run(
            "packets",
            self.base / "threads.jsonl",
            "-o",
            self.base / "packets.jsonl",
            "--sample",
            7,
        )
        self.assertEqual(status, 0)
        self.assertIn("Wrote 7 of 20 runs", out)
        packets = [
            json.loads(line)
            for line in (self.base / "packets.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(packets), 7)
        self.assertTrue(
            all(p["target_run_index"] > 1 and p["request_parts"] for p in packets)
        )
        again = run(
            "packets",
            self.base / "threads.jsonl",
            "-o",
            self.base / "again.jsonl",
            "--sample",
            7,
        )
        self.assertEqual(again[0], 0)
        self.assertEqual(
            (self.base / "again.jsonl").read_text(),
            (self.base / "packets.jsonl").read_text(),
        )

    def test_the_version_is_the_one_pyproject_declares(self):
        root = Path(__file__).parent.parent
        project = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))
        declared = project["project"]["version"]
        # The Hermes plugin names it too.
        plugin = (root / "integrations" / "hermes" / "plugin.yaml").read_text("utf-8")
        self.assertIn(f"\nversion: {declared}\n", plugin)
        try:
            installed = metadata.version("compache")
        except metadata.PackageNotFoundError:
            self.skipTest("compache is not installed: a source tree has no version")
        # After a new version in pyproject.toml, install again: `pip install -e .`
        self.assertEqual((compache.__version__, installed), (declared, declared))

    def test_models_lists_the_price_sheet(self):
        status, out, _ = run("models")
        self.assertEqual(status, 0)
        self.assertIn("claude-sonnet-5-5", out)
        self.assertIn("input $2, cache read $0.1, output $10, cache 5 min or 1 h", out)
        status, out, _ = run("models", "--json")
        self.assertIn("gpt-6-luna", json.loads(out))

    def test_traces_kept_in_mlflow_or_an_opentelemetry_export_become_a_threads_file(
        self,
    ):
        from test_mlflow import tool_loop
        from test_otel import export, genai_spans

        traces = [t for n in range(3) for t in tool_loop(session=f"s{n}")]
        (self.base / "traces.json").write_text(json.dumps({"traces": traces}))
        spans = [s for n in range(3) for s in genai_spans(session=f"visit-{n}")]
        (self.base / "spans.jsonl").write_text(json.dumps(export(spans)))
        for source, name in (("mlflow", "traces.json"), ("otel", "spans.jsonl")):
            pulled = self.base / f"{source}.jsonl.gz"
            status, out, err = run("pull", source, self.base / name, "-o", pulled)
            self.assertEqual((status, err), (0, ""))
            self.assertIn("model calls in 3 sessions.", out)
            self.assertIn("Wrote 3 threads, 6 turns", out)
            self.assertIn(f"Next: compache fit {pulled}", out)
            status, out, _ = run("check", pulled)
            self.assertIn("3 threads, 6 turns.", out)
        status, _, err = run("pull", "otel")
        self.assertEqual(status, 1)
        self.assertIn("compache pull otel spans.jsonl", err)

    def test_a_pull_says_which_options_its_source_does_not_use_and_goes_on(self):
        from test_mlflow import anthropic_call, tool_loop
        from test_otel import export, genai_spans

        traces = tool_loop(session="s0") + tool_loop(anthropic_call, session="s1")
        (self.base / "traces.json").write_text(json.dumps({"traces": traces}))
        spans = genai_spans(session="visit-0")
        (self.base / "spans.jsonl").write_text(json.dumps(export(spans)))
        for words, note in (
            (
                ["mlflow", "traces.json", "--tag", "chat", "--days", "7"],
                "note: not used by pull mlflow from a file: --days, --tag",
            ),
            (
                ["otel", "spans.jsonl", "--tracking-uri", "http://localhost:5000"],
                "note: not used by pull otel from a file: --tracking-uri",
            ),
        ):
            with self.subTest(source=words[0]):
                words[1] = str(self.base / words[1])
                status, out, err = run("pull", *words, "-o", self.base / "t.jsonl")
                self.assertEqual((status, err), (0, note + "\n"))
                self.assertIn("Wrote", out)
        # Two models answered, and a file has no option to narrow the read with.
        status, out, _ = run(
            "pull", "mlflow", self.base / "traces.json", "-o", self.base / "t.jsonl"
        )
        self.assertIn("A fit prices every thread as one model", out)
        self.assertNotIn("--tag", out)

    def test_an_until_that_is_not_a_time_is_said_to_be_so_for_every_export(self):
        from test_langfuse import tool_loop as langfuse_loop
        from test_mlflow import tool_loop
        from test_otel import export, genai_spans

        files = {
            "langfuse": {"data": langfuse_loop(session="s0"), "meta": {}},
            "mlflow": {"traces": tool_loop(session="s0")},
            "otel": export(genai_spans(session="visit-0")),
        }
        for source, content in files.items():
            with self.subTest(source=source):
                path = self.base / f"{source}.json"
                path.write_text(json.dumps(content))
                status, out, err = run("pull", source, path, "--until", "later")
                self.assertEqual((status, out), (1, ""))
                self.assertIn("error: 'later': expected an ISO timestamp", err)

    def test_an_export_that_is_not_utf8_text_is_an_error_and_no_traceback(self):
        export = self.base / "export.json"
        export.write_bytes(b'\xff\xfe{"data": []}')
        for source in ("langfuse", "mlflow", "otel"):
            with self.subTest(source=source):
                status, out, err = run("pull", source, export)
                self.assertEqual((status, out), (1, ""))
                self.assertIn(f"error: {export}: expected UTF-8 text", err)

    def test_an_empty_file_is_an_error_and_no_traceback(self):
        (self.base / "empty.jsonl").write_text("")
        status, out, err = run(
            "fit", self.base / "empty.jsonl", "--model", "gpt-6-luna"
        )
        self.assertEqual((status, out), (1, ""))
        self.assertIn("no threads", err)

    def test_check_on_an_empty_file_says_there_are_no_threads(self):
        (self.base / "empty.jsonl").write_text("")
        status, out, err = run("check", self.base / "empty.jsonl")
        self.assertEqual((status, out), (1, ""))
        self.assertIn("error: no threads", err)

    def test_learn_on_a_name_with_no_record_is_an_error_and_makes_no_folder(self):
        home = self.base / "home"
        home.mkdir()
        with mock.patch.dict(os.environ, {"COMPACHE_HOME": str(home)}):
            for name in ("claude", "no-such-agent"):
                with self.subTest(name=name):
                    status, out, err = run("learn", name)
                    self.assertEqual((status, out), (1, ""))
                    self.assertIn(f"error: no record at {home / name}", err)
        self.assertEqual(list(home.iterdir()), [])

    def test_learn_on_a_folder_that_is_not_a_record_leaves_it_as_it_was(self):
        folder = self.base / "notes"
        folder.mkdir()
        (folder / "todo.txt").write_text("nothing recorded here")
        status, out, err = run("learn", folder)
        self.assertEqual((status, out), (1, ""))
        self.assertIn(f"error: no record at {folder}", err)
        self.assertEqual([p.name for p in folder.iterdir()], ["todo.txt"])

    def test_the_help_says_what_profile_proxy_sample_and_wrap_folder_do(self):
        for command, words in (
            ("profile", "print a link that opens the cost calculator"),
            ("proxy", "Needs --record or --learn"),
            ("wrap", "the agent's folder in ~/.compache or COMPACHE_HOME"),
        ):
            out = io.StringIO()
            with redirect_stdout(out), self.assertRaises(SystemExit):
                main([command, "--help"])
            self.assertIn(words, " ".join(out.getvalue().split()))

    def test_called_bare_it_lists_its_commands(self):
        status, out, err = run()
        self.assertEqual((status, out), (2, ""))
        for command in ("demo", "fit", "wrap", "doctor"):
            self.assertIn(f"\n    {command} ", err)

    def test_a_fit_that_left_nothing_out_says_where_labels_come_from(self):
        base = self.base
        fit = ("fit", base / "threads.jsonl", "-o", base / "p.json")
        _, out, _ = run(*fit, "--model", "claude-sonnet-5-6")
        self.assertIn("without labels only the caching is fitted", out)
        self.assertIn("settled at about 60 labelled turns", out)
        self.assertIn("sample=0.1", out)
        _, out, _ = run(
            *fit, "--model", "claude-sonnet-5-6", "--labels", base / "labels.jsonl"
        )
        self.assertNotIn("settled at about", out)

    def test_the_help_names_one_model_and_where_the_others_are(self):
        for command in ("fit", "default"):
            out = io.StringIO()
            with redirect_stdout(out), self.assertRaises(SystemExit):
                main([command, "--help"])
            said = " ".join(out.getvalue().split())
            self.assertIn("such as claude-sonnet-5-6 (`compache models` lists", said)
            self.assertNotIn("gpt-6-luna", said)

    def test_an_unknown_model_is_an_error_not_a_guess(self):
        status, _, err = run(
            "fit", self.base / "threads.jsonl", "--model", "no-such-model"
        )
        self.assertEqual(status, 1)
        self.assertIn("no price sheet for model 'no-such-model'", err)


if __name__ == "__main__":
    unittest.main()
