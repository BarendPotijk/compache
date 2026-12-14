"""Every major integration with three kinds of users, against a stand-in provider that bills by the real one's rules.

A law, a finance and a coding user are played through each integration twice,
as the application is and with compache in it. The application has to get every
answer, see nothing of compache, and be billed what `docs/assets/data/integrations.json`
says: the numbers of the README's table. Integrations whose package is not
installed are skipped: `pip install openai anthropic google-genai langchain langchain-openai langgraph litellm`.
"""

import importlib.util
import json
import sys
import unittest
from pathlib import Path

import compache

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "benchmarks" / "integrations"
# At the end: other benchmarks are found by `import run` too, and theirs has to come first for them.
sys.path.append(str(HERE))

import harness  # noqa: E402

# Other benchmarks have a `run` of their own: this one is loaded under a name of its own.
_spec = importlib.util.spec_from_file_location("integrations_run", HERE / "run.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)

DATA = json.loads(
    (ROOT / "docs" / "assets" / "data" / "integrations.json").read_text("utf-8")
)
# The APIs that take cache marks, so that a longer cache lifetime can be asked for.
MARKS = {"anthropic", "openai-chat", "langchain", "litellm", "proxy", "direct"}
# What the front page calls each integration. It leaves out the transport of one's own.
FRONT = {
    "anthropic": "Anthropic SDK",
    "openai-chat": "OpenAI Chat Completions",
    "openai-responses": "OpenAI Responses",
    "google-genai": "Google GenAI SDK",
    "langchain": "LangChain",
    "litellm": "LiteLLM",
    "proxy": "the proxy",
}


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.users = {name: harness.load(name) for name in harness.USERS}
        cls.policies = {name: harness.fit(user) for name, user in cls.users.items()}

    def both(self, app, name):
        user = self.users[name]
        alone = harness.play(user, app)
        ours = harness.play(user, app, policy=self.policies[name])
        return alone, ours

    def check(self, app):
        if not harness.available(app):
            self.skipTest(f"needs {', '.join(harness.NEEDS[app])}")
        committed = next(i for i in DATA["integrations"] if i["id"] == app)["results"]
        for name in harness.USERS:
            with self.subTest(user=name):
                alone, ours = self.both(app, name)
                # The application as it is sends everything, and nothing but its own calls.
                self.assertEqual((alone.trimmed, alone.pings, alone.fetches), (0, 0, 0))
                # Whatever a turn needed was in its request, or was fetched back for it.
                self.assertEqual((alone.missing, ours.missing), (0, 0))
                self.assertLess(ours.dollars, alone.dollars)
                saving = 1 - ours.dollars / alone.dollars
                self.assertAlmostEqual(saving, committed[name]["saving"], delta=0.015)
                if name == "coding":
                    # This policy keeps every result and holds the cache through the breaks.
                    self.assertEqual(ours.trimmed, 0)
                    self.assertGreater(ours.pings, 0)
                    self.assertGreater(ours.ping_read, 0)
                    continue
                self.assertGreater(ours.trimmed, 0)
                self.assertLess(ours.largest, alone.largest)
                if name == "finance":
                    # One turn needs a passage that was trimmed: the model fetches it back.
                    self.assertGreaterEqual(ours.fetches, 1)
                if name == "law":
                    # Half an hour between questions: one-hour entries, where the API lets them be asked for.
                    self.assertGreater(ours.pings, 0)
                    self.assertGreater(ours.ping_read, 0)
                    self.assertEqual(ours.written_long > 0, app in MARKS)

    def test_the_anthropic_sdk(self):
        self.check("anthropic")

    def test_the_openai_sdk_on_chat_completions(self):
        self.check("openai-chat")

    def test_the_openai_sdk_on_responses(self):
        self.check("openai-responses")

    def test_the_google_genai_sdk(self):
        self.check("google-genai")

    def test_a_langchain_agent(self):
        self.check("langchain")

    def test_litellm(self):
        self.check("litellm")

    def test_the_proxy(self):
        self.check("proxy")

    def test_a_transport_of_the_application_s_own(self):
        self.check("direct")

    def test_what_the_fit_priced_is_what_an_integration_is_billed(self):
        for name, user in self.users.items():
            with self.subTest(user=name):
                replayed = compache.replay(
                    self.policies[name], *harness.threads(user, "test")
                )
                self.assertAlmostEqual(
                    replayed["saving"],
                    DATA["users"][name]["replay_saving"],
                    delta=0.015,
                )
                billed = next(i for i in DATA["integrations"] if i["id"] == "direct")
                self.assertAlmostEqual(
                    replayed["saving"],
                    billed["results"][name]["saving"],
                    delta=0.03,
                )

    def test_every_integration_is_in_the_results_and_the_pages_show_them(self):
        self.assertEqual([i["id"] for i in DATA["integrations"]], list(harness.APPS))
        self.assertEqual(list(DATA["users"]), list(harness.USERS))
        # The benchmark's page has a row for every integration.
        page = (HERE / "README.md").read_text("utf-8")
        for line in run.table(DATA).splitlines():
            self.assertTrue(line in page, f"the benchmark's page lacks the row {line}")
        # The front page puts the integrations that save the same on one row, a user per column.
        front = (ROOT / "README.md").read_text("utf-8")
        part = front[front.index("### Through every integration") :]
        table = [
            [cell.strip().replace("&nbsp;", " ") for cell in line.strip("|").split("|")]
            for line in part[: part.index("\n## ")].splitlines()
            if line.startswith("| ")
        ]
        users = [name.lower() for name in table[0][1:]]
        self.assertEqual(sorted(users), sorted(harness.USERS))
        shown = {}
        for names, *cells in table[1:]:
            for name in names.split(" · "):
                shown[name] = dict(zip(users, cells, strict=True))
        self.assertEqual(set(FRONT), set(harness.APPS) - {"direct"})
        self.assertLessEqual(set(FRONT.values()), set(shown))
        for made in DATA["integrations"]:
            if made["id"] in FRONT:
                saved = {
                    u: f"{made['results'][u]['saving']:.0%}" for u in harness.USERS
                }
                self.assertEqual(shown[FRONT[made["id"]]], saved, made["name"])


if __name__ == "__main__":
    unittest.main()
