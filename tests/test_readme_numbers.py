"""Every number on the front page is the number its figure shows.

The figures are drawn from `docs/assets/data`, and `FigureTests` holds them to it.
This holds the README's sentences, tables and image descriptions to the same data,
so that a figure and the text beside it cannot come to say different things.
"""

import json
import re
import runpy
import unittest
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import compache

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text("utf-8")
# The three parts of the results.
AWAY = "### The longer users are away, the more it saves"
NEED = "### The less of the history is needed again, the more it saves"
WAYS = "### Through every integration"


def data(name: str) -> dict:
    return json.loads((ROOT / "docs" / "assets" / "data" / name).read_text("utf-8"))


def mean(values) -> Decimal:
    values = [Decimal(str(v)) for v in values]
    return sum(values) / len(values)


def dollars(value, places: str = "0.01") -> str:
    return f"${Decimal(str(value)).quantize(Decimal(places), ROUND_HALF_UP)}"


def percent(share) -> str:
    return f"{Decimal(str(share * 100)).quantize(Decimal(1), ROUND_HALF_UP)}%"


def thousands(tokens) -> str:
    return f"{round(tokens / 1000)}k"


def listed(values) -> str:
    """Values as a sentence lists them: a, b and c."""
    *first, last = values
    return f"{', '.join(first)} and {last}"


def rows(text: str) -> list[list[str]]:
    """The rows of the tables in a text, without header and rule, as lists of cells."""
    return [
        [cell.strip().replace("&nbsp;", " ") for cell in line.strip("|").split("|")]
        for line in text.splitlines()
        if line.startswith("| ") and re.search(r"[%$]", line)
    ]


def unlinked(cell: str) -> str:
    return re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cell)


def section(heading: str) -> str:
    """The text under one heading of the README, up to the next of its level or above."""
    level = len(heading) - len(heading.lstrip("#"))
    start = README.index(heading + "\n")
    after = re.search(rf"^#{{1,{level}}} ", README[start + len(heading) :], re.M)
    return (
        README[start : start + len(heading) + after.start()]
        if after
        else README[start:]
    )


class ReadmeNumbers(unittest.TestCase):
    def shows(self, text: str, *said: str) -> None:
        for piece in said:
            self.assertIn(piece, text)

    def test_the_release_audits_match_the_held_out_replay(self):
        fixture = ROOT / "benchmarks" / "agent_tasks"
        results = runpy.run_path(str(fixture / "run.py"))["compare"]()
        tasks = {
            json.loads(row)["task_id"]
            for row in (fixture / "heldout.jsonl").read_text().splitlines()
        }
        pooled, fitted = results["pooled"], results["tool_aware"]
        self.assertEqual(len(tasks), 4)
        self.shows(
            section(NEED),
            f"keeping each tool's results for a length of its own saved {percent(fitted['saving'])} "
            "on [four synthetic release audits]",
            f"against {percent(pooled['saving'])} with one length for all tools",
        )
        # The costs behind the two savings are on the benchmark's own page.
        self.shows(
            (fixture / "README.md").read_text("utf-8"),
            f"| Full history, default cache | {dollars(fitted['cost_per_1000_calls']['keep_everything'])} |",
            f"| Compache, pooled across tools | {dollars(pooled['cost_per_1000_calls']['policy'])} |",
            f"| Compache, fitted by tool | {dollars(fitted['cost_per_1000_calls']['policy'])} |",
        )

    def test_the_headline(self):
        answers, live = data("answers.json"), data("live.json")
        ways = [w for w in live["ways"] if answers["model"] in w["detail"]]

        def billed(arm):
            return mean(
                a["cost"] for w in ways for a in w["arms"] if a["name"].startswith(arm)
            )

        without, with_ = billed("No policy"), billed("Fitted on past traces")
        task = data("agents-live.json")["panels"][0]

        def spent(arm):
            return mean(r["curve"][-1] for r in task["runs"] if r["arm"] == arm)

        def passed(arm):
            return min(r["right"] for r in task["runs"] if r["arm"] == arm)

        right = f"{answers['no_policy']} and {answers['past_traces']} of {answers['turns']} answers right"
        top = README[: README.index("\n## ")]
        self.shows(
            top,
            f"{dollars(without)} without compache, {dollars(with_)} with, {right}",
            f"{dollars(spent('none'))} without, {dollars(spent('compache'))} with",
            # The sentence above the figure gives the figure's two savings.
            f"a chatbot paid {percent(1 - with_ / without)} less and a coding agent "
            f"{percent(1 - spent('compache') / spent('none'))} less",
            f"all {passed('compache')} tests passed in both",
        )
        self.assertEqual(passed("compache"), passed("none"))
        self.assertEqual(passed("compache"), task["runs"][0]["of"])

    def test_what_a_growing_chat_costs(self):
        growth = data("chat-growth.json")
        sides = {side["id"]: side for side in growth["sides"]}
        text = section("## What it costs as a chat grows")
        self.shows(text, f"{growth['turns']}-turn chat", growth["model"])
        for side in sides.values():
            self.shows(text, dollars(side["total"]))
        # Where a line levels off: its mean from the tenth turn on, in cents.
        level = {
            name: round(100 * sum(side["per_turn"][9:]) / len(side["per_turn"][9:]))
            for name, side in sides.items()
        }
        first = round(100 * sides["everything"]["per_turn"][0])
        self.assertAlmostEqual(max(sides["everything"]["per_turn"]), 1.0, delta=0.1)
        self.shows(text, f"from {first} cents to about a dollar")
        self.shows(
            text, f"around {level['openclaw']} cents", f"near {level['compache']} cents"
        )

    def test_the_policy_for_each_kind_of_user(self):
        text = section("## The best policy is different for every app")
        clocks = data("policy-grid.json")["clocks"]
        for clock in clocks.values():
            away = clock["median_idle_seconds"]
            away = f"{away} seconds" if away < 60 else f"{away // 60} minutes"
            policy = next(c for c in clock["candidates"] if c["fitted"])
            cache = "1-hour" if policy["cache_ttl_seconds"] == 3600 else "5-minute"
            pings = (
                f"up to {policy['max_pings']} pings"
                if policy["max_pings"]
                else "no pings"
            )
            self.shows(text, f"| {away} | {cache} cache, {pings} |")
        # Against the cheapest setting that keeps the whole history.
        savings = []
        for clock in data("compare.json")["clocks"]:
            arms = {arm["name"]: arm["cost"] for arm in clock["arms"]}
            savings.append(
                1 - arms["compache"] / arms["Whole history, cache kept warm"]
            )
        self.shows(text, f"{percent(min(savings))} to {percent(max(savings))} less")

    def test_what_users_who_are_away_longer_cost(self):
        clocks = data("compare.json")["clocks"]
        costs = [
            {arm["name"]: arm["cost"] for arm in clock["arms"]} for clock in clocks
        ]
        whole = [cost["Whole history, default cache"] for cost in costs]
        alone = [cost["Whole history, cache kept warm"] for cost in costs]
        ours = [cost["compache"] for cost in costs]

        def away(seconds):
            return f"{seconds} seconds" if seconds < 120 else f"{seconds // 60} minutes"

        def bills(values):
            return listed([dollars(value, "0.1") for value in values])

        def less(than):
            return listed([percent(1 - o / t) for o, t in zip(ours, than, strict=True)])

        text = section(AWAY)
        self.shows(
            text,
            f"users back after {listed([away(clock['away_seconds']) for clock in clocks])}",
            f"Whole history on the default cache: {bills(whole)}",
            f"Caching alone at its best: {bills(alone)}",
            f"compache: {bills(ours)}, which is {less(whole)} less than the default cache "
            f"and {less(alone)} less than caching alone",
        )
        # From the shortest breaks to the longest: eight times as much, and compache's own.
        self.assertEqual(round(whole[-1] / whole[0]), 8)
        self.shows(
            text,
            "costs eight times as much",
            f"from {dollars(ours[0], '1')} to {dollars(ours[-1], '1')} per 1,000 messages",
        )
        self.assertLess(ours[-1] / ours[0], 2)
        # The default cache it names, and why these chats cost more than the billed ones.
        model = data("compare.json")["model"]
        spec = compache.model_spec(re.sub(r"[ .]", "-", model.lower()))
        self.assertEqual(spec.cache_ttl_seconds, 300)
        self.shows(text, "the default cache, five minutes on Claude")
        self.shows(text, f"These chats run up to 90 turns on {model}")
        docchat = (ROOT / "benchmarks" / "docchat" / "README.md").read_text("utf-8")
        self.shows(docchat, "one of 70 to 90 turns")

    def test_what_the_fit_keeps(self):
        keep = data("keep.json")
        kinds = {kind["kind"]: kind for kind in keep["kinds"]}
        text = section("### Fit 1: what to keep when compacting")
        found = kinds["retrieval"]
        again = sum(found["turns_back"].values())
        self.shows(
            text,
            f"On the {keep['threads']} sample chats",
            f"retrieved text is {percent(found['share'])} of the history",
            f"only {again} of the {keep['turns']} turns need any of it again",
            f"the other {percent(1 - found['share'])}",
            f"questions for {kinds['input']['keep_turns']} turns, "
            f"answers for {kinds['output']['keep_turns']} "
            f"and retrieved text for {found['keep_turns']}",
            f"{percent(keep['in_view'])} of the turns that need history",
        )
        for name, kind in (
            ("question", "input"),
            ("retrieved text", "retrieval"),
            ("answer", "output"),
        ):
            tokens = " tokens" if kind == "input" else ""
            self.shows(text, f"{kinds[kind]['tokens']:,}{tokens} of {name}")
        # What `compache demo` prints, further down, is the same policy.
        started = section("## Get started")
        self.shows(
            started,
            f"Fitted on {keep['threads']} sample threads, {keep['turns']} turns",
            f"questions from the last {kinds['input']['keep_turns']} turns, "
            f"answers from the last {kinds['output']['keep_turns']} turns",
            f"{keep['in_view']:.2%} of what the labelled turns need",
        )

    def test_when_it_pings_and_when_it_cuts(self):
        chat = data("requests.json")
        turns, lifetime = chat["turns"], chat["cache_seconds"] / 60
        returns = turns[1:]
        pinged = sum(bool(t["pings_before"]) for t in returns)
        cold = sum(t["cache"] != "warm" for t in returns)
        inside = sum(t["minutes_since"] <= lifetime for t in returns)
        self.assertEqual(inside + pinged + cold, len(returns))
        # It cut on the returns that found the cache expired, and on no other.
        cut = {
            now["turn"]
            for before, now in zip(turns, returns)
            if now["archived"] > before["archived"]
        }
        self.assertEqual(cut, {t["turn"] for t in returns if t["cache"] != "warm"})
        text = section("### Fit 2: when to keep the cache warm, when to compact")
        last = turns[-1]
        self.shows(
            text,
            f"One {len(turns)}-turn chat",
            f"{inside} returns came inside the {lifetime:g}-minute cache lifetime",
            f"before {pinged} a ping kept the cache warm",
            f"and {cold} found it expired",
            f"that happened {cold} times",
            f"{thousands(last['sent'])} tokens instead of {thousands(last['full'])}",
        )

    def test_the_three_users_of_the_integrations(self):
        users = data("integrations.json")["users"]
        table = [
            [cell.strip().replace("&nbsp;", " ") for cell in line.strip("|").split("|")]
            for line in section(WAYS).splitlines()
            if line.startswith("| ")
        ]
        # A column per user, from the one who is back soonest to the one who is away longest.
        columns = [name.lower() for name in table[0][1:]]
        self.assertEqual(sorted(columns), sorted(users))
        by_row = {row[0]: dict(zip(columns, row[1:], strict=True)) for row in table[1:]}
        away = by_row["The user is back after"]
        seconds = []
        for name, user in users.items():
            self.assertTrue(user["about"].endswith(f"back after {away[name]}"), name)
            count, unit = away[name].split()
            seconds.append((int(count) * (60 if unit == "minutes" else 1), name))
        self.assertEqual([name for _, name in sorted(seconds)], columns)
        # Against an application that asks for the 1-hour cache itself.
        hour = by_row["First row, next to an app already on the 1-hour cache"]
        for name, user in users.items():
            self.assertEqual(hour[name], percent(user["saving_against_hour"]), name)

    def test_the_benchmark_table_gives_the_ranges_of_the_benchmarks_page(self):
        page = (ROOT / "benchmarks" / "README.md").read_text("utf-8")
        ranges = {unlinked(row[0]): row[-1] for row in rows(page)}
        front, kept = {}, {}
        for what, held, saving in rows(section(NEED)):
            # A row names its benchmark at the end, in brackets.
            name = re.search(r"\((\w+)\)$", unlinked(what)).group(1)
            front[name], kept[name] = saving, held
        # From the least of the history kept to all of it, and so from the largest saving down.
        self.assertEqual(list(front), ["BEAM", "DocChat", "LongDS"])
        for name, saving in front.items():
            self.assertEqual(saving, ranges[name])
        tops = [int(saving.split(" to ")[1].rstrip("%")) for saving in front.values()]
        self.assertEqual(tops, sorted(tops, reverse=True))
        held = [
            next(c for c in clock["candidates"] if c["fitted"])["tokens_kept"]
            for clock in data("policy-grid.json")["clocks"].values()
        ]
        self.assertTrue(
            kept["DocChat"].endswith(
                f": {percent(min(held))} to {percent(max(held))} of the tokens"
            )
        )
        beam = (ROOT / "benchmarks" / "beam" / "README.md").read_text("utf-8")
        self.shows(beam, "| 83.0% | 8.2% (10.4%) |")
        self.assertTrue(kept["BEAM"].endswith(f": {percent(0.082)} of the tokens"))
        # DocChat's range is the one the figure above the table draws.
        savings = []
        for clock in data("compare.json")["clocks"]:
            arms = {arm["name"]: arm["cost"] for arm in clock["arms"]}
            savings.append(1 - arms["compache"] / arms["Whole history, default cache"])
        self.assertEqual(
            front["DocChat"], f"{percent(min(savings))} to {percent(max(savings))}"
        )


if __name__ == "__main__":
    unittest.main()
