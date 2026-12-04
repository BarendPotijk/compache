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

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text("utf-8")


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

    def test_release_audit_table_matches_held_out_replay(self):
        fixture = ROOT / "benchmarks" / "agent_tasks"
        results = runpy.run_path(str(fixture / "run.py"))["compare"]()
        tasks = {
            json.loads(row)["task_id"]
            for row in (fixture / "heldout.jsonl").read_text().splitlines()
        }
        pooled, fitted = results["pooled"], results["tool_aware"]
        factor = fitted["calls"] / (1000 * len(tasks))
        costs = (
            fitted["cost_per_1000_calls"]["keep_everything"],
            pooled["cost_per_1000_calls"]["policy"],
            fitted["cost_per_1000_calls"]["policy"],
        )
        self.shows(
            section("### Every integration, three kinds of users"),
            "| Modeled cost per task, Claude Sonnet 5.5 | "
            + " | ".join(dollars(c * factor, "0.001") for c in costs)
            + " |",
            f"| Saving against full history | — | {percent(pooled['saving'])} | {percent(fitted['saving'])} |",
        )

    def test_the_headline_and_what_providers_billed(self):
        answers, live = data("answers.json"), data("live.json")
        ways = [w for w in live["ways"] if answers["model"] in w["detail"]]

        def billed(arm):
            return dollars(
                mean(
                    a["cost"]
                    for w in ways
                    for a in w["arms"]
                    if a["name"].startswith(arm)
                )
            )

        without, with_ = billed("No policy"), billed("Fitted on past traces")
        task = data("agents-live.json")["panels"][0]

        def spent(arm):
            return dollars(
                mean(r["curve"][-1] for r in task["runs"] if r["arm"] == arm)
            )

        def passed(arm):
            return min(r["right"] for r in task["runs"] if r["arm"] == arm)

        right = f"{answers['no_policy']} and {answers['past_traces']} of {answers['turns']} answers right"
        top = README[: README.index("\n## ")]
        self.shows(top, f"{without} without compache, {with_} with, {right}")
        self.shows(top, f"{spent('none')} without, {spent('compache')} with")
        results = section("### Billed by the provider")
        self.shows(
            results, f"| Document chat, per 1,000 messages | {without} | {with_} |"
        )
        prompts = len(task["runs"][0]["curve"])
        self.shows(
            results,
            f"| Claude Code, one task in {prompts} prompts | {spent('none')} | {spent('compache')} |",
        )
        # The longer sessions, as their own page's figure and table give them.
        agents = (ROOT / "benchmarks" / "agents" / "README.md").read_text("utf-8")
        self.shows(
            agents, "alone $0.98, compache $0.15", "| $0.059 |", "| **$0.050** |"
        )
        tools = {arm["name"]: arm for arm in data("compare-live.json")["arms"]}
        hour, ours = tools["Whole history, one-hour entries"], tools["compache"]
        self.shows(
            results,
            "| Document chat, next to an app already on the 1-hour cache "
            f"| {dollars(hour['cost'])} | {dollars(ours['cost'])} |",
        )
        # As many right with compache as without, but for the short sessions.
        self.assertGreaterEqual(answers["past_traces"], answers["no_policy"])
        self.assertGreaterEqual(ours["correct"], hour["correct"])
        self.assertGreaterEqual(passed("compache"), passed("none"))
        self.shows(agents, "| Right, of 34 | 26 | 27 | 22 | 24 |")
        self.shows(results, "24 of 34 issues against 26")
        self.shows(results, "| $0.98 | $0.15 |", "| $0.059 | $0.050 |")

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

    def test_the_integrations_against_the_one_hour_cache(self):
        users = data("integrations.json")["users"]
        shares = [percent(user["saving_against_hour"]) for user in users.values()]
        self.shows(
            section("### Every integration, three kinds of users"),
            f"it is {shares[0]}, {shares[1]} and {shares[2]} less",
        )

    def test_the_result_figures_say_what_the_tables_say(self):
        results = data("results.json")
        # One bar for each row of the benchmarks' own table, with that row's range. A number in a
        # bar's description is a number of that row.
        page = (ROOT / "benchmarks" / "README.md").read_text("utf-8")
        table = [
            [cell.strip() for cell in line.strip("|").split("|")]
            for line in page.splitlines()
            if line.startswith("| ") and line.endswith("% |")
        ]
        self.assertEqual(len(results["measured"]), len(table))
        for row, (name, what, _, saving) in zip(results["measured"], table):
            self.assertIn(row["name"], name)
            self.assertEqual(saving, f"{row['low']:.0%} to {row['high']:.0%}")
            self.shows(what, *re.findall(r"\d[\d,]*[kKM]?", row["what"]))
            self.assertRegex(
                section("### Three benchmarks"),
                rf"{row['name']}, [^:.]+: {saving} less",
            )
        # Every bar of the billed figure is a row of the table under it, in the table's order.
        billed = section("### Billed by the provider")
        table = [
            [cell.strip() for cell in line.strip("|").split("|")]
            for line in billed.splitlines()
            if line.startswith("| ") and "$" in line
        ]
        bars = [(g["group"], row) for g in results["billed"] for row in g["rows"]]
        self.assertEqual(len(bars), len(table))
        for (group, bar), (workload, without, with_, change) in zip(bars, table):
            # A bar is named as its row is: the tool before the comma, what was run after it, and
            # the model in the row or in the section's "unless noted".
            tool, model = group.split(", ")
            ran = bar["name"][0].lower() + bar["name"][1:]
            self.assertTrue(
                workload.startswith(tool) and workload.endswith(f", {ran}"), workload
            )
            noted = re.search(r" on ([^,]+),", workload)
            usual = re.search(r"Live on (.+?) unless noted", billed)
            self.assertEqual(model, (noted or usual).group(1))
            cent = "0.001" if bar["without"] < 0.1 else "0.01"
            self.assertEqual(
                (without, with_),
                (dollars(bar["without"], cent), dollars(bar["with"], cent)),
            )
            way = "less" if bar["change"] < 0 else "more"
            said = f"{abs(bar['change']):.0%} {way}"
            self.assertEqual(change.lstrip("≈"), said)
            self.assertIn(said, billed.split("<details>")[0])
            # The change is one the two bills can give, each being rounded to its last digit.
            half = Decimal(cent) / 2
            paid, was = Decimal(str(bar["with"])), Decimal(str(bar["without"]))
            low, high = (
                (paid - half) / (was + half) - 1,
                (paid + half) / (was - half) - 1,
            )
            self.assertTrue(
                low - Decimal("0.005")
                <= Decimal(str(bar["change"]))
                <= high + Decimal("0.005"),
                bar,
            )


if __name__ == "__main__":
    unittest.main()
