#!/usr/bin/env python3
"""Write the three kinds of users that the integration runs play: `users/law.json`, `finance.json`, `coding.json`.

    python benchmarks/integrations/users.py chats --law <DocChat build> --finance <DocChat build>
    python benchmarks/integrations/users.py coding

A user file holds conversations by size and time, never text: for each turn when
it began, how many tokens its question, each tool result and its answer had, and
which earlier parts it needed. Law and finance are DocChat's contract and filing
chats, with needs as DocChat measured them and the pace of the build they are
read from. Coding is generated here from the numbers in `CODING`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
USERS = HERE / "users"

# A coding agent at work. Tokens and seconds: a middle value and a 95th percentile.
CODING = {
    "seed": 20261130,
    "train": 6,
    "test": 2,
    "prompts": (8, 8),
    "header_tokens": 12_000,
    "prompt_tokens": 150,
    "tool_rounds": (5, 10),
    "result_tokens": (1_200, 8_000),
    "answer_tokens": 300,
    "call_seconds": (6, 20),
    "tool_seconds": (4, 45),
    "away_seconds": (240, 1_500),
    # The chance that a prompt needs a result of an earlier prompt, and how many prompts back.
    "needs_earlier": 0.3,
    "prompts_back": (1, 4),
}


def tokens(text: str) -> int:
    return math.ceil(len(text.encode()) / 4)


def seconds(stamp: str) -> float:
    return datetime.fromisoformat(stamp).timestamp()


def docchat(build: Path, domain: str, name: str, tiers=("short", "medium")) -> dict:
    """One domain's conversations of a DocChat build, by size, with its measured needs."""
    manifest = json.loads((build / "manifest.json").read_text("utf-8"))

    def lines(path):
        with gzip.open(build / path, "rt", encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]

    made = {"train": [], "test": []}
    for entry in manifest["threads"]:
        if entry["domain"] != domain:
            continue
        if entry["split"] == "test" and entry["tier"] not in tiers:
            continue
        thread = lines(entry["trace_path"])[0]
        labels = {row["run_id"]: row["needs"] for row in lines(entry["labels_path"])}
        start, turns = seconds(thread["runs"][0]["started_at"]), []
        for run in thread["runs"]:
            needs = labels.get(run["run_id"])
            if needs is not None:
                # A part is named by its kind and its turn: every passage of a turn came in one result.
                ways = []
                for way in needs:
                    refs = []
                    for source in way:
                        kind, turn = re.fullmatch(
                            r".*-([ura])(\d+)(?:-\d+)?", source["part_id"]
                        ).groups()
                        ref = f"{'q' if kind == 'u' else kind}{int(turn)}"
                        if ref not in refs:
                            refs.append(ref)
                    if refs not in ways:
                        ways.append(refs)
                needs = ways
            turns.append(
                {
                    "at": round(seconds(run["started_at"]) - start, 1),
                    "took": round(
                        seconds(run["ended_at"]) - seconds(run["started_at"]), 1
                    ),
                    "question": tokens(run["input"]["text"]),
                    "results": [sum(tokens(p["text"]) for p in run["retrievals"])],
                    "answer": tokens(run["output"]["text"]),
                    "needs": needs,
                }
            )
        made[entry["split"]].append(
            {"id": f"{name}-{entry['tier']}-{entry['split']}", "turns": turns}
        )
    clock = manifest["clock"]["median_idle_seconds"]
    return {
        "user": name,
        "source": f"DocChat, {domain} domain: sizes and measured needs. Users back after "
        f"{clock} seconds at the median, as that build declares.",
        "header_tokens": 14,
        **made,
    }


def _lognormal(rng, middle, p95):
    """A draw from the lognormal with this median and 95th percentile."""
    sigma = math.log(p95 / middle) / 1.6448536269514722 if p95 > middle else 0.0
    return middle * math.exp(sigma * rng.gauss(0, 1))


def coding(given=CODING) -> dict:
    """Sessions of a coding agent: prompts answered in loops of tool calls."""
    rng = random.Random(given["seed"])

    def session(name):
        at, turns = 0.0, []
        for n in range(1, round(_lognormal(rng, *given["prompts"])) + 1):
            if n > 1:
                at += _lognormal(rng, *given["away_seconds"])
            rounds = max(1, min(14, round(_lognormal(rng, *given["tool_rounds"]))))
            results = [
                max(60, round(_lognormal(rng, *given["result_tokens"])))
                for _ in range(rounds)
            ]
            took = sum(
                _lognormal(rng, *given["call_seconds"])
                + _lognormal(rng, *given["tool_seconds"])
                for _ in range(rounds)
            ) + _lognormal(rng, *given["call_seconds"])
            needs = []
            if n > 1 and rng.random() < given["needs_earlier"]:
                back = max(1, round(_lognormal(rng, *given["prompts_back"])))
                earlier = turns[max(0, n - 1 - back)]
                which = rng.randrange(len(earlier["results"])) + 1
                needs = [[f"r{max(1, n - back)}.{which}"]]
            turns.append(
                {
                    "at": round(at, 1),
                    "took": round(took, 1),
                    "question": given["prompt_tokens"],
                    "results": results,
                    "answer": given["answer_tokens"],
                    "needs": needs,
                }
            )
            at += took
        return {"id": name, "turns": turns}

    return {
        "user": "coding",
        "source": "Generated by benchmarks/integrations/users.py from the numbers in CODING: "
        "loops of tool calls, back after 4 minutes at the median.",
        "header_tokens": given["header_tokens"],
        "train": [session(f"coding-train-{i + 1}") for i in range(given["train"])],
        "test": [session(f"coding-test-{i + 1}") for i in range(given["test"])],
    }


def write(user: dict) -> None:
    USERS.mkdir(exist_ok=True)
    path = USERS / f"{user['user']}.json"
    path.write_text(json.dumps(user, separators=(",", ":")) + "\n", "utf-8")
    turns = sum(len(c["turns"]) for part in ("train", "test") for c in user[part])
    print(f"wrote {path.relative_to(HERE.parents[1])}: {turns} turns")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    chats = commands.add_parser("chats")
    chats.add_argument("--law", type=Path, required=True, help="A DocChat build")
    chats.add_argument("--finance", type=Path, required=True, help="A DocChat build")
    commands.add_parser("coding")
    args = parser.parse_args(argv)
    if args.command == "coding":
        write(coding())
    else:
        write(docchat(args.law, "legal", "law"))
        write(docchat(args.finance, "finance", "finance"))


if __name__ == "__main__":
    main()
