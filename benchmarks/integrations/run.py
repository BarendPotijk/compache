#!/usr/bin/env python3
"""Run every integration with every kind of user, and write what each was billed.

    python benchmarks/integrations/run.py                 # prints the table
    python benchmarks/integrations/run.py --output docs/assets/data/integrations.json

An integration whose package is not installed is left out, and said so. With
`--output` every one of them has to be there.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    # At the end, so that no other benchmark finds this folder's `run` for its own.
    sys.path.append(str(HERE))

import compache  # noqa: E402
import harness  # noqa: E402

ABOUT = {
    "law": "Contract review: long passages, back after 30 minutes",
    "finance": "Questions on an annual report: quick follow-ups, back after 30 seconds",
    "coding": "A coding agent: loops of tool calls, back after 4 minutes",
}
PACKAGES = {
    "anthropic": "anthropic",
    "openai-chat": "openai",
    "openai-responses": "openai",
    "google-genai": "google-genai",
    "langchain": "langchain",
    "litellm": "litellm",
}
HOUR = {"type": "ephemeral", "ttl": "1h"}


def row(bill, turns) -> dict:
    return {
        "per_1000": round(1000 * bill.dollars / turns, 2),
        "calls": bill.calls,
        "pings": bill.pings,
        "fetches": bill.fetches,
        "largest": bill.largest,
    }


def measure(only=None) -> dict:
    """Play every installed integration, or those in `only`, with every user, alone and with compache."""
    users, policies = {}, {}
    for name in harness.USERS:
        user = harness.load(name)
        policy = policies[name] = harness.fit(user)
        held = harness.threads(user, "test")
        turns = sum(len(c["turns"]) for c in user["test"])
        # The application alone, on the default cache and on the provider's one-hour cache: the
        # strongest thing it can do without compache.
        alone = harness.play(
            user, "anthropic" if harness.available("anthropic") else "proxy"
        )
        hour = harness.play(
            user,
            "anthropic" if harness.available("anthropic") else "proxy",
            cache=HOUR,
        )
        users[name] = {
            "about": ABOUT[name],
            "source": user["source"],
            "conversations": len(user["test"]),
            "turns": turns,
            "fitted_on": sum(len(c["turns"]) for c in user["train"]),
            "policy": [
                line
                for line in policy.describe().splitlines()
                if line.startswith(("Keep", "Ask", "Send"))
            ],
            "replay_saving": round(compache.replay(policy, *held)["saving"], 4),
            "alone_per_1000": round(1000 * alone.dollars / turns, 2),
            "hour_per_1000": round(1000 * hour.dollars / turns, 2),
        }
    integrations = []
    for app, made in harness.APPS.items():
        if only and app not in only:
            continue
        if not harness.available(app):
            print(f"{made.name}: not installed, left out", file=sys.stderr)
            continue
        results = {}
        for name in harness.USERS:
            user, turns = harness.load(name), users[name]["turns"]
            alone = harness.play(user, app)
            ours = harness.play(user, app, policy=policies[name])
            results[name] = {
                "alone": row(alone, turns),
                "compache": row(ours, turns),
                "saving": round(1 - ours.dollars / alone.dollars, 4),
            }
        package = PACKAGES.get(app)
        integrations.append(
            {
                "id": app,
                "name": made.name,
                "package": f"{package} {importlib.metadata.version(package)}"
                if package
                else f"compache {importlib.metadata.version('compache')}",
                "results": results,
            }
        )
        print(
            f"{made.name:36}"
            + "  ".join(
                f"{name} {results[name]['saving']:.1%}" for name in harness.USERS
            ),
            flush=True,
        )
    reference = next(
        (i for i in integrations if i["id"] in ("anthropic", "proxy")), None
    )
    for name, said in users.items():
        if reference is not None:
            ours = reference["results"][name]["compache"]["per_1000"]
            said["saving_against_hour"] = round(1 - ours / said["hour_per_1000"], 4)
    return {
        "model": harness.MODEL,
        "users": users,
        "integrations": integrations,
    }


def table(data: dict, shown=None) -> str:
    """The results as a Markdown table: an integration per row, a kind of user per column."""
    names = {"law": "Law", "finance": "Finance", "coding": "Coding"}
    lines = [
        "| Integration | " + " | ".join(names[u] for u in data["users"]) + " |",
        "|:--|" + ":-:|" * len(data["users"]),
    ]
    for made in data["integrations"]:
        if shown is not None and made["id"] not in shown:
            continue
        cells = [f"{made['results'][u]['saving']:.0%}" for u in data["users"]]
        lines.append(f"| {made['name']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--only", nargs="*", choices=list(harness.APPS))
    args = parser.parse_args(argv)
    if args.output and not all(map(harness.available, harness.APPS)):
        missing = [a for a in harness.APPS if not harness.available(a)]
        raise SystemExit(f"not installed: {', '.join(missing)}")
    data = measure(args.only)
    for name, said in data["users"].items():
        print(
            f"{name}: {said['policy'][0]} Replay {said['replay_saving']:.1%}. "
            f"Alone ${said['alone_per_1000']}, on one-hour entries ${said['hour_per_1000']} per 1,000 turns."
        )
    print(table(data))
    if args.output:
        args.output.write_text(json.dumps(data, indent=1) + "\n", "utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
