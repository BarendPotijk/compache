"""Compare a policy fitted by tool with one fitted without tool names, on held-out tasks, offline."""

import json
from pathlib import Path

import compache


def compare():
    """Fit both on train.jsonl, replay both on heldout.jsonl, and return each one's recipe and costs."""
    here = Path(__file__).parent
    train = [
        json.loads(line) for line in (here / "train.jsonl").read_text().splitlines()
    ]
    heldout = here / "heldout.jsonl"
    model = "claude-sonnet-5-5"
    # Fix the lifetime to five minutes in both arms to isolate tool-boundary decisions.
    fitted = compache.fit(train, model=model, lifetimes=[])
    # The pooled arm fits the same rows with their tool names taken out. `named` keeps each
    # tool group's names for the report.
    named = {}
    for row in train:
        for step in row["runs"][0]["steps"]:
            names = step.pop("tool_names", ())
            if names:
                named[compache.tool_group(names)] = " + ".join(names)
    pooled = compache.fit(train, model=model, lifetimes=[])
    reports = {}
    for name, policy in (("pooled", pooled), ("tool_aware", fitted)):
        report = compache.replay(policy, heldout)
        reports[name] = {
            "rounds": policy.recipe.rounds,
            "keep_by_tool": {named[k]: n for k, n in policy.recipe.keep_by_tool},
            "default_ping_cap": policy.recipe.tool_pings,
            "pings_by_tool": {named[k]: n for k, n in policy.recipe.pings_by_tool},
            **{
                k: report[k]
                for k in (
                    "threads",
                    "calls",
                    "relying_calls",
                    "missed_calls",
                    "cuts",
                    "pings",
                    "cost_per_1000_calls",
                    "saving",
                )
            },
        }
    return reports


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
