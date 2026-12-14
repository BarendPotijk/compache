"""Rebuild the two synthetic JSONL files. All times, sizes and dependencies are generated."""

import json
import random
from pathlib import Path

MODEL = "claude-sonnet-5-5"
HERE = Path(__file__).parent


def context(task, thread, start, tools, rng, *, child=False):
    """One user request, the model calls it makes and the results its context receives."""
    at = start
    results, steps, children = [], [], []
    spec_index = None
    for k, names in enumerate([*tools, ()]):
        ended = at + rng.randint(2, 8)
        needs = []
        if k >= 2 and k % 3 == 0:
            needs.append(f"{thread}:1:retrieval:{k - 1}")
        if spec_index and k - spec_index >= 6 and (k % 4 == 0 or not names):
            needs.append(f"{thread}:1:retrieval:{spec_index}")
        steps.append(
            {
                "started_at": at,
                "ended_at": ended,
                "results": k,
                "bytes": rng.randint(100, 380),
                "needs": list(dict.fromkeys(needs)),
                **({"tool_names": list(names)} if names else {}),
            }
        )
        if not names:
            break
        name = names[0]
        if name == "read_specification":
            spec_index = k + 1
        if name == "delegate_review":
            delay = rng.randint(365, 470)
            # The worker makes its own model calls during the parent's wait.
            children += context(
                task,
                f"{thread}/review-{k}",
                ended + 3,
                [("read_file",)] * rng.randint(4, 7),
                rng,
                child=True,
            )
        elif name == "inspect_index":
            delay = rng.randint(260, 282)
        elif name == "await_external_check":
            delay = rng.randint(3700, 4900)
        else:
            delay = rng.randint(1, 9)
        size = (
            rng.randint(600, 1500)
            if child or name in {"delegate_review", "read_specification"}
            else rng.randint(7000, 18000)
        )
        # A parallel search is returned by the host as one merged result batch.
        results.append({"bytes": size})
        at = ended + delay
    row = {
        "task_id": task,
        "thread_id": thread,
        "model": MODEL,
        "system_bytes": 3200,
        "runs": [
            {
                "started_at": start,
                "ended_at": ended,
                "input": "Review the proposed change."
                if child
                else "Audit the release against the specification.",
                "output": "Review complete.",
                "retrievals": results,
                "steps": steps,
            }
        ],
    }
    return [row, *children]


def tasks(seed, count):
    """`count` tasks from consecutive seeds: each a parent's row and those of its review workers."""
    rows = []
    for i in range(count):
        rng = random.Random(seed + i)
        task = f"release-{seed + i}"
        rounds = []
        for _ in range(rng.randint(2, 3)):
            checks = [
                ("read_file",),
                ("search_source", "search_tests"),
                ("inspect_index",),
            ] * 3
            rng.shuffle(checks)
            rounds += [
                ("read_specification",),
                *checks[:5],
                ("delegate_review",),
                *checks[5:],
                ("await_external_check",),
            ]
        rows += context(task, task, 1_800_000_000 + (seed + i) * 86400, rounds, rng)
    return rows


if __name__ == "__main__":
    for name, seed, count in (("train", 1, 8), ("heldout", 201, 4)):
        with (HERE / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for row in tasks(seed, count):
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
