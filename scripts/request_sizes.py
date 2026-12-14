#!/usr/bin/env python3
"""The two fits on the sample chats: what is kept, and what one chat then sends on every turn.

    python scripts/request_sizes.py     # writes docs/assets/data/keep.json and requests.json

`keep.json`: what a turn of the quickstart's chats adds of each kind, how far
back later turns reached for it, and the windows the fit chose. `requests.json`:
the 26-turn chat replayed through a session with that policy, as
`examples/quickstart/apply.py` does, with the pings it asks for. Sizes are the
package's estimates.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import compache
from compache.labels import normalize_label

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "quickstart"
DATA = ROOT / "docs" / "assets" / "data"
KINDS = {"input": "questions", "retrieval": "retrieved", "output": "answers"}


def seconds(stamp):
    return datetime.fromisoformat(stamp).timestamp()


def middle(values):
    ordered = sorted(values)
    return ordered[(len(ordered) - 1) // 2]


def keep(policy, threads, labels):
    """Per kind of part: what a turn adds, how far back needed parts lay, and the fitted window."""
    spec, sizes = policy.spec, {kind: [] for kind in KINDS}
    for thread in threads:
        for run in thread.runs:
            sizes["input"].append(spec.part_tokens(run.input.text))
            sizes["retrieval"].append(
                sum(spec.part_tokens(part.text) for part in run.retrievals)
            )
            sizes["output"].append(spec.part_tokens(run.output.text))
    by_id = {thread.thread_id: thread for thread in threads}
    back, turns, needing = {kind: Counter() for kind in KINDS}, 0, 0
    for row in labels:
        thread = by_id[row["thread_id"]]
        label = normalize_label(row, thread)
        target = next(
            r.run_index for r in thread.runs if r.run_id == label["target_run_id"]
        )
        turns += 1
        # Of the ways a turn could be answered, the one whose evidence lies nearest.
        nearest = None
        for requirement in label["task_requirements"]:
            if requirement["historical_context_needed"] != "yes":
                continue
            for way in requirement["alternatives"]:
                far = {}
                for source in way["sources"]:
                    kind, turn = thread.part_origin[source["part_id"]]
                    if turn < target:
                        far[kind] = max(far.get(kind, 0), target - turn)
                key = (max(far.values(), default=0), len(way["sources"]))
                if far and (nearest is None or key < nearest[0]):
                    nearest = (key, far)
        if nearest:
            needing += 1
            for kind, turns_back in nearest[1].items():
                back[kind][turns_back] += 1
    total, window = sum(map(sum, sizes.values())), policy.summary["keep"]
    return {
        "threads": len(threads),
        "turns": turns,
        "turns_needing_history": needing,
        "in_view": policy.summary["coverage"],
        "kinds": [
            {
                "kind": kind,
                "tokens": middle(sizes[kind]),
                "share": sum(sizes[kind]) / total,
                "keep_turns": window[name],
                "turns_back": {str(n): back[kind][n] for n in sorted(back[kind])},
            }
            for kind, name in KINDS.items()
        ],
    }


def requests(policy, recorded):
    """Per turn of one recorded chat: the tokens sent and in the whole history, the parts archived, the cache found and the pings before it."""
    session, spec = policy.session("sample"), policy.spec
    lifetime = spec.cache_ttl_seconds
    rows, full, refreshed = [], 0, None
    due = last = None
    for run in recorded.runs:
        start, end = seconds(run.started_at), seconds(run.ended_at)
        # The pings that fall due before the user is back, each finding the cache warm.
        pings = 0
        while due is not None and due < start:
            ping = session.ping(at=due)
            if ping is None:
                break
            usage = {
                "input_tokens": 0,
                "cache_read_input_tokens": ping.tokens,
                "cache_creation_input_tokens": 0,
                "output_tokens": 1,
            }
            session.ping_sent(at=due, usage=usage)
            pings, refreshed, due = pings + 1, due, session.next_ping_at
        warm = refreshed is not None and start - refreshed < lifetime
        retrieved = [part.text for part in run.retrievals]
        turn = session.prepare(run.input.text, retrieved, at=start)
        due = session.complete(turn, run.output.text, at=end)
        full += sum(spec.part_tokens(text) for text in (run.input.text, *retrieved))
        rows.append(
            {
                "turn": run.run_index,
                "minutes_since": None
                if last is None
                else round((start - last) / 60, 2),
                "sent": turn.tokens,
                "full": full,
                "archived": len(turn.archived_ids),
                "cache": "first" if refreshed is None else "warm" if warm else "cold",
                "pings_before": pings,
            }
        )
        full += spec.part_tokens(run.output.text)
        refreshed = last = start
    return rows


def write(name, data):
    (DATA / name).write_text(json.dumps(data, indent=1) + "\n", "utf-8")
    print(f"wrote {(DATA / name).relative_to(ROOT)}")


def main():
    policy = compache.fit(
        SAMPLE / "threads.jsonl.gz", SAMPLE / "labels.jsonl", model="claude-sonnet-5-5"
    )
    threads = compache.load_threads(SAMPLE / "threads.jsonl.gz")
    labels = [
        json.loads(line)
        for line in (SAMPLE / "labels.jsonl").read_text("utf-8").splitlines()
    ]
    write("keep.json", keep(policy, threads, labels))
    recorded = threads[1]
    write(
        "requests.json",
        {
            "thread_id": recorded.thread_id,
            "model": "Claude Sonnet 5.5",
            "cache_seconds": policy.spec.cache_ttl_seconds,
            "turns": requests(policy, recorded),
        },
    )


if __name__ == "__main__":
    main()
