# Release audits with subagents

Whether a policy fitted by tool beats one pooled across tools when a parent agent delegates to workers, modeled offline on synthetic tasks. For coding agents on live calls, see [Agents](../agents/README.md).

Each synthetic task audits a release. The parent reads a specification, searches files, delegates reviews and waits for external checks. Each review worker issues its own model calls within the parent's wait. The parent's next request receives only the worker's result. The steps contain timestamps, result sizes and explicit IDs of earlier results the modeled reply requires.

Eight complete tasks are in [train.jsonl](train.jsonl). Four separately seeded tasks are in [heldout.jsonl](heldout.jsonl). A task and all its workers stay on one side of the split. Both fits use the same eight training tasks, the 80% training floor and the package's five-minute Claude Sonnet 5.5 price sheet. The pooled fit drops the dispatched tool names. Each policy replays exactly the same held-out calls. No provider requests are needed.

| Policy | Modeled USD per 1,000 model calls | Calls with all required earlier results in view | Pings | Compactions |
| --- | ---: | ---: | ---: | ---: |
| Full history, default cache | $20.19 | 66 / 66 | 0 | 0 |
| Compache, pooled across tools | $9.43 | 56 / 66 | 50 | 10 |
| Compache, fitted by tool | $7.71 | 66 / 66 | 10 | 13 |

The four tasks made 191 foreground calls across four parent and ten worker contexts. Costs include modeled pings and reopening. The retention count is before reopening. The fixture measures whether specific evidence is in view. It supplies no generated answers or provider receipts.

The pooled fit kept five result rounds. The tool-aware fit kept three, with twelve for specification reads. It allowed one ping for a delegated review. Index inspections returned after the 255-second ping deadline but before the 300-second expiry. External checks lasted over an hour. Neither wait earned a ping.

From an installed checkout:

```sh
python benchmarks/agent_tasks/run.py
```

The command fits both policies and prints the held-out results. To rebuild both JSONL files from their fixed seeds, run `python benchmarks/agent_tasks/fixture.py`.
