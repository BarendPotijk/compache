"""Recorded conversations as the model calls they were made of, with what labels say a turn needed."""

from __future__ import annotations

from dataclasses import replace

from ..errors import ContractError
from ..labels import normalize_label
from ..optimizer.contracts import ModelSpec, seconds
from .flow import _MOST_OFF, Call, Talk

# Calls per turn above which a conversation is taken to be an agent's.
LOOP_CALLS = 4


def _steps(run, spec):
    """The calls of a run: start, end, results seen, reply tokens that join the history, output, needs,
    input, and reasoning that stays.
    """
    start, end = seconds(run.started_at), seconds(run.ended_at)
    total = len(run.retrievals)
    if run.steps:
        for step in run.steps:
            said = spec.text_tokens("." * step.bytes)
            yield (
                seconds(step.started_at),
                seconds(step.ended_at),
                step.results,
                said,
                said if step.output_tokens is None else step.output_tokens,
                step.needs,
                step.input_tokens,
                step.thought_tokens,
            )
        return
    # Where the calls were only counted, the results are taken to have come one round at a time.
    count = run.calls or (2 if total else 1)
    reply = spec.part_tokens(run.output.text or "")
    for k in range(count):
        at = start + (end - start) * k / count
        done = start + (end - start) * (k + 1) / count
        seen = total if count == 1 else round(total * k / (count - 1))
        last = k + 1 == count
        said = reply if last else 0
        yield at, done, seen, said, said, None, None, 0


def calls_of(thread, spec: ModelSpec, header_tokens: int = 0) -> Talk:
    """A thread as the calls it was made of.

    Where the provider's count of a request is on record, what had joined since
    the one before it is taken to hold what the count grew by. Elsewhere sizes
    are scaled by how far off the counted ones were.
    """
    calls = Talk()
    calls.task_id = thread.task_id
    calls.header = said = header_tokens
    held = known = measured = thought = 0
    for run in thread.runs:
        said += spec.part_tokens(run.input.text or "")
        sizes = [
            (p.part_id, spec.part_tokens(p.text or ""))
            for p in run.retrievals
            if p.exposed_to_model
        ]
        steps, seen = list(_steps(run, spec)), 0
        for k, step in enumerate(steps):
            at, end, results, reply, output, needs, counted, after = step
            results = max(seen, min(results, len(sizes)))
            found, seen = tuple(sizes[seen:results]), results
            fresh = {name for name, _ in found}
            ruled = said + sum(tokens for _, tokens in found)
            off = known / measured if measured else 1.0
            grown = counted - held - thought if counted is not None else 0
            if grown > 0 and found and ruled:
                # The reply and what surrounds a result are counted too: all of it grows alike.
                off = grown / ruled
                known, measured = known + grown, measured + ruled
            if found:
                off = min(_MOST_OFF, max(1 / _MOST_OFF, off))
                said = round(said * off)
                found = tuple((name, round(tokens * off)) for name, tokens in found)
            if grown > 0:
                # What no size accounts for, such as instructions the log leaves out, was said.
                counted_said = max(0, grown - sum(tokens for _, tokens in found))
                if not calls and said:
                    calls.header = min(
                        counted_said, round(header_tokens * counted_said / said)
                    )
                said = counted_said
            held += said + thought + sum(tokens for _, tokens in found)
            calls.append(
                Call(
                    at,
                    end,
                    said,
                    found,
                    output,
                    None
                    if needs is None
                    else frozenset(n for n in needs if n not in fresh),
                    k + 1 < len(steps),
                    thought,
                    run.steps[k].tool_group if run.steps else None,
                )
            )
            said, thought = reply, after
    return calls


def is_agentic(threads) -> bool:
    """Whether these conversations are loops of calls, so that a policy has to decide call by call."""
    counts = sorted(len(run.steps) or run.calls or 1 for t in threads for run in t.runs)
    # By the turn a call is most likely to be in: one long loop among short turns is what costs.
    if not counts:
        return False
    half, passed = sum(counts) / 2, 0
    for count in counts:
        passed += count
        if passed >= half:
            return count > LOOP_CALLS
    return False


def _wanted(threads, labels) -> dict:
    """The earlier results that labelled turns needed, by thread and turn. Unassessable turns are left out."""
    by_id = {t.thread_id: t for t in threads}
    owner = {r.run_id: t for t in threads for r in t.runs}
    wanted: dict = {}
    for row in labels or ():
        thread = by_id.get(row.get("thread_id")) if isinstance(row, dict) else None
        if thread is None and isinstance(row, dict):
            thread = owner.get(row.get("target_run_id", row.get("run_id")))
        if thread is None:
            raise ContractError(
                "label targets must be unique runs in the supplied traces"
            )
        label = normalize_label(row, thread)
        index = {r.run_id: r.run_index for r in thread.runs}
        turn = index.get(label.get("target_run_id"))
        if turn is None or label.get("status") == "unassessable":
            continue
        named = {
            source["part_id"]
            for requirement in label.get("task_requirements") or ()
            for way in (requirement.get("alternatives") or ())[:1]
            for source in way.get("sources") or ()
        }
        found = {p for p in named if thread.part_origin.get(p, ("",))[0] == "retrieval"}
        # That a first turn needs nothing from before it says nothing.
        if found or turn > 1:
            wanted.setdefault((thread.thread_id, turn), set()).update(found)
    return wanted


def _conversations(threads, spec, header_tokens, labels=()):
    """Threads as calls, with what their labels say a turn needed on the turn's last call.

    `header_tokens` is the size of instructions and tools, or one by thread ID.
    """
    wanted = _wanted(threads, labels)
    named = {thread_id for thread_id, _ in wanted}
    made: list[Talk] = []
    for thread in threads:
        opens = header_tokens
        if isinstance(header_tokens, dict):
            opens = header_tokens.get(thread.thread_id, 0)
        calls = calls_of(thread, spec, opens)
        if thread.thread_id in named:
            at = 0
            for run in thread.runs:
                at += len(list(_steps(run, spec)))
                more = wanted.get((thread.thread_id, run.run_index))
                last = calls[at - 1]
                # A call that nothing is known of stays that, unless its turn was only counted.
                if more is not None and (last.needs is not None or not run.steps):
                    needs = (last.needs or frozenset()) | frozenset(more)
                    calls[at - 1] = replace(last, needs=needs)
        made.append(calls)
    # Conversations that open with as many tokens are taken to open with the same.
    behind: dict[int, list[float]] = {}
    for calls in made:
        behind.setdefault(calls.header // 256, []).extend(c.at for c in calls)
    for times in behind.values():
        times.sort()
    for calls in made:
        calls.times = behind[calls.header // 256]
    return made


def _ages(conversations) -> list[int]:
    """How many rounds back each result lay that a call relied on, 1 for the newest round but one."""
    found = []
    for calls in conversations:
        arrived, rounds = {}, 0
        for call in calls:
            if call.found:
                rounds += 1
                arrived.update((name, rounds) for name, _ in call.found)
            found += [rounds - arrived[n] for n in call.needs or () if n in arrived]
    return sorted(found)
