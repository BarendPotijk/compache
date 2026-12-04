"""Tool-batch identities and training evidence for decisions between model calls."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable

from .errors import ContractError


def tool_group(names: str | Iterable[str]) -> str | None:
    """A stable fingerprint of the tools dispatched together. Never include arguments or call IDs."""
    if isinstance(names, str):
        names = [names]
    names = tuple(names)
    if not names or not all(isinstance(n, str) and n.strip() for n in names):
        return None
    data = json.dumps(sorted(names), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()[:24]


def check_group(group):
    if not isinstance(group, str) or not re.fullmatch(r"[a-f0-9]{24}", group):
        raise ContractError("tool_group must be a tool batch fingerprint")


class ToolEvidence:
    """Bound the fit to repeated tool batches. Keep other batches on the pooled policy."""

    def __init__(self, conversations):
        self.ages = defaultdict(list)
        self.waits = defaultdict(list)
        counts = Counter()
        tasks = defaultdict(set)
        for calls in conversations:
            origin = {}
            round_index = 0
            previous = None
            for call in calls:
                group = previous.tool_group if previous and previous.tool else None
                if group:
                    self.waits[group].append(call.at - previous.at)
                    counts[group] += 1
                    tasks[group].add(calls.task_id)
                if call.found:
                    round_index += 1
                    origin.update(
                        (name, (group, round_index)) for name, _ in call.found
                    )
                for name in call.needs or ():
                    if name in origin:
                        source, arrived = origin[name]
                        if source:
                            self.ages[source].append(round_index - arrived)
                previous = call
        # A single tool with no other kind of wait is already covered by the pooled fit.
        mixed = len(counts) > 1 or any(
            c.tool and not c.tool_group for calls in conversations for c in calls
        )
        self.groups = tuple(
            group
            for group in sorted(counts, key=lambda g: (-counts[g], g))
            if mixed
            and counts[group] >= 8
            and (len(tasks[group]) >= 2 or counts[group] >= 32)
        )

    def keep(self, rounds, floor):
        """Propose extra protection for sources reused beyond the pooled horizon."""
        rules = []
        for group in self.groups:
            ages = sorted(self.ages[group])
            if len(ages) >= 8:
                age = ages[max(0, math.ceil(len(ages) * floor) - 1)]
                if age + 1 > rounds:
                    rules.append((group, age + 1))
        # Bound the candidate size. Give priority to evidence repeatedly needed far back.
        rules.sort(key=lambda r: (-(r[1] - rounds) * len(self.ages[r[0]]), r[0]))
        return tuple(sorted(rules[:4]))

    def ping_groups(self, interval):
        """Only waits still in progress at the first timer can benefit from different caps."""
        spans = {g: sum(wait > interval for wait in self.waits[g]) for g in self.groups}
        return sorted((g for g in spans if spans[g]), key=lambda g: (-spans[g], g))[:4]

    def ping_caps(self, group, ttl, interval):
        """Candidate caps that could bridge at least one observed return, plus no pings."""
        caps = {0}
        for wait in self.waits[group]:
            if wait >= ttl:
                needed = math.floor((wait - ttl) / interval) + 1
                if needed <= 11:
                    caps.add(needed)
        return sorted(caps)
