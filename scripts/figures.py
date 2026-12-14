#!/usr/bin/env python3
"""Draw the figures under docs/assets from the data files in docs/assets/data.

    python scripts/figures.py              # every figure
    python scripts/figures.py breaks thread   # some of: headline, growth, keep, requests, breaks, agents, sessions, thread, openclaw, preview, live, compare, tools, workflow, measured, billed

Each writes docs/assets/<file>.svg, as named in `FIGURES`. Every figure paints its own
surface and, but for `preview`, carries a light and a dark palette, so it reads on
either GitHub theme.

The README's figures and `thread` are plots, drawn with `plot()`: monospace type, square
and hatched bars, no card and no title inside, and the caption under the plot. The others
are cards, drawn with `svg()` in the calculator's palette and typeface. `PLOT` also styles
the class names the cards use, so a card becomes a plot by dropping its title and calling
`plot()`.

Where the data comes from:
    policy-grid.json   python benchmarks/docchat/run.py grid --data <fast> <mixed> <slow> --output ...
    thread.json        python benchmarks/docchat/run.py thread --data <build> --thread <id> --recipe ... --output ...
    openclaw.json      node scripts/openclaw_comparison.mjs --json docs/assets/data/openclaw.json
    chat-growth.json   node scripts/chat_growth.mjs --json docs/assets/data/chat-growth.json
    keep.json, requests.json   python scripts/request_sizes.py
    live.json          python benchmarks/live/run.py report --work <folder> --figure docs/assets/data/live.json
    answers.json       the graded answers on benchmarks/live/README.md
    agents.json        python benchmarks/agents/public.py price <runs> --output ...
    agents-live.json   python benchmarks/agents/run.py report --work <folders> --figure ..., with its headings
    compare.json       python benchmarks/compare/run.py price --data <fast> <mixed> <slow> --sizes ... --output ...
    compare-live.json  python benchmarks/compare/live.py report --work <folder> --figure docs/assets/data/compare-live.json
    results.json       the result tables of README.md and benchmarks/README.md, which tests/test_readme_numbers.py holds it to
"""

from __future__ import annotations

import json
import re
import sys
import textwrap
from decimal import ROUND_HALF_UP, Decimal
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
DATA = ASSETS / "data"

STYLE = """
text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;font-size:12px;fill:#0b0b0b}
.surface{fill:#fcfcfb;stroke:rgba(11,11,11,.1)}
.t2{fill:#52514e}.tm{fill:#898781}.b{font-weight:600}.h{font-size:13px;font-weight:600}.big{font-size:15px;font-weight:600}
.grid{stroke:#e1e0d9}.axis{stroke:#c3c2b7}.box{fill:none;stroke:#c3c2b7}
.c{fill:#2a78d6}.cs{stroke:#2a78d6}.n{fill:#898781}.ns{stroke:#898781}.o{fill:#eb6834}.os{stroke:#eb6834}
.cell{fill:#e1e0d9}.ring{stroke:#fcfcfb;stroke-width:2}.line{fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.arc{fill:none;stroke-width:1.75;stroke-linecap:round}
@media (prefers-color-scheme:dark){
text{fill:#f0efec}.surface{fill:#1a1a19;stroke:rgba(255,255,255,.1)}.t2{fill:#c3c2b7}
.grid{stroke:#2c2c2a}.axis{stroke:#383835}.box{stroke:#52514e}
.c{fill:#3987e5}.cs{stroke:#3987e5}.o{fill:#d95926}.os{stroke:#d95926}
.cell{fill:#383835}.ring{stroke:#1a1a19}
}
"""


def svg(width, height, title, description, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">\n'
        f'<title id="t">{escape(title)}</title>\n<desc id="d">{escape(description)}</desc>\n'
        f"<style>{STYLE}</style>\n"
        f'<rect class="surface" x=".5" y=".5" width="{width - 1}" height="{height - 1}" rx="10"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def text(x, y, content, cls="", anchor="start"):
    cls = f' class="{cls}"' if cls else ""
    anchor = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return f'<text x="{x:.1f}" y="{y:.1f}"{cls}{anchor}>{escape(str(content))}</text>'


def dollars(value):
    return f"${value:,.2f}" if value < 10 else f"${value:,.0f}"


def away(seconds):
    return f"{seconds} seconds" if seconds < 120 else f"{seconds // 60} minutes"


# -- figures drawn as plots ---------------------------------------------------

PLOT = """
text{font-family:"IBM Plex Mono",ui-monospace,"SF Mono","DejaVu Sans Mono",Menlo,monospace;font-size:11px;fill:#302f2b}
.surface{fill:#fff}.s{font-size:10.5px}.s,.t2{fill:#5f5d57}.tm{fill:#96938b}
.h,.k{font-weight:500}.b{font-weight:600}.h{font-size:11.5px}.k{font-size:12px}.cap{font-size:11.5px;fill:#5f5d57}
.u{font-size:10px;font-weight:500;letter-spacing:1.2px;fill:#5f5d57}
.grid{stroke:#e3e1db}.axis{stroke:#96938b}.box{fill:none;stroke:#96938b}
.c{fill:#2448ff}.cs{stroke:#2448ff}.n{fill:#c0beba}.ns,.gs{stroke:#96938b}.o,.ink{fill:#302f2b}.os,.inks{stroke:#302f2b}
.cell{fill:#e3e1db}.hs{stroke:#a5a49f;stroke-width:1.2}.dg{fill:#5f5d57}.ring{stroke:#fff;stroke-width:1.5}
.line,.ln{fill:none;stroke-linejoin:round;stroke-linecap:round}.line{stroke-width:1.5}
.arc{fill:none;stroke-width:1.4;stroke-linecap:round}
.halo{paint-order:stroke;stroke:#fff;stroke-width:6px;stroke-linejoin:round}
@media (prefers-color-scheme:dark){
text{fill:#ece9e2}.surface{fill:#0d1117}.s,.t2,.u,.cap{fill:#b5b2aa}.tm{fill:#8a877f}
.grid{stroke:#2b2a27}.axis,.ns,.gs,.box{stroke:#8a877f}.c{fill:#5b7bff}.cs{stroke:#5b7bff}.n{fill:#55534e}
.o,.ink{fill:#ece9e2}.os,.inks{stroke:#ece9e2}.cell{fill:#33322e}.hs{stroke:#7a7872}.dg{fill:#b5b2aa}.ring,.halo{stroke:#0d1117}
}
"""


def plot(width, height, title, description, caption, body, top=0, size=None, margin=0):
    """A figure as a plot: no card and no title inside, and its caption under it.

    The surface is the colour of GitHub's page in either theme and has no edge, so on
    GitHub it is not seen. It is still painted, so that the figure can be read where
    the page's theme and the reader's differ. `top` cuts that many pixels off the top,
    where an older figure had its title. `size` sets the type size of such a figure,
    whose layout was measured for a narrower typeface. `margin` is where its marks begin.
    """
    foot = height + 16
    lines = [text(margin, foot + 17 * i, line, "cap") for i, line in enumerate(caption)]
    tall = foot - top + 17 * len(caption) - 6
    smaller = f"text{{font-size:{size}px}}.cap{{font-size:11.5px}}" if size else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{tall}" '
        f'viewBox="0 {top} {width} {tall}" role="img" aria-labelledby="t d">\n'
        f'<title id="t">{escape(title)}</title>\n<desc id="d">{escape(description)}</desc>\n'
        f"<style>{PLOT}{smaller}</style>\n"
        '<defs><pattern id="hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        '<line class="hs" x1="0" y1="0" x2="0" y2="5"/></pattern></defs>\n'
        f'<rect class="surface" y="{top}" width="{width}" height="{tall}"/>\n'
        + "\n".join(body + lines)
        + "\n</svg>\n"
    )


def upright(x, y, content):
    """The title of a y axis: one line of text turned a quarter, read from below."""
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" transform="rotate(-90 {x:.1f} {y:.1f})">{escape(str(content))}</text>'


def square(x, y, wide, tall, kind):
    """A bar with square corners: "hatch" fills it with the hatch pattern, anything else is the class of its fill."""
    look = 'fill="url(#hatch)" class="gs"' if kind == "hatch" else f'class="{kind}"'
    return f'<rect {look} x="{x:.1f}" y="{y:.1f}" width="{max(wide, 1):.1f}" height="{tall:.1f}" rx="1"/>'


def key(entries, y=4):
    """A legend in one row: a small square and a name for each kind of bar."""
    out, x = [], 1
    for kind, label in entries:
        out += [square(x, y, 11, 11, kind), text(x + 18, y + 9.5, label)]
        x += 18 + 6.7 * len(label) + 26
    return out


def wrap(sentence):
    """A caption as lines that fit under a figure 760 wide, in the widest of the typefaces it may fall back to."""
    return textwrap.wrap(sentence, 104)


def money(value):
    return f"${value:,.3f}" if value < 0.1 else f"${value:,.2f}"


def stride(most, steps):
    """The distance between ticks: the smallest of 1, 2 or 5 times a power of ten that passes `most` in `steps` strides."""
    power = Decimal(10) ** Decimal(most / steps).adjusted()
    return float(
        next(power * m for m in (1, 2, 5, 10) if most <= steps * float(power * m))
    )


# -- the headline -----------------------------------------------------------


def headline(data):
    """Two panels, a chatbot and a coding agent: the bill without and with compache, and that the work held up."""
    answers = json.loads((DATA / "answers.json").read_text("utf-8"))
    ways = [w for w in data["ways"] if answers["model"] in w["detail"]]

    def mean(costs):
        # In decimals: a float mean lands on either side of half a cent, by Python version.
        costs = [Decimal(str(cost)) for cost in costs]
        return sum(costs) / len(costs)

    def billed(arm):
        return mean(
            a["cost"] for w in ways for a in w["arms"] if a["name"].startswith(arm)
        )

    task = json.loads((DATA / "agents-live.json").read_text("utf-8"))["panels"][0]

    def spent(arm):
        return mean(r["curve"][-1] for r in task["runs"] if r["arm"] == arm)

    def passed(arm):
        runs = [r for r in task["runs"] if r["arm"] == arm]
        return f"{min(r['right'] for r in runs)} of {runs[0]['of']}"

    right = (answers["no_policy"], answers["past_traces"])
    panels = [
        (
            "Chatbot",
            "1,000 messages to a document chat",
            billed("No policy"),
            billed("Fitted on past traces"),
            f"{right[0]} answers right without, {right[1]} with, of {answers['turns']}",
        ),
        (
            "Coding agent",
            f"a {len(task['runs'][0]['curve'])}-prompt task in Claude Code",
            spent("none"),
            spent("compache"),
            f"{passed('none')} tests passed without, {passed('compache')} with",
        ),
    ]
    units = ("$ per 1,000 messages", "$ per task")
    top, base = 46, 232
    body = key([("hatch", "Without"), ("c", "With compache")])
    said, caption = [], [f"Billed by the provider on {answers['model']}."]
    for i, (name, what, before, after, held) in enumerate(panels):
        x0, wide = 78 + i * 380, 250
        was, now = (
            f"${v.quantize(Decimal('0.01'), ROUND_HALF_UP)}" for v in (before, after)
        )
        step = stride(float(before), 4)
        places = max(0, -Decimal(str(step)).adjusted())
        ticks = [step * j for j in range(int(-(-float(before) // step)) + 1)]
        per = (base - top) / ticks[-1]
        for tick in ticks:
            at = base - tick * per
            if tick:
                body.append(
                    f'<line class="grid" x1="{x0}" x2="{x0 + wide}" y1="{at:.1f}" y2="{at:.1f}"/>'
                )
            body.append(
                text(
                    x0 - 10, at + 4, f"${tick:.{places}f}" if tick else "$0", "", "end"
                )
            )
        body += [
            upright(x0 - 52, (top + base) / 2, units[i]),
            f'<line class="inks" stroke-width="1.5" x1="{x0}" x2="{x0 + wide}" y1="{base}" y2="{base}"/>',
        ]
        for k, (kind, value, label) in enumerate(
            (("hatch", before, was), ("c", after, now))
        ):
            x, at = x0 + wide / 2 - 44 + k * 50, base - float(value) * per
            body += [
                square(x, at, 38, base - at, kind),
                text(x + 19, at - 7, label, "", "middle"),
            ]
        body += [
            text(x0 + wide / 2, base + 22, name, "k", "middle"),
            text(
                x0 + wide / 2,
                base + 39,
                f"{1 - after / before:.0%} less",
                "k c",
                "middle",
            ),
        ]
        said.append(f"{name}, {what}: {was} without, {now} with, {held}")
        caption.append(f"{name}, {what}: {held}.")
    return plot(
        760,
        base + 46,
        "The same work for a lower bill",
        f"Billed by the provider on {answers['model']}. {'. '.join(said)}.",
        caption,
        body,
    )


# -- what a growing chat costs ------------------------------------------------


def growth(data):
    """One line per side: what each turn of a growing chat costs, with the bill of the whole chat at its end."""
    sides, turns = data["sides"], data["turns"]
    width, left, right, top, base = 760, 62, 490, 14, 232
    highest = max(max(side["per_turn"]) for side in sides)
    step = stride(highest, 5.5)
    ceiling = step * -(-highest // step)
    # One dot per turn and per half tick, so that every tick of either axis lies on a dot.
    dx, dy = (right - left) / (turns - 1), (base - top) / round(ceiling / step) / 2

    def x(turn):
        return left + (turn - 1) / (turns - 1) * (right - left)

    def y(value):
        return base - value / ceiling * (base - top)

    first, last = sides[0]["per_turn"][0], sides[0]["per_turn"][-1]
    body = [
        f'<pattern id="grid" x="{left - dx / 2:.2f}" y="{top - dy / 2:.2f}" width="{dx:.2f}" height="{dy:.2f}" '
        f'patternUnits="userSpaceOnUse"><circle class="dg" cx="{dx / 2:.2f}" cy="{dy / 2:.2f}" r=".75"/></pattern>',
        f'<rect fill="url(#grid)" x="{left - 2}" y="{top - 2}" width="{right - left + 4}" height="{base - top + 4}"/>',
    ]
    places = max(2, -Decimal(str(step)).adjusted())
    for j in range(round(ceiling / step) + 1):
        body.append(
            text(left - 10, y(j * step) + 4, f"${j * step:.{places}f}", "", "end")
        )
    for turn in (1, *range(5, turns + 1, 5)):
        body.append(text(x(turn), base + 18, turn, "", "middle"))
    body += [
        f'<line class="inks" stroke-width="1.5" x1="{left}" x2="{right}" y1="{base}" y2="{base}"/>',
        upright(left - 50, (top + base) / 2, "Cost of a turn"),
        text(right, base + 36, "Turn", "", "end"),
    ]
    tones = {
        "everything": ("inks", 1.4),
        "openclaw": ("gs", 1.4),
        "compache": ("cs", 2),
    }
    said, free = [], float("-inf")
    for side in sides:
        cls, thick = tones[side["id"]]
        path = " ".join(
            f"{x(k):.1f},{y(v):.1f}" for k, v in enumerate(side["per_turn"], 1)
        )
        body.append(
            f'<polyline class="ln {cls}" stroke-width="{thick}" points="{path}"/>'
        )
    # A label at the end of each line, highest first, moved apart where two would touch.
    for side in sorted(sides, key=lambda s: -s["per_turn"][-1]):
        end, ours = y(side["per_turn"][-1]), side["id"] == "compache"
        body.append(
            f'<rect class="c" x="{right - 5}" y="{end - 5:.1f}" width="10" height="10" rx="1.5"/>'
            if ours
            else f'<circle class="{"ink" if side["id"] == "everything" else "tm"} ring" cx="{right}" cy="{end:.1f}" r="4"/>'
        )
        place = max(end + 1, free + 34)
        free = place
        body += [
            text(right + 16, place, side["name"], "k"),
            text(right + 16, place + 15, f"${side['total']:.2f} for the chat", "s"),
        ]
        said.append(f"{side['name']} ${side['total']:.2f} for the chat")
    return plot(
        width,
        base + 44,
        "What each turn costs as a chat grows",
        f"Modeled cost of each turn of a {turns}-turn chat on {data['model']}. With the whole history and prompt caching "
        f"a turn goes from ${first:.2f} to ${last:.2f}. " + ". ".join(said) + ".",
        wrap(
            f"A {turns}-turn chat on {data['model']} with {data['retrieved_tokens'] / 1000:.0f}k tokens of retrieved text per turn, "
            f"users back after {data['away_minutes']:g} minutes at the median. Mean of {data['chats']} modeled chats at list prices. "
            "No product or provider is run."
        ),
        body,
    )


# -- the first fit: what to keep -----------------------------------------------


def keep(data):
    """A lane per kind of part: what a turn adds of it, how far back later turns reached for it, and its window."""
    names = {"input": "Questions", "retrieval": "Retrieved text", "output": "Answers"}
    kinds = data["kinds"]
    width, height = 880, 398
    top, lane = 114, 62
    bars, strip, labels = 138, 398, 734
    base = top + lane * len(kinds) - 8
    most = max(kind["tokens"] for kind in kinds)
    furthest = max(int(n) for kind in kinds for n in kind["turns_back"])
    unit = (labels - 24 - strip) / furthest

    def x(turns_back):
        return strip + (turns_back - 0.5) * unit

    body = [
        "<style>.win{fill:#2448ff;opacity:.13}"
        "@media (prefers-color-scheme:dark){.win{fill:#5b7bff;opacity:.24}}</style>",
        text(bars, top - 30, "What a turn adds", "h"),
        text(strip, top - 30, "How far back later turns reached for it", "h"),
        f'<line class="axis" x1="{bars}" x2="{bars}" y1="{top - 14}" y2="{base}"/>',
        f'<line class="axis" x1="{strip}" x2="{labels - 24}" y1="{base}" y2="{base}"/>',
    ]
    for n in range(1, furthest + 1, 2):
        body.append(text(x(n), base + 18, n, "tm", "middle"))
    body.append(
        text((strip + labels - 24) / 2, base + 38, "Turns back", "t2", "middle")
    )
    said = []
    for i, kind in enumerate(kinds):
        middle, kept = top + i * lane + 16, kind["keep_turns"]
        length = max(2.0, kind["tokens"] / most * 96)
        body += [
            text(bars - 12, middle + 4, names[kind["kind"]], "b", "end"),
            f'<rect class="n" x="{bars}" y="{middle - 11}" width="{length:.1f}" height="22" '
            f'rx="1"/>',
            text(bars + length + 9, middle - 3, f"{kind['tokens']:,} tokens", "t2"),
            text(
                bars + length + 9,
                middle + 12,
                f"{kind['share']:.0%} of the history",
                "tm",
            ),
            f'<rect class="win" x="{strip}" y="{middle - 19}" width="{kept * unit:.1f}" height="38" rx="1"/>',
            text(
                labels,
                middle + 4,
                f"keep {kept} turn{'' if kept == 1 else 's'}",
                "h",
            ),
        ]
        for turns_back, count in kind["turns_back"].items():
            inside = int(turns_back) <= kept
            radius = 3.2 + 2.6 * count**0.5
            body.append(
                f'<circle class="{"c" if inside else "o"} ring" cx="{x(int(turns_back)):.1f}" cy="{middle}" '
                f'r="{radius:.1f}"/>'
            )
            body.append(
                text(x(int(turns_back)), middle - radius - 5, count, "tm", "middle")
            )
        reach = ", ".join(f"{c} at {n}" for n, c in kind["turns_back"].items())
        said.append(
            f"{names[kind['kind']]}: {kind['tokens']:,} tokens a turn, {kind['share']:.0%} of the history, "
            f"kept for {kept} turn{'' if kept == 1 else 's'}, needed from turns back: {reach}"
        )
    foot = base + 64
    body += [
        f'<rect class="win" x="24" y="{foot - 10}" width="22" height="12" rx="1"/>',
        text(52, foot, "kept window", "t2"),
        f'<circle class="c" cx="150" cy="{foot - 4}" r="5"/>',
        text(161, foot, "inside: still in the request", "t2"),
        f'<circle class="o" cx="346" cy="{foot - 4}" r="5"/>',
        text(357, foot, "outside: trimmed, fetched back when needed", "t2"),
    ]
    return plot(
        width,
        height - 28,
        "Fit 1: what to keep when compacting",
        f"On the {data['threads']} sample chats. " + ". ".join(said) + ".",
        wrap(
            f"Fit 1, what to keep when compacting. The {data['threads']} sample chats that ship with compache: "
            f"{data['turns']} labelled turns, {data['turns_needing_history']} of them needed something from an earlier turn. "
            f"With these windows {data['in_view']:.0%} of those {data['turns_needing_history']} turns still have it in the request. "
            "The rest fetch it back, and that call is in the cost."
        ),
        body,
        top=56,
        size=10,
        margin=24,
    )


# -- the second fit: when to cut, when to keep the cache warm --------------------


def requests(data):
    """Two panels over one chat: how long each return took and what it found, and what the request then held."""
    turns = data["turns"]
    count, minutes = len(turns), data["cache_seconds"] / 60
    width, height = 880, 530
    left, right = 62, 104
    span = (width - left - right) / count
    upper, pause = 230, 96
    lower, tokens = 452, 150
    waits = [t["minutes_since"] or 0 for t in turns]
    wait_step = stride(max(waits), 3.5)
    wait_top = wait_step * -(-max(waits) // wait_step)
    full_top = 20_000 * -(-max(t["full"] for t in turns) // 20_000)

    def x(i):
        return left + (i + 0.5) * span

    def state(i):
        # A return that found the cache expired, one a ping had kept it warm for, or one inside its lifetime.
        t = turns[i]
        return "o" if t["cache"] == "cold" else "c" if t["pings_before"] else "n"

    counted = {s: sum(state(i) == s for i in range(1, count)) for s in "nco"}
    body = [
        "<style>.cut{fill:#302f2b;opacity:.06}@media (prefers-color-scheme:dark){.cut{fill:#ece9e2;opacity:.1}}</style>",
    ]
    at = 24
    for cls, label in (
        ("n", f"back in time: cache still warm ({counted['n']} turns)"),
        ("c", f"longer pause: a ping kept it warm ({counted['c']})"),
        ("o", f"cache expired: the history is cut ({counted['o']})"),
    ):
        body.append(
            f'<rect class="{cls}" x="{at}" y="66" width="10" height="10" rx="1"/>'
        )
        body.append(text(at + 16, 75.5, label, "t2"))
        at += 6.1 * len(label) + 40
    for i in range(count):
        if state(i) == "o":
            body.append(
                f'<rect class="cut" x="{left + i * span:.1f}" y="{upper - pause - 8}" width="{span:.1f}" '
                f'height="{lower - upper + pause + 8}"/>'
            )
    # How long the user was away, against the cache lifetime.
    body.append(
        text(left - 38, upper - pause - 16, "Minutes since the previous request", "h")
    )
    for j in range(round(wait_top / wait_step) + 1):
        level = upper - j * wait_step / wait_top * pause
        body.append(
            f'<line class="{"grid" if j else "axis"}" x1="{left}" x2="{width - right}" y1="{level:.1f}" y2="{level:.1f}"/>'
        )
        body.append(text(left - 9, level + 4, f"{j * wait_step:g}", "tm", "end"))
    thick = min(20, span * 0.62)
    for i, wait in enumerate(waits):
        if i == 0:
            continue
        tall = max(1.5, min(wait, wait_top) / wait_top * pause)
        r = min(1.0, tall / 2)
        body.append(
            f'<path class="{state(i)}" d="M{x(i) - thick / 2:.1f},{upper} v-{tall - r:.1f} a{r:.1f},{r:.1f} 0 0 1 '
            f'{r:.1f},-{r:.1f} h{thick - 2 * r:.1f} a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f} v{tall - r:.1f} z"/>'
        )
    limit = upper - minutes / wait_top * pause
    body += [
        f'<line class="axis" style="stroke-dasharray:4 3" x1="{left}" x2="{width - right + 6}" y1="{limit:.1f}" '
        f'y2="{limit:.1f}"/>',
        text(width - right + 10, limit - 2, "cache lifetime", "t2"),
        text(width - right + 10, limit + 13, f"{minutes:g} minutes", "t2"),
    ]
    # What the request held.
    body.append(text(left - 38, lower - tokens - 16, "Tokens in the request", "h"))
    for j in range(full_top // 20_000 + 1):
        level = lower - j * 20_000 / full_top * tokens
        body.append(
            f'<line class="{"grid" if j else "axis"}" x1="{left}" x2="{width - right}" y1="{level:.1f}" y2="{level:.1f}"/>'
        )
        body.append(text(left - 9, level + 4, f"{j * 20}k" if j else "0", "tm", "end"))

    def level(value):
        return lower - value / full_top * tokens

    for key, cls in (("full", "ns"), ("sent", "cs")):
        path = " ".join(
            f"{x(i):.1f},{level(min(t[key], t['full'])):.1f}"
            for i, t in enumerate(turns)
        )
        body.append(f'<polyline class="line {cls}" points="{path}"/>')
    for i, t in enumerate(turns):
        if state(i) == "o":
            body.append(
                f'<circle class="o ring" cx="{x(i):.1f}" cy="{level(t["sent"]):.1f}" r="5"/>'
            )
        body.append(text(x(i), lower + 20, t["turn"], "tm", "middle"))
    last = turns[-1]
    body += [
        text(
            x(count - 1) + 12,
            level(last["full"]) + 4,
            f"{last['full'] / 1000:.0f}k",
            "t2",
        ),
        text(x(count - 1) + 12, level(last["full"]) + 19, "whole history", "tm"),
        text(
            x(count - 1) + 12,
            level(last["sent"]) + 4,
            f"{last['sent'] / 1000:.0f}k",
            "h",
        ),
        text(x(count - 1) + 12, level(last["sent"]) + 19, "compache sends", "tm"),
        text(left + (width - left - right) / 2, lower + 40, "Turn", "t2", "middle"),
    ]
    return plot(
        width,
        height - 30,
        "Fit 2: when to keep the cache warm, when to compact",
        f"A {count}-turn chat. {counted['n']} returns came inside the cache lifetime of {minutes:g} minutes, before "
        f"{counted['c']} a ping kept the cache warm, and {counted['o']} found it expired: the history was cut on those "
        f"turns and on no other. The last request holds {last['sent']:,} tokens instead of {last['full']:,}.",
        wrap(
            f"Fit 2, when to keep the cache warm, when to compact. One {count}-turn sample chat that ships with compache, "
            f"replayed with the policy fitted on the sample chats ({data['model']}). It never cuts while the cache is warm: "
            "a cut rewrites the prefix, and on an expired cache that prefix has to be written again anyway."
        ),
        body,
        top=56,
        size=10,
        margin=24,
    )


# -- how long users are away ---------------------------------------------------


def grouped(title, subtitle, legend, groups, description, size):
    """A panel of columns per group, the saving beside them and what was picked under them."""
    width, height = 880, 400
    left, right, top, bottom, gap = 24, 24, 112, 52, 20
    panel = (width - left - right - gap * (len(groups) - 1)) / len(groups)
    plot, thick, space = height - top - bottom, 46, 14
    base = top + plot
    highest = max(value for group in groups for _, value in group["columns"])
    body = [
        "<style>.n2{fill:#c3c2b7}@media (prefers-color-scheme:dark){.n2{fill:#5a5954}}</style>",
        text(24, 32, title, "big"),
        text(24, 51, subtitle, "t2"),
    ]
    at = 24
    for cls, label in legend:
        body.append(
            f'<rect class="{cls}" x="{at}" y="66" width="10" height="10" rx="2"/>'
        )
        body.append(text(at + 16, 75.5, label, "t2"))
        at += 6.2 * len(label) + 44
    for i, group in enumerate(groups):
        x0, columns = left + i * (panel + gap), group["columns"]
        wide = len(columns) * thick + (len(columns) - 1) * space
        body += [
            text(x0, top - 4, group["heading"], "h"),
            f'<line class="axis" x1="{x0:.1f}" x2="{x0 + wide:.1f}" y1="{base}" y2="{base}"/>',
        ]
        # The tallest column leaves room for its own number under the heading.
        scale = (plot - 40) / highest
        for k, (cls, value) in enumerate(columns):
            x, tall = x0 + k * (thick + space), value * scale
            body.append(
                f'<path class="{cls}" d="M{x:.1f},{base} v-{tall - 4:.1f} a4,4 0 0 1 4,-4 h{thick - 8} '
                f'a4,4 0 0 1 4,4 v{tall - 4:.1f} z"/>'
            )
            body.append(
                text(
                    x + thick / 2,
                    base - tall - 8,
                    size(value),
                    "h" if cls == "c" else "t2",
                    "middle",
                )
            )
        # The saving stands beside the column it belongs to.
        beside = x0 + wide + space
        for row, (saved, against) in enumerate(group["beside"]):
            body += [
                text(beside, base - 56 + 36 * row, saved, "h"),
                text(beside, base - 41 + 36 * row, against, "tm"),
            ]
        body += [
            text(x0, base + 20, "compache picked", "tm"),
            text(x0, base + 36, group["picked"], "t2"),
        ]
    return svg(width, height, title, description, body)


def breaks(data):
    """Three groups of columns, one per return pattern: sending everything on each cache, and compache."""
    clocks = list(data["clocks"].values())

    def everything(clock, seconds):
        return next(
            r["dollars_per_1000_turns"]
            for r in clock["candidates"]
            if r["recipe"] is None
            and r["max_pings"] == 0
            and r["cache_ttl_seconds"] == seconds
        )

    groups, summary = [], []
    for clock in clocks:
        fitted = next(r for r in clock["candidates"] if r["fitted"])
        ours = fitted["dollars_per_1000_turns"]
        short, long = everything(clock, 300), everything(clock, 3600)
        pings = fitted["max_pings"]
        cache = "1-hour" if fitted["cache_ttl_seconds"] == 3600 else "5-minute"
        chose = f"{cache} cache, " + (f"up to {pings} pings" if pings else "no pings")
        groups.append(
            {
                "heading": f"Users back after {away(clock['median_idle_seconds'])}",
                "columns": [("n", short), ("n2", long), ("c", ours)],
                "beside": [
                    (f"{1 - ours / short:.0%} less", "than 5-minute"),
                    (f"{1 - ours / long:.0%} less", "than 1-hour"),
                ],
                "picked": chose,
            }
        )
        summary.append(
            f"Users back after {away(clock['median_idle_seconds'])}: everything {dollars(short)} on the 5-minute cache, "
            f"{dollars(long)} on the 1-hour cache, compache {dollars(ours)} with {chose}."
        )
    return grouped(
        "The longer users are away, the more compache saves",
        f"Cost per 1,000 messages. Same document chats, {data['model_name']}, "
        f"{clocks[0]['test_turns']:,} messages compache had not seen.",
        (
            ("n", "Send everything, 5-minute cache"),
            ("n2", "Send everything, 1-hour cache"),
            ("c", "compache"),
        ),
        groups,
        "Cost per 1,000 messages of sending everything and of compache, for three return patterns. "
        + " ".join(summary),
        dollars,
    )


def agents(data):
    """Three groups of columns, one per way of working: an agent's calls as they are, and with compache."""
    groups, summary = [], []
    for row in data["figure"]:
        ours, whole, best = row["policy"], row["whole"], row["cached"]
        picked = f"{row['rounds']} rounds in full, "
        pings = row["user_pings"]
        if row["header_ttl"] > row["ttl"]:
            picked += "1-hour instructions"
        elif pings:
            picked += f"{pings} ping{'' if pings == 1 else 's'}"
        else:
            picked += f"{'1-hour' if row['ttl'] == 3600 else '5-minute'} cache"
        groups.append(
            {
                "heading": row["heading"],
                "columns": [("n", whole), ("n2", best), ("c", ours)],
                "beside": [
                    (f"{1 - ours / whole:.0%} less", "than everything"),
                    (f"{1 - ours / best:.0%} less", "than cached"),
                ],
                "picked": picked,
            }
        )
        summary.append(
            f"{row['heading']}: everything {dollars(whole)}, cached at its best {dollars(best)}, "
            f"compache {dollars(ours)} with {picked}."
        )
    return grouped(
        "What an agent saves follows from how it is worked with",
        f"Cost per 1,000 model calls on {data['model_name']}. {data['runs']} public coding-agent runs, "
        "the half compache had not seen.",
        (
            ("n", "Send everything"),
            ("n2", "Send everything, cached at its best"),
            ("c", "compache"),
        ),
        groups,
        "Cost per 1,000 model calls of sending everything and of compache, for three ways of working. "
        + " ".join(summary),
        dollars,
    )


def sessions(data):
    """A panel per long session, one line per tool: the bill so far after each prompt, averaged over its runs."""
    called = {
        "none": "alone",
        "headroom": "Headroom",
        "kompressor": "Kompressor",
        "compache": "compache",
    }
    tone = {"compache": "c", "none": "n"}
    width, height = 880, 400
    left, right, top, bottom, gap = 62, 134, 118, 82, 186
    panel = (width - left - right - gap) / 2
    plot, base = height - top - bottom, height - bottom
    body = [
        "<style>.n2s{stroke:#b5b3a9}.n2{fill:#b5b3a9}.band{opacity:.16}"
        "@media (prefers-color-scheme:dark){.n2s{stroke:#66655f}.n2{fill:#66655f}.band{opacity:.26}}</style>",
        text(24, 32, data["title"], "big"),
        text(24, 51, data["subtitle"], "t2"),
    ]

    def reach(arm):
        """The largest request of each run of one arm, from the smallest of them to the largest."""
        sizes = [
            r["largest"] for p in data["panels"] for r in p["runs"] if r["arm"] == arm
        ]
        return f"{min(sizes) / 1000:.0f}k to {max(sizes) / 1000:.0f}k"

    said = []
    for i, part in enumerate(data["panels"]):
        x0 = left + i * (panel + gap)
        runs = {
            arm: [r["curve"] for r in part["runs"] if r["arm"] == arm] for arm in called
        }
        # As far as both compache and the agent alone got in every run. A tool that stopped before that is left out.
        count = min(len(c) for arm in ("none", "compache") for c in runs[arm])
        early = [a for a, cs in runs.items() if cs and min(map(len, cs)) < count]
        lines = {}
        for arm, curves in runs.items():
            if curves and arm not in early:
                at = list(zip(*(c[:count] for c in curves), strict=True))
                lines[arm] = [(sum(v) / len(v), min(v), max(v)) for v in at]
        highest = max(v[-1][2] for v in lines.values())
        step = stride(highest, 4.5)
        ceiling = step * -(-highest // step)

        def x(k, x0=x0, count=count):
            return x0 + (k - 1) / (count - 1) * panel

        def y(value, ceiling=ceiling):
            return base - value / ceiling * plot

        body.append(text(x0 - 38, top - 34, part["heading"], "h"))
        for j in range(round(ceiling / step) + 1):
            at = y(j * step)
            body.append(
                f'<line class="{"grid" if j else "axis"}" x1="{x0:.1f}" x2="{x0 + panel:.1f}" '
                f'y1="{at:.1f}" y2="{at:.1f}"/>'
            )
            label = f"${j * step:.2f}" if j else "0"
            body.append(text(x0 - 9, at + 4, label, "tm", "end"))
        for k in (1, 5, 10, count):
            body.append(text(x(k), base + 20, k, "tm", "middle"))
        body.append(text(x0 + panel / 2, base + 38, "Prompt", "t2", "middle"))
        order = [
            a for a in ("none", "headroom", "kompressor", "compache") if a in lines
        ]
        for arm in order:
            values, cls = lines[arm], tone.get(arm, "n2")
            if len(runs[arm]) > 1:
                upper = [f"{x(k):.1f},{y(v[2]):.1f}" for k, v in enumerate(values, 1)]
                lower = [f"{x(k):.1f},{y(v[1]):.1f}" for k, v in enumerate(values, 1)]
                body.append(
                    f'<polygon class="band {cls}" points="{" ".join(upper + lower[::-1])}"/>'
                )
        for arm in order:
            values, cls = lines[arm], tone.get(arm, "n2")
            path = " ".join(
                f"{x(k):.1f},{y(v[0]):.1f}" for k, v in enumerate(values, 1)
            )
            body.append(f'<polyline class="line {cls}s" points="{path}"/>')
        alone, ours = lines["none"][-1][0], lines["compache"][-1][0]
        # A label at the end of each line, moved apart where two would touch.
        free = float("-inf")
        for arm in sorted(order, key=lambda a: -lines[a][-1][0]):
            cost, cls = lines[arm][-1][0], tone.get(arm, "n2")
            end = y(cost)
            body.append(
                f'<circle class="{cls} ring" cx="{x(count):.1f}" cy="{end:.1f}" r="5"/>'
            )
            place = max(end + 4, free + 17)
            free = place
            if place - end - 4 > 2:
                body.append(
                    f'<line class="axis" x1="{x(count) + 7:.1f}" y1="{end + 1:.1f}" '
                    f'x2="{x(count) + 12:.1f}" y2="{place - 4:.1f}"/>'
                )
            style = "h" if arm == "compache" else "t2"
            body.append(text(x(count) + 15, place, f"{called[arm]} ${cost:.2f}", style))
        body.append(text(x(count) + 15, free + 17, f"{1 - ours / alone:.0%} less", "h"))
        if early:
            names = " and ".join(called[a] for a in early)
            body.append(
                text(
                    x0 - 38,
                    top - 17,
                    f"{names} ran out of budget and are left out.",
                    "tm",
                )
            )
        said.append(
            f"{part['heading']}, after prompt {count}: "
            + ", ".join(f"{called[a]} ${lines[a][-1][0]:.2f}" for a in order)
        )
    body.append(
        text(
            24,
            height - 16,
            "Above 100k tokens a request costs five times as much on this model. "
            f"Largest requests: alone {reach('none')}, with compache {reach('compache')}.",
            "t2",
        )
    )
    return svg(
        width,
        height,
        data["title"],
        f"{data['subtitle']} {'. '.join(said)}.",
        body,
    )


# -- one thread -------------------------------------------------------------


def thread(data):
    """One conversation as three lanes, with a curve from each turn to the earlier parts it needed."""
    turns = data["turns"]
    count = len(turns)
    width = 880
    left, right, top = 178, 150, 104
    span = (width - left - right) / count
    lanes = {
        "input": (top + 44, 8),
        "retrieval": (top + 76, 30),
        "output": (top + 130, 10),
    }
    height = top + 168
    marker = top + 14
    names = {"input": "Questions", "retrieval": "Retrieved text", "output": "Answers"}
    recipe = data["recipe"]
    kept = {
        "input": recipe["input_runs"],
        "retrieval": recipe["retrieval_runs"],
        "output": recipe["output_runs"],
    }

    def x(turn):
        return left + (turn - 0.5) * span

    def median(kind):
        values = sorted(t["tokens"][kind] for t in turns)
        return values[len(values) // 2]

    needing = [t for t in turns if isinstance(t["needs"], dict)]
    in_view = sum(t["needs"]["in_view"] for t in needing)
    unknown = sum(t["needs"] == "unknown" for t in turns)
    body = [
        '<path class="arc cs" d="M24,72 q9,-10 18,0"/>',
        text(48, 74, "needed part still in view", "t2"),
        '<path class="arc os" d="M222,72 q9,-10 18,0"/>',
        text(246, 74, "needed part archived, fetched back", "t2"),
        '<circle class="box" cx="478" cy="70" r="3.5"/>',
        text(488, 74, "needs nothing earlier", "t2"),
        text(634, 74, "?", "tm"),
        text(646, 74, "not assessed", "t2"),
        text(left - 14, marker + 4, "Turn", "t2", "end"),
        text(width - right + 14, marker + 4, "Kept in view for", "t2"),
    ]
    for kind, (y0, tall) in lanes.items():
        body.append(text(left - 14, y0 + tall / 2 + 1, names[kind], "b", "end"))
        body.append(
            text(
                left - 14,
                y0 + tall / 2 + 16,
                f"about {median(kind):,} tokens a turn",
                "tm",
                "end",
            )
        )
        window = kept[kind]
        note = (
            "the whole thread"
            if window is None
            else "1 turn"
            if window == 1
            else f"{window} turns"
        )
        body.append(
            text(
                width - right + 14,
                y0 + tall / 2 + 4,
                note,
                "b" if kind == "retrieval" else "",
            )
        )
        for t in turns:
            body.append(
                f'<rect class="cell" x="{x(t["turn"]) - span * 0.36:.1f}" y="{y0}" width="{span * 0.72:.1f}" height="{tall}" rx="1"/>'
            )
    for t in turns:
        number = t["turn"]
        if number == 1 or number % 5 == 0:
            body.append(text(x(number), marker - 14, number, "tm", "middle"))
        if t["needs"] == "unknown":
            body.append(text(x(number), marker + 4, "?", "tm", "middle"))
        elif isinstance(t["needs"], dict):
            body.append(
                f'<circle class="{"c" if t["needs"]["in_view"] else "o"}" cx="{x(number):.1f}" cy="{marker}" r="4.5"/>'
            )
        else:
            body.append(
                f'<circle class="box" cx="{x(number):.1f}" cy="{marker}" r="3.5"/>'
            )
    # Curves last, so they sit above the cells they point at.
    for t in needing:
        cls = "c" if t["needs"]["in_view"] else "o"
        for kind, source in t["needs"]["parts"]:
            y0, tall = lanes[kind]
            x1, x2, y2 = x(t["turn"]), x(source), y0 + tall / 2
            bend = min(60, 18 + 5 * (t["turn"] - source))
            body.append(
                f'<rect class="{cls}" x="{x2 - span * 0.36:.1f}" y="{y0}" width="{span * 0.72:.1f}" height="{tall}" rx="1"/>'
            )
            body.append(
                f'<path class="arc {cls}s" d="M{x1:.1f},{marker + 5} C{x1:.1f},{marker + 5 + bend} {x2 + span * 0.9:.1f},{y2:.1f} {x2 + span * 0.36:.1f},{y2:.1f}"/>'
            )
    return plot(
        width,
        height,
        "What each turn of one conversation needed from earlier turns",
        f"A {count}-turn conversation drawn as three lanes: questions, retrieved text and answers. "
        f"{len(needing)} turns need an earlier part. For {in_view} of them that part is still in view under the fitted "
        f"policy, which keeps questions and answers for a long time and retrieved text for one turn. "
        f"The other {len(needing) - in_view} fetch it back.",
        wrap(
            f"What each turn of one conversation needed from earlier turns. A {count}-turn DocChat thread about a medicine "
            f"label. {len(needing)} turns need something earlier, {count - len(needing) - unknown} need nothing, "
            f"{unknown} could not be assessed."
        ),
        body,
        top=52,
        size=10,
        margin=24,
    )


# -- against OpenClaw -------------------------------------------------------


def openclaw(data):
    """Two bars per thread length: OpenClaw's defaults in grey, compache in blue."""
    rows = data["rows"]
    width, height = 880, 96 + 62 * len(rows) + 30
    x0, full, bar, top, step = 190, 520, 18, 100, 62
    longest = max(r["openclaw"] for r in rows)
    body = [
        text(24, 30, f"Cost per 1,000 turns · {data['model']}", "big"),
        text(
            24,
            49,
            "The calculator's default workload at three thread lengths, against OpenClaw's defaults.",
            "t2",
        ),
        '<rect class="n" x="24" y="64" width="10" height="10" rx="2"/>',
        text(40, 73.5, "OpenClaw", "t2"),
        '<rect class="c" x="116" y="64" width="10" height="10" rx="2"/>',
        text(132, 73.5, "compache", "t2"),
        f'<line class="axis" x1="{x0}" x2="{x0}" y1="{top - 10}" y2="{top + step * len(rows) - 14}"/>',
    ]
    described = []
    for i, row in enumerate(rows):
        y0 = top + i * step
        body.append(
            text(x0 - 14, y0 + bar + 5, f"{row['turns']}-turn threads", "b", "end")
        )
        for j, (key, cls) in enumerate((("openclaw", "n"), ("compache", "c"))):
            length = max(2, row[key] / longest * full)
            yy = y0 + j * (bar + 2)
            body.append(
                f'<path class="{cls}" d="M{x0},{yy} h{length - 4:.1f} a4,4 0 0 1 4,4 v{bar - 8} a4,4 0 0 1 -4,4 h-{length - 4:.1f} z"/>'
            )
            body.append(
                text(
                    x0 + length + 8,
                    yy + bar - 4.5,
                    dollars(row[key]),
                    "b" if key == "compache" else "t2",
                )
            )
        saving = 1 - row["compache"] / row["openclaw"]
        body.append(text(width - 24, y0 + bar + 5, f"{saving:.0%} less", "h", "end"))
        described.append(
            f"{row['turns']}-turn threads: OpenClaw {dollars(row['openclaw'])}, compache {dollars(row['compache'])}"
        )
    return svg(
        width,
        height,
        f"Cost per 1,000 turns on {data['model']}: OpenClaw against compache",
        "Modeled cost per 1,000 turns at three thread lengths. "
        + "; ".join(described)
        + ".",
        body,
    )


# -- the calculator's link preview ------------------------------------------------


def preview(data):
    """What a shared calculator link shows: the calculator's default workload, priced both ways.

    Link previews need a bitmap. `site/preview.png` is this figure, taken with a browser:

        chrome --headless --window-size=1200,630 --screenshot=site/preview.png docs/assets/preview.svg
    """
    row = data["rows"][0]
    drawn = (ROOT / "site" / "mark.svg").read_text("utf-8")
    mark = re.search(r' d="([^"]+)"', drawn)[1]
    width, height, x0, full, bar = 1200, 630, 80, 820, 74
    longest = max(row["openclaw"], row["compache"])
    style = (
        'text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;fill:#0b0b0b}'
        ".two{fill:#52514e}.c{fill:#2a78d6}.n{fill:#898781}"
    )

    def line(x, y, size, content, cls="", weight=400):
        return (
            f'<text x="{x:.0f}" y="{y}" font-size="{size}" font-weight="{weight}"'
            f"{f' class={chr(34)}{cls}{chr(34)}' if cls else ''}>{escape(content)}</text>"
        )

    body = [
        f'<path class="c" transform="translate({x0 - 2.5} 59) scale(.65)" d="{mark}"/>',
        line(x0 + 50, 94, 36, "compache", weight=650),
        line(x0, 186, 58, "What would your long chats cost?", weight=650),
        line(
            x0,
            238,
            28,
            f"{data['model']} · {row['turns']}-turn threads · 25k retrieved tokens per turn",
            "two",
        ),
    ]
    for i, (key, name, cls) in enumerate(
        (("openclaw", "OpenClaw’s defaults", "n"), ("compache", "compache", "c"))
    ):
        top = 306 + i * 118
        length = row[key] / longest * full
        body += [
            line(x0, top - 10, 24, name, "two"),
            f'<rect class="{cls}" x="{x0}" y="{top}" width="{length:.1f}" height="{bar}" rx="8"/>',
            line(x0 + length + 22, top + 52, 44, dollars(row[key]), weight=650),
        ]
    saving = 1 - row["compache"] / row["openclaw"]
    body += [
        line(x0, 568, 32, f"{saving:.0%} less per 1,000 turns, modeled.", weight=650),
        line(x0 + 562, 568, 32, "Put in your own numbers.", "two"),
    ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t">\n'
        f'<title id="t">compache cost calculator: {escape(data["model"])}, {row["turns"]}-turn threads, '
        f"OpenClaw {dollars(row['openclaw'])}, compache {dollars(row['compache'])} per 1,000 turns</title>\n"
        f"<style>{style}</style>\n"
        f'<rect width="{width}" height="{height}" fill="#f9f9f7"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


# -- live model calls ---------------------------------------------------------


def live(data):
    """One group of bars per way in: what the provider billed under no policy and under each policy."""
    ways = data["ways"]
    rows = sum(len(way["arms"]) for way in ways)
    bar, pitch, gap, top = 14, 21, 26, 104
    width, height = 880, top + rows * pitch + len(ways) * gap + 10
    x0, full = 392, 356
    longest = max(arm["cost"] for way in ways for arm in way["arms"])
    body = [
        text(
            24,
            30,
            "What the provider billed per 1,000 turns, through every way in",
            "big",
        ),
        text(24, 49, data["subtitle"], "t2"),
        '<rect class="n" x="24" y="64" width="10" height="10" rx="2"/>',
        text(
            40, 73.5, "No policy: the application as it is, with its own caching", "t2"
        ),
        '<rect class="c" x="396" y="64" width="10" height="10" rx="2"/>',
        text(412, 73.5, "With a compache policy", "t2"),
    ]
    described, y0 = [], top
    for way in ways:
        arms, base = way["arms"], way["arms"][0]["cost"]
        body.append(text(24, y0 + bar - 2.5, way["name"], "b"))
        body += [
            text(24, y0 + bar + 15.5 + 16 * k, line, "tm")
            for k, line in enumerate(way["detail"])
        ]
        body.append(
            f'<line class="axis" x1="{x0}" x2="{x0}" y1="{y0 - 5}" y2="{y0 + len(arms) * pitch - 2}"/>'
        )
        said = []
        for j, arm in enumerate(arms):
            yy, length = y0 + j * pitch, max(6, arm["cost"] / longest * full)
            body.append(text(x0 - 12, yy + bar - 2.5, arm["name"], "t2", "end"))
            body.append(
                f'<path class="{"c" if j else "n"}" d="M{x0},{yy} h{length - 4:.1f} a4,4 0 0 1 4,4 '
                f'v{bar - 8} a4,4 0 0 1 -4,4 h-{length - 4:.1f} z"/>'
            )
            body.append(
                text(
                    x0 + length + 8,
                    yy + bar - 2.5,
                    dollars(arm["cost"]),
                    "b" if j else "t2",
                )
            )
            if j:
                change = f"{arm['cost'] / base - 1:+.0%}".replace("-", "\u2212")
                body.append(text(x0 + length + 54, yy + bar - 2.5, change, "t2"))
            said.append(f"{arm['name'].lower()} {dollars(arm['cost'])}")
        described.append(
            f"{way['name']}, {', '.join(way['detail'])}: " + ", ".join(said)
        )
        y0 += len(arms) * pitch + gap
    return svg(
        width,
        height,
        "What the provider billed per 1,000 turns through every way in, with and without a compache policy",
        f"{data['subtitle']} {'. '.join(described)}.",
        body,
    )


# -- other tools ----------------------------------------------------------------


def compare(data):
    """One group of bars per return pattern: what each tool's requests cost, and compache's."""
    clocks = data["clocks"]
    rows = sum(len(clock["arms"]) for clock in clocks)
    bar, pitch, gap, top = 14, 21, 26, 92
    width, height = 880, top + rows * pitch + len(clocks) * gap + 4
    x0, full = 388, 372
    longest = max(arm["cost"] for clock in clocks for arm in clock["arms"])
    body = [
        text(24, 30, "Cost per 1,000 turns of document chats, by tool", "big"),
        text(
            24,
            49,
            f"DocChat's held-out chats on {data['model']}, priced by the provider's cache rules. Headroom and Kompressor were",
            "t2",
        ),
        text(
            24,
            65,
            "run on the retrieved text. Cache kept warm is the cheapest of ten settings. compache's price includes fetching back.",
            "t2",
        ),
    ]
    described, y0 = [], top
    for clock in clocks:
        arms, base = clock["arms"], clock["arms"][0]["cost"]
        body.append(
            text(
                24,
                y0 + bar - 2.5,
                f"Users back after {away(clock['away_seconds'])}",
                "b",
            )
        )
        body.append(text(24, y0 + bar + 13.5, "at the median", "tm"))
        body.append(
            f'<line class="axis" x1="{x0}" x2="{x0}" y1="{y0 - 5}" y2="{y0 + len(arms) * pitch - 2}"/>'
        )
        said = []
        for j, arm in enumerate(arms):
            ours = arm["name"] == "compache"
            yy, length = y0 + j * pitch, max(6, arm["cost"] / longest * full)
            body.append(
                text(x0 - 12, yy + bar - 2.5, arm["name"], "b" if ours else "t2", "end")
            )
            body.append(
                f'<path class="{"c" if ours else "n"}" d="M{x0},{yy} h{length - 4:.1f} a4,4 0 0 1 4,4 '
                f'v{bar - 8} a4,4 0 0 1 -4,4 h-{length - 4:.1f} z"/>'
            )
            body.append(
                text(
                    x0 + length + 8,
                    yy + bar - 2.5,
                    dollars(arm["cost"]),
                    "b" if ours else "t2",
                )
            )
            if j:
                change = f"{arm['cost'] / base - 1:+.0%}".replace("-", "\u2212")
                body.append(text(x0 + length + 54, yy + bar - 2.5, change, "t2"))
            said.append(f"{arm['name']} {dollars(arm['cost'])}")
        described.append(
            f"Users back after {away(clock['away_seconds'])}: " + ", ".join(said)
        )
        y0 += len(arms) * pitch + gap
    return svg(
        width,
        height,
        "Cost per 1,000 turns of document chats: other tools against compache",
        f"DocChat's held-out chats on {data['model']}. {'. '.join(described)}.",
        body,
    )


def tools(data):
    """Two panels, one bar per tool in each: what the provider billed, and how many answers were right."""
    arms, base = data["arms"], data["arms"][0]
    bar, pitch, top = 16, 27, 106
    width, height = 880, top + len(arms) * pitch + 12
    panels = [
        (262, 232, "cost", "Bill per 1,000 turns"),
        (656, 150, "correct", f"Right answers, out of {base['graded']}"),
    ]
    title = "Live: the same conversations through each tool"
    body = [
        text(24, 30, title, "big"),
        text(
            24,
            49,
            f"{data['conversations']} held-out DocChat conversations, {base['turns']} turns on {data['model']}, "
            "at the users' own pace. Billed by the provider.",
            "t2",
        ),
    ]
    for x0, full, key, name in panels:
        longest = max(arm[key] for arm in arms)
        body += [
            text(x0, top - 18, name, "h"),
            f'<line class="axis" x1="{x0}" x2="{x0}" y1="{top - 6}" y2="{top + len(arms) * pitch - 5}"/>',
        ]
        for j, arm in enumerate(arms):
            ours, with_ours = arm["name"] == "compache", "compache" in arm["name"]
            yy, length = top + j * pitch, max(6, arm[key] / longest * full)
            label = f"${arm[key]:.2f}" if key == "cost" else str(arm[key])
            body += [
                f'<path class="{"c" if with_ours else "n"}" d="M{x0},{yy} h{length - 4:.1f} a4,4 0 0 1 4,4 '
                f'v{bar - 8} a4,4 0 0 1 -4,4 h-{length - 4:.1f} z"/>',
                text(x0 + length + 8, yy + bar - 4, label, "b" if ours else "t2"),
            ]
            if key != "cost":
                continue
            body.append(
                text(x0 - 12, yy + bar - 4, arm["name"], "b" if ours else "t2", "end")
            )
            if j:
                change = f"{arm[key] / base[key] - 1:+.0%}".replace("-", "\u2212")
                body.append(text(x0 + length + 54, yy + bar - 4, change, "t2"))
    said = [
        f"{arm['name']} ${arm['cost']:.2f}, {arm['correct']} of {arm['graded']} answers right"
        for arm in arms
    ]
    return svg(width, height, title, ". ".join(said) + ".", body)


# -- how it works -----------------------------------------------------------


def workflow():
    """Three steps: record threads, fit a policy, apply it on every request."""
    width, height = 880, 208
    steps = [
        (
            "1  Record",
            "Your threads",
            ["each message with its time", "labels for a sample of turns"],
        ),
        (
            "2  Fit",
            "compache fit",
            ["replays every candidate policy", "against the cache at your timestamps"],
        ),
        (
            "3  Apply",
            "policy.json",
            [
                "what stays in view, per kind of part",
                "how many pings keep the cache warm",
            ],
        ),
    ]
    box, gap, top = 252, 38, 58
    body = [text(24, 32, "Fit once on recorded threads, apply on every request", "big")]
    for i, (step, name, lines) in enumerate(steps):
        x0 = 24 + i * (box + gap)
        body.append(
            f'<rect class="box" x="{x0}" y="{top}" width="{box}" height="118" rx="8"/>'
        )
        body.append(text(x0 + 18, top + 28, step, "tm b"))
        body.append(text(x0 + 18, top + 54, name, "big"))
        body += [
            text(x0 + 18, top + 78 + 17 * k, line, "t2") for k, line in enumerate(lines)
        ]
        if i < len(steps) - 1:
            ax = x0 + box + 8
            body.append(
                f'<path class="line cs" d="M{ax},{top + 59} h{gap - 16} m-6,-6 l6,6 l-6,6"/>'
            )
    body.append(
        text(
            24,
            height - 12,
            "compache decides what each request holds and when a ping is due. Your application sends the requests and the pings.",
            "tm",
        )
    )
    return svg(
        width,
        height,
        "How compache works: record, fit, apply",
        "Recorded threads with timestamps and labels for a sample of turns go into compache fit, which replays every "
        "candidate policy against the cache. The result is a policy file that says what stays in view and how many "
        "keep-warm pings to send, applied on every request without a model call.",
        body,
    )


# -- the results ----------------------------------------------------------------


def measured(data):
    """Two bars per benchmark: the saving in the setting where compache saved least, and where it saved most."""
    rows = data["measured"]
    left, right, top, base = 58, 760, 44, 236
    body = key([("n", "Smallest saving"), ("c", "Largest saving")])

    def y(share):
        return base - share * (base - top)

    for tick in (0, 0.25, 0.5, 0.75, 1):
        if tick:
            body.append(
                f'<line class="grid" x1="{left}" x2="{right}" y1="{y(tick):.1f}" y2="{y(tick):.1f}"/>'
            )
        body.append(text(left - 10, y(tick) + 4, f"{tick:.0%}", "", "end"))
    body += [
        upright(12, (top + base) / 2, "Share of the bill saved"),
        f'<line class="inks" stroke-width="1.5" x1="{left}" x2="{right}" y1="{base}" y2="{base}"/>',
    ]
    wide = (right - left) / len(rows)
    # What each benchmark is, on as many lines as its share of the width needs.
    told = [textwrap.wrap(row["what"], int(wide / 7)) for row in rows]
    for i, row in enumerate(rows):
        middle = left + (i + 0.5) * wide
        for k, (kind, share) in enumerate((("n", row["low"]), ("c", row["high"]))):
            x = middle - 44 + k * 50
            body += [
                square(x, y(share), 38, base - y(share), kind),
                text(
                    x + 19,
                    y(share) - 7,
                    f"{share:.0%}",
                    "k" if kind == "c" else "",
                    "middle",
                ),
            ]
        body.append(text(middle, base + 22, row["name"], "k", "middle"))
        for j, line in enumerate(told[i]):
            body.append(text(middle, base + 39 + 15 * j, line, "s", "middle"))
    return plot(
        760,
        base + 30 + 15 * max(2, *map(len, told)),
        "What compache was measured on",
        ". ".join(
            f"{r['name']}, {r['what']}: {r['low']:.0%} to {r['high']:.0%} less. {r['kept']}"
            for r in rows
        )
        + ".",
        wrap(
            "Modeled saving against sending the whole history, on conversations the fit had not seen. Each benchmark "
            "was priced under several settings, such as how soon users return. The two bars are the setting where "
            "compache saved least and the one where it saved most."
        ),
        body,
    )


def billed(data):
    """One bar per live workload: the share of the bill compache saved, or left of the line, the share it added."""
    groups = data["billed"]
    rows = [row for group in groups for row in group["rows"]]
    rise = max(0, *(row["change"] for row in rows))
    # The length of a bar that saves the whole bill: shorter where a bill rose so far that the bar
    # for it, a whole bar and its label would otherwise reach the column of bills.
    whole = min(240, 262 / (1 + rise))
    # The line the bars start from, with room on its left for the largest bill that went up.
    x0 = 312 + whole * rise
    marks, y, said = [], 50, []
    for group in groups:
        marks.append(text(0, y, group["group"], "k"))
        y += 24
        for row in group["rows"]:
            less, long = row["change"] < 0, whole * abs(row["change"])
            change = f"{abs(row['change']):.0%} {'less' if less else 'more'}"
            bills = f"{money(row['without'])} to {money(row['with'])}"
            marks += [
                text(14, y, row["name"]),
                square(
                    x0 if less else x0 - long, y - 11, long, 14, "c" if less else "n"
                ),
                text(x0 + (long if less else 0) + 10, y, change, "k halo"),
                text(760, y, bills, "s", "end"),
            ]
            said.append(f"{group['group']}, {row['name']}: {bills}, {change}")
            y += 24
        y += 8
    foot = y - 20
    body = key(
        [("c", "Share of the bill saved")] + [("n", "Bill went up")] * (rise > 0)
    )
    body.append(text(760, 13.5, "Bill without, to bill with", "s", "end"))
    for share in (0.5, 1):
        at = x0 + share * whole
        body += [
            f'<line class="grid" x1="{at:.1f}" x2="{at:.1f}" y1="30" y2="{foot}"/>',
            text(at, foot + 16, f"{share:.0%}", "", "middle"),
        ]
    body += marks + [
        f'<line class="inks" stroke-width="1.5" x1="{x0:.1f}" x2="{x0:.1f}" y1="30" y2="{foot}"/>',
        text(x0, foot + 16, "0%", "", "middle"),
    ]
    return plot(
        760,
        foot + 22,
        "Billed by the provider: how much of the bill compache saved",
        "; ".join(said) + ".",
        wrap(
            "Live runs, billed by the provider. A bar is the difference between the bill without compache and the "
            "bill with it, as a share of the bill without."
        ),
        body,
    )


FIGURES = {
    "headline": ("headline.svg", "live.json", headline),
    "growth": ("chat-growth.svg", "chat-growth.json", growth),
    "keep": ("fit-keep.svg", "keep.json", keep),
    "requests": ("requests.svg", "requests.json", requests),
    "breaks": ("breaks-cost.svg", "policy-grid.json", breaks),
    "agents": ("agents-cost.svg", "agents.json", agents),
    "sessions": ("agents-live.svg", "agents-live.json", sessions),
    "thread": ("thread-dependencies.svg", "thread.json", thread),
    "openclaw": ("openclaw-cost.svg", "openclaw.json", openclaw),
    "preview": ("preview.svg", "openclaw.json", preview),
    "live": ("live-cost.svg", "live.json", live),
    "compare": ("compare-cost.svg", "compare.json", compare),
    "tools": ("compare-live.svg", "compare-live.json", tools),
    "workflow": ("workflow.svg", None, workflow),
    "measured": ("results-benchmarks.svg", "results.json", measured),
    "billed": ("results-billed.svg", "results.json", billed),
}


def main(argv=None):
    names = (sys.argv[1:] if argv is None else argv) or list(FIGURES)
    for name in names:
        if name not in FIGURES:
            raise SystemExit(
                f"unknown figure {name!r}; choose from {', '.join(FIGURES)}"
            )
        target, source, draw = FIGURES[name]
        args = [json.loads((DATA / source).read_text("utf-8"))] if source else []
        (ASSETS / target).write_text(draw(*args), "utf-8")
        print(f"wrote {(ASSETS / target).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
