#!/usr/bin/env python3
"""Draw the figures under docs/assets from the data files in docs/assets/data.

    python scripts/figures.py              # every figure
    python scripts/figures.py breaks thread   # some of: headline, growth, keep, requests, breaks, agents, sessions, thread, openclaw, preview, live, compare, tools, workflow, billed

Each writes docs/assets/<file>.svg, as named in `FIGURES`.

But for `preview`, every figure is drawn with `figure()` and looks the same: 760 wide,
Instrument Sans with IBM Plex Mono for the small capitals and the axes, grey marks and
one blue for compache, no card and no title inside. Under the drawing stand a caption
in italics and, in small monospace, where the numbers come from. The typefaces are
embedded, as scripts/figure_fonts.py cut them, so a figure is set in them wherever it is
shown. A figure paints its own ground, the colour of GitHub's page, and carries a light
and a dark palette, so it reads on either GitHub theme. `preview` is the calculator's
link preview, in the calculator's palette.

Text is laid out by the widths in docs/assets/fonts/metrics.json. A character that file
does not have is a KeyError: add it to `CHARACTERS` in scripts/figure_fonts.py.

Where the data comes from:
    policy-grid.json   python benchmarks/docchat/run.py grid --data <fast> <mixed> <slow> --output ...
                       No figure draws it: it is behind the README's table of what the fit chose.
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
    results.json       the live runs under "What providers billed" in README.md, which tests/test_readme_numbers.py
                       holds to the data of the pages they come from
"""

from __future__ import annotations

import base64
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
DATA = ASSETS / "data"
FONTS = ASSETS / "fonts"
WIDTH = 760

# Each colour, light and dark. A mark takes one as its class, a line as `<name>-s`.
COLOURS = {
    "ground": ("#ffffff", "#0d1117"),  # GitHub's page
    "surface": ("#fffefa", "#181d26"),
    "sunken": ("#f1f0ea", "#212836"),
    "hair": ("#dddcd4", "#303846"),
    "ink": ("#101521", "#edf0f5"),
    "ink2": ("#526073", "#abb4c2"),
    "faint": ("#7c8798", "#818da0"),
    "accent": ("#2450ff", "#8fa3ff"),
    "wash": ("#edf2ff", "#222b43"),
    "mid": ("#8ea5e8", "#5d72c4"),
    "read": ("#cdd7fb", "#323f6e"),
    "grey": ("#c9ccd3", "#454e5d"),
    "grey2": ("#8c93a0", "#7d8796"),
    "break": ("#c45535", "#e08b72"),
}
A, INK, INK2, HAIR, GREY, GREY2, BRK, SURF, SUNK, WASH, GROUND = (
    "accent",
    "ink",
    "ink2",
    "hair",
    "grey",
    "grey2",
    "break",
    "surface",
    "sunken",
    "wash",
    "ground",
)

# Each class of text: its face, weight, size, tracking in em, whether its figures are tabular, and its colour.
TYPE = {
    "t": ("sans", 400, 14, 0, False, "ink"),
    "tb": ("sans", 600, 14, 0, False, "ink"),
    "t13": ("sans", 400, 13, 0, False, "ink"),
    "t13b": ("sans", 600, 13, 0, False, "ink"),
    "l": ("sans", 400, 12.5, 0, False, "ink2"),
    "s": ("sans", 400, 11.5, 0, False, "faint"),
    "v": ("sans", 500, 12.5, 0, True, "ink"),
    "v13": ("sans", 600, 13.5, 0, True, "ink"),
    "big": ("sans", 600, 19, 0, True, "ink"),
    "pn": ("sans", 600, 11, 0, False, "ink"),
    "m": ("mono", 400, 10, 0.09, False, "faint"),
    "ax": ("mono", 400, 10.5, 0, False, "faint"),
    "cap": ("italic", 400, 14, 0, False, "ink2"),
    "src": ("mono", 400, 10.5, 0.02, False, "faint"),
}
SANS = '"Instrument Sans",Inter,system-ui,-apple-system,"Segoe UI",sans-serif'
MONO = (
    '"Compache Figure Mono","IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace'
)
METRICS = json.loads((FONTS / "metrics.json").read_text("utf-8"))


def stylesheet():
    def face(family, file, how=""):
        font = base64.b64encode((FONTS / file).read_bytes()).decode("ascii")
        return f'@font-face{{font-family:"{family}";{how}src:url(data:font/woff2;base64,{font}) format("woff2")}}'

    rules = [
        face("Instrument Sans", "sans.woff2", "font-weight:400 600;"),
        face(
            "Instrument Sans",
            "sans-italic.woff2",
            "font-style:italic;font-weight:400;",
        ),
        face("Compache Figure Mono", "mono.woff2"),
        f"text{{font-family:{SANS}}}",
        ".halo{paint-order:stroke;stroke-width:5px;stroke-linejoin:round}",
    ]
    for name, (kind, weight, size, tracking, tabular, _) in TYPE.items():
        rule = f"font-size:{size:g}px"
        rule += f";font-family:{MONO}" if kind == "mono" else ""
        rule += ";font-style:italic" if kind == "italic" else ""
        rule += f";font-weight:{weight}" if weight != 400 else ""
        rule += f";letter-spacing:{tracking:g}em" if tracking else ""
        rule += ";font-variant-numeric:tabular-nums" if tabular else ""
        rules.append(f".{name}{{{rule}}}")
    for mode in (0, 1):
        tones = [
            ",".join(f".{name}" for name, kind in TYPE.items() if kind[5] == colour)
            + f"{{fill:{both[mode]}}}"
            for colour, both in COLOURS.items()
            if any(kind[5] == colour for kind in TYPE.values())
        ]
        tones += [
            f".{colour}{{fill:{both[mode]}}}.{colour}-s{{stroke:{both[mode]}}}"
            for colour, both in COLOURS.items()
        ]
        rules.append(
            "".join(tones)
            if mode == 0
            else "@media (prefers-color-scheme:dark){" + "".join(tones) + "}"
        )
    return "".join(rules)


STYLE = stylesheet()


def wide(content, cls="l"):
    """The width of a line of text in one of the classes of `TYPE`."""
    kind, weight, size, tracking, tabular, _ = TYPE[cls.split()[0]]
    face = METRICS[
        {"sans": f"sans-{weight}", "italic": "sans-italic", "mono": "mono"}[kind]
    ]
    content = str(content)
    units = sum(
        face["tabular"] if tabular and c.isdigit() else face["characters"][c]
        for c in content
    )
    return size * (units / 1000 + tracking * len(content))


def wrap(sentence, cls):
    """A caption as lines that fit under a figure, with room for a typeface that runs wider."""
    lines = [""]
    for word in sentence.split():
        longer = f"{lines[-1]} {word}".strip()
        if lines[-1] and wide(longer, cls) > WIDTH * 0.96:
            lines.append(word)
        else:
            lines[-1] = longer
    return [line for line in lines if line]


def figure(height, title, description, body, caption, source=""):
    """A figure: the drawing, under it a caption in italics, and under that where the numbers come from."""
    under, at = [], height + 4
    for row in wrap(caption, "cap"):
        at += 20
        under.append(tx(0, at, row, "cap"))
    for i, row in enumerate(wrap(source, "src")):
        at += 16 if i else 22
        under.append(tx(0, at, row, "src"))
    tall = round(at + 8)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{tall}" '
        f'viewBox="0 0 {WIDTH} {tall}" role="img" aria-labelledby="t d">\n'
        f'<title id="t">{escape(title)}</title>\n<desc id="d">{escape(description)}</desc>\n'
        f"<style>{STYLE}</style>\n"
        f'<rect class="ground" width="{WIDTH}" height="{tall}"/>\n'
        + "\n".join(body + under)
        + "\n</svg>\n"
    )


def tx(x, y, content, cls="l", anchor="start"):
    reach = wide(content, cls)
    start = x - {"start": 0, "middle": reach / 2, "end": reach}[anchor]
    if start < -1 or start + reach > WIDTH + 1:
        raise ValueError(f"{content!r} runs from {start:.0f} to {start + reach:.0f}")
    anchor = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}"{anchor}>{escape(str(content))}</text>'


def rect(x, y, width, height, fill, rx=2, stroke=None, dash=False, thick=1.25):
    look = f'class="{fill}{f" {stroke}-s" if stroke else ""}"'
    if stroke:
        look += f' stroke-width="{thick:g}"' + (' stroke-dasharray="3 3"' * dash)
    return (
        f'<rect {look} x="{x:.1f}" y="{y:.1f}" width="{max(width, 0):.1f}" '
        f'height="{max(height, 0):.1f}" rx="{rx:g}"/>'
    )


def line(x1, y1, x2, y2, colour=HAIR, thick=1, dash=False):
    look = (f' stroke-width="{thick:g}"' if thick != 1 else "") + (
        ' stroke-dasharray="4 3"' * dash
    )
    return f'<line class="{colour}-s"{look} x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>'


def dot(x, y, colour=A, r=4.5):
    """A point, with a ring in the colour of the ground that sets it off from what it lies on."""
    return f'<circle class="{colour} ground-s" stroke-width="2" cx="{x:.1f}" cy="{y:.1f}" r="{r:g}"/>'


def curve(points, colour, thick=2):
    """A line through `points`."""
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline class="{colour}-s" fill="none" stroke-width="{thick:g}" stroke-linejoin="round" points="{path}"/>'


def chips(items, y, x=0.0):
    """A legend in one row: a small mark and a name for each. A third item, "dot", makes the mark round."""
    out = []
    for colour, label, *shape in items:
        out += [
            dot(x + 6, y - 4, colour, 5) if shape else rect(x, y - 10, 12, 12, colour),
            tx(x + 18, y, label),
        ]
        x += 18 + wide(label) + 18
    if x - 18 > WIDTH:
        raise ValueError(f"the legend at {y} is {x - 18:.0f} wide")
    return out


def dollars(value):
    return f"${value:,.2f}" if value < 10 else f"${value:,.0f}"


def away(seconds):
    return f"{seconds} seconds" if seconds < 120 else f"{seconds // 60} minutes"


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
            "a document chat",
            "$ per 1,000 messages",
            billed("No policy"),
            billed("Fitted on past traces"),
            f"{right[0]} of {answers['turns']} strictly graded answers right without, {right[1]} with",
        ),
        (
            "Coding agent",
            f"a {len(task['runs'][0]['curve'])}-prompt task in Claude Code",
            "$ per task",
            spent("none"),
            spent("compache"),
            f"{passed('none')} tests passed without, {passed('compache')} with",
        ),
    ]
    base, tall, thick = 236, 150, 64
    # Without compache the application and the agent already cache: the saving is on top of that.
    billing = (
        f"Billed by the provider on {answers['model']}, prompt caching on in every run."
    )
    body, said, caption = [], [], []
    for i, (name, what, unit, before, after, held) in enumerate(panels):
        x0 = i * 400
        was, now = (
            f"${v.quantize(Decimal('0.01'), ROUND_HALF_UP)}" for v in (before, after)
        )
        body += [
            tx(x0, 12, name.upper(), "m"),
            tx(x0, 32, what[0].upper() + what[1:], "t13b"),
            tx(x0, 48, unit),
            line(x0, base, x0 + 340, base, GREY2),
        ]
        for k, (colour, value, label, side) in enumerate(
            ((GREY2, before, was, "without"), (A, after, now, "with compache"))
        ):
            x, at = x0 + 14 + k * (thick + 18), base - float(value / before) * tall
            body += [
                rect(x, at, thick, base - at, colour, 3),
                tx(x + thick / 2, at - 8, label, "v13", "middle"),
                tx(x + thick / 2, base + 17, side, "s", "middle"),
            ]
        body.append(
            tx(x0 + 340, base - 62, f"{1 - after / before:.0%} less", "big", "end")
        )
        said.append(f"{name}, {what}: {was} without, {now} with, {held}")
        caption.append(f"{name}, {what}: {held}.")
    return figure(
        base + 26,
        "The same work for a lower bill",
        f"{billing} {'. '.join(said)}.",
        body,
        " ".join(caption),
        billing,
    )


# -- what a growing chat costs ------------------------------------------------


def growth(data):
    """One line per side: what each turn of a growing chat costs, with the bill of the whole chat at its end."""
    sides, turns = data["sides"], data["turns"]
    left, right, top, base = 44, 500, 28, 232
    highest = max(max(side["per_turn"]) for side in sides)
    step = stride(highest, 5.5)
    ceiling = step * -(-highest // step)

    def x(turn):
        return left + (turn - 1) / (turns - 1) * (right - left)

    def y(value):
        return base - value / ceiling * (base - top)

    first, last = sides[0]["per_turn"][0], sides[0]["per_turn"][-1]
    body = [tx(0, 12, "COST OF A TURN", "m")]
    places = max(2, -Decimal(str(step)).adjusted())
    for j in range(round(ceiling / step) + 1):
        at = y(j * step)
        body += [
            line(left, at, right, at),
            tx(left - 8, at + 4, f"${j * step:.{places}f}", "ax", "end"),
        ]
    for turn in (1, *range(5, turns + 1, 5)):
        body.append(tx(x(turn), base + 18, turn, "ax", "middle"))
    body.append(tx((left + right) / 2, base + 38, "turn of the chat", "l", "middle"))
    tones = {"everything": INK, "openclaw": GREY2, "compache": A}
    for side in sides:
        body.append(
            curve(
                [(x(k), y(v)) for k, v in enumerate(side["per_turn"], 1)],
                tones[side["id"]],
            )
        )
    # A label at the end of each line, highest first, moved apart where two would touch
    # and up where the lowest would reach the axis.
    ranked = sorted(sides, key=lambda s: -s["per_turn"][-1])
    places, free = [], float("-inf")
    for side in ranked:
        free = max(y(side["per_turn"][-1]) + 4, free + 32)
        places.append(free)
    free = base - 17
    for k in reversed(range(len(places))):
        places[k] = free = min(places[k], free)
        free -= 32
    said = []
    for side, place in zip(ranked, places):
        body += [
            dot(right, y(side["per_turn"][-1]), tones[side["id"]]),
            tx(right + 14, place, side["name"], "t13b"),
            tx(right + 14, place + 15, f"${side['total']:.2f} for the chat", "s"),
        ]
        said.append(f"{side['name']} ${side['total']:.2f} for the chat")
    return figure(
        base + 46,
        "What each turn costs as a chat grows",
        f"Modeled cost of each turn of a {turns}-turn chat on {data['model']}. With the whole history and prompt caching "
        f"a turn goes from ${first:.2f} to ${last:.2f}. " + ". ".join(said) + ".",
        body,
        f"What each turn of a {turns}-turn chat costs, with the bill of the whole chat at the end of its line.",
        f"Modeled: a {turns}-turn chat on {data['model']} with {data['retrieved_tokens'] / 1000:.0f}k tokens of retrieved text per "
        f"turn, users back after {data['away_minutes']:g} minutes at the median. Mean of {data['chats']} chats at list prices. "
        "No product or provider is run.",
    )


# -- the first fit: what to keep -----------------------------------------------


def keep(data):
    """A lane per kind of part: what a turn adds of it, how far back later turns reached for it, and its window."""
    names = {"input": "Questions", "retrieval": "Retrieved text", "output": "Answers"}
    kinds = data["kinds"]
    bars, strip, end, lane, first = 124, 336, 636, 62, 52
    base = first + lane * (len(kinds) - 1) + 38
    most = max(kind["tokens"] for kind in kinds)
    furthest = max(int(n) for kind in kinds for n in kind["turns_back"])
    unit = (end - strip) / furthest

    def x(turns_back):
        return strip + (turns_back - 0.5) * unit

    body = [
        tx(bars, 12, "WHAT A TURN ADDS", "m"),
        tx(strip, 12, "HOW FAR BACK LATER TURNS REACHED FOR IT", "m"),
        line(strip, base, end, base),
    ]
    for n in range(1, furthest + 1, 2):
        body.append(tx(x(n), base + 18, n, "ax", "middle"))
    body.append(tx((strip + end) / 2, base + 38, "turns back", "l", "middle"))
    said = []
    for i, kind in enumerate(kinds):
        middle, kept = first + i * lane, kind["keep_turns"]
        length = max(2.0, kind["tokens"] / most * 96)
        body += [
            tx(0, middle + 5, names[kind["kind"]], "tb"),
            rect(bars, middle - 11, length, 22, GREY2, min(3, length / 2)),
            tx(bars + length + 9, middle - 2, f"{kind['tokens']:,} tokens", "v"),
            tx(
                bars + length + 9,
                middle + 13,
                f"{kind['share']:.0%} of the history",
                "s",
            ),
            rect(strip, middle - 29, kept * unit, 50, WASH, 3, A, thick=1.1),
            tx(
                end + 16,
                middle + 5,
                f"keep {kept} turn{'' if kept == 1 else 's'}",
                "t13b",
            ),
        ]
        for turns_back, count in kind["turns_back"].items():
            inside = int(turns_back) <= kept
            radius = 3.2 + 2.6 * count**0.5
            body += [
                dot(x(int(turns_back)), middle, A if inside else INK, radius),
                tx(x(int(turns_back)), middle - radius - 5, count, "s", "middle"),
            ]
        reach = ", ".join(f"{c} at {n}" for n, c in kind["turns_back"].items())
        said.append(
            f"{names[kind['kind']]}: {kind['tokens']:,} tokens a turn, {kind['share']:.0%} of the history, "
            f"kept for {kept} turn{'' if kept == 1 else 's'}, needed from turns back: {reach}"
        )
    body += chips(
        [
            (A, "needed part inside the kept window: still in the request", "dot"),
            (INK, "outside: trimmed, fetched back when needed", "dot"),
        ],
        base + 66,
    )
    return figure(
        base + 76,
        "Fit 1: what to keep when compacting",
        f"On the {data['threads']} sample chats. " + ". ".join(said) + ".",
        body,
        "For each kind of content: what a turn adds, how far back later turns reached for it, and the window the "
        "fit keeps. The number over a dot is how many turns reached that far back.",
        f"The {data['threads']} sample chats that ship with compache: "
        f"{data['turns']} labelled turns, {data['turns_needing_history']} of them needed something from an earlier turn. "
        f"With these windows {data['in_view']:.0%} of those {data['turns_needing_history']} turns still have it in the request. "
        "The rest fetch it back, and that call is in the cost.",
    )


# -- the second fit: when to cut, when to keep the cache warm --------------------


def requests(data):
    """Two panels over one chat: how long each return took and what it found, and what the request then held."""
    turns = data["turns"]
    count, minutes = len(turns), data["cache_seconds"] / 60
    left, right = 44, 650
    span = (right - left) / count
    upper, pause = 124, 96
    lower, tokens = 316, 140
    waits = [t["minutes_since"] or 0 for t in turns]
    wait_step = stride(max(waits), 3.5)
    wait_top = wait_step * -(-max(waits) // wait_step)
    full_top = 20_000 * -(-max(t["full"] for t in turns) // 20_000)

    def x(i):
        return left + (i + 0.5) * span

    def state(i):
        # A return inside the cache's lifetime, one a ping had kept the cache warm for, or one that found it expired.
        t = turns[i]
        return (
            GREY
            if t["cache"] != "cold" and not t["pings_before"]
            else A
            if t["cache"] != "cold"
            else BRK
        )

    counted = {s: sum(state(i) == s for i in range(1, count)) for s in (GREY, A, BRK)}
    body = [
        rect(
            left + i * span, upper - pause - 8, span, lower - upper + pause + 8, SUNK, 0
        )
        for i in range(count)
        if state(i) == BRK
    ]
    # How long the user was away, against the cache lifetime.
    body.append(tx(0, 12, "MINUTES SINCE THE PREVIOUS REQUEST", "m"))
    for j in range(round(wait_top / wait_step) + 1):
        level = upper - j * wait_step / wait_top * pause
        body += [
            line(left, level, right, level, HAIR if j else GREY2),
            tx(left - 8, level + 4, f"{j * wait_step:g}", "ax", "end"),
        ]
    thick = min(20, span * 0.62)
    for i, wait in enumerate(waits):
        if i:
            tall = max(1.5, min(wait, wait_top) / wait_top * pause)
            body.append(
                rect(
                    x(i) - thick / 2,
                    upper - tall,
                    thick,
                    tall,
                    state(i),
                    min(2, tall / 2),
                )
            )
    limit = upper - minutes / wait_top * pause
    body += [
        line(left, limit, right + 6, limit, INK2, 1, True),
        tx(right + 10, limit - 2, "cache lifetime,"),
        tx(right + 10, limit + 13, f"{minutes:g} minutes"),
    ]
    # What the request held.
    body.append(tx(0, lower - tokens - 16, "TOKENS IN THE REQUEST", "m"))
    for j in range(full_top // 20_000 + 1):
        level = lower - j * 20_000 / full_top * tokens
        body += [
            line(left, level, right, level, HAIR if j else GREY2),
            tx(left - 8, level + 4, f"{j * 20}k" if j else "0", "ax", "end"),
        ]

    def level(value):
        return lower - value / full_top * tokens

    for key, colour in (("full", GREY2), ("sent", A)):
        body.append(
            curve(
                [(x(i), level(min(t[key], t["full"]))) for i, t in enumerate(turns)],
                colour,
            )
        )
    for i, t in enumerate(turns):
        if state(i) == BRK:
            body.append(dot(x(i), level(t["sent"]), BRK))
        body.append(tx(x(i), lower + 18, t["turn"], "ax", "middle"))
    last = turns[-1]
    body += [
        tx(
            x(count - 1) + 12,
            level(last["full"]) + 4,
            f"{last['full'] / 1000:.0f}k",
            "v",
        ),
        tx(x(count - 1) + 12, level(last["full"]) + 19, "whole history", "s"),
        tx(
            x(count - 1) + 12,
            level(last["sent"]) + 4,
            f"{last['sent'] / 1000:.0f}k",
            "v13",
        ),
        tx(x(count - 1) + 12, level(last["sent"]) + 19, "compache sends", "s"),
        tx((left + right) / 2, lower + 38, "turn of the chat", "l", "middle"),
    ]
    body += chips(
        [
            (
                GREY,
                f"back within {minutes:g} minutes: cache still warm ({counted[GREY]} turns)",
            ),
            (A, f"a ping kept the cache warm ({counted[A]})"),
            (BRK, f"cache expired: the history is cut ({counted[BRK]})"),
        ],
        lower + 66,
    )
    return figure(
        lower + 76,
        "Fit 2: when to keep the cache warm, when to compact",
        f"A {count}-turn chat. {counted[GREY]} returns came inside the cache lifetime of {minutes:g} minutes, before "
        f"{counted[A]} a ping kept the cache warm, and {counted[BRK]} found it expired: the history was cut on those "
        f"turns and on no other. The last request holds {last['sent']:,} tokens instead of {last['full']:,}.",
        body,
        f"One {count}-turn chat: how long each return took and what it found, and what the request then held. "
        "The history is cut on the shaded turns, where the cache had expired, and on no other.",
        f"A sample chat that ships with compache, replayed with the policy fitted on the sample chats ({data['model']}). "
        "It never cuts while the cache is warm: a cut rewrites the prefix, and on an expired cache that prefix "
        "has to be written again anyway.",
    )


# -- how long users are away ---------------------------------------------------


def breaks(data):
    """Three bars per kind of user: the whole history on the default cache, caching alone at its best, and compache."""
    # The colour of a bar, the arm it is in the data, and what the figure calls it.
    sides = (
        (GREY, "Whole history, default cache", "Whole history, default cache"),
        (GREY2, "Whole history, cache kept warm", "Caching alone, at its best"),
        (A, "compache", "compache"),
    )
    clocks = data["clocks"]
    costs = [{arm["name"]: arm["cost"] for arm in clock["arms"]} for clock in clocks]
    left, top, base, thick = 52, 28, 214, 44
    highest = max(cost[arm] for cost in costs for _, arm, _ in sides)
    step = stride(highest, 4)
    places = max(0, -Decimal(str(step)).adjusted())
    ticks = [step * j for j in range(int(-(-highest // step)) + 1)]

    def y(value):
        return base - value / ticks[-1] * (base - top)

    def exact(value):
        # To a tenth: the savings under a group are then the ones its three amounts give.
        return f"${value:,.1f}"

    body = [tx(0, 12, "$ PER 1,000 MESSAGES", "m")]
    for tick in ticks:
        body += [
            line(left, y(tick), WIDTH, y(tick), HAIR if tick else GREY2),
            tx(
                left - 8,
                y(tick) + 4,
                f"${tick:,.{places}f}" if tick else "$0",
                "ax",
                "end",
            ),
        ]
    room = (WIDTH - left) / len(clocks)
    said = []
    for i, (clock, cost) in enumerate(zip(clocks, costs, strict=True)):
        middle = left + (i + 0.5) * room
        whole, alone, ours = (cost[arm] for _, arm, _ in sides)
        for k, (colour, arm, _) in enumerate(sides):
            x = middle - 1.5 * thick - 8 + k * (thick + 8)
            body += [
                rect(x, y(cost[arm]), thick, base - y(cost[arm]), colour, 3),
                tx(
                    x + thick / 2,
                    y(cost[arm]) - 7,
                    exact(cost[arm]),
                    "v13 halo ground-s" if colour == A else "v halo ground-s",
                    "middle",
                ),
            ]
        back = f"back after {away(clock['away_seconds'])}"
        less, than = f"{1 - ours / whole:.0%} less", f"{1 - ours / alone:.0%} less"
        body += [
            tx(middle, base + 20, back[0].upper() + back[1:], "t13b", "middle"),
            tx(middle, base + 37, f"{less} than the default cache", "l", "middle"),
            tx(middle, base + 53, f"{than} than caching alone", "s", "middle"),
        ]
        said.append(
            f"Users {back}: whole history on the default cache {exact(whole)}, caching alone at its best "
            f"{exact(alone)}, compache {exact(ours)}, which is {less} and {than}"
        )
    body += chips([(colour, label) for colour, _, label in sides], base + 82)
    return figure(
        base + 92,
        "The longer users are away, the more compache saves",
        f"Modeled cost per 1,000 messages of the same document chats on {data['model']}. "
        + ". ".join(said)
        + ".",
        body,
        "The same document chats for three kinds of users, sent whole on the default cache, with caching alone "
        "at its best, and with compache.",
        f"Modeled: DocChat's held-out document chats, {clocks[0]['turns']} messages, priced on {data['model']} at "
        "list prices. Caching alone is the cheapest of ten cache lifetime and ping "
        "settings, picked on these same chats. compache's cost includes fetching back what it cut.",
    )


def agents(data):
    """Three groups of columns, one per way of working: an agent's calls as they are, and with compache."""
    sides = (
        (GREY, "Send everything"),
        (GREY2, "Send everything, cached at its best"),
        (A, "compache"),
    )
    base, tall, thick, space = 190, 118, 40, 10
    highest = max(max(row["whole"], row["cached"]) for row in data["figure"])
    body, summary = [], []
    for i, row in enumerate(data["figure"]):
        ours, whole, best = row["policy"], row["whole"], row["cached"]
        picked = f"{row['rounds']} rounds in full, "
        pings = row["user_pings"]
        if row["header_ttl"] > row["ttl"]:
            picked += "1-hour instructions"
        elif pings:
            picked += f"{pings} ping{'' if pings == 1 else 's'}"
        else:
            picked += f"{'1-hour' if row['ttl'] == 3600 else '5-minute'} cache"
        x0 = i * 256
        columns = 3 * thick + 2 * space
        body += [
            tx(x0, 14, row["heading"], "t13b"),
            line(x0, base, x0 + columns, base, GREY2),
        ]
        for k, ((colour, _), value) in enumerate(zip(sides, (whole, best, ours))):
            x, high = x0 + k * (thick + space), value / highest * tall
            body += [
                rect(x, base - high, thick, high, colour, 3),
                tx(
                    x + thick / 2,
                    base - high - 7,
                    dollars(value),
                    "v13" if colour == A else "v",
                    "middle",
                ),
            ]
        # The saving stands beside the column it belongs to.
        for k, (saved, against) in enumerate(
            ((1 - ours / whole, "than everything"), (1 - ours / best, "than cached"))
        ):
            body += [
                tx(x0 + columns + 14, base - 56 + 36 * k, f"{saved:.0%} less", "v13"),
                tx(x0 + columns + 14, base - 41 + 36 * k, against, "s"),
            ]
        body += [
            tx(x0, base + 18, "compache picked", "s"),
            tx(x0, base + 34, picked),
        ]
        summary.append(
            f"{row['heading']}: everything {dollars(whole)}, cached at its best {dollars(best)}, "
            f"compache {dollars(ours)} with {picked}."
        )
    body += chips(sides, base + 62)
    return figure(
        base + 72,
        "What an agent saves follows from how it is worked with",
        "Cost per 1,000 model calls of sending everything and of compache, for three ways of working. "
        + " ".join(summary),
        body,
        "What an agent saves follows from how it is worked with.",
        f"Cost per 1,000 model calls on {data['model_name']}. {data['runs']} public coding-agent runs, "
        "the half compache had not seen.",
    )


def sessions(data):
    """A panel per long session, one line per tool: the bill so far after each prompt, averaged over its runs."""
    called = {
        "none": "alone",
        "headroom": "Headroom",
        "kompressor": "Kompressor",
        "compache": "compache",
    }
    tone = {"compache": A, "none": GREY2}
    room, top, base = 200, 52, 250

    def reach(arm):
        """The largest request of each run of one arm, from the smallest of them to the largest."""
        sizes = [
            r["largest"] for p in data["panels"] for r in p["runs"] if r["arm"] == arm
        ]
        return f"{min(sizes) / 1000:.0f}k to {max(sizes) / 1000:.0f}k"

    body, said = [], []
    for i, part in enumerate(data["panels"]):
        x0 = 40 + i * 380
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
            return x0 + (k - 1) / (count - 1) * room

        def y(value, ceiling=ceiling):
            return base - value / ceiling * (base - top)

        body.append(tx(x0 - 40, 14, part["heading"], "t13b"))
        for j in range(round(ceiling / step) + 1):
            at = y(j * step)
            body += [
                line(x0, at, x0 + room, at, HAIR if j else GREY2),
                tx(x0 - 8, at + 4, f"${j * step:.2f}" if j else "$0", "ax", "end"),
            ]
        for k in (1, 5, 10, count):
            body.append(tx(x(k), base + 18, k, "ax", "middle"))
        body.append(tx(x0 + room / 2, base + 38, "prompt", "l", "middle"))
        order = [
            a for a in ("none", "headroom", "kompressor", "compache") if a in lines
        ]
        for arm in order:
            values = lines[arm]
            if len(runs[arm]) > 1:
                upper = [f"{x(k):.1f},{y(v[2]):.1f}" for k, v in enumerate(values, 1)]
                lower = [f"{x(k):.1f},{y(v[1]):.1f}" for k, v in enumerate(values, 1)]
                body.append(
                    f'<polygon class="{tone.get(arm, GREY)}" opacity=".16" points="{" ".join(upper + lower[::-1])}"/>'
                )
        for arm in order:
            body.append(
                curve(
                    [(x(k), y(v[0])) for k, v in enumerate(lines[arm], 1)],
                    tone.get(arm, GREY),
                )
            )
        alone, ours = lines["none"][-1][0], lines["compache"][-1][0]
        # A label at the end of each line, moved apart where two would touch.
        free = float("-inf")
        for arm in sorted(order, key=lambda a: -lines[a][-1][0]):
            cost, end = lines[arm][-1][0], y(lines[arm][-1][0])
            body.append(dot(x(count), end, tone.get(arm, GREY)))
            place = max(end + 4, free + 17)
            free = place
            if place - end - 4 > 2:
                body.append(
                    line(x(count) + 7, end + 1, x(count) + 12, place - 4, GREY2)
                )
            body.append(
                tx(
                    x(count) + 15,
                    place,
                    f"{called[arm]} ${cost:.2f}",
                    "t13b" if arm == "compache" else "l",
                )
            )
        body.append(tx(x(count) + 15, free + 19, f"{1 - ours / alone:.0%} less", "v13"))
        if early:
            names = " and ".join(called[a] for a in early)
            body.append(
                tx(x0 - 40, 30, f"{names} ran out of budget and are left out.", "s")
            )
        said.append(
            f"{part['heading']}, after prompt {count}: "
            + ", ".join(f"{called[a]} ${lines[a][-1][0]:.2f}" for a in order)
        )
    return figure(
        base + 46,
        data["title"],
        f"{data['subtitle']} {'. '.join(said)}.",
        body,
        f"{data['title']}.",
        f"{data['subtitle']} Above 100k tokens a request costs five times as much on this model. "
        f"Largest requests: alone {reach('none')}, with compache {reach('compache')}.",
    )


# -- one thread -------------------------------------------------------------


def thread(data):
    """One conversation as three lanes, with a curve from each turn to the earlier parts it needed."""
    turns = data["turns"]
    count = len(turns)
    left, right, top = 150, 118, 30
    span = (WIDTH - left - right) / count
    lanes = {
        "input": (top + 44, 8),
        "retrieval": (top + 76, 30),
        "output": (top + 130, 10),
    }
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

    def cell(turn, kind, colour):
        y0, tall = lanes[kind]
        return rect(x(turn) - span * 0.36, y0, span * 0.72, tall, colour, 1.5)

    def ring(at, y):
        return (
            f'<circle class="grey2-s" fill="none" cx="{at:.1f}" cy="{y:.1f}" r="3.5"/>'
        )

    def arc(colour, d):
        return f'<path class="{colour}-s" fill="none" stroke-width="1.4" stroke-linecap="round" d="{d}"/>'

    needing = [t for t in turns if isinstance(t["needs"], dict)]
    in_view = sum(t["needs"]["in_view"] for t in needing)
    unknown = sum(t["needs"] == "unknown" for t in turns)
    body = [
        tx(left - 14, marker + 4, "turn", "l", "end"),
        tx(WIDTH - right + 14, marker + 3, "KEPT IN VIEW", "m"),
    ]
    for kind, (y0, tall) in lanes.items():
        window = kept[kind]
        note = (
            "the whole thread"
            if window is None
            else "1 turn"
            if window == 1
            else f"{window} turns"
        )
        body += [
            tx(left - 14, y0 + tall / 2 + 1, names[kind], "tb", "end"),
            tx(
                left - 14,
                y0 + tall / 2 + 16,
                f"about {median(kind):,} tokens a turn",
                "s",
                "end",
            ),
            tx(
                WIDTH - right + 14,
                y0 + tall / 2 + 4,
                note,
                "t13b" if kind == "retrieval" else "t13",
            ),
        ]
        body += [cell(t["turn"], kind, HAIR) for t in turns]
    for t in turns:
        number = t["turn"]
        if number == 1 or number % 5 == 0:
            body.append(tx(x(number), marker - 14, number, "ax", "middle"))
        if t["needs"] == "unknown":
            body.append(tx(x(number), marker + 4, "?", "s", "middle"))
        elif isinstance(t["needs"], dict):
            colour = A if t["needs"]["in_view"] else INK
            body.append(
                f'<circle class="{colour}" cx="{x(number):.1f}" cy="{marker}" r="4.5"/>'
            )
        else:
            body.append(ring(x(number), marker))
    # Curves last, so they sit above the cells they point at.
    for t in needing:
        colour = A if t["needs"]["in_view"] else INK
        for kind, source in t["needs"]["parts"]:
            y0, tall = lanes[kind]
            x1, x2, y2 = x(t["turn"]), x(source), y0 + tall / 2
            bend = min(60, 18 + 5 * (t["turn"] - source))
            body += [
                cell(source, kind, colour),
                arc(
                    colour,
                    f"M{x1:.1f},{marker + 5} C{x1:.1f},{marker + 5 + bend} {x2 + span * 0.9:.1f},{y2:.1f} {x2 + span * 0.36:.1f},{y2:.1f}",
                ),
            ]
    at, foot = 0.0, top + 190
    for mark, label in (
        (A, "needed part still in view"),
        (INK, "needed part archived, fetched back"),
        (None, "needs nothing earlier"),
        ("?", "not assessed"),
    ):
        if mark in (A, INK):
            body.append(arc(mark, f"M{at:.1f},{foot - 2} q9,-10 18,0"))
            at += 24
        elif mark:
            body.append(tx(at, foot, mark, "s"))
            at += 12
        else:
            body.append(ring(at + 4, foot - 4))
            at += 14
        body.append(tx(at, foot, label))
        at += wide(label) + 20
    return figure(
        foot + 10,
        "What each turn of one conversation needed from earlier turns",
        f"A {count}-turn conversation drawn as three lanes: questions, retrieved text and answers. "
        f"{len(needing)} turns need an earlier part. For {in_view} of them that part is still in view under the fitted "
        f"policy, which keeps questions and answers for a long time and retrieved text for one turn. "
        f"The other {len(needing) - in_view} fetch it back.",
        body,
        "What each turn of one conversation needed from earlier turns. A curve joins a turn to each earlier "
        "part it needed.",
        f"A {count}-turn DocChat thread about a medicine "
        f"label. {len(needing)} turns need something earlier, {count - len(needing) - unknown} need nothing, "
        f"{unknown} could not be assessed.",
    )


# -- against OpenClaw -------------------------------------------------------


def openclaw(data):
    """Two bars per thread length: OpenClaw's defaults in grey, compache in blue."""
    rows = data["rows"]
    x0, full, bar, pitch = 150, 430, 18, 64
    longest = max(r["openclaw"] for r in rows)
    body, described = [], []
    for i, row in enumerate(rows):
        y0 = 4 + i * pitch
        if i:
            body.append(line(0, y0 - 12, WIDTH, y0 - 12))
        body.append(tx(0, y0 + bar + 6, f"{row['turns']}-turn threads", "tb"))
        for j, (key, colour) in enumerate((("openclaw", GREY2), ("compache", A))):
            length = max(2, row[key] / longest * full)
            yy = y0 + j * (bar + 3)
            body += [
                rect(x0, yy, length, bar, colour, 3),
                tx(
                    x0 + length + 8,
                    yy + bar - 5,
                    dollars(row[key]),
                    "v13" if key == "compache" else "v",
                ),
            ]
        saving = 1 - row["compache"] / row["openclaw"]
        body.append(tx(WIDTH, y0 + bar + 6, f"{saving:.0%} less", "v13", "end"))
        described.append(
            f"{row['turns']}-turn threads: OpenClaw {dollars(row['openclaw'])}, compache {dollars(row['compache'])}"
        )
    foot = 4 + (len(rows) - 1) * pitch + 2 * bar + 31
    body += chips([(GREY2, "OpenClaw's defaults"), (A, "compache")], foot)
    return figure(
        foot + 10,
        f"Cost per 1,000 turns on {data['model']}: OpenClaw against compache",
        "Modeled cost per 1,000 turns at three thread lengths. "
        + "; ".join(described)
        + ".",
        body,
        f"Cost per 1,000 turns on {data['model']}, at three thread lengths.",
        "Modeled: the calculator's default workload at three thread lengths, against OpenClaw's defaults.",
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


def ranked(groups):
    """Groups of bars, a row each. A group is its name, a note beside it and its rows: a label, an amount, a colour.

    Returns the marks and where they end. The change beside a bar is against the first row of its group.
    """
    x0, full, bar, pitch = 220, 400, 14, 21
    longest = max(value for _, _, rows in groups for _, value, _ in rows)
    body, y = [], 0
    for i, (name, note, rows) in enumerate(groups):
        if i:
            body.append(line(0, y, WIDTH, y))
            y += 8
        body += [
            tx(0, y + 14, name, "tb"),
            tx(wide(name, "tb") + 10, y + 14, note, "s"),
        ]
        y += 28
        for j, (label, value, colour) in enumerate(rows):
            length = max(6, value / longest * full)
            amount = dollars(value)
            body += [
                tx(
                    14,
                    y + bar - 3,
                    label,
                    "t13b" if colour == A and rows[0][2] == rows[1][2] else "l",
                ),
                rect(x0, y, length, bar, colour),
                tx(x0 + length + 8, y + bar - 3, amount, "v"),
            ]
            if j:
                change = f"{value / rows[0][1] - 1:+.0%}".replace("-", "−")
                body.append(
                    tx(x0 + length + 16 + wide(amount, "v"), y + bar - 3, change)
                )
            y += pitch
        y += 9
    return body, y


def live(data):
    """One group of bars per way in: what the provider billed under no policy and under each policy."""
    groups, described = [], []
    for way in data["ways"]:
        groups.append(
            (
                way["name"],
                " · ".join(way["detail"]),
                [
                    (arm["name"], arm["cost"], A if j else GREY2)
                    for j, arm in enumerate(way["arms"])
                ],
            )
        )
        said = [f"{arm['name'].lower()} {dollars(arm['cost'])}" for arm in way["arms"]]
        described.append(
            f"{way['name']}, {', '.join(way['detail'])}: " + ", ".join(said)
        )
    body, foot = ranked(groups)
    body += chips(
        [
            (GREY2, "No policy: the application as it is, with its own caching"),
            (A, "With a compache policy"),
        ],
        foot + 20,
    )
    return figure(
        foot + 30,
        "What the provider billed per 1,000 turns through every way in, with and without a compache policy",
        f"{data['subtitle']} {'. '.join(described)}.",
        body,
        "What the provider billed per 1,000 turns, through every way in.",
        data["subtitle"],
    )


# -- other tools ----------------------------------------------------------------


def compare(data):
    """One group of bars per return pattern: what each tool's requests cost, and compache's."""
    groups, described = [], []
    for clock in data["clocks"]:
        back = f"Users back after {away(clock['away_seconds'])}"
        groups.append(
            (
                back,
                "at the median",
                [
                    (
                        arm["name"],
                        arm["cost"],
                        A if arm["name"] == "compache" else GREY2,
                    )
                    for arm in clock["arms"]
                ],
            )
        )
        said = [f"{arm['name']} {dollars(arm['cost'])}" for arm in clock["arms"]]
        described.append(f"{back}: " + ", ".join(said))
    body, foot = ranked(groups)
    return figure(
        foot,
        "Cost per 1,000 turns of document chats: other tools against compache",
        f"DocChat's held-out chats on {data['model']}. {'. '.join(described)}.",
        body,
        "Cost per 1,000 turns of document chats, by tool.",
        f"DocChat's held-out chats on {data['model']}, priced by the provider's cache rules. Headroom and "
        "Kompressor were run on the retrieved text. Cache kept warm is the cheapest of ten settings. "
        "compache's price includes fetching back.",
    )


def tools(data):
    """Two panels, one bar per tool in each: what the provider billed, and how many answers were right."""
    arms, base = data["arms"], data["arms"][0]
    bar, pitch = 18, 32
    panels = [
        (232, 200, "cost", "BILL PER 1,000 TURNS"),
        (560, 150, "correct", f"RIGHT ANSWERS, OUT OF {base['graded']}"),
    ]
    body = [tx(x0, 12, name, "m") for x0, _, _, name in panels]
    for j, arm in enumerate(arms):
        ours, with_ours = arm["name"] == "compache", "compache" in arm["name"]
        y = 44 + j * pitch
        body += [
            line(0, y - 20, WIDTH, y - 20),
            tx(0, y + 4, arm["name"], "t13b" if ours else "t13"),
        ]
        for x0, full, key, _ in panels:
            length = max(6, arm[key] / max(a[key] for a in arms) * full)
            label = f"${arm[key]:.2f}" if key == "cost" else str(arm[key])
            body += [
                rect(x0, y - 10, length, bar, A if with_ours else GREY2, 3),
                tx(x0 + length + 7, y + 4, label, "v13" if ours else "v"),
            ]
            if key == "cost" and j:
                change = f"{arm[key] / base[key] - 1:+.0%}".replace("-", "−")
                body.append(
                    tx(
                        x0 + length + 15 + wide(label, "v13" if ours else "v"),
                        y + 4,
                        change,
                    )
                )
    said = [
        f"{arm['name']} ${arm['cost']:.2f}, {arm['correct']} of {arm['graded']} answers right"
        for arm in arms
    ]
    return figure(
        44 + (len(arms) - 1) * pitch + 16,
        "Live: the same conversations through each tool",
        ". ".join(said) + ".",
        body,
        "The same conversations through each tool: what the provider billed, and how many answers were right.",
        f"{data['conversations']} held-out DocChat conversations, {base['turns']} turns on {data['model']}, "
        "at the users' own pace. Billed by the provider.",
    )


# -- how it works -----------------------------------------------------------


def workflow():
    """Three steps: record threads, fit a policy, apply it on every request."""
    steps = [
        (
            "Record",
            "Your threads",
            ["each message with its time", "labels for a sample of turns"],
        ),
        (
            "Fit",
            "compache fit",
            ["replays every candidate policy", "against the cache at your timestamps"],
        ),
        (
            "Apply",
            "policy.json",
            [
                "what stays in view, per kind of part",
                "how many pings keep the cache warm",
            ],
        ),
    ]
    box, gap, top, tall = 232, 32, 10, 112
    body = []
    for i, (step, name, lines) in enumerate(steps):
        x0 = i * (box + gap)
        body += [
            rect(x0 + 0.6, top, box - 1.2, tall, SURF, 8, GREY2, thick=1.1),
            f'<circle class="surface ink2-s" stroke-width="1.4" cx="{x0 + 25}" cy="{top + 25}" r="9"/>',
            tx(x0 + 25, top + 29, i + 1, "pn", "middle"),
            tx(x0 + 42, top + 28.5, step.upper(), "m"),
            tx(x0 + 16, top + 60, name, "tb"),
        ]
        body += [
            tx(x0 + 16, top + 80 + 15 * k, row, "s") for k, row in enumerate(lines)
        ]
        if i < len(steps) - 1:
            ax, ay = x0 + box + gap - 4, top + tall / 2
            body += [
                line(x0 + box + 4, ay, ax, ay, GREY2, 1.25),
                f'<path class="grey2-s" fill="none" stroke-width="1.5" d="M{ax - 6},{ay - 4} L{ax},{ay} L{ax - 6},{ay + 4}"/>',
            ]
    return figure(
        top + tall + 4,
        "How compache works: record, fit, apply",
        "Recorded threads with timestamps and labels for a sample of turns go into compache fit, which replays every "
        "candidate policy against the cache. The result is a policy file that says what stays in view and how many "
        "keep-warm pings to send, applied on every request without a model call.",
        body,
        "Fit once on recorded threads, apply on every request. compache decides what each request holds and "
        "when a ping is due. Your application sends the requests and the pings.",
    )


# -- the results ----------------------------------------------------------------


def billed(data):
    """One bar per live workload: the share of the bill compache saved, or left of the line, the share it added."""
    groups = data["billed"]
    rows = [row for group in groups for row in group["rows"]]
    rise = max(0, *(row["change"] for row in rows))
    # The length of a bar that saves the whole bill: shorter where a bill rose so far that the bar
    # for it, a whole bar and its label would otherwise reach the column of bills.
    whole = min(220, 240 / (1 + rise))
    # The line the bars start from: right of the longest name of a workload, with room on its
    # left for the largest bill that went up.
    x0 = 334 + whole * rise
    marks, y, said = [], 42, []
    for group in groups:
        marks.append(tx(0, y, group["group"].upper(), "m"))
        y += 22
        told = []
        for row in group["rows"]:
            less, long = row["change"] < 0, whole * abs(row["change"])
            change = f"{abs(row['change']):.0%} {'less' if less else 'more'}"
            bills = f"{money(row['without'])} to {money(row['with'])}"
            marks += [
                tx(0, y, row["name"], "t13"),
                rect(
                    x0 if less else x0 - long,
                    y - 11,
                    max(long, 1),
                    14,
                    A if less else GREY2,
                    min(2, long / 2),
                ),
                tx(x0 + (long if less else 0) + 8, y, change, "v halo ground-s"),
                tx(WIDTH, y, bills, "s", "end"),
            ]
            told.append(f"{row['name']}, {bills}, {change}")
            y += 22
        said.append(f"{group['group']}: {'; '.join(told)}")
        y += 10
    foot = y - 26
    body = [
        tx(x0, 12, "SHARE OF THE BILL SAVED", "m"),
        tx(WIDTH, 12, "BILL WITHOUT, TO BILL WITH", "m", "end"),
    ]
    for share in (0.5, 1):
        at = x0 + share * whole
        body += [
            line(at, 22, at, foot),
            tx(at, foot + 16, f"{share:.0%}", "ax", "middle"),
        ]
    body += marks + [
        line(x0, 22, x0, foot, GREY2),
        tx(x0, foot + 16, "0%", "ax", "middle"),
    ]
    if rise > 0:
        body += chips(
            [(A, "share of the bill saved"), (GREY2, "bill went up")], foot + 44
        )
        foot += 30
    return figure(
        foot + 24,
        "Billed by the provider: how much of the bill compache saved",
        ". ".join(said) + ".",
        body,
        "The share of the bill compache took off, for the same conversations or tasks without and with it.",
        "Billed by the provider. Chat bills are per 1,000 messages, agent bills per task or session.",
    )


FIGURES = {
    "headline": ("headline.svg", "live.json", headline),
    "growth": ("chat-growth.svg", "chat-growth.json", growth),
    "keep": ("fit-keep.svg", "keep.json", keep),
    "requests": ("requests.svg", "requests.json", requests),
    "breaks": ("breaks-cost.svg", "compare.json", breaks),
    "agents": ("agents-cost.svg", "agents.json", agents),
    "sessions": ("agents-live.svg", "agents-live.json", sessions),
    "thread": ("thread-dependencies.svg", "thread.json", thread),
    "openclaw": ("openclaw-cost.svg", "openclaw.json", openclaw),
    "preview": ("preview.svg", "openclaw.json", preview),
    "live": ("live-cost.svg", "live.json", live),
    "compare": ("compare-cost.svg", "compare.json", compare),
    "tools": ("compare-live.svg", "compare-live.json", tools),
    "workflow": ("workflow.svg", None, workflow),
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
