#!/usr/bin/env python3
"""Does a keep-warm ping read and hold Gemini's cache? Live, through OpenRouter's Chat Completions.

    python benchmarks/live/gemini_pings.py --env .env --output benchmarks/live/gemini-pings.jsonl

A ping is a request that may say next to nothing: the conversation so far, a "." and an
output limit of one token. Three things are asked of the provider, each on a document of
its own so that no trial reads another's cache:

    repeat   the same request again with another output limit: is it read from the cache?
    follow   a turn, perhaps a ping, the next turn: does the next turn still read the cache?
    away     a turn, minutes away with a ping every three minutes or none, the next turn

One JSON line per request: what it was, when, and the usage that came back.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import ssl
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS = ("google/gemini-3.5-flash-lite", "google/gemini-3.1-flash-lite")
WORDS = (
    "ledger clause tenant harbour filing margin statute quarter invoice tariff "
    "covenant audit notice premium deposit charter vessel freight parcel survey"
).split()
QUESTION = "Name the first three words of the document."
NEXT = {"role": "user", "content": "And the last three words before 'End'?"}
PING = {"role": "user", "content": "."}


def key(env: Path | None) -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    for line in env.read_text("utf-8").splitlines() if env else ():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit("no OPENROUTER_API_KEY in the environment or the --env file")


def tls() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


class Run:
    def __init__(self, args):
        self.key, self.out, self.budget = key(args.env), args.output, args.budget
        self.backend, self.tokens, self.every = args.backend, args.tokens, args.every
        self.tls, self.lock, self.spent = tls(), threading.Lock(), 0.0

    def opening(self) -> list:
        """A question about a document nobody has sent before."""
        seed = uuid.uuid4().hex
        rng = random.Random(seed)
        body = " ".join(rng.choice(WORDS) for _ in range(self.tokens))
        document = f"Reference document {seed}.\n{body}\nEnd of the document."
        return [
            {"role": "system", "content": document},
            {"role": "user", "content": QUESTION},
        ]

    def ask(self, model, messages, limit, trial, step, started) -> str:
        """Send one request and write its row. Returns the reply's text, or a stand-in."""
        if self.spent > self.budget:
            raise SystemExit(f"stopped: more than ${self.budget:.2f} billed")
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": limit,
            "temperature": 0,
            "usage": {"include": True},
            # One backend, or the next request may land where nothing is cached.
            "provider": {"order": [self.backend], "allow_fallbacks": False},
        }
        request = urllib.request.Request(
            URL,
            json.dumps(body).encode(),
            {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        row = {"model": model, "trial": trial, "step": step, "limit": limit}
        try:
            with urllib.request.urlopen(
                request, timeout=120, context=self.tls
            ) as reply:
                got = json.loads(reply.read())
        except urllib.error.HTTPError as error:
            row["error"], got = f"{error.code}", {}
        usage = got.get("usage") or {}
        choice = (got.get("choices") or [{}])[0]
        row.update(
            at=round(time.time() - started, 1),
            prompt=usage.get("prompt_tokens"),
            cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            out=usage.get("completion_tokens"),
            cost=usage.get("cost"),
            finish=choice.get("finish_reason"),
        )
        with self.lock:
            self.spent += usage.get("cost") or 0.0
            with self.out.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
        return (choice.get("message") or {}).get(
            "content"
        ) or "The document lists terms."

    def repeat(self, model, n, limit):
        trial, started = f"repeat-{limit}-{n}", time.time()
        messages = self.opening()
        self.ask(model, messages, 64, trial, "first", started)
        time.sleep(6)
        self.ask(model, messages, limit, trial, "again", started)

    def follow(self, model, n, ping):
        trial, started = f"follow-ping{ping}-{n}", time.time()
        messages = self.opening()
        answer = self.ask(model, messages, 64, trial, "first", started)
        said = [*messages, {"role": "assistant", "content": answer}]
        time.sleep(6)
        if ping:
            self.ask(model, [*said, PING], ping, trial, "ping", started)
            time.sleep(6)
        self.ask(model, [*said, NEXT], 64, trial, "second", started)

    def away(self, model, n, minutes, ping=0):
        trial = f"away-{minutes}m-{'ping' + str(ping) if ping else 'none'}-{n}"
        started = time.time()
        messages = self.opening()
        answer = self.ask(model, messages, 64, trial, "first", started)
        said = [*messages, {"role": "assistant", "content": answer}]
        end = started + minutes * 60
        due = time.time() + self.every * 60
        while ping and due < end - 20:
            time.sleep(max(0, due - time.time()))
            self.ask(model, [*said, PING], ping, trial, "ping", started)
            due += self.every * 60
        time.sleep(max(0, end - time.time()))
        self.ask(model, [*said, NEXT], 64, trial, "second", started)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--env", type=Path, help="A file with an OPENROUTER_API_KEY line"
    )
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--backend", default="google-ai-studio")
    parser.add_argument("--tokens", type=int, default=9000, help="Words in a document")
    parser.add_argument("--every", type=float, default=3, help="Minutes between pings")
    parser.add_argument("--budget", type=float, default=2.0, help="Dollars")
    args = parser.parse_args(argv)
    run, jobs = Run(args), []
    for model in args.models:
        for n in range(3):
            jobs += [(run.repeat, (model, n, limit)) for limit in (64, 8, 1)]
            jobs += [(run.follow, (model, n, ping)) for ping in (0, 1, 8)]
        for n in range(2):
            jobs += [(run.away, (model, n, minutes)) for minutes in (2, 5, 10, 20)]
            jobs += [(run.away, (model, n, 20, ping)) for ping in (1, 8)]
    threads = []
    for job, given in jobs:
        thread = threading.Thread(target=job, args=given)
        thread.start()
        threads.append(thread)
        time.sleep(2)
    for thread in threads:
        thread.join()
    print(f"billed ${run.spent:.2f}, as far as usage was reported")


if __name__ == "__main__":
    main()
