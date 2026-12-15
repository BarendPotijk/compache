#!/usr/bin/env python3
"""Coding agents on long tasks, with and without a tool between them and the model: cost and grade.

    python run.py play --agent claude --swe swe --session --env .env
    python run.py play --agent codex --tasks 1 2 3 --parts 4 --env .env
    python run.py report

Every arm gets the same agent, the same task (tasks.py, or swe.py with `--swe`) and the same model. What each call
cost is read off the provider's bill on its way back, and the work is graded by hidden tests.

  none        the agent as it is, with its own caching
  compache    compache's proxy as `compache wrap` starts it, learning from nothing
  learned     the same after `compache learn`, on the sessions of the first arm on other tasks
  headroom    Headroom's proxy with its defaults
  kompressor  OptScale Kompressor's proxy with the settings its package ships

The key is put in by the last server on the way, so neither the agent nor a tool is given it.
`--sandbox` is put ahead of every command of theirs.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import shlex
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import swe  # noqa: E402
import tasks  # noqa: E402

import compache  # noqa: E402
from compache import launch, stats  # noqa: E402
from compache.learn import Learner  # noqa: E402
from compache.live import Live  # noqa: E402
from compache.models import pricing  # noqa: E402
from compache.proxy import serve  # noqa: E402
from compache.threads import canonical_usage  # noqa: E402
from compache.transcripts import imported, pull  # noqa: E402

ARMS = ("none", "compache", "learned", "headroom", "kompressor")
# Kompressor 1.6.1's packaged settings, with an upstream for each of the two APIs the agents use.
KOMPRESSOR = """
[server]
listen = "127.0.0.1:{port}"
[engine]
mode = "recoverable"
max_ref_bytes = 1048576
[refs]
backend = "sqlite"
path = "{state}/refs.db"
[stats]
enabled = true
path = "{state}/stats.db"
[proxy]
retrieve_tool = "auto"
frozen_prefix = "marker"
cache_ttl = "default"
websocket_relay = true
[proxy.providers.anthropic]
retrieve_tool = "always"
frozen_prefix = "first_seen"
cache_ttl = "adaptive"
[proxy.providers.anthropic.engine]
enable_code_aware = false
min_elision_saving_chars = 4000
[[proxy.upstreams]]
name = "openai"
path_prefix = "/v1"
base_url = "{upstream}"
api_family = "openai"
forward_auth = true
[[proxy.upstreams]]
name = "anthropic"
path_prefix = "/v1/messages"
base_url = "{upstream}"
api_family = "anthropic"
forward_auth = true
"""


# -- the provider ------------------------------------------------------------


def secret(args) -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key and args.env:
        for line in Path(args.env).read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "OPENROUTER_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit("no OPENROUTER_API_KEY in the environment or with --env")
    return key


class Bill:
    """What the calls of one `play` command have cost, across all its runs, against its budget."""

    def __init__(self, budget: float):
        self.budget, self.spent, self.lock = budget, 0.0, threading.Lock()

    def add(self, cost: float) -> None:
        with self.lock:
            self.spent += cost


def provider(key: str, bill: Bill, log: Path) -> ThreadingHTTPServer:
    """A local server in front of OpenRouter that puts the key in and reads the bill.

    It logs each call's status, usage and cost to `log`, and answers 402 once the budget is spent."""
    context = ssl.create_default_context()
    if not context.get_ca_certs():
        context.load_verify_locations("/etc/ssl/cert.pem")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, status, body):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def handle_one(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if bill.spent >= bill.budget:
                row = {"at": round(time.time(), 2), "status": 402, "cost": 0}
                with bill.lock, open(log, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
                return self._send(402, b'{"error": {"message": "the budget is spent"}}')
            sent = None
            try:
                sent = json.loads(raw) if raw else None
            except ValueError:
                pass
            if isinstance(sent, dict) and "/" not in str(sent.get("model", "/")):
                # A tool may take the gateway's prefix off.
                name = str(sent["model"])
                maker = "anthropic/" if name.startswith("claude") else "openai/"
                sent["model"] = maker + name.replace("-5-5", "-5.5")
                raw = json.dumps(sent).encode()
            path = self.path if self.path.startswith("/v1") else "/v1" + self.path
            dropped = (
                "host",
                "authorization",
                "x-api-key",
                "content-length",
                "connection",
            )
            dropped += ("accept-encoding", "transfer-encoding", "content-encoding")
            head = {k: v for k, v in self.headers.items() if k.lower() not in dropped}
            head |= {
                "Authorization": f"Bearer {key}",
                "Accept-Encoding": "identity",
                "Content-Length": str(len(raw)),
            }
            begun = time.time()
            connection = http.client.HTTPSConnection(
                "openrouter.ai", timeout=300, context=context
            )
            connection.request(
                self.command, "/api" + path, body=raw or None, headers=head
            )
            answer = connection.getresponse()
            streams = "event-stream" in (answer.getheader("Content-Type") or "")
            self.send_response(answer.status)
            held = (
                "content-length",
                "transfer-encoding",
                "connection",
                "content-encoding",
            )
            for name, value in answer.getheaders():
                if name.lower() not in held:
                    self.send_header(name, value)
            # An agent may hang up before a reply is through: Codex does as soon as it has read the
            # last event. The provider bills the call all the same, so the reply is read to its end
            # and counted, whoever is still listening.
            got, gone = b"", False

            def pass_on(send, *data) -> None:
                nonlocal gone
                if not gone:
                    try:
                        send(*data)
                        self.wfile.flush()
                    except OSError:
                        gone = self.close_connection = True

            if streams:
                self.send_header("Transfer-Encoding", "chunked")
                pass_on(self.end_headers)
                while chunk := answer.read1(65536):
                    got += chunk
                    pass_on(self.wfile.write, b"%x\r\n%s\r\n" % (len(chunk), chunk))
                pass_on(self.wfile.write, b"0\r\n\r\n")
            else:
                got = answer.read()
                self.send_header("Content-Length", str(len(got)))
                pass_on(self.end_headers)
                pass_on(self.wfile.write, got)
            connection.close()
            usage, error = _usage(got, streams), None
            bill.add(usage.get("cost") or 0)
            if answer.status >= 400:
                error = got[:300].decode("utf-8", "replace")
            row = {
                "at": round(begun, 2),
                "seconds": round(time.time() - begun, 2),
                "path": self.path.split("?")[0],
                "status": answer.status,
                "cost": usage.get("cost") or 0,
                "usage": canonical_usage(usage),
                "limit": (sent or {}).get("max_tokens")
                if isinstance(sent, dict)
                else None,
                **({"error": error} if error else {}),
            }
            with bill.lock, open(log, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")

        def do_POST(self):
            try:
                self.handle_one()
            except (OSError, http.client.HTTPException) as error:
                # No reply was read to its end: the provider could not be reached or broke off, or
                # the agent left before it had asked. What was billed, if anything, is not known,
                # and nothing is counted.
                self.close_connection = True
                row = {
                    "at": round(time.time(), 2),
                    "path": self.path.split("?")[0],
                    "status": 599,
                    "cost": 0,
                    "error": str(error) or type(error).__name__,
                }
                with bill.lock, open(log, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")

        do_GET = do_POST

    class Server(ThreadingHTTPServer):
        daemon_threads = True

        def handle_error(self, request, client_address):
            pass

    return started(Server(("127.0.0.1", 0), Handler))


def _usage(got: bytes, streams: bool) -> dict:
    """The usage of a reply, whole or streamed, in any of the APIs."""
    found: dict = {}

    def look(data):
        for part in (data, data.get("response"), data.get("message")):
            if isinstance(part, dict) and isinstance(part.get("usage"), dict):
                found.update({k: v for k, v in part["usage"].items() if v is not None})

    lines = got.decode("utf-8", "replace").splitlines() if streams else []
    for text in [line[5:] for line in lines if line.startswith("data:")] or [got]:
        try:
            data = json.loads(text)
        except ValueError:
            continue
        if isinstance(data, dict):
            look(data)
    return found


def started(server: ThreadingHTTPServer) -> ThreadingHTTPServer:
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def at(server) -> str:
    return f"http://127.0.0.1:{server.server_address[1]}"


# -- what it starts -------------------------------------------------------------

# Agents and tools run in sessions of their own: neither Ctrl-C nor the runner's end reaches them.
# Every one is noted here until its process group is ended, so that `play` ends what is left on its
# way out, whatever that way is.
GRACE_SECONDS = 5.0
_GROUPS: set[subprocess.Popen] = set()
_LOCK = threading.Lock()
_STOPPING = threading.Event()


def _keep(running: subprocess.Popen) -> subprocess.Popen:
    """Note a process started in a session of its own. Once `play` is stopping, end it instead."""
    with _LOCK:
        _GROUPS.add(running)
    if _STOPPING.is_set():
        _end(running)
        raise RuntimeError("stopped: nothing more is started")
    return running


def _signal(group: int, number: int) -> None:
    try:
        os.killpg(group, number)
    except (ProcessLookupError, PermissionError):
        # The group is gone. macOS answers EPERM for a group that holds only zombies.
        pass


def _end(*running: subprocess.Popen, grace: float | None = None) -> None:
    """End the process groups of noted processes: SIGTERM, up to `grace` seconds for each leader to
    go (GRACE_SECONDS by default), then SIGKILL to what is left in each group, and reap the leaders.

    A group is ended once: after that its number may belong to another."""
    with _LOCK:
        mine = [r for r in running if r in _GROUPS]
        _GROUPS.difference_update(mine)
    for one in mine:
        _signal(one.pid, signal.SIGTERM)
    until = time.monotonic() + (GRACE_SECONDS if grace is None else grace)
    for one in mine:
        try:
            one.wait(max(0.0, until - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for one in mine:
        # What the leader started may outlive it in its group.
        _signal(one.pid, signal.SIGKILL)
        one.wait()


def _end_all() -> None:
    """End every process group that is noted and not ended yet."""
    with _LOCK:
        left = list(_GROUPS)
    _end(*left)


def _on_signals() -> dict:
    """Make SIGTERM and SIGHUP leave `play` as an exception does, so that its `finally` runs.

    Their default ends the runner at once and leaves the agents running. Returns the handlers
    they had."""
    if threading.current_thread() is not threading.main_thread():
        return {}

    def leave(number, frame):
        if not _STOPPING.is_set():
            raise SystemExit(128 + number)

    return {n: signal.signal(n, leave) for n in (signal.SIGTERM, signal.SIGHUP)}


# -- the tools ----------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def process(command: list[str], port: int, folder: Path, env: dict, tries: int = 900):
    """Start a tool in a process group of its own, and return it once `port` takes connections.

    A tool that does not listen after `tries` looks, or that exits, is ended and RuntimeError raised."""
    log = folder / "tool.log"
    with open(log, "wb") as out:
        running = _keep(
            subprocess.Popen(
                command,
                env={"PATH": "/usr/bin:/bin", "HOME": str(folder.resolve()), **env},
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
    for _ in range(tries):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return running
        except OSError:
            if running.poll() is not None:
                break
            time.sleep(0.1)
    _end(running)
    raise RuntimeError(f"it did not start: {log.read_text()[-800:]}")


def learn_from(args, which: str, learner: Learner) -> None:
    """Fit `learner` on the sessions the agent kept in the `none` arm's runs of other tasks."""
    kept = {"claude": ".claude/projects", "codex": ".codex/sessions"}[args.agent]
    for folder in sorted((Path(args.past or args.work) / "runs").iterdir()):
        sessions = folder / "home" / kept
        if folder.name.startswith(f"{args.agent}-none-") and sessions.is_dir():
            if f"-none-{which}-" not in folder.name:
                imported(learner.folder, args.agent, sessions, days=365)
    learner.refit(wait=True)
    if not learner.fitted:
        raise RuntimeError("too few sessions of other tasks to learn from")


class Between:
    """What stands between the agent and the provider in one arm: where it listens, and how to end it."""

    def __init__(self, arm: str, upstream: str, folder: Path, args, which: str):
        self.base, self.process, self.server, self.live = upstream, None, None, None
        self.folder = folder
        sandbox, port = shlex.split(args.sandbox), free_port()
        if arm in ("compache", "learned"):
            learner = Learner(folder / "compache")
            if arm == "learned":
                learn_from(args, which, learner)
            self.live = Live(learn=learner)
            self.server = started(serve(self.live, port=0, upstream=upstream))
            self.base = at(self.server)
        elif arm == "headroom":
            command = [*shlex.split(args.headroom), "proxy", "--port", str(port)]
            self.process = process(
                [*sandbox, *command, "--no-rate-limit"],
                port,
                folder,
                {
                    "ANTHROPIC_TARGET_API_URL": upstream,
                    "OPENAI_TARGET_API_URL": upstream,
                    "HF_HUB_OFFLINE": "1",
                    "HEADROOM_TELEMETRY": "off",
                    "DO_NOT_TRACK": "1",
                    **({"HF_HOME": args.hf_home} if args.hf_home else {}),
                },
            )
            self.base = f"http://127.0.0.1:{port}"
        elif arm == "kompressor":
            config = folder / "kompressor.toml"
            config.write_text(
                KOMPRESSOR.format(port=port, state=folder.resolve(), upstream=upstream)
            )
            command = shlex.split(args.kompressor)
            self.process = process(
                [*sandbox, *command, "serve", "--proxy", "--config", str(config)],
                port,
                folder,
                {},
            )
            self.base = f"http://127.0.0.1:{port}"

    def end(self) -> dict:
        """Stop it. For compache's arms, return its stats, its estimate without it, and the recipes."""
        if self.process is not None:
            _end(self.process)
        if self.server is not None:
            if self.live.pinger is not None:
                self.live.pinger.stop()
            self.server.shutdown()
            self.server.server_close()
            found = stats.savings(self.folder / "compache")
            policies = self.live.learner._policies.values()
            recipes = [asdict(p.recipe) for p in policies if p is not None]
            return {
                "stats": self.live.stats,
                "estimate": found["without"],
                "recipes": recipes,
            }
        return {}


# -- the agents ---------------------------------------------------------------


def command(args, base: str, prompt: str, again: bool, home: Path) -> tuple[list, dict]:
    """An agent's command line and its environment."""
    env = {
        "HOME": str(home),
        "PATH": f"{args.path}:/usr/bin:/bin" if args.path else os.environ["PATH"],
        "TMPDIR": str(home / "tmp"),
        "TERM": "dumb",
        "LANG": "en_US.UTF-8",
        "ANTHROPIC_API_KEY": "none",
        "OPENAI_API_KEY": "none",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_ERROR_REPORTING": "1",
        "DISABLE_AUTOUPDATER": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }
    if args.agent == "claude":
        model = args.model or "anthropic/claude-haiku-5.5"
        for name in ("MODEL", "SMALL_FAST_MODEL", "DEFAULT_HAIKU_MODEL"):
            env[f"ANTHROPIC_{name}"] = model
        env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model
        env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model
        env["CLAUDE_CONFIG_DIR"] = str(home / ".claude")
        words = ["-p", prompt, "--dangerously-skip-permissions"]
        words += ["--output-format", "json", "--max-turns", str(args.turns)]
        words += ["--continue"] if again else []
    else:
        env["CODEX_HOME"] = str(home / ".codex")
        (home / ".codex").mkdir(parents=True, exist_ok=True)
        words = ["exec", *(["resume", "--last"] if again else [])]
        words += ["--skip-git-repo-check", "--dangerously-bypass-approvals-and-sandbox"]
        words += ["-m", args.model or "openai/gpt-6-luna"]
        words += ["-c", "model_reasoning_effort=low", "--json", prompt]
    changes, ahead, _ = launch.prepared(launch.AGENTS[args.agent], base, env)
    return [args.agent, *ahead, *words], {**env, **changes}


# What follows the corrections in a long session.
EXTRA = (
    "Now write a test file `more_<module>.py` for each of {0}: at least ten unittest cases a module, read "
    "off its section in SPEC.md, its edge cases first. Run them, and correct the module where one shows "
    "that it still departs from SPEC.md. Reply with the single word DONE."
)
REVIEW = (
    "Read SPEC.md once more, and for each of {0} say in one line which edge case of its section is the "
    "easiest to get wrong. Run `python3 -m unittest -v` and correct what fails."
)
GUIDE = (
    "Write docs/<module>.md for each of {0}: every rule of its section with an example call and what it "
    "returns. Run every example and print what it returns, and correct the page where it says otherwise. "
    "Reply with the single word DONE."
)
RANDOM = (
    "For each of {0}, write a file `random_<module>.py` that checks it on 200 random inputs against a "
    "second, plain implementation of its section that you write in the test file. Run them, and where the "
    "two differ, read the section again and correct the one that is wrong. Reply with the single word DONE."
)


def inside(folder: Path) -> list[int]:
    """The PIDs of the processes whose working directory is in `folder`."""
    if Path("/proc/self/cwd").exists():
        said = [(p.name, _link(p / "cwd")) for p in Path("/proc").glob("[0-9]*")]
        return [int(pid) for pid, at in said if Path(at).is_relative_to(folder)]
    said = subprocess.run(
        ["lsof", "-a", "-d", "cwd", "-Fpn"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ).stdout
    found, pid = [], 0
    for line in said.splitlines():
        if line.startswith("p"):
            pid = int(line[1:])
        elif line.startswith("n") and Path(line[1:]).is_relative_to(folder):
            found.append(pid)
    return found


def _link(path: Path) -> str:
    try:
        return os.readlink(path)
    except OSError:
        return "/"


def sweep(folder: Path, over: int = 0, but: int = 0) -> None:
    """Kill the processes working in `folder`, except `but`: all, or with `over`, those above `over` MB.

    An agent's test runs outlive it, for hours and with gigabytes."""
    pids = [pid for pid in inside(folder) if pid != but]
    if over and pids:
        listed = ",".join(map(str, pids))
        said = subprocess.run(
            ["ps", "-o", "pid=,rss=", "-p", listed], stdout=subprocess.PIPE, text=True
        ).stdout
        sizes = [line.split() for line in said.splitlines()]
        pids = [int(pid) for pid, rss in sizes if int(rss) > over * 1024]
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def wait(running, folder: Path, limit: float, over: int):
    """Wait up to `limit` seconds for an agent's prompt, killing what it starts above `over` MB.

    Returns its exit code, or "timeout" once its process group is killed."""
    until = time.time() + limit
    while time.time() < until:
        try:
            return running.wait(min(5, max(0.1, until - time.time())))
        except subprocess.TimeoutExpired:
            sweep(folder, over, but=running.pid)
    _end(running, grace=0)
    return "timeout"


class Repository:
    """A generated task (tasks.py), in one prompt, in several, or as a long session."""

    def __init__(self, seed: int, modules: int, long: bool = False):
        self.name, self.seed, self.modules = str(seed), seed, modules
        self.long = long
        self.hidden: dict = {}

    def make(self, tree: Path) -> None:
        self.hidden = tasks.make(tree, self.seed, self.modules)

    def prompts(self, parts: int) -> list[str]:
        names = sorted(self.hidden)
        if self.long:
            parts = -(-len(names) // 3)
        if parts == 1:
            return [tasks.PROMPT]
        size = -(-len(names) // parts)
        groups = [names[i : i + size] for i in range(0, len(names), size)]
        first = tasks.PROMPT.replace(
            "When every module does",
            "Leave the others for later. When every one of these does",
        )
        said = [f"{first} Start with {', '.join(groups[0])}."]
        said += [f"Now go on with {', '.join(g)}." for g in groups[1:]]
        if self.long:
            # The same modules again, from other sides.
            for ask in (EXTRA, REVIEW, GUIDE, RANDOM):
                halves = (names[: len(names) // 2], names[len(names) // 2 :])
                said += [ask.format(", ".join(half)) for half in halves]
        return said

    def grade(self, tree: Path) -> dict:
        return tasks.grade(tree, self.hidden)


def task_of(args, name: str):
    """The task a name stands for: with `--swe` an issue, a session or a day, else a seed."""
    if args.swe:
        kind = swe.Day if args.day else swe.Session if args.session else swe.Issue
        return kind(Path(args.swe), name)
    return Repository(int(name), args.modules, args.long)


def play_one(args, arm: str, which: str, repeat: int, key: str, bill: Bill) -> dict:
    """Play one task through one arm, grade it, and add the result to `results.jsonl`."""
    work, asked = Path(args.work).resolve(), task_of(args, which)
    name = f"{args.agent}-{arm}-{which}-{repeat}" + (
        f"-p{args.parts}" if args.parts > 1 else ""
    )
    folder = work / "runs" / name
    home, task, first = folder / "home", folder / "task", 0
    if args.resume and task.is_dir():
        # It was broken off. The prompt that was under way is given again.
        first = max(0, len(list(folder.glob("out-*.txt"))) - 1)
        with tempfile.TemporaryDirectory() as other:
            asked.make(Path(other) / "task")
    else:
        shutil.rmtree(folder, ignore_errors=True)
        (home / "tmp").mkdir(parents=True)
        asked.make(task)
        for words in (["init", "-q"], ["add", "-A"]):
            subprocess.run(["git", *words], cwd=task, check=True)
        who = ["-c", "user.email=a@b", "-c", "user.name=a"]
        subprocess.run(["git", *who, "commit", "-qm", "task"], cwd=task, check=True)
    log = folder / "provider.jsonl"
    server = provider(key, bill, log)
    between = None
    status, begun, said, pauses = None, time.time(), [], args.pause
    try:
        between = Between(arm, at(server), folder, args, which)
        for k, prompt in enumerate(asked.prompts(args.parts)):
            if k < first:
                continue
            if k:
                _STOPPING.wait(pauses[(k - 1) % len(pauses)])
            if _STOPPING.is_set():
                raise RuntimeError(f"stopped before prompt {k}")
            words, env = command(args, between.base, prompt, k > 0, home)
            with open(folder / f"out-{k}.txt", "wb") as out:
                running = _keep(
                    subprocess.Popen(
                        [*shlex.split(args.sandbox), *words],
                        cwd=task,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=out,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                )
                status = wait(running, folder.resolve(), args.limit, args.memory)
                _end(running)
                sweep(folder.resolve())
            said.append(
                (folder / f"out-{k}.txt").read_bytes()[-300:].decode("utf-8", "replace")
            )
            with open(folder / "prompts.jsonl", "a", encoding="utf-8") as stream:
                ended = {"prompt": k, "until": round(time.time(), 2), "status": status}
                stream.write(json.dumps(ended) + "\n")
        if _STOPPING.is_set():
            # Broken off: not graded and not recorded, so that `--resume` gives the prompt again.
            raise RuntimeError("stopped before grading")
    finally:
        told = between.end() if between is not None else {}
        server.shutdown()
        server.server_close()
        sweep(folder.resolve())
    rows = (
        [json.loads(line) for line in log.read_text().splitlines()]
        if log.exists()
        else []
    )
    billed = [r for r in rows if r.get("usage")]
    result = {
        "agent": args.agent,
        "arm": arm,
        "task": which,
        "repeat": repeat,
        "parts": args.parts,
        "long": args.long,
        "pause": args.pause
        if args.parts > 1 or args.session or args.long or args.day
        else [],
        "status": status,
        "seconds": round(time.time() - begun, 1),
        "cost": sum(r["cost"] for r in rows if r.get("cost")),
        "calls": len(billed),
        "errors": sum(r["status"] >= 400 for r in rows),
        "input": sum(r["usage"]["input"] for r in billed),
        "cache_read": sum(r["usage"]["cache_read"] for r in billed),
        "cache_write": sum(r["usage"]["cache_write"] for r in billed),
        "output": sum(r["usage"]["output"] for r in billed),
        "largest": max((r["usage"]["input"] for r in billed), default=0),
        **asked.grade(task),
        **told,
        "said": said[-1][-160:] if said else "",
    }
    if args.swe:
        # A tree of sympy is large. What the agent changed in it is enough to keep.
        shutil.rmtree(task, ignore_errors=True)
    with bill.lock, open(work / "results.jsonl", "a", encoding="utf-8") as stream:
        stream.write(json.dumps(result) + "\n")
    print(
        f"{name}: {result['right']} of {result['of']}, {result['calls']} calls, "
        f"${result['cost']:.4f}, {result['seconds']:.0f} s, {result['status']}, "
        f"{result['errors']} errors, spent ${bill.spent:.3f}",
        flush=True,
    )
    return result


def play(args):
    Path(args.work).mkdir(parents=True, exist_ok=True)
    key, bill = secret(args), Bill(args.budget)
    names = args.tasks or ["1"]
    if args.swe and not args.tasks:
        root = Path(args.swe)
        names = (
            list(json.loads((root / "sessions.json").read_text()))
            if args.session
            else swe.issues(root)
        )
    jobs = [
        (arm, name, repeat)
        for repeat in range(args.repeats)
        for name in names
        for arm in args.arms
    ]
    done = set()
    results = Path(args.work) / "results.jsonl"
    if results.exists():
        for line in results.read_text().splitlines():
            r = json.loads(line)
            if r["agent"] == args.agent and r["parts"] == args.parts:
                done.add((r["arm"], r["task"], r["repeat"]))
    jobs = [job for job in jobs if job not in done]
    # In an order shuffled with a fixed seed, so that no arm is always first.
    random.Random(7).shuffle(jobs)
    _STOPPING.clear()
    handlers = _on_signals()
    pool = ThreadPoolExecutor(args.workers)
    try:
        for made in [pool.submit(play_one, args, *job, key, bill) for job in jobs]:
            try:
                made.result()
            except Exception as error:
                print(f"a run failed: {error!r}", flush=True)
    finally:
        # Whatever the way out, Ctrl-C and SIGTERM included: the queued runs are dropped, no run
        # starts anything more, and every agent and tool still running is ended before the runs
        # under way are waited for.
        _STOPPING.set()
        pool.shutdown(wait=False, cancel_futures=True)
        _end_all()
        pool.shutdown(wait=True)
        for number, handler in handlers.items():
            signal.signal(number, signal.SIG_DFL if handler is None else handler)


# -- report ---------------------------------------------------------------------


def curve(folder: Path) -> list[float]:
    """What a run had cost after each of its prompts, as far as the budget went."""

    def rows(name):
        return [json.loads(line) for line in (folder / name).read_text().splitlines()]

    ended = {row["prompt"]: row["until"] for row in rows("prompts.jsonl")}
    calls, found = [r for r in rows("provider.jsonl") if "at" in r], []
    for k in sorted(ended):
        mine = [r for r in calls if r["at"] <= ended[k]]
        if any(r["status"] == 402 for r in mine):
            break
        found.append(round(sum(r["cost"] for r in mine), 4))
    return found


def report(args):
    rows = [
        json.loads(line) | {"work": work}
        for work in args.work
        for line in (Path(work) / "results.jsonl").read_text().splitlines()
    ]
    if args.figure:
        panels: dict[str, list] = {}
        for r in rows:
            name = f"{r['agent']}-{r['arm']}-{r['task']}-{r['repeat']}"
            panels.setdefault(Path(r["work"]).name, []).append(
                {
                    **{k: r[k] for k in ("arm", "repeat", "right", "of", "largest")},
                    "curve": curve(Path(r["work"]) / "runs" / name),
                }
            )
        Path(args.figure).write_text(json.dumps(panels, indent=1) + "\n", "utf-8")
    for agent in sorted({r["agent"] for r in rows}):
        for parts in sorted({r["parts"] for r in rows}):
            mine = [r for r in rows if r["agent"] == agent and r["parts"] == parts]
            if not mine:
                continue
            print(f"\n{agent}, {parts} part{'s' if parts > 1 else ''}")
            base = {(r["task"], r["repeat"]): r for r in mine if r["arm"] == "none"}
            print(
                "arm          runs    cost   vs none  right        calls  largest  minutes"
            )
            for arm in ARMS:
                some = [r for r in mine if r["arm"] == arm]
                if not some:
                    continue
                pairs = [
                    (r["cost"], base[r["task"], r["repeat"]]["cost"])
                    for r in some
                    if (r["task"], r["repeat"]) in base
                ]
                change = (
                    f"{sum(a for a, _ in pairs) / sum(b for _, b in pairs) - 1:+.0%}"
                    if pairs
                    else ""
                )
                right, of = sum(r["right"] for r in some), sum(r["of"] for r in some)
                print(
                    f"{arm:12} {len(some):4} ${mean(r['cost'] for r in some):.4f} {change:>8}  "
                    f"{right:3} of {of:3} {right / of:4.0%} {mean(r['calls'] for r in some):6.1f} "
                    f"{mean(r['largest'] for r in some):8,.0f} {mean(r['seconds'] for r in some) / 60:8.1f}"
                )


def priced(args):
    """What the sessions of the first arm would have cost under compache: the same calls, modeled."""
    model = {"claude": "claude-haiku-5-5", "codex": "gpt-6-luna"}[args.agent]
    kept = {"claude": ".claude/projects", "codex": ".codex/sessions"}[args.agent]
    threads: dict[str, list] = {}
    for folder in sorted((Path(args.work) / "runs").iterdir()):
        sessions = folder / "home" / kept
        if folder.name.startswith(f"{args.agent}-none-") and sessions.is_dir():
            task = folder.name.split("-none-")[1].rsplit("-", 1)[0]
            for row in pull(args.agent, sessions, days=365)[0]:
                threads.setdefault(task, []).append(row)
    default = compache.default_policy(model, agent=True)
    paid = [0.0, 0.0, 0.0]
    for task, rows in threads.items():
        others = [r for name, some in threads.items() if name != task for r in some]
        fitted = compache.fit(others, model=model, agent=True)
        found = [compache.replay(policy, rows) for policy in (default, fitted)]
        for k, cost in enumerate(
            [found[0]["keep_everything_cost"], *(f["policy_cost"] for f in found)]
        ):
            paid[k] += cost
        whole = found[0]["keep_everything_cost"]
        print(
            f"{task}: {found[0]['calls']} calls, as compache starts "
            f"{1 - found[0]['policy_cost'] / whole:.0%} less, learned on the others "
            f"{1 - found[1]['policy_cost'] / whole:.0%} less, {fitted.recipe}"
        )
    unit = pricing(model)["input_price_per_million"] / 1e6
    print(
        f"all: ${paid[0] * unit:.4f} whole, as it starts {1 - paid[1] / paid[0]:.0%} less, "
        f"learned {1 - paid[2] / paid[0]:.0%} less"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("play")
    sub.add_argument("--agent", choices=["claude", "codex"], default="claude")
    sub.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    sub.add_argument("--swe", help="The folder of swe.py, for issues instead of seeds")
    sub.add_argument("--tasks", nargs="+", help="Seeds, or names of issues")
    sub.add_argument("--repeats", type=int, default=1)
    sub.add_argument("--modules", type=int, default=14)
    sub.add_argument("--parts", type=int, default=1, help="Prompts a task is given in")
    sub.add_argument(
        "--session", action="store_true", help="Sessions of several issues"
    )
    sub.add_argument(
        "--day", action="store_true", help="All sessions in one conversation"
    )
    sub.add_argument(
        "--long", action="store_true", help="A long session on a generated task"
    )
    sub.add_argument(
        "--pause",
        type=float,
        nargs="+",
        default=[60, 20, 420, 120, 780, 30, 330],
        help="Seconds before each prompt after the first, over and over",
    )
    sub.add_argument(
        "--resume", action="store_true", help="Go on with runs that were broken off"
    )
    sub.add_argument("--model")
    sub.add_argument("--env", help="A file of NAME=value lines with OPENROUTER_API_KEY")
    sub.add_argument(
        "--budget", type=float, default=1.0, help="Dollars for this command"
    )
    sub.add_argument(
        "--workers", type=int, default=1, help="Runs at a time. Each wants 1 to 2 GB"
    )
    sub.add_argument(
        "--memory", type=int, default=1200, help="Most megabytes of a process it starts"
    )
    sub.add_argument("--turns", type=int, default=150, help="Most turns of an agent")
    sub.add_argument(
        "--limit", type=float, default=900, help="Most seconds of a prompt"
    )
    sub.add_argument("--sandbox", default="", help="Put ahead of what is under test")
    sub.add_argument("--path", default="", help="Where the agents are")
    sub.add_argument("--headroom", default="headroom")
    sub.add_argument("--hf-home", default="")
    sub.add_argument("--kompressor", default="kompressor")
    sub.add_argument("--work", default="agents-out")
    sub.add_argument(
        "--past", help="The folder whose sessions `learned` learns from, if another"
    )
    sub = commands.add_parser("report")
    sub.add_argument("--work", nargs="+", default=["agents-out"])
    sub.add_argument(
        "--figure", help="Write what each run had cost by prompt to this file"
    )
    sub = commands.add_parser("priced")
    sub.add_argument("--agent", choices=["claude", "codex"], default="claude")
    sub.add_argument("--work", default="agents-out")
    args = parser.parse_args(argv)
    {"play": play, "report": report, "priced": priced}[args.command](args)


if __name__ == "__main__":
    main()
