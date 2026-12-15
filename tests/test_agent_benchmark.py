"""The agent benchmark ends every process it starts, and reads the bill of every call.

Agents and tools run in sessions of their own, out of reach of Ctrl-C and of the runner's end.
These tests play harmless local processes in their place: one that ignores SIGTERM and has
started a child that ignores it too. The provider's bill is read by a server of the benchmark's
own, which here stands in front of a local server that streams a reply as the provider does.
"""

import http.client
import importlib.util
import json
import os
import shlex
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
AGENTS = ROOT / "benchmarks" / "agents"

# Other benchmarks have a `run` of their own: this one is loaded under a name of its own. Loading
# it puts its folder first on sys.path for its `swe` and `tasks`; the path is put back, so that
# another benchmark's `import run` still finds its own.
_path = list(sys.path)
_spec = importlib.util.spec_from_file_location("agents_run", AGENTS / "run.py")
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)
sys.path[:] = _path

# Stands in for an agent or a tool: ignores SIGTERM, starts a child that ignores it too, writes
# both PIDs to $HOME/pids once the child is ready, and listens where `--port` says.
FAKE = textwrap.dedent(
    """
    import os, signal, socket, subprocess, sys, time

    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen(
        [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
         " print('ready', flush=True); time.sleep(60)"],
        stdout=subprocess.PIPE,
    )
    child.stdout.readline()
    pids = os.path.join(os.environ["HOME"], "pids")
    with open(pids + ".part", "w") as out:
        out.write(f"{os.getpid()} {child.pid}")
    os.replace(pids + ".part", pids)
    if "--port" in sys.argv:
        listening = socket.socket()
        listening.bind(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])))
        listening.listen()
    time.sleep(60)
    """
)
# Runs `play` from the command line as a person would, its grace cut so that a test is quick.
DRIVER = textwrap.dedent(
    """
    import importlib.util, signal, sys

    signal.signal(signal.SIGINT, signal.default_int_handler)
    spec = importlib.util.spec_from_file_location("agents_run", sys.argv[1])
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    run.GRACE_SECONDS = 0.5
    run.main(sys.argv[2:])
    """
)


def alive(pid: int) -> bool:
    """Whether a process runs. A zombie counts as gone."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


def running(pids: list[int], within: float = 3.0) -> list[int]:
    """Those of `pids` still running after up to `within` seconds."""
    until = time.monotonic() + within
    while True:
        left = [pid for pid in pids if alive(pid)]
        if not left or time.monotonic() > until:
            return left
        time.sleep(0.05)


def written(path: Path, within: float = 10.0, driver=None, log=None) -> list[int]:
    """The PIDs a fake process wrote, once it has. `log` is what the runner said, for a failure."""
    until = time.monotonic() + within
    while not path.exists():
        if time.monotonic() > until or (
            driver is not None and driver.poll() is not None
        ):
            said = log.read_text(errors="replace") if log and log.exists() else ""
            raise AssertionError(f"no PIDs at {path} after {within:g} s\n{said}")
        time.sleep(0.05)
    return [int(pid) for pid in path.read_text().split()]


def kill(path: Path) -> None:
    """Kill what a fake process wrote down, its group included, if anything is left."""
    if not path.exists():
        return
    leader, *others = [int(pid) for pid in path.read_text().split()]
    for send in (
        lambda: os.killpg(leader, signal.SIGKILL),
        lambda: os.kill(leader, signal.SIGKILL),
    ):
        try:
            send()
        except OSError:
            pass
    for pid in others:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


@unittest.skipUnless(
    hasattr(os, "killpg"), "the benchmark runs agents in POSIX process groups"
)
class AgentBenchmarkProcessTests(unittest.TestCase):
    def setUp(self):
        made = tempfile.TemporaryDirectory()
        self.addCleanup(made.cleanup)
        self.folder = Path(made.name).resolve()
        self.fake = self.folder / "fake.py"
        self.fake.write_text(FAKE)
        self.env = {
            "HOME": str(self.folder),
            "COMPACHE_HOME": str(self.folder / "compache"),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        for patch in (
            mock.patch.dict(os.environ, self.env),
            mock.patch.object(run, "GRACE_SECONDS", 0.5),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        run._STOPPING.clear()
        # Last in, first out: whatever a failed test left behind is ended before the folder goes.
        self.addCleanup(run._end_all)

    def args(self, **changes) -> Namespace:
        given = {
            "work": str(self.folder / "work"),
            "agent": "claude",
            "swe": None,
            "session": False,
            "day": False,
            "long": False,
            "modules": 2,
            "parts": 1,
            "resume": False,
            "pause": [0.0],
            "limit": 60.0,
            "memory": 1200,
            "turns": 1,
            "model": None,
            "sandbox": "",
            "path": "",
            "headroom": "headroom",
            "hf_home": "",
            "kompressor": "kompressor",
            "past": None,
        }
        return Namespace(**(given | changes))

    def test_a_tool_that_never_listens_is_ended_with_what_it_started(self):
        self.addCleanup(kill, self.folder / "pids")
        command = [sys.executable, str(self.fake)]
        with self.assertRaisesRegex(RuntimeError, "did not start"):
            run.process(command, run.free_port(), self.folder, {}, tries=10)
        started = written(self.folder / "pids", within=0)
        self.assertEqual(running(started), [])

    def test_a_run_whose_tool_fails_to_start_shuts_its_provider_down(self):
        servers = []

        def provider(*given):
            server = real(*given)
            servers.append(server)
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            return server

        real = run.provider
        args = self.args(headroom=shlex.join([sys.executable, "-c", "pass"]))
        with mock.patch.object(run, "provider", provider):
            with self.assertRaisesRegex(RuntimeError, "did not start"):
                run.play_one(args, "headroom", "1", 0, "key", run.Bill(0.0))
        self.assertEqual(len(servers), 1)
        with self.assertRaises(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", servers[0].server_address[1]), 1)

    def test_ending_a_tool_kills_its_whole_group_when_it_ignores_sigterm(self):
        self.addCleanup(kill, self.folder / "pids")
        args = self.args(headroom=shlex.join([sys.executable, str(self.fake)]))
        between = run.Between("headroom", "http://127.0.0.1:9", self.folder, args, "1")
        started = written(self.folder / "pids")
        between.end()
        self.assertEqual(running(started), [])
        self.assertIsNotNone(between.process.returncode)

    def test_stopping_the_runner_ends_every_agent_and_what_it_started(self):
        driver_code = self.folder / "driver.py"
        driver_code.write_text(DRIVER)
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            with self.subTest(signal=number.name):
                work = self.folder / number.name
                pids = work / "runs" / "claude-none-1-0" / "home" / "pids"
                self.addCleanup(kill, pids)
                log = self.folder / f"{number.name}.log"
                said = open(log, "wb")
                self.addCleanup(said.close)
                driver = subprocess.Popen(
                    [sys.executable, str(driver_code), str(AGENTS / "run.py"), "play"]
                    + ["--agent", "claude", "--arms", "none", "--tasks", "1"]
                    + [
                        "--modules",
                        "2",
                        "--pause",
                        "0",
                        "--limit",
                        "60",
                        "--budget",
                        "0",
                    ]
                    + ["--sandbox", shlex.join([sys.executable, str(self.fake)])]
                    + ["--work", str(work)],
                    env={**os.environ, "OPENROUTER_API_KEY": "unused"},
                    stdin=subprocess.DEVNULL,
                    stdout=said,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                self.addCleanup(driver.wait)
                self.addCleanup(
                    lambda d=driver: d.poll() is None and os.killpg(d.pid, 9)
                )
                # A hosted runner can take a long time to start the runner and its provider.
                started = written(pids, within=90, driver=driver, log=log)
                driver.send_signal(number)
                driver.wait(timeout=15)
                self.assertEqual(running(started), [])
                # A run broken off is not recorded as done, so that `--resume` takes it up again.
                self.assertFalse((work / "results.jsonl").exists())


# A reply as the provider streams it: what the call cost comes with the last event.
USAGE = {
    "input_tokens": 18265,
    "input_tokens_details": {"cached_tokens": 16692},
    "output_tokens": 328,
    "cost": 0.00052747,
}
EVENTS = (
    {"type": "response.output_text.delta", "delta": "DONE"},
    {"type": "response.completed", "response": {"usage": USAGE}},
)
CALL = json.dumps({"model": "openai/gpt-6-luna", "stream": True}).encode()


class Upstream(BaseHTTPRequestHandler):
    """Stands in for the provider. It waits at the server's gates: with the call in hand before it
    answers, and with every event sent before it ends the reply."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        gates = self.server.gates
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        gates["asked"].set()
        gates["answer"].wait(10)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for event in EVENTS:
            data = b"data: %s\n\n" % json.dumps(event).encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()
        gates["end"].wait(10)
        self.wfile.write(b"0\r\n\r\n")


@unittest.skipUnless(
    hasattr(os, "killpg"), "the benchmark runs agents in POSIX process groups"
)
class AgentBenchmarkBillTests(unittest.TestCase):
    """The provider bills a call that it answered, whether or not the agent stayed for the reply."""

    def setUp(self):
        made = tempfile.TemporaryDirectory()
        self.addCleanup(made.cleanup)
        self.log = Path(made.name) / "provider.jsonl"
        self.gates = {name: threading.Event() for name in ("asked", "answer", "end")}
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        upstream.daemon_threads = True
        upstream.gates = self.gates
        port = upstream.server_address[1]
        patch = mock.patch.object(
            http.client,
            "HTTPSConnection",
            lambda host, timeout, context: http.client.HTTPConnection(
                "127.0.0.1", port, timeout=timeout
            ),
        )
        patch.start()
        self.addCleanup(patch.stop)
        self.bill = run.Bill(1.0)
        self.meter = run.provider("key", self.bill, self.log)
        for server in (run.started(upstream), self.meter):
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
        # Last in, first out: nothing waits at a gate while the servers shut down.
        self.addCleanup(lambda: [gate.set() for gate in self.gates.values()])

    def ask(self) -> socket.socket:
        """Send the call as an agent does, and return the connection its reply comes on."""
        client = socket.create_connection(self.meter.server_address, 10)
        client.sendall(
            b"POST /v1/responses HTTP/1.1\r\nHost: provider\r\n"
            b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
            % (len(CALL), CALL)
        )
        return client

    @staticmethod
    def hang_up(client: socket.socket) -> None:
        """Drop the connection at once, so that whatever is written to it next fails."""
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        client.close()

    def assert_billed(self, within: float = 10.0) -> None:
        """The call is on the bill once, with what the provider said it cost."""
        until = time.monotonic() + within
        while not (self.log.exists() and self.log.read_text().endswith("\n")):
            if time.monotonic() > until:
                raise AssertionError("the call was not logged")
            time.sleep(0.02)
        (row,) = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual(
            (row["status"], row.get("path"), row.get("cost")),
            (200, "/v1/responses", USAGE["cost"]),
        )
        self.assertEqual(
            row.get("usage"),
            {"input": 18265, "output": 328, "cache_read": 16692, "cache_write": 0},
        )
        self.assertEqual(self.bill.spent, USAGE["cost"])

    def test_a_reply_read_to_its_end_is_passed_on_whole_and_billed(self):
        for gate in ("answer", "end"):
            self.gates[gate].set()
        connection = http.client.HTTPConnection(*self.meter.server_address, timeout=10)
        self.addCleanup(connection.close)
        connection.request(
            "POST", "/v1/responses", CALL, {"Content-Type": "application/json"}
        )
        answer = connection.getresponse()
        lines = answer.read().decode().splitlines()
        self.assertEqual(answer.status, 200)
        self.assertEqual(
            [json.loads(line[5:]) for line in lines if line.startswith("data:")],
            list(EVENTS),
        )
        self.assert_billed()

    def test_an_agent_that_hangs_up_after_the_last_event_is_billed_all_the_same(self):
        # As Codex does: it drops the stream once it has read `response.completed`, ahead of the
        # end of the reply.
        self.gates["answer"].set()
        client = self.ask()
        read = b""
        while b"response.completed" not in read:
            more = client.recv(65536)
            self.assertTrue(more, "the reply ended before its last event")
            read += more
        self.hang_up(client)
        self.gates["end"].set()
        self.assert_billed()

    def test_an_agent_that_hangs_up_before_the_reply_is_billed_all_the_same(self):
        client = self.ask()
        self.assertTrue(self.gates["asked"].wait(10))
        self.hang_up(client)
        for gate in ("answer", "end"):
            self.gates[gate].set()
        self.assert_billed()


if __name__ == "__main__":
    unittest.main()
