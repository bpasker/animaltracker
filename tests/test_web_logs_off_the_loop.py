"""Reading the logs does not hold up the cameras, or read without limit.

The journal's JSON and the log file were parsed on the event loop: 20,000
entries stopped everything else for a quarter of a second, and a custom range
had no limit at all while the Monitor asked again every 5 s.
"""
import asyncio
import json
import threading

import pytest

from animaltracker import web
from animaltracker.web import CUSTOM_RANGE_MAX_ENTRIES, WebServer

BASE_US = 1_789_000_000_000_000
RANGE = {"start": "2026-09-10T00:00", "end": "2026-09-11T00:00"}


class Req:
    def __init__(self, **query):
        self.query = query
        self.match_info = {}


@pytest.fixture
def server(tmp_path):
    return WebServer({}, tmp_path, tmp_path / "logs", port=0)


def journal(monkeypatch, lines, fail_with_grep=False):
    """journalctl stand-in that gives its lines newest first, as --reverse does."""
    calls = []

    async def fake_exec(*argv, **kw):
        calls.append(list(argv))

        class Proc:
            returncode = 0

            async def communicate(self):
                if fail_with_grep and "--grep" in argv:
                    self.returncode = 1
                    return b"", b"no pattern matching"
                out = [json.dumps({"__REALTIME_TIMESTAMP": str(ts), "PRIORITY": "6", "MESSAGE": msg})
                       for ts, msg in reversed(lines)]
                return "\n".join(out).encode(), b""
        return Proc()
    monkeypatch.setattr(web.asyncio, "create_subprocess_exec", fake_exec)
    return calls


def test_both_sources_are_parsed_on_another_thread(server, monkeypatch):
    server.logs_root.mkdir(exist_ok=True)
    (server.logs_root / "animaltracker.log").write_text(
        "[2026-09-10 12:00:00,000] INFO animaltracker.pipeline: from the file\n", encoding="utf-8")
    journal(monkeypatch, [(BASE_US, "INFO animaltracker.pipeline: from the journal")])
    threads = {}
    real = web._classify_log_line

    def classify(line, *a):
        threads[line.rsplit(" ", 1)[1]] = threading.current_thread()
        return real(line, *a)
    monkeypatch.setattr(web, "_classify_log_line", classify)

    body = json.loads(asyncio.run(server.handle_get_logs(Req(**RANGE))).body)

    assert {e["message"] for e in body["logs"]} == {"from the file", "from the journal"}
    assert set(threads) == {"file", "journal"}
    assert threading.main_thread() not in threads.values()


def test_a_custom_range_reads_a_limited_number_of_the_newest_entries(server, monkeypatch):
    calls = journal(monkeypatch, [(BASE_US, "INFO animaltracker.pipeline: x")], fail_with_grep=True)

    asyncio.run(server.handle_get_logs(Req(type="tracking", **RANGE)))

    assert len(calls) == 2, "with --grep, then without"
    for argv in calls:
        assert argv[argv.index("-n") + 1] == str(CUSTOM_RANGE_MAX_ENTRIES)
        # -n alone may keep the oldest of a window; which end depends on the version.
        assert "--reverse" in argv


def test_lines_logged_in_one_instant_keep_their_order(server, monkeypatch):
    """A traceback's lines can carry the same timestamp."""
    journal(monkeypatch, [(BASE_US, f"INFO animaltracker.pipeline: line {i}") for i in range(4)])

    body = json.loads(asyncio.run(server.handle_get_logs(Req())).body)

    assert [e["message"] for e in body["logs"]] == ["line 3", "line 2", "line 1", "line 0"]
