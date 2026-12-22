"""What an archive scan costs, and who shares one.

The scan listed a clip's whole directory again for every clip in it, so a busy
day's directory was listed hundreds of times, seconds of work over NFS. Its
result was stamped with the time the scan *began*, so once a scan took longer
than the cache's 3 s nothing was ever served from the cache, and the requests a
page sends together each ran a scan of their own, each holding one of the
threads the cameras read on. A scan under way when a clip was deleted put the
deleted clip back into the cache.
"""
import asyncio
import collections
import json
import logging
import os
import threading
import time

import pytest

from animaltracker import web as web_mod
from animaltracker.web import WebServer

DAY = "cam1/2026/09/07"


class Req:
    def __init__(self, date=None, **query):
        self.headers = {}
        self.query = query
        self.match_info = {"date": date}


@pytest.fixture
def server(tmp_path):
    return WebServer({}, tmp_path, tmp_path / "logs", port=0)


def write(server, rel, data=b"x"):
    path = server.storage_root / "clips" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class CountingScan:
    """Replaces the scan with one that can be held open, and counts itself."""

    def __init__(self, server, hold=0.0):
        self.real = server._scan_recordings
        self.hold = hold
        self.calls = 0
        self.started = threading.Event()
        self.release = None
        server._scan_recordings = self

    def __call__(self):
        self.calls += 1
        clips = self.real()
        self.started.set()
        if self.release is not None:
            assert self.release.wait(5)
        time.sleep(self.hold)
        return clips


# --- the listing ------------------------------------------------------------

def test_each_directory_is_listed_once(server, monkeypatch):
    for i in range(20):
        write(server, f"{DAY}/17887927{i:02d}_bird.mp4")
        write(server, f"{DAY}/17887927{i:02d}_bird_thumb_bird_t0.jpg")
    listed = collections.Counter()
    for name in ("scandir", "listdir"):
        real = getattr(os, name)

        def spy(path=".", real=real):
            listed[os.fspath(path)] += 1
            return real(path)
        monkeypatch.setattr(os, name, spy)

    clips = server._scan_recordings()

    assert len(clips) == 20 and all(len(c["thumbnails"]) == 1 for c in clips)
    assert listed[str(server.storage_root / "clips" / DAY)] == 1


@pytest.mark.parametrize("error, warnings", [
    (FileNotFoundError(2, "No such file or directory"), 0),     # removed during the scan
    (OSError(116, "Stale file handle"), 1),
])
def test_a_directory_that_cannot_be_listed_costs_only_itself(server, monkeypatch, caplog, error, warnings):
    write(server, f"{DAY}/1788792747_bird.mp4")
    bad = write(server, "cam1/2026/09/06/1788700000_bird.mp4").parent
    real = os.scandir

    def scandir(path="."):
        if os.fspath(path) == str(bad):
            raise error
        return real(path)
    monkeypatch.setattr(os, "scandir", scandir)

    with caplog.at_level(logging.WARNING, logger="animaltracker.web"):
        clips = server._scan_recordings()

    assert [c["filename"] for c in clips] == ["1788792747_bird.mp4"]
    assert len(caplog.records) == warnings


# --- the cache ----------------------------------------------------------------

def test_a_scan_slower_than_the_ttl_is_still_served_from_the_cache(server, monkeypatch):
    monkeypatch.setattr(web_mod, "RECORDINGS_CACHE_TTL", 0.2)
    write(server, f"{DAY}/1788792747_bird.mp4")
    scan = CountingScan(server, hold=0.3)

    first = server._scan_recordings_cached()

    assert server._scan_recordings_cached() is first
    assert scan.calls == 1


def test_threads_asking_together_share_one_scan(server):
    write(server, f"{DAY}/1788792747_bird.mp4")
    scan = CountingScan(server, hold=0.1)
    threads = [threading.Thread(target=server._scan_recordings_cached) for _ in range(4)]

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert scan.calls == 1


def test_a_page_s_requests_share_one_scan_and_one_thread(server, monkeypatch):
    write(server, f"{DAY}/1788792747_bird.mp4")
    CountingScan(server, hold=0.1)
    entered = []
    cached = server._scan_recordings_cached
    monkeypatch.setattr(server, "_scan_recordings_cached", lambda: entered.append(1) or cached())

    async def page():
        return await asyncio.gather(
            server.handle_recordings_api(Req()), server.handle_visits_api(Req()),
            server.handle_visits_api(Req()), server.handle_recordings_api(Req(limit="5")))

    answers = asyncio.run(page())

    assert [a.status for a in answers] == [200] * 4
    assert json.loads(answers[0].body)["total"] == 1
    assert len(entered) == 1, "waiting requests must not each hold an executor thread"


def test_a_request_does_not_wait_forever_on_a_scan_that_failed(server):
    write(server, f"{DAY}/1788792747_bird.mp4")
    real, calls = server._scan_recordings, []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("Stale file handle")
        return real()
    server._scan_recordings = flaky

    async def both():
        with pytest.raises(OSError):
            await server.handle_recordings_api(Req())
        return await server.handle_recordings_api(Req())

    assert json.loads(asyncio.run(both()).body)["total"] == 1


# --- a change while a scan runs ---------------------------------------------------

def test_a_scan_that_began_before_a_delete_is_not_kept(server):
    doomed = write(server, f"{DAY}/1788792747_bird.mp4")
    scan = CountingScan(server)
    scan.release = threading.Event()
    reader = threading.Thread(target=server._recent_clips_for_monitor)
    reader.start()
    assert scan.started.wait(5)

    assert server._delete_file(f"{DAY}/{doomed.name}")[0] is True   # must not wait for the scan
    scan.release.set()
    reader.join(5)

    assert server._scan_recordings_cached() == []
    assert server._recent_clips_for_monitor() == []


def test_a_request_after_a_delete_does_not_get_the_scan_from_before_it(server):
    doomed = write(server, f"{DAY}/1788792747_bird.mp4")
    scan = CountingScan(server)
    scan.release = threading.Event()

    async def run():
        loop = asyncio.get_running_loop()
        before = asyncio.ensure_future(server.handle_recordings_api(Req()))
        assert await loop.run_in_executor(None, scan.started.wait, 5)
        server._delete_file(f"{DAY}/{doomed.name}")
        after = asyncio.ensure_future(server.handle_recordings_api(Req()))
        await asyncio.sleep(0.05)
        scan.release.set()
        return json.loads((await before).body), json.loads((await after).body)

    before, after = asyncio.run(run())

    assert before["total"] == 1, "asked before the delete"
    assert after["total"] == 0
