"""A figure the Monitor could not read is null, never zero.

CPU, memory and the archive's disk were read in one try that answered all of
them with 0 when any failed. With the archive unreachable the page cleared its
disk alarm ("0%") and showed an idle host, at the moment something was wrong.
"""
import asyncio
import json
from types import SimpleNamespace

import psutil
import pytest

from animaltracker import web
from animaltracker.web import WebServer


class Req:
    query: dict = {}
    match_info: dict = {}


@pytest.fixture
def server(tmp_path):
    (tmp_path / "logs").mkdir()
    return WebServer({}, tmp_path / "storage", tmp_path / "logs", port=0)


def monitor(server):
    return json.loads(asyncio.run(server.handle_get_monitor_data(Req())).body)


DISK = ("disk_percent", "disk_used_gb", "disk_total_gb")
HOST = ("cpu_percent", "memory_percent", "memory_used_gb", "memory_total_gb")


def no_archive(monkeypatch, server):
    """The storage root stops answering; every other path still does."""
    real = psutil.disk_usage

    def disk_usage(path):
        if path == str(server.storage_root):
            raise OSError(116, "Stale file handle")
        return real(path)

    def same_filesystem(a, b):
        raise OSError(116, "Stale file handle")
    monkeypatch.setattr(psutil, "disk_usage", disk_usage)
    monkeypatch.setattr(web, "_same_filesystem", same_filesystem)


def test_an_unreadable_archive_leaves_cpu_and_memory(server, monkeypatch):
    no_archive(monkeypatch, server)

    system = monitor(server)["system"]

    assert [system[k] for k in DISK] == [None] * 3
    assert all(system[k] is not None for k in HOST) and system["memory_total_gb"] > 0


def test_an_unreadable_archive_leaves_the_disk_events_record_to(server, monkeypatch):
    """That disk is the one that fills while the archive is away."""
    no_archive(monkeypatch, server)

    assert monitor(server)["system"]["recording_disk"]["total_gb"] > 0


def test_unreadable_memory_leaves_the_disk(server, monkeypatch):
    def boom():
        raise RuntimeError("no /proc")
    monkeypatch.setattr(psutil, "virtual_memory", boom)

    system = monitor(server)["system"]

    assert [system[k] for k in HOST] == [None] * 4
    assert system["disk_total_gb"] > 0


def test_a_probe_that_fails_outright_reports_no_figures(server, monkeypatch):
    def boom():
        raise RuntimeError("boom")
    monkeypatch.setattr(server, "_monitor_host_stats", boom)

    system = monitor(server)["system"]

    assert [system[k] for k in HOST + DISK] == [None] * 7


# --- the pre-roll buffer ------------------------------------------------------

def camera(buffer):
    cam = SimpleNamespace(id="cam1", name="cam1", location="Yard", detect_enabled=True,
                          thresholds=SimpleNamespace(blur_threshold=0.0))
    return SimpleNamespace(camera=cam, latest_frame=object(), event_state=None,
                           tracking_enabled=False, clip_buffer=buffer, get_perf_stats=dict)


@pytest.mark.parametrize("extra, expected", [
    ({"capacity_seconds": 22.5004}, 22.5),    # 450 frames arriving at 20 a second
    ({}, 30),                                 # a buffer that does not say
])
def test_the_buffer_s_maximum_is_what_it_really_holds(server, extra, expected):
    server.workers = {"cam1": camera(SimpleNamespace(
        frame_count=450, max_frames=450, duration=22.5, max_seconds=30, **extra))}

    assert monitor(server)["cameras"][0]["buffer_max_seconds"] == expected
