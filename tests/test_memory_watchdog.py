"""The memory watchdog must judge what the service holds, not its file cache.

Background (2026-12-19): it compared the cgroup's ``memory.current`` with the
limits. That figure includes the file cache, which the kernel lets grow up to
MemoryHigh and drops on demand, so from 2026-11-06 to 11-12 production logged
42 "MEMORY DANGER ... expect cgroup OOM-kill" lines at cgroup=58.0G while the
process itself held 17.7 GB. The VM was kept at 72 GB on the strength of it.
"""
from __future__ import annotations

import asyncio
import configparser
import logging
from pathlib import Path

import pytest

from animaltracker import pipeline

GB = 1024 ** 3
MEMORY_CONF = (Path(__file__).resolve().parent.parent
               / "systemd/animaltracker.service.d/memory.conf")


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A fake cgroup and /proc/self/status; returns the reading they give."""
    def build(rss, cache, high="max", ceiling="max", host=72, other=0.1, shmem=0.0):
        def size(value):
            return "max" if value == "max" else str(int(value * GB))

        current = rss + cache + other + shmem
        (tmp_path / "memory.current").write_text(size(current) + "\n")
        (tmp_path / "memory.high").write_text(size(high) + "\n")
        (tmp_path / "memory.max").write_text(size(ceiling) + "\n")
        (tmp_path / "memory.stat").write_text(
            f"anon {int(rss * GB)}\nfile {int((cache + shmem) * GB)}\n"
            f"shmem {int(shmem * GB)}\n"
            f"inactive_file {int(cache * 0.75 * GB)}\nactive_file {int(cache * 0.25 * GB)}\n")
        status = tmp_path / "status"
        status.write_text(f"Name:\tpython\nVmHWM:\t1 kB\nVmRSS:\t{int(rss * GB / 1024)} kB\n")
        monkeypatch.setattr(pipeline, "_host_memory_bytes", lambda: int(host * GB))
        return pipeline._read_memory(tmp_path, status)
    return build


def test_a_full_file_cache_is_not_memory_pressure(machine):
    """The figures of 2026-11-12 23:43, which logged MEMORY DANGER."""
    reading = machine(rss=17.7, cache=40.2, high=58, ceiling=64)
    assert reading.state == "ok"
    assert reading.held / GB == pytest.approx(17.8, abs=0.05)
    assert reading.cache / GB == pytest.approx(40.2, abs=0.05)


@pytest.mark.parametrize("rss, state", [(17.9, "ok"), (20.0, "ok"), (21.0, "warn"), (23.5, "danger")])
def test_held_memory_is_judged_against_the_installed_limits(machine, rss, state):
    assert machine(rss=rss, cache=0.5, high=24, ceiling=27, host=31).state == state


def test_limits_larger_than_the_machine_do_not_silence_the_warning(machine):
    """A VM cut to 32 GB with the old 58G/64G limits still installed."""
    reading = machine(rss=30, cache=0.2, high=58, ceiling=64, host=31)
    assert reading.limit == 31 * GB
    assert reading.state == "danger"


def test_shared_memory_is_held_and_not_cache(machine):
    """memory.stat counts it under "file", but nothing can drop it."""
    reading = machine(rss=15, cache=1, shmem=8, high=24, ceiling=27, host=31)
    assert reading.held / GB == pytest.approx(23.1, abs=0.05)
    assert reading.state == "danger"


def test_without_a_cgroup_the_process_is_judged_against_the_machine(tmp_path, monkeypatch):
    status = tmp_path / "status"
    status.write_text(f"VmRSS:\t{30 * GB // 1024} kB\n")
    monkeypatch.setattr(pipeline, "_host_memory_bytes", lambda: 31 * GB)
    assert pipeline._read_memory(None, status).state == "danger"


def test_nothing_readable_raises_no_alarm(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "_host_memory_bytes", lambda: None)
    assert pipeline._read_memory(None, tmp_path / "missing").state == "ok"
    assert pipeline._read_memory(tmp_path, tmp_path / "missing").state == "ok"


def test_it_logs_pressure_then_danger_then_recovery(machine, monkeypatch, caplog):
    readings = [machine(rss=rss, cache=2, high=24, ceiling=27, host=31)
                for rss in (17, 21, 23.5, 17, 17)]

    async def main():
        stop = asyncio.Event()

        def next_reading(_cgroup_dir):
            if len(readings) == 1:
                stop.set()
            return readings.pop(0)

        monkeypatch.setattr(pipeline, "_read_memory", next_reading)
        await asyncio.wait_for(pipeline._memory_watchdog(stop, interval_seconds=0.001), 5)

    with caplog.at_level(logging.INFO, logger=pipeline.LOGGER.name):
        asyncio.run(main())

    lines = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == pipeline.LOGGER.name]
    assert [level for level, _ in lines] == ["WARNING", "ERROR", "INFO"]
    assert lines[0][1].startswith("Memory pressure: held=21.1G rss=21.0G cache=2.0G high=24.0G max=27.0G")
    assert lines[1][1].startswith("MEMORY DANGER: held=23.6G")
    assert lines[2][1].startswith("Memory recovered: held=17.1G")


def test_the_installed_limits_fit_a_32_gb_machine():
    """Above what the machine has they never trigger; too low and they throttle us."""
    conf = configparser.ConfigParser()
    conf.optionxform = str
    conf.read(MEMORY_CONF)
    high, ceiling = (int(conf["Service"][key].removesuffix("G"))
                     for key in ("MemoryHigh", "MemoryMax"))
    assert high < ceiling < 31
    assert pipeline.MEMORY_WARN_FRACTION * high > 18   # what three cameras hold
