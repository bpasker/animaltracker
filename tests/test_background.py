"""What the service hands to a process of its own (``background.py``)."""
from __future__ import annotations

import logging
import sys
import threading
import time

import pytest

from animaltracker import background
from animaltracker.background import Keeper


class Keep(Keeper):
    TAG = "TEST"
    NOTHING_DONE = "done: 0"
    log = logging.getLogger("test-keeper")

    def __init__(self, tmp_path, busy=lambda: False):
        super().__init__("test", tmp_path, busy)
        self.now, self.ok, self.made = ("a",), True, []

    def wanted(self):
        return self.now

    def make(self, wanted):
        self.made.append(wanted)
        return self.ok


def python(code):
    return [sys.executable, "-c", code]


def test_a_run_is_made_when_something_is_new_and_only_then(tmp_path):
    keeper = Keep(tmp_path)
    assert [keeper.check(), keeper.check()] == [True, False]
    keeper.now = ("a", "b")
    assert keeper.check()
    keeper.now = None
    assert not keeper.check() and keeper.made == [("a",), ("a", "b")]


def test_a_failed_run_is_tried_again_after_an_hour(tmp_path, monkeypatch):
    keeper = Keep(tmp_path)
    keeper.ok = False
    clock = [1000.0]
    monkeypatch.setattr(background.time, "monotonic", lambda: clock[0])
    assert keeper.check() and not keeper.check()
    clock[0] += keeper.AGAIN_S
    assert keeper.check()


def test_a_live_event_is_waited_for_but_not_for_ever(tmp_path):
    keeper = Keep(tmp_path, busy=lambda: True)
    assert [keeper.check() for _ in range(keeper.WAIT_FOR_LIVE + 1)] == [False] * keeper.WAIT_FOR_LIVE + [True]


@pytest.mark.parametrize("code, ok, said", [
    ("print('INFO done: 3')", True, "[TEST] done: 3"),
    ("print('INFO done: 0')", True, None),
    ("print('WARNING one is bad'); print('INFO done: 1')", True, "[TEST] one is bad"),
    ("print('ERROR it broke'); raise SystemExit(3)", False, "code 3"),
])
def test_what_a_run_says_reaches_the_log(tmp_path, caplog, code, ok, said):
    with caplog.at_level(logging.INFO, logger="test-keeper"):
        assert Keep(tmp_path).run_command(python(code)) is ok
    assert (said in caplog.text) if said else not caplog.text


def test_stopping_ends_a_run_and_starts_no_other(tmp_path):
    keeper = Keep(tmp_path)
    done = []
    thread = threading.Thread(target=lambda: done.append(keeper.run_command(python("import time; time.sleep(60)"))))
    thread.start()
    while keeper._proc is None:
        time.sleep(0.01)
    keeper.stop()
    thread.join(10)
    assert done == [True], "a run that was stopped did not fail"
    assert keeper.run_command(python("raise SystemExit(1)")) is True
