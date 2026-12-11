"""Live clips are saved before the backlog of an earlier run."""
from __future__ import annotations

import threading
import time

from animaltracker.pipeline import TranscodeTurns


def test_a_live_clip_goes_ahead_of_a_backlog_that_waited_longer():
    turns, order = TranscodeTurns(), []
    running, finish = threading.Event(), threading.Event()

    def first():
        with turns.backlog():
            running.set()
            finish.wait(5)
            order.append("backlog 1")

    def job(turn, name):
        with turn():
            order.append(name)

    threads = [threading.Thread(target=first)]
    threads[0].start()
    assert running.wait(5)
    for turn, name in ((turns.backlog, "backlog 2"), (turns.live, "live")):
        t = threading.Thread(target=job, args=(turn, name))
        t.start()
        threads.append(t)
        time.sleep(0.1)                     # the backlog file is in line first
    finish.set()
    for t in threads:
        t.join(5)

    assert order == ["backlog 1", "live", "backlog 2"]


def test_a_transcode_that_raises_gives_its_turn_back():
    turns = TranscodeTurns()
    for turn in (turns.live, turns.backlog):
        try:
            with turn():
                raise OSError("archive gone")
        except OSError:
            pass
    done = threading.Event()

    def after():
        with turns.backlog():
            done.set()

    threading.Thread(target=after, daemon=True).start()
    assert done.wait(2)
