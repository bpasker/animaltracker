"""The rolling buffer is 450 frames, not 30 seconds, and says so."""
from __future__ import annotations

import numpy as np
import pytest

from test_manual_clip_save import RecordingWrite, worker

from animaltracker.clip_buffer import ClipBuffer

FRAME = np.zeros((4, 4, 3), np.uint8)


@pytest.mark.parametrize("rate, seconds", [(10, 30.0), (15, 30.0), (20, 22.5), (30, 15.0)])
def test_the_capacity_is_the_time_a_full_ring_holds(rate, seconds):
    buffer = ClipBuffer(max_seconds=30, fps=15)
    assert buffer.capacity_seconds == 30 and buffer.duration == 0.0       # nothing to go by yet

    for i in range(2 * rate):
        buffer.push(1000 + i / rate, FRAME)

    assert buffer.capacity_seconds == pytest.approx(seconds)
    assert buffer.duration == pytest.approx(2 - 1 / rate)


def test_a_saved_clip_reports_the_seconds_it_holds(tmp_path):
    w = worker(tmp_path, rate=30.0, seconds=15.0)      # all a 30 fps camera's ring holds
    w.storage.write_clip = RecordingWrite()

    assert w.save_manual_clip().seconds == pytest.approx(15.0)
