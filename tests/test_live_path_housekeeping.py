"""Smaller things the live path got wrong: events with detection switched
off, key frames nobody reads, and a log line for every failed frame."""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from test_event_seam_frames import Camera, RecordingWriter
from test_event_seam_frames import worker as streaming_worker

from animaltracker import pipeline as pipeline_mod
from animaltracker.detector import Detection
from animaltracker.pipeline import EventState, StreamWorker
from animaltracker.tracker import ObjectTracker


def test_switching_detection_off_lets_the_open_event_end(tmp_path, monkeypatch):
    """Only the detection path closed an idle event, so one that was open
    when detection was switched off recorded on to its maximum length."""
    monkeypatch.setattr(pipeline_mod.cv2, "VideoCapture", Camera)
    monkeypatch.setattr(pipeline_mod, "stream_host_answers", lambda uri: True)
    monkeypatch.setattr(pipeline_mod, "StreamingClipWriter", RecordingWriter)
    w = streaming_worker(tmp_path)                     # detect_enabled is False
    w._tracker_lock = threading.Lock()
    w.runtime.general.clip.post_seconds = 0.05
    w.pending_detection_start_ts, w.pending_detection_count = time.time(), 2

    async def main() -> bool:
        stop = asyncio.Event()
        task = asyncio.ensure_future(w.run(stop))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and w.event_state is not None:
            await asyncio.sleep(0.01)
        closed = w.event_state is None
        stop.set()
        await asyncio.wait_for(task, timeout=5)
        return closed

    assert asyncio.run(main())
    assert w.pending_detection_start_ts is None        # nor does a stale sighting count later


def clip_settings(on: bool):
    return SimpleNamespace(general=SimpleNamespace(
        clip=SimpleNamespace(post_analysis=on, unified_post_processing=True)))


@pytest.mark.parametrize("analysed", [True, False])
def test_live_key_frames_are_kept_only_when_something_reads_them(analysed):
    frame = np.zeros((120, 160, 3), np.uint8)
    detection = Detection(species="animal", confidence=0.9, bbox=[10.0, 10.0, 60.0, 60.0])
    w = object.__new__(StreamWorker)
    w.camera, w.runtime = SimpleNamespace(id="cam1"), clip_settings(analysed)
    w.tracker, w._tracker_lock = ObjectTracker(frame_rate=15), threading.Lock()
    w.event_state = event = EventState(
        camera=w.camera, start_ts=0.0, species={"animal"}, max_confidence=0.9, last_detection_ts=0.0,
        collect_key_frames=not w._analyses_saved_clip())

    for i in range(3):
        w._tick_live_tracker([detection], frame, i)
        event.update([detection], float(i), frame)

    track = next(iter(w.tracker.tracks.values()))
    assert (track.best_frame is None) is analysed
    assert (event.species_key_frames == {}) is analysed
    assert track.get_best_species()[0] == "animal"      # the label never needed the frame


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(pipeline_mod.time, "time", lambda: now[0])
    return now


def test_a_detector_that_fails_on_every_frame_logs_once_a_minute(clock, caplog):
    caplog.set_level(logging.INFO, logger="animaltracker.pipeline")
    w = object.__new__(StreamWorker)
    w.camera = SimpleNamespace(id="cam1")
    w._init_log_state()

    for _ in range(130 * 10):                           # 130 s at 10 frames a second
        w._note_inference_failure(RuntimeError("CUDA error"))
        clock[0] += 0.1
    assert len(caplog.records) == 3                     # the first, then one a minute
    assert caplog.records[0].exc_info and "frames over" in caplog.records[-1].getMessage()

    w._note_inference_ok()                              # one good frame proves nothing
    assert len(caplog.records) == 3
    clock[0] += 60
    w._note_inference_ok()
    assert "works again" in caplog.records[-1].getMessage()


def test_a_live_tracker_that_fails_is_not_logged_per_frame():
    import inspect
    assert "ObjectTracker.update failed" not in inspect.getsource(StreamWorker._process_frame)
