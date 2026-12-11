"""A camera that is off must not keep the others from opening their streams.

Streams are opened one at a time: the options go through a process-wide
environment variable, and OpenCV holds its own lock for the whole of an open.
A camera that did not answer held both for its entire attempt, every five
seconds, while another camera's reconnect and the settings page's "Test
stream" waited.
"""
from __future__ import annotations

import socket
import threading
import time

import pytest

from animaltracker import configstore
from animaltracker import pipeline as pipeline_mod


@pytest.fixture
def listening():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(5)
    yield server.getsockname()[1]
    server.close()


def closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_a_host_that_refuses_is_never_handed_to_opencv(monkeypatch):
    opened = []
    monkeypatch.setattr(pipeline_mod.cv2, "VideoCapture", lambda *a: opened.append(a))

    with pipeline_mod._CAPTURE_OPEN_LOCK:            # another stream is being opened
        done = []
        t = threading.Thread(target=lambda: done.append(
            pipeline_mod.open_stream(f"rtsp://u:p@127.0.0.1:{closed_port()}/x")))
        t.start()
        t.join(timeout=3)

    assert done == [None] and opened == []


def test_a_host_that_answers_is_opened_with_a_limit(monkeypatch, listening):
    opened = []
    monkeypatch.setattr(pipeline_mod.cv2, "VideoCapture", lambda *a: opened.append(a) or "capture")

    assert pipeline_mod.open_stream(f"rtsp://127.0.0.1:{listening}/x") == "capture"

    uri, backend, params = opened[0]
    assert params == [pipeline_mod.cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, pipeline_mod.STREAM_OPEN_TIMEOUT_MS]


def test_a_camera_that_connects_and_says_nothing_is_given_up_on(monkeypatch, listening):
    monkeypatch.setattr(pipeline_mod, "STREAM_OPEN_TIMEOUT_MS", 1000)
    started = time.monotonic()

    capture = pipeline_mod.open_stream(f"rtsp://127.0.0.1:{listening}/x")

    assert not capture.isOpened()
    assert time.monotonic() - started < 5          # OpenCV's own limit is 30 s


@pytest.mark.parametrize("uri", ["/clips/test.mp4", "http://host.invalid/a.m3u8", "rtsp://[broken/x", ""])
def test_what_cannot_be_asked_is_left_to_ffmpeg(uri):
    assert pipeline_mod.stream_host_answers(uri)


def test_the_stream_test_says_the_camera_is_away():
    answer = configstore.probe_rtsp(f"rtsp://127.0.0.1:{closed_port()}/x")
    assert answer["ok"] is False and "did not accept a connection" in answer["error"]
