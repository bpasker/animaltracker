"""Every recording whose clip was not saved is noted, so it is tried again.

Two were not: a recording from an earlier run whose day folder could not be
created (a full archive fails there, before the transcode), and one whose
writer took over two minutes to drain. Both waited for the next restart
without the Monitor counting them.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np

from test_event_temp_recovery import EVENT_TS, _storage, _temp, _wait_for

from animaltracker import storage as storage_mod
from animaltracker.pipeline import PipelineOrchestrator, StreamWorker
from animaltracker.storage import StreamingClipWriter


def test_an_earlier_run_s_recording_that_finds_the_archive_full(tmp_path, monkeypatch):
    storage = _storage(tmp_path)
    recording = _temp(storage, f"cam1_{EVENT_TS}_0a1b2c3d.temp.avi")

    def archive_full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(storage, "build_clip_path", archive_full)
    orchestrator = object.__new__(PipelineOrchestrator)
    orchestrator.storage = storage
    orchestrator._orphan_stop = threading.Event()

    orchestrator._recover_orphan_recordings([recording], recovery=None)

    assert storage.kept_recordings() == [recording]


def test_a_writer_that_drains_too_slowly_is_noted_once_it_is_done(tmp_path, monkeypatch):
    storage = _storage(tmp_path)
    worker = object.__new__(StreamWorker)
    worker.camera, worker.storage = SimpleNamespace(id="cam1"), storage
    writer = StreamingClipWriter(storage.build_event_temp_avi("cam1", EVENT_TS), fps=10)
    let_go, encode = threading.Event(), writer._encode

    def slow_disk(frame, ts=None):
        let_go.wait(10)
        encode(frame, ts)

    monkeypatch.setattr(writer, "_encode", slow_disk)
    for i in range(5):
        writer.write(np.full((48, 64, 3), i * 40, np.uint8))
    first_close, writer.close = writer.close, None

    def impatient(timeout=0.1):             # 120 s in real life
        return first_close(timeout=timeout)

    writer.close = impatient
    assert worker._drain_writer(writer) is None
    # Not yet: a retry now would save half a recording and delete the rest.
    assert writer.draining and storage.kept_recordings() == []

    let_go.set()
    assert _wait_for(lambda: storage.kept_recordings() == [writer.temp_path])
    assert not writer.draining


def test_a_full_disk_does_not_stop_the_startup_that_would_free_it(tmp_path, monkeypatch):
    storage = _storage(tmp_path)

    def disk_full(*args):
        raise OSError(28, "No space left on device")

    class FullDiskFile:
        """The lock file opens (it is there from an earlier run) and takes no bytes."""
        def __init__(self, *args):
            self._file = open(*args)
            self.write = disk_full

        def __getattr__(self, name):
            return getattr(self._file, name)

    monkeypatch.setattr(storage_mod.os, "write", disk_full)
    monkeypatch.setattr(storage_mod, "open", FullDiskFile, raising=False)

    claim = storage.claim_event_temp()

    assert claim is not None
    assert _storage(tmp_path).claim_event_temp() is None       # and it is a real claim
    claim.close()


def test_an_mp4_without_its_index_is_not_a_saved_clip(tmp_path):
    def box(name, payload=b""):
        return (8 + len(payload)).to_bytes(4, "big") + name + payload

    good, cut, empty = tmp_path / "good.mp4", tmp_path / "cut.mp4", tmp_path / "empty.mp4"
    whole = box(b"ftyp", b"isom") + box(b"mdat", b"x" * 100) + box(b"moov", b"y" * 50)
    good.write_bytes(whole)
    cut.write_bytes(whole[:-10])
    empty.write_bytes(b"")

    assert storage_mod.mp4_is_complete(good)
    assert not storage_mod.mp4_is_complete(cut)
    assert not storage_mod.mp4_is_complete(empty)
    assert not storage_mod.mp4_is_complete(tmp_path / "missing.mp4")


def test_a_recording_survives_an_ffmpeg_that_exits_0_without_finishing(tmp_path, monkeypatch):
    storage = _storage(tmp_path)
    recording = _temp(storage, f"cam1_{EVENT_TS}_0a1b2c3d.temp.avi")
    clip = storage.build_clip_path("cam1", "animal", EVENT_TS)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "ffmpeg").write_text('#!/bin/sh\nfor last; do :; done\necho "half a file" > "$last"\n')
    (bin_dir / "ffmpeg").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")

    assert storage.transcode_avi_to_mp4(recording, clip) is False

    assert recording.exists() and not clip.exists()
    assert storage.kept_recordings() == [recording]
