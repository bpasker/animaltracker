"""A read that stops early is not the end of the clip.

Background (code review, 2026-12-11): ``cap.read()`` answers False both at
the end of a file and when OpenCV gives up on a read, which it does after 30
seconds. The archive is an NFS share, and a stall longer than that ended the
analysis with no error on record. If the animal came later than the stall the
result was a successful "no animal", and the live path deleted the clip and
sent no alert.

A header can also promise more frames than the file holds. Such a clip must
not fail, or the recovery sweep would find it unfinished for ever.
"""
from __future__ import annotations

import io
import json

import cv2
import numpy as np
import pytest
from test_postprocess_inference_failures import (
    DOG, EVENT_TS, FRAMES, ScriptedDetector, close_and_wait, closing_worker, dog, make_clip,
    processor, wait_for,
)

import animaltracker.postprocess as postprocess
from animaltracker.analysis_recovery import (
    ClipAnalysisRegistry, RecoverySweeper, find_unfinished_clips, has_analysis_sidecar,
)
from animaltracker.pipeline import StreamWorker
from animaltracker.postprocess import INFER_CHUNK_FRAMES, ClipReader

RealCapture = cv2.VideoCapture


@pytest.fixture(autouse=True)
def fresh_slots():
    StreamWorker._postprocess_semaphore = None
    StreamWorker._postprocess_limit = 2
    yield
    StreamWorker._postprocess_semaphore = None


class Archive:
    """Stands in for cv2.VideoCapture over a share that stalls.

    ``stalls[n]`` is the frame at which the n-th open of a clip stops
    answering (None: it reads to the end); opens past the list read to the
    end. ``header`` overrides the frame count the file claims.
    """

    def __init__(self, stalls=(), header=None, refuse_from=None):
        self.stalls = list(stalls)
        self.header = header
        self.refuse_from = refuse_from      # this open and later ones fail
        self.opens = 0
        self.reads = 0
        self.grabs = 0

    def __call__(self, path, *args):
        archive, nth = self, self.opens
        self.opens += 1

        class Capture:
            def __init__(self):
                self.real = RealCapture(path, *args)
                self.at = 0
                self.stop = archive.stalls[nth] if nth < len(archive.stalls) else None

            def isOpened(self):
                refused = archive.refuse_from is not None and nth >= archive.refuse_from
                return not refused and self.real.isOpened()

            def _answers(self):
                self.at += 1
                return self.stop is None or self.at <= self.stop

            def read(self):
                archive.reads += 1
                return self.real.read() if self._answers() else (False, None)

            def grab(self):
                archive.grabs += 1
                return self.real.grab() if self._answers() else False

            def get(self, prop):
                if prop == cv2.CAP_PROP_FRAME_COUNT and archive.header is not None:
                    return archive.header
                return self.real.get(prop)

            def set(self, *a):
                return self.real.set(*a)

            def release(self):
                self.real.release()

        return Capture()


def serve(monkeypatch, *args, **kwargs) -> Archive:
    archive = Archive(*args, **kwargs)
    monkeypatch.setattr(postprocess.cv2, "VideoCapture", archive)
    return archive


class Watching(ScriptedDetector):
    """Remembers the brightness of each frame, which says which frame it was."""

    def __init__(self, script):
        super().__init__(script)
        self.seen = []

    def infer(self, frame, *args, **kwargs):
        self.seen.append(int(round(float(np.mean(frame)) / 9)))
        return super().infer(frame, *args, **kwargs)


def dog_from(frame):
    return lambda call: dog() if call >= frame else []


def files(clip):
    return sorted(p.name for p in clip.parent.iterdir())


# --- a stall -----------------------------------------------------------------------

def test_the_analysis_reads_on_after_a_stall(tmp_path, monkeypatch):
    clip = make_clip(tmp_path)
    archive = serve(monkeypatch, stalls=[8])
    detector = Watching(dog_from(12))               # the dog comes after the stall

    result = processor(tmp_path, detector).process_clip(clip, regenerate_thumbnails=False)

    assert result.success is True and result.new_species == DOG
    assert archive.opens == 2
    assert detector.seen == list(range(FRAMES))     # every frame once, in order
    log = json.loads(result.new_path.with_suffix(".log.json").read_text())
    assert log["video"]["frames_read"] == FRAMES
    assert log["analysis_summary"]["frames_analyzed"] == FRAMES


@pytest.mark.parametrize("serves, why", [
    (dict(stalls=[8], refuse_from=1), "could not be read again"),        # the share is still away
    (dict(stalls=[8, 5]), "could not be read again"),                    # it stops sooner than before
    (dict(stalls=[4, 8, 12, 16, 18]), "kept stopping"),                  # it never reads through
    (dict(stalls=[0, 0]), "no frame"),                                   # nothing comes at all
])
def test_a_clip_that_cannot_be_read_through_is_a_failed_job_that_touches_nothing(
        tmp_path, monkeypatch, serves, why):
    clip = make_clip(tmp_path)
    serve(monkeypatch, **serves)

    result = processor(tmp_path, ScriptedDetector(dog_from(0))).process_clip(clip)

    assert result.success is False and why in result.error
    assert result.species_results == {} and result.new_path is None and result.thumbnails_saved == []
    assert files(clip) == [clip.name]
    assert find_unfinished_clips(tmp_path / "clips", min_age_s=0) == [clip]


def test_an_i_o_error_is_not_the_end_of_the_clip_either(tmp_path, monkeypatch):
    # A soft mount answers with an error instead of waiting, and the file's
    # first part can still come from the page cache: both opens stop at the
    # same frame, which would look like the end of the file.
    clip = make_clip(tmp_path)
    serve(monkeypatch, stalls=[8, 8])

    class Broken(io.BytesIO):
        def read(self, *args):
            raise OSError(5, "Input/output error")

    monkeypatch.setattr(postprocess, "open", lambda *args: Broken(), raising=False)

    result = processor(tmp_path, ScriptedDetector(dog_from(12))).process_clip(clip)

    assert result.success is False and "Input/output error" in result.error
    assert files(clip) == [clip.name]


def test_the_live_path_keeps_a_clip_it_could_not_read_through_and_alerts(tmp_path, monkeypatch):
    detector = ScriptedDetector(dog_from(12))
    worker, storage, notifier = closing_worker(tmp_path, monkeypatch, detector)
    clip = storage.build_clip_path("cam1", "animal", EVENT_TS)
    serve(monkeypatch, stalls=[8], refuse_from=1)

    close_and_wait(worker, lambda: StreamWorker.analysis_registry.live_count == 0 and detector.calls)

    assert wait_for(lambda: len(notifier.sent) == 1)       # it used to be deleted, with no alert
    assert notifier.sent[0].species == "animal"
    assert clip.exists()
    assert find_unfinished_clips(storage.storage_root / "clips", min_age_s=0) == [clip]


# --- a header that is wrong -----------------------------------------------------------

def test_a_header_that_overstates_the_clip_does_not_fail_it(tmp_path, monkeypatch):
    clip = make_clip(tmp_path)
    archive = serve(monkeypatch, header=3 * FRAMES)

    result = processor(tmp_path, ScriptedDetector(lambda call: [])).process_clip(
        clip, regenerate_thumbnails=False)

    assert result.success is True and archive.opens == 2
    assert result.frames_analyzed == FRAMES
    log = json.loads(clip.with_suffix(".log.json").read_text())
    assert log["video"]["total_frames"] == 3 * FRAMES and log["video"]["frames_read"] == FRAMES
    assert log["analysis_summary"]["frames_analyzed"] == FRAMES    # not the 60 the header promised
    assert find_unfinished_clips(tmp_path / "clips", min_age_s=0) == []


def test_the_live_path_never_deletes_a_clip_with_frames_nobody_saw(tmp_path, monkeypatch):
    """Ending twice at one frame may also be damage in the middle of the file."""
    detector = ScriptedDetector(lambda call: [])
    worker, storage, notifier = closing_worker(tmp_path, monkeypatch, detector)
    clip = storage.build_clip_path("cam1", "animal", EVENT_TS)
    serve(monkeypatch, header=3 * FRAMES)

    close_and_wait(worker, lambda: StreamWorker.analysis_registry.live_count == 0 and detector.calls)

    assert wait_for(lambda: len(notifier.sent) == 1)
    assert clip.exists()


def test_the_live_path_still_deletes_a_clip_read_to_its_end(tmp_path, monkeypatch):
    detector = ScriptedDetector(lambda call: [])
    worker, storage, notifier = closing_worker(tmp_path, monkeypatch, detector)
    clip = storage.build_clip_path("cam1", "animal", EVENT_TS)
    serve(monkeypatch, stalls=[8])                         # a stall that passed costs nothing

    close_and_wait(worker, lambda: StreamWorker.analysis_registry.live_count == 0 and detector.calls)

    assert wait_for(lambda: not clip.exists())
    assert notifier.sent == []


@pytest.mark.parametrize("header", [0, -1, FRAMES, FRAMES - 5])
def test_a_header_that_promises_no_more_than_was_read_is_not_looked_into(tmp_path, monkeypatch, header):
    clip = make_clip(tmp_path)
    archive = serve(monkeypatch, header=header)

    result = processor(tmp_path, ScriptedDetector(dog_from(0))).process_clip(
        clip, regenerate_thumbnails=False)

    assert result.success is True and result.new_species == DOG
    assert result.frames_analyzed == FRAMES and archive.opens == 1


def test_a_clip_that_fails_every_time_is_swept_once_per_process(tmp_path, monkeypatch):
    clip = make_clip(tmp_path)
    detector = ScriptedDetector(dog_from(0))
    serve(monkeypatch, stalls=[8, 4] * 10)
    sweeper = RecoverySweeper(
        tmp_path / "clips", ClipAnalysisRegistry(),
        lambda path: processor(tmp_path, detector).process_clip(path).success, min_age_s=0)

    assert [sweeper.sweep() for _ in range(3)] == [0, 0, 0]

    assert detector.calls == 8                             # one attempt, not one every half hour
    assert sweeper.status()["failed"] == 1
    assert not has_analysis_sidecar(clip)                  # the next start tries it again


# --- what is decoded --------------------------------------------------------------------

def test_only_the_sampled_frames_are_decoded_to_pictures(tmp_path, monkeypatch):
    clip = make_clip(tmp_path)
    archive = serve(monkeypatch)
    reader = ClipReader(clip, postprocess.cv2.VideoCapture(str(clip)))

    sampled = [(i, int(round(float(frame.mean()) / 9))) for i, frame in reader.sampled(3)]
    reader.release()

    assert sampled == [(i, i) for i in range(0, FRAMES, 3)]
    assert reader.frames_read == FRAMES and reader.error is None
    assert archive.reads == len(sampled)
    assert archive.reads + archive.grabs == FRAMES + 1     # and the one that found the end


def test_a_stall_between_sampled_frames_loses_none(tmp_path, monkeypatch):
    clip = make_clip(tmp_path)
    serve(monkeypatch, stalls=[8])                         # frame 8 is grabbed, not read
    reader = ClipReader(clip, postprocess.cv2.VideoCapture(str(clip)))

    assert [i for i, _ in reader.sampled(3)] == list(range(0, FRAMES, 3))
    assert INFER_CHUNK_FRAMES < FRAMES                     # so the tests above cross a chunk
    reader.release()
