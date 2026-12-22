"""A clip is looked at again, closely, before it is deleted for want of an animal.

Background (2026-12-21): the analysis samples a clip evenly, at most 120
frames of it, and the live path deletes a clip with an animal on fewer than
two of those. In one week that deleted the household's own dog and a red
squirrel, each named on one sampled frame, while the live detector had seen
both several times. The analysis was never told. Now an event remembers when
the live detector saw something, and a clip about to be deleted is looked at
again just there.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from test_people import CROW, HUMAN, MODEL, look
from test_postprocess_inference_failures import EVENT_TS, close_and_wait, closing_worker, wait_for
from test_postprocess_short_read import serve

from animaltracker.analysis_recovery import ClipAnalysisRegistry, find_unfinished_clips, has_analysis_sidecar
from animaltracker.config import CameraConfig, GeneralSettings
from animaltracker.detector import NON_ANIMAL_REASON_PREFIX, BaseDetector, Detection
from animaltracker.pipeline import EventState, StreamWorker
from animaltracker.postprocess import ClipPostProcessor, ClipReader, build_processing_settings, stretches_of
from animaltracker.storage import StorageManager, StreamingClipWriter
from animaltracker.web import WebServer

DOG = "mammalia_carnivora_canidae"
SQUIRREL = "mammalia_rodentia_sciuridae"
WIDTH, HEIGHT, FPS, FRAMES = 320, 240, 15.0, 240
# With 24 frames to spend the even look takes every 10th of the 240, and the
# closer one may spend 12.
SETTINGS = {"sample_rate": 1, "max_frames": 24}


def numbered(index: int) -> np.ndarray:
    """A frame that says which one it is, in eight black or white stripes."""
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for bit in range(8):
        if index >> bit & 1:
            frame[:, bit * 40:(bit + 1) * 40] = 255
    return frame


def number_of(frame: np.ndarray) -> int:
    return sum((frame[100:140, bit * 40 + 15:bit * 40 + 25].mean() > 127) << bit for bit in range(8))


def write_video(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write mp4v test clips")
    for index in range(FRAMES):
        writer.write(numbered(index))
    writer.release()
    return path


class Watching(BaseDetector):
    """``there(frame number)`` is what the picture shows, or an exception to raise."""

    def __init__(self, there) -> None:
        self.there = there
        self.looked_at: list = []

    @property
    def backend_name(self) -> str:
        return "watching"

    def infer(self, frame, conf_threshold=0.5, generic_confidence=None, return_filtered=False):
        index = number_of(frame)
        self.looked_at.append(index)
        found = self.there(index)
        if isinstance(found, Exception):
            raise found
        return (found, []) if return_filtered else found


def a(species, at=100.0, conf=0.9):
    return [Detection(species=species, confidence=conf, bbox=[at, 100.0, at + 80, 170.0], taxonomy=species)]


def crossing(species, first=118, last=126):
    """An animal in the picture for half a second: one evenly spaced frame, 120, shows it."""
    return lambda index: a(species, 40.0 + 10 * (index - first)) if first <= index <= last else []


def clip_in(root: Path) -> Path:
    return write_video(root / "clips" / "cam1" / "2026" / "12" / "19" / f"{EVENT_TS}_animal.mp4")


def analyse(root: Path, there, seen_live=None, exclude=(), clip=None, **overrides):
    detector = Watching(there)
    processor = ClipPostProcessor(
        detector=detector, storage_root=root,
        settings=build_processing_settings(None, {**SETTINGS, **overrides}, exclude_species=list(exclude)))
    clip = clip or clip_in(root)
    return processor.process_clip(clip, seen_live=seen_live), detector


def sidecar(root: Path) -> dict:
    (path,) = (root / "clips").rglob("*.log.json")
    return json.loads(path.read_text())


# --- the analysis -------------------------------------------------------------------

def test_an_animal_the_even_look_nearly_missed_is_found_where_the_live_detector_saw_it(tmp_path):
    blind, _ = analyse(tmp_path / "blind", crossing(DOG))
    assert blind.detection_frames == 1 and blind.frames_analyzed == 24       # what got it deleted

    result, detector = analyse(tmp_path, crossing(DOG), seen_live=[(118, 124)])

    assert result.success and result.new_species == DOG
    assert result.detection_frames >= 3
    closer = detector.looked_at[24:]
    assert closer and min(closer) >= 118 - 8 and max(closer) <= 124 + 8       # half a second around
    assert result.frames_analyzed == len(closer) <= 12
    log = sidecar(tmp_path)
    assert log["seen_live"] == [[118, 124]]
    assert log["video"]["first_look"]["detection_frames"] == 1
    assert [e["species"] for e in log["log_entries"] if e["event"] == "closer_look"] == [DOG]


def test_a_clip_the_even_look_would_keep_is_not_looked_at_again(tmp_path):
    result, detector = analyse(tmp_path, crossing(DOG, 100, 200), seen_live=[(110, 190)])

    assert result.new_species == DOG and len(detector.looked_at) == 24
    assert sidecar(tmp_path)["seen_live"] == [[110, 190]]                     # for a later analysis
    assert "first_look" not in sidecar(tmp_path)["video"]


@pytest.mark.parametrize("what, exclude", [
    ("nothing", ()), ("one frame", ()), ("person", ()), ("excluded", ["squirrel"])])
def test_the_even_look_stands_when_the_closer_one_finds_nothing_to_keep(tmp_path, what, exclude):
    there = {
        "nothing": lambda index: [],
        "one frame": lambda index: a(DOG) if index == 120 else [],
        "person": crossing("person"),
        "excluded": crossing(SQUIRREL),
    }[what]
    clip = clip_in(tmp_path)
    plain, _ = analyse(tmp_path / "plain", there, exclude=exclude)

    result, detector = analyse(tmp_path, there, seen_live=[(118, 124)], exclude=exclude, clip=clip)

    assert len(detector.looked_at) > 24                                       # it did look
    assert (result.detection_frames, result.frames_analyzed, result.new_species) == (
        plain.detection_frames, 24, plain.new_species)
    assert plain.detection_frames < 2


def test_the_minimums_hold_however_few_frames_the_closer_look_has(tmp_path):
    # Ten frames of a "reptile" are fewer than the twenty asked for, and the
    # rule lets off a clip with fewer sampled frames than it asks.
    result, detector = analyse(tmp_path, crossing("reptile", 116, 128), seen_live=[(121, 122)],
                               min_reptile_detection_frames=20)

    assert 8 <= len(detector.looked_at) - 24 < 20
    assert result.frames_analyzed == 24 and result.detection_frames == 1


def test_an_excluded_animal_does_not_come_back_under_a_broader_name(tmp_path):
    def there(index):
        if index == 200:
            return a(SQUIRREL)
        return a("mammalia_rodentia") if 114 <= index <= 128 and index % 10 else []

    result, detector = analyse(tmp_path / "excluded", there, seen_live=[(118, 124)], exclude=["squirrel"])
    assert len(detector.looked_at) > 24 and result.new_species == SQUIRREL     # to be deleted, as before

    kept, _ = analyse(tmp_path / "welcome", there, seen_live=[(118, 124)])
    assert kept.detection_frames > 2


def test_the_closer_look_is_closer_or_it_is_not_made(tmp_path):
    _, detector = analyse(tmp_path, lambda index: [], seen_live=[(0, 230)])

    assert len(detector.looked_at) == 24


def test_a_clip_that_is_kept_for_what_could_not_be_seen_is_left_at_that(tmp_path):
    result, detector = analyse(
        tmp_path, lambda index: RuntimeError("one-off") if index == 50 else crossing(DOG)(index),
        seen_live=[(118, 124)])

    assert result.success and result.inference_errors == 1 and len(detector.looked_at) == 24


# --- people the live detector took for an animal ------------------------------------------

STANDING, CROUCHING = [40.0, 60.0, 90.0, 200.0], [200.0, 150.0, 260.0, 210.0]


class WithPeople(Watching):
    """``there`` gives the detections and the people the detector recognised."""

    look_model = MODEL

    def looks_and_classes_of(self, frame, boxes):
        return [(look(1.0), HUMAN) for _ in boxes]

    def infer(self, frame, conf_threshold=0.5, generic_confidence=None, return_filtered=False):
        index = number_of(frame)
        self.looked_at.append(index)
        return self.there(index)


def someone(box, crow_from, crow_to):
    """Recognised where they stand; read as a crow in ``box`` meanwhile."""
    def there(index):
        if crow_from <= index <= crow_to:
            return [Detection(species=CROW, confidence=0.8, bbox=box, taxonomy=CROW, look=look(0.8, 0, index))], []
        return [], [(Detection("person", 0.9, STANDING), NON_ANIMAL_REASON_PREFIX + "person")]
    return there


@pytest.mark.parametrize("there, frames", [
    (someone(STANDING, 100, 145), 24),              # by the place: the even look recognised them there
    (someone(CROUCHING, 105, 135), 12),             # by their looks: recognised elsewhere in the clip
])
def test_people_the_even_look_knows_are_people_to_the_closer_one(tmp_path, monkeypatch, there, frames):
    worker, storage, notifier, _ = an_event(tmp_path, monkeypatch, there, [118, 121, 124])
    worker.runtime.general.clip.post_analysis_frames = frames
    detector = WithPeople(there)
    worker._get_postprocess_detector = lambda: detector
    day = storage.build_clip_path("cam1", "animal", EVENT_TS).parent

    close_and_wait(worker, lambda: len(detector.looked_at) > frames and not any(day.glob("*.mp4")))

    assert wait_for(lambda: not StreamWorker.analysis_registry.live_busy())
    assert notifier.sent == [] and list(day.iterdir()) == []


# --- a closer look that could not be made -------------------------------------------------

@pytest.mark.parametrize("archive, what", [
    ({"refuse_from": 1}, "could not be opened"),
    ({"stalls": [None, 115, 0, 0, 0]}, ""),
])
def test_a_clip_that_cannot_be_read_again_is_no_grounds_to_delete(tmp_path, monkeypatch, archive, what):
    clip = clip_in(tmp_path)
    serve(monkeypatch, **archive)

    result, detector = analyse(tmp_path, crossing(DOG), seen_live=[(118, 124)], clip=clip)

    assert not result.success and what in result.error
    assert not clip.with_suffix(".log.json").exists()


def test_both_looks_let_go_of_the_clip(tmp_path, monkeypatch):
    released, real = [], ClipReader.release
    monkeypatch.setattr(ClipReader, "release", lambda self: (released.append(self), real(self)))
    calls = []

    def there(index):
        calls.append(index)
        return [] if len(calls) <= 24 else RuntimeError("CUDA out of memory")

    analyse(tmp_path, there, seen_live=[(118, 124)])

    assert len({id(reader) for reader in released}) == 2


def test_a_closer_look_that_fails_is_no_grounds_to_delete(tmp_path):
    calls = []

    def there(index):
        calls.append(index)
        return [] if len(calls) <= 24 else RuntimeError("CUDA out of memory")

    result, _ = analyse(tmp_path, there, seen_live=[(118, 124)])

    assert not result.success and "closer look" in result.error
    assert not list((tmp_path / "clips").rglob("*.log.json"))


def test_a_few_failed_frames_of_the_closer_look_are_counted(tmp_path):
    calls = []

    def there(index):
        calls.append(index)
        return RuntimeError("CUDA out of memory") if len(calls) == 26 else []

    result, _ = analyse(tmp_path, there, seen_live=[(118, 124)])

    assert result.success and result.inference_errors == 1                    # the live path keeps such a clip


def test_a_later_analysis_knows_where_to_look(tmp_path):
    first, _ = analyse(tmp_path, crossing(DOG), seen_live=[(118, 124)])

    again, detector = analyse(tmp_path, crossing(DOG), clip=first.new_path)

    assert again.new_species == DOG and again.detection_frames == first.detection_frames
    assert len(detector.looked_at) > 24 and sidecar(tmp_path)["seen_live"] == [[118, 124]]


@pytest.mark.parametrize("kept", [None, "118", [118, 124], [["a", "b"]], {"from": 118}, [[118]]])
def test_a_log_with_no_usable_stretches_is_a_log_without_them(tmp_path, kept):
    clip = clip_in(tmp_path)
    clip.with_suffix(".log.json").write_text(json.dumps({"timestamp": 1, "seen_live": kept}))

    result, detector = analyse(tmp_path, lambda index: [], clip=clip)

    assert result.success and len(detector.looked_at) == 24


def test_stretches_past_the_end_of_the_clip_are_cut_to_it(tmp_path):
    result, detector = analyse(tmp_path, crossing(DOG, 232, 239), seen_live=[(236, 300), (400, 410)])

    assert result.new_species == DOG and max(detector.looked_at) <= 239
    nothing, detector = analyse(tmp_path / "past", lambda index: [], seen_live=[(400, 410)])
    assert nothing.success and len(detector.looked_at) == 24


def test_a_long_visit_is_spread_over_the_frames_there_are(tmp_path):
    _, detector = analyse(tmp_path, lambda index: [], seen_live=[(40, 60), (180, 200)])

    closer = detector.looked_at[24:]
    assert 8 <= len(closer) <= 13
    assert all(32 <= index <= 68 or 172 <= index <= 208 for index in closer)
    assert any(index <= 68 for index in closer) and any(index >= 172 for index in closer)


def test_the_reader_stops_after_the_last_stretch(tmp_path):
    cap = cv2.VideoCapture(str(write_video(tmp_path / "clip.mp4")))
    reader = ClipReader(tmp_path / "clip.mp4", cap)

    seen = [(index, number_of(frame)) for index, frame in reader.sampled(3, [(10, 20), (40, 41), (60, 66)])]

    assert seen == [(i, i) for i in (12, 15, 18, 60, 63, 66)]
    assert reader.frames_read == 67 and reader.error is None
    reader.release()


@pytest.mark.parametrize("frames, gap, stretches", [
    ([], 5, []), ([7], 5, [(7, 7)]), ([9, 1, 4, 30, 31], 5, [(1, 9), (30, 31)]), ([1, 7], 5, [(1, 1), (7, 7)]),
])
def test_sightings_become_stretches(frames, gap, stretches):
    assert stretches_of(frames, gap) == stretches


# --- which frame of the clip shows a moment -------------------------------------------

@pytest.fixture
def quiet_encoder(monkeypatch):
    class Encoder:
        def __init__(self, path, fourcc, fps, size):
            Path(path).write_bytes(b"x")

        def isOpened(self):
            return True

        def write(self, frame):
            pass

        def release(self):
            pass

    monkeypatch.setattr("animaltracker.storage.cv2.VideoWriter", Encoder)


FRAME = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)


def test_the_writer_knows_which_frame_shows_a_moment(tmp_path, quiet_encoder):
    writer = StreamingClipWriter(tmp_path / "a.avi", fps=10)
    writer.seed([FRAME] * 10, [100 + i / 10 for i in range(10)])
    for i in range(10, 20):
        writer.write(FRAME, 100 + i / 10)
    writer.close()

    assert writer.frame_count == 20
    assert writer.frames_at([100.0, 100.9, 101.0, 101.9]) == [0, 9, 10, 19]   # across the seam
    assert writer.frames_at([101.0, 101.0, 100.5]) == [5, 10]                  # in order, each once
    assert writer.frames_at([98.0, 105.0]) == [] == writer.frames_at([])       # not in the clip


def test_frames_the_encoder_shed_do_not_shift_the_rest(tmp_path, quiet_encoder):
    writer = StreamingClipWriter(tmp_path / "a.avi", fps=10)
    for i in [0, 1, 2, 3, 12, 13, 14]:                                         # 4 to 11 were shed
        writer.write(FRAME, 100 + i / 10)
    writer.close()

    assert writer.frames_at([101.3]) == [5]                                    # by the rate it would be 13
    assert writer.frames_at([100.5, 101.1]) == [3, 4]                          # the nearest that was kept


def test_every_second_frame_and_frames_without_a_time(tmp_path, quiet_encoder):
    strided = StreamingClipWriter(tmp_path / "a.avi", fps=10, stride=2)
    for i in range(10):
        strided.write(FRAME, 100 + i / 10)
    strided.close()
    assert strided.frame_count == 5
    assert strided.frames_at([100.4, 100.8]) == [2, 4]

    untold = StreamingClipWriter(tmp_path / "b.avi", fps=10)
    untold.write(FRAME)
    untold.write(FRAME, 100.1)
    untold.close()
    assert untold.frames_at([100.0, 100.1]) == [1]


# --- the live path ----------------------------------------------------------------------

def an_event(tmp_path, monkeypatch, there, sightings):
    """A worker whose event is about to close on a clip of ``there``."""
    detector = Watching(there)
    worker, storage, notifier = closing_worker(tmp_path, monkeypatch, detector)
    worker.runtime.general.clip.post_analysis_frames = 24
    worker._record_stride = 1

    def transcode(avi: Path, output: Path) -> bool:
        avi.unlink()
        write_video(output)
        return True

    monkeypatch.setattr(storage, "transcode_avi_to_mp4", transcode)
    writer = StreamingClipWriter(worker.event_state.clip_writer.temp_avi, fps=FPS)
    monkeypatch.setattr(writer, "_encode", lambda frame, ts=None: (
        setattr(writer, "frame_count", writer.frame_count + 1), writer._frame_times.append(ts)))
    monkeypatch.setattr(writer, "close", lambda _close=writer.close: (_close(), writer.temp_path)[1])
    start = EVENT_TS - 8.0                                                     # the first frame of the clip
    writer.max_pending = FRAMES
    writer.seed([FRAME] * 120, [start + i / FPS for i in range(120)])
    for i in range(120, FRAMES):
        writer.write(FRAME, start + i / FPS)
    worker.event_state.clip_writer = writer
    worker.event_state.sightings = [start + i / FPS for i in sightings]
    return worker, storage, notifier, detector


@pytest.fixture(autouse=True)
def fresh_slots():
    StreamWorker._postprocess_semaphore = None
    StreamWorker._postprocess_limit = 2
    yield
    StreamWorker._postprocess_semaphore = None


def test_the_live_path_keeps_the_dog_it_used_to_delete(tmp_path, monkeypatch):
    worker, storage, notifier, detector = an_event(tmp_path, monkeypatch, crossing(DOG), [118, 121, 124])

    close_and_wait(worker, lambda: len(notifier.sent) == 1)

    assert notifier.sent[0].species == DOG and Path(notifier.sent[0].clip_path).exists()
    assert sidecar(storage.storage_root)["seen_live"] == [[118, 124]]
    assert find_unfinished_clips(storage.storage_root / "clips", min_age_s=0) == []


def test_the_live_path_still_deletes_a_clip_with_nothing_in_it(tmp_path, monkeypatch):
    worker, storage, notifier, detector = an_event(tmp_path, monkeypatch, lambda index: [], [118, 121, 124])
    day = storage.build_clip_path("cam1", "animal", EVENT_TS).parent

    close_and_wait(worker, lambda: len(detector.looked_at) > 24 and not any(day.glob("*.mp4")))

    assert wait_for(lambda: not StreamWorker.analysis_registry.live_busy())
    assert notifier.sent == [] and list(day.iterdir()) == []


@pytest.mark.parametrize("fails_from", [0, 24])
def test_an_analysis_that_never_finished_leaves_the_sightings_to_the_next(tmp_path, monkeypatch, fails_from):
    calls = []

    def there(index):
        calls.append(index)
        return RuntimeError("CUDA out of memory") if len(calls) > fails_from else crossing(DOG)(index)

    worker, storage, notifier, _ = an_event(tmp_path, monkeypatch, there, [118, 121, 124])
    clip = storage.build_clip_path("cam1", "animal", EVENT_TS)

    close_and_wait(worker, lambda: len(notifier.sent) == 1)

    assert wait_for(lambda: not StreamWorker.analysis_registry.live_busy())
    assert json.loads(clip.with_suffix(".log.json").read_text()) == {"clip": clip.name, "seen_live": [[118, 124]]}
    assert find_unfinished_clips(storage.storage_root / "clips", min_age_s=0) == [clip]
    # What the sweep does with it.
    again, detector = analyse(storage.storage_root, crossing(DOG), clip=clip)
    assert again.new_species == DOG and again.detection_frames >= 3
    assert find_unfinished_clips(storage.storage_root / "clips", min_age_s=0) == []
    assert not clip.with_suffix(".log.json").exists() and len(sidecar(storage.storage_root)["log_entries"]) > 3


def test_an_archive_that_takes_no_note_still_gets_its_analysis(tmp_path, monkeypatch):
    worker, storage, notifier, _ = an_event(tmp_path, monkeypatch, crossing(DOG), [118, 121, 124])

    def full(path, data):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("animaltracker.pipeline.write_json_atomically", full)

    close_and_wait(worker, lambda: len(notifier.sent) == 1)

    assert notifier.sent[0].species == DOG


@pytest.mark.parametrize("parked, finished", [
    ({"clip": "a", "seen_live": [[1, 2]]}, False),
    ({"clip": "a", "seen_live": [[1, 2]], "ptz_decisions": [{"x": 1}]}, False),
    ({"clip": "a", "timestamp": "1", "seen_live": [[1, 2]]}, True),
])
def test_noted_sightings_are_not_an_analysis(tmp_path, parked, finished):
    clip = clip_in(tmp_path)
    clip.with_suffix(".log.json").write_text(json.dumps(parked, indent=2))

    assert has_analysis_sidecar(clip) is finished


def test_the_clip_page_shows_no_log_for_noted_sightings(tmp_path):
    clip = clip_in(tmp_path)
    clip.with_suffix(".log.json").write_text(json.dumps({"clip": clip.name, "seen_live": [[1, 2]]}))
    server = WebServer({}, tmp_path, tmp_path / "logs", port=0, analysis_registry=ClipAnalysisRegistry())

    status, body = server._read_processing_log(str(clip.relative_to(tmp_path / "clips")))

    assert status == 200 and body["exists"] is False


# --- what an event remembers --------------------------------------------------------------

class LiveDetector(BaseDetector):
    backend_name = "live"
    seen: list = []

    def infer(self, frame, conf_threshold=0.5, generic_confidence=None, return_filtered=False):
        return [d for d in self.seen if d.confidence >= conf_threshold]


def watching_worker(tmp_path) -> StreamWorker:
    """A worker between events, fed one frame at a time."""
    detector = LiveDetector()
    camera = CameraConfig(id="cam1", name="Cam 1", rtsp={"uri": "rtsp://camera.invalid/stream"})
    camera.thresholds.confidence = 0.5
    camera.thresholds.min_frames, camera.thresholds.min_duration = 3, 1.0
    camera.thresholds.motion_gate = "off"
    general = GeneralSettings(storage_root=str(tmp_path / "storage"), logs_root=str(tmp_path / "logs"),
                              notification={"pushover_app_token_env": "NONE", "pushover_user_key_env": "NONE"})
    storage = StorageManager(storage_root=tmp_path / "storage", logs_root=tmp_path / "logs")
    return StreamWorker(camera=camera, runtime=SimpleNamespace(general=general), detector=detector,
                        notifier=SimpleNamespace(), storage=storage, tracking_enabled=False)


def show(worker, frames) -> None:
    """``frames`` are (capture time, the confidence of what is there or None)."""
    async def run() -> None:
        for number, (ts, conf) in enumerate(frames):
            worker.detector.seen = a("animal", conf=conf) if conf else []
            await worker._process_frame(FRAME, ts, number)

    asyncio.run(run())


def test_an_event_remembers_what_opened_it_and_not_a_flicker_before(tmp_path):
    worker = watching_worker(tmp_path)

    show(worker, [(5.0, 0.9), (5.3, None), (5.6, None), (5.9, None), (6.2, None),     # came to nothing
                  (9.0, 0.9), (9.5, None), (9.8, 0.9), (10.1, 0.9), (10.4, 0.9)])

    assert worker.event_state is not None and worker.event_state.start_ts == 10.1
    assert worker.event_state.sightings == [9.0, 9.8, 10.1, 10.4]
    assert worker.pending_sightings == ()


def test_an_event_remembers_each_sighting_and_none_of_the_weak_ones():
    event = EventState(camera=SimpleNamespace(id="cam1"), start_ts=10.0, species=set(), max_confidence=0.0,
                       last_detection_ts=10.0, collect_key_frames=False, sightings=[9.0, 9.5])

    event.update(a("animal"), 10.0, FRAME, 0)
    event.sustain(10.5)
    event.update(a("animal"), 11.0, FRAME, 1)

    assert event.sightings == [9.0, 9.5, 10.0, 11.0]
