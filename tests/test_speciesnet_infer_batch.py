"""Sampled frames go to the detector a few at a time, with the same answers.

Background (code review, 2026-12-11): the post-processor asked SpeciesNet
about one frame at a time, and most frames give its classifier a single crop,
which alone costs about twice what it does in a batch. ``infer_batch`` pools
the crops of several frames. It must not change a detection, hold the model
for longer than one forward pass, or let one bad frame spoil its neighbours.
"""
from __future__ import annotations

import weakref

import numpy as np
import pytest
from test_postprocess_inference_failures import (
    DOG as DOG_LABEL, FRAMES, ScriptedDetector, dog, make_clip, processor,
)
from test_speciesnet_per_box import (
    BIKE, DEER, DEER_BOX, DOG, DOG_BOX, FAINT_BOX, H, PERSON, TRUCK, VEHICLE, W, DOG_LABEL as FULL_DOG_LABEL,
    _detector, _key,
)

import animaltracker.postprocess as postprocess
from animaltracker.detector import MegaDetectorBackend, SpeciesNetDetector, _to_rgb
from animaltracker.postprocess import INFER_CHUNK_FRAMES

ANSWERS = {
    _key(DOG_BOX["bbox"]): (DOG, 0.8), _key(DEER_BOX["bbox"]): (DEER, 0.85),
    _key(TRUCK["bbox"]): (VEHICLE, 0.9), _key(FAINT_BOX["bbox"]): (DEER, 0.7),
}
# What MegaDetector finds on each of nine frames: several boxes, one, none, only a faint one...
SCENES = [
    [BIKE, DOG_BOX], [], [PERSON], [DOG_BOX, DEER_BOX, TRUCK], [FAINT_BOX],
    [DEER_BOX, FAINT_BOX], [], [DOG_BOX], [BIKE, PERSON, TRUCK],
]
ASK = dict(conf_threshold=0.3, generic_confidence=0.8, return_filtered=True)


class SceneDetector:
    """MegaDetector's part: a frame's first pixel says which scene it shows."""

    def preprocess(self, img):
        scene = int(img[0, 0, 0])
        if scene == 99:
            raise ValueError("a frame the model cannot take")
        return scene

    def predict(self, key, scene):
        return {"filepath": key, "detections": list(SCENES[scene])}


def frame(scene):
    return np.full((H, W, 3), scene, dtype=np.uint8)


def detector():
    det = _detector([], ANSWERS)
    det._sn_detector = SceneDetector()
    return det


def plain(answer):
    detections, filtered = answer
    return ([(d.species, d.confidence, d.bbox, d.taxonomy) for d in detections],
            [(d.species, d.confidence, d.bbox, d.taxonomy, why) for d, why in filtered])


# --- SpeciesNet ---------------------------------------------------------------------

def test_a_batch_says_what_single_frames_say():
    frames = [frame(i) for i in range(len(SCENES))]
    single = [plain(detector().infer(f, **ASK)) for f in frames]

    batched = [plain(answer) for answer in detector().infer_batch(frames, **ASK)]

    assert batched == single
    assert [len(detections) for detections, _ in batched] == [1, 0, 0, 2, 1, 1, 0, 1, 0]
    assert [f[-1] for f in batched[1][1]] == ["no_animal_detected"]
    # Without the filtered list, as infer gives it.
    assert [len(d) for d in detector().infer_batch(frames, conf_threshold=0.3, generic_confidence=0.8)] \
        == [1, 0, 0, 2, 1, 1, 0, 1, 0]


def test_crops_of_several_frames_share_a_forward_pass_four_at_a_time():
    det = detector()

    det.infer_batch([frame(i) for i in range(len(SCENES))], **ASK)

    # dog | dog deer truck | faint | deer | dog | truck: eight crops, not six calls.
    assert [len(call) for call in det._sn_classifier.calls] == [4, 4]
    assert det.CLASSIFIER_BATCH == 4


def test_a_frame_without_a_box_costs_no_classifier_pass():
    det = detector()

    answers = det.infer_batch([frame(1), frame(6)], **ASK)

    assert det._sn_classifier.calls == []
    assert [[why for _, why in filtered] for _, filtered in answers] == [["no_animal_detected"]] * 2


def test_the_model_is_free_between_forward_passes(monkeypatch):
    """A live check on the same instance must get in between, so the lock is
    taken once per pass and never held while a frame is prepared."""
    det = detector()
    lock = det._instance_lock()
    passes = []

    def counted(target, name):
        real = getattr(target, name)

        def run(*args):
            assert lock.locked(), f"{name} ran without the model lock"
            passes.append(name)
            return real(*args)
        setattr(target, name, run)

    def unlocked(target, name):
        real = getattr(target, name)

        def run(*args, **kwargs):
            assert not lock.locked(), f"{name} ran with the model lock held"
            return real(*args, **kwargs)
        setattr(target, name, run)

    counted(det._sn_detector, "predict")
    counted(det._sn_classifier, "batch_predict")
    unlocked(det._sn_detector, "preprocess")
    unlocked(det._sn_classifier, "preprocess")
    unlocked(det._sn_ensemble, "combine")
    guard = type(det.model_lock)
    real_enter = guard.__enter__
    taken = []
    monkeypatch.setattr(guard, "__enter__", lambda self: (taken.append(1), real_enter(self))[1])

    answers = det.infer_batch([frame(0), frame(3), frame(7)], **ASK)

    assert not any(isinstance(a, Exception) for a in answers)
    assert passes == ["predict"] * 3 + ["batch_predict"] * 2
    assert len(taken) == len(passes)


def test_one_bad_frame_costs_only_itself(caplog):
    det = detector()

    answers = det.infer_batch([frame(0), frame(99), frame(7)], **ASK)

    assert isinstance(answers[1], ValueError)
    assert [plain(a) for a in (answers[0], answers[2])] == \
        [plain(detector().infer(frame(i), **ASK)) for i in (0, 7)]
    assert "one at a time" in caplog.text


def test_a_batch_the_gpu_has_no_room_for_goes_frame_by_frame():
    det = detector()
    real = det._sn_classifier.batch_predict

    def small_gpu(keys, imgs):
        if len(imgs) > 1:
            raise RuntimeError("CUDA out of memory")
        return real(keys, imgs)

    det._sn_classifier.batch_predict = small_gpu

    answers = det.infer_batch([frame(0), frame(7)], **ASK)

    assert [plain(a)[0][0][0] for a in answers] == [FULL_DOG_LABEL] * 2


# --- every other backend -----------------------------------------------------------------

def test_the_default_asks_frame_by_frame_and_hands_back_what_it_raised():
    det = ScriptedDetector(lambda call: RuntimeError("one-off") if call == 1 else dog())

    answers = det.infer_batch([frame(0)] * 3, **ASK)

    assert det.calls == 3
    assert [type(a) for a in answers] == [tuple, RuntimeError, tuple]


# --- the post-processor ----------------------------------------------------------------------

def test_the_post_processor_feeds_small_chunks_in_order(tmp_path, monkeypatch):
    chunks, tracked = [], []

    class Chunked(ScriptedDetector):
        def infer_batch(self, frames, **kwargs):
            chunks.append([int(round(float(f.mean()) / 9)) for f in frames])
            return super().infer_batch(frames, **kwargs)

    real_tracker = postprocess.create_tracker

    def watched(**kwargs):
        tracker = real_tracker(**kwargs)
        update = tracker.update
        tracker.update = lambda dets, frame, frame_idx: (
            tracked.append((frame_idx, int(round(float(frame.mean()) / 9)))),
            update(dets, frame, frame_idx=frame_idx))[1]
        return tracker

    monkeypatch.setattr(postprocess, "create_tracker", watched)

    result = processor(tmp_path, Chunked(lambda call: dog())).process_clip(make_clip(tmp_path))

    assert result.success and result.new_species == DOG_LABEL
    assert max(len(c) for c in chunks) == INFER_CHUNK_FRAMES > 1
    assert [f for c in chunks for f in c] == list(range(FRAMES))
    assert tracked == [(i, i) for i in range(FRAMES)]      # each frame with its own index


def test_one_chunk_of_frames_is_in_memory_at_a_time(tmp_path, monkeypatch):
    """A 2688x1512 frame is 12 MB, and several jobs can run at once."""
    read, held = [], []
    real = postprocess.ClipReader.sampled

    def watched(self, every, within=None):
        for index, frame in real(self, every, within):
            read.append(weakref.ref(frame))
            held.append(sum(ref() is not None for ref in read))
            yield index, frame
            del frame

    monkeypatch.setattr(postprocess.ClipReader, "sampled", watched)

    processor(tmp_path, ScriptedDetector(lambda call: dog())).process_clip(make_clip(tmp_path))

    assert len(held) == FRAMES > 2 * INFER_CHUNK_FRAMES
    assert max(held) <= INFER_CHUNK_FRAMES + 1             # and the last one dealt with


def test_a_bad_frame_in_a_chunk_is_one_error_in_the_result(tmp_path):
    det = detector()

    def dog_but_in_frame_5(img):
        if round(float(img.mean()) / 9) == 5:
            raise ValueError("a frame the model cannot take")
        return 0

    det._sn_detector.preprocess = dog_but_in_frame_5

    result = processor(tmp_path, det).process_clip(make_clip(tmp_path))

    assert result.success and result.inference_errors == 1
    assert result.new_species == FULL_DOG_LABEL and result.detection_frames == FRAMES - 1


def test_a_detector_with_nothing_but_infer_still_works(tmp_path):
    class Bare:
        calls = 0

        def infer(self, frame, conf_threshold=0.5, generic_confidence=None, return_filtered=False):
            Bare.calls += 1
            return dog(), []

    result = processor(tmp_path, Bare()).process_clip(make_clip(tmp_path))

    assert result.success and result.new_species == DOG_LABEL and Bare.calls == FRAMES


# --- the colour conversion ----------------------------------------------------------------------

@pytest.mark.parametrize("backend", [MegaDetectorBackend, SpeciesNetDetector])
def test_pil_is_handed_a_plain_rgb_array(backend):
    """A reversed view gives the same picture, but PIL copies it pixel by
    pixel with the GIL held: 25 ms in which no camera could be read."""
    bgr = np.random.default_rng(0).integers(0, 255, (48, 64, 3), np.uint8)
    given = []

    class PIL:
        @staticmethod
        def fromarray(arr):
            given.append(arr)
            return arr

    if backend is SpeciesNetDetector:
        det = detector()
        det._sn_detector.preprocess = lambda img: 1
    else:
        det = object.__new__(MegaDetectorBackend)
        det._detector = type("Found", (), {
            "preprocess": lambda self, img: img, "predict": lambda self, key, img: {"detections": []}})()
        for name in ("prep", "infer", "post"):
            setattr(det, f"_stage_t_{name}", 0.0)
            setattr(det, f"_stage_t_{name}_max", 0.0)
        det._stage_count = 0
    det._PILImage = PIL

    det.infer(bgr)

    rgb, = given
    assert np.array_equal(rgb, bgr[:, :, ::-1])
    assert rgb.flags["C_CONTIGUOUS"] and rgb.strides[2] == 1


def test_a_grey_frame_passes_as_it_is():
    grey = np.zeros((4, 4), dtype=np.uint8)
    assert _to_rgb(grey) is grey
