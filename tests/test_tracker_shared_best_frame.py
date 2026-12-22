"""A track keeps one copy of its best frame, not two.

Background (code review, 2026-12-11): a new best detection was nearly always
the track's best overall and the best of its species, and the same frame was
copied for each record: 23.5 MB a track at 2688x1512. Both records now hold
the one copy, so nothing that reads a key frame may draw on it.
"""
from __future__ import annotations

import numpy as np
import pytest

from animaltracker.postprocess import ClipPostProcessor, ProcessingSettings
from animaltracker.storage import StorageManager
from animaltracker.tracker import ObjectTracker, TrackInfo

DOG = "mammalia_carnivora_canidae"
CAT = "mammalia_carnivora_felidae"
BOX = [40.0, 40.0, 90.0, 90.0]


def frame(value):
    return np.full((240, 320, 3), value, dtype=np.uint8)


def seen(*votes):
    info = TrackInfo(track_id=1)
    for i, (species, confidence) in enumerate(votes):
        info.add_classification(species, confidence, None, BOX, i, frame(i))
    return info


def test_both_records_hold_the_one_copy():
    live = frame(0)
    info = TrackInfo(track_id=1)
    info.add_classification(DOG, 0.9, None, BOX, 0, live)

    assert info.best_frame is info.species_best_frames[DOG][0]
    assert info.best_frame is not live                  # the caller's buffer is not ours to keep
    live[:] = 255
    assert info.best_frame.max() == 0


def test_each_record_still_keeps_its_own_best():
    info = seen((DOG, 0.6), (CAT, 0.5), (DOG, 0.4), (CAT, 0.8), (DOG, 0.7))

    assert (info.best_confidence, info.best_frame.max()) == (0.8, 3)
    assert [(sp, held.confidence, held.frame.max()) for sp, held in info.species_best_frames.items()] == \
        [(DOG, 0.7, 4), (CAT, 0.8, 3)]


def test_a_vote_that_is_no_best_copies_nothing():
    class Frame(np.ndarray):
        copies = 0

        def copy(self, *args, **kwargs):
            Frame.copies += 1
            return super().copy(*args, **kwargs)

    info = TrackInfo(track_id=1)
    for confidence in (0.9, 0.5, 0.9):
        info.add_classification(DOG, confidence, None, BOX, 0, frame(1).view(Frame))

    assert Frame.copies == 1


def test_a_vote_without_a_frame_changes_no_frame():
    info = seen((DOG, 0.6))
    kept = info.best_frame
    info.add_classification(DOG, 0.9, None, [1.0, 1.0, 2.0, 2.0], 1)

    # Nor what is said of the frame: its confidence and box are its own.
    assert (info.best_confidence, info.best_bbox) == (0.6, BOX)
    assert info.best_frame is kept and info.species_best_frames[DOG][0] is kept


@pytest.mark.parametrize("cropped", [True, False])
@pytest.mark.parametrize("bbox", [BOX, None, [5.0, 5.0, 6.0, 6.0]])
def test_writing_key_frames_draws_on_a_copy(tmp_path, cropped, bbox):
    tracker = object.__new__(ObjectTracker)
    info = TrackInfo(track_id=1)
    info.add_classification(DOG, 0.9, None, bbox, 0, np.random.default_rng(0).integers(
        0, 255, (240, 320, 3), np.uint8))
    tracker.tracks = {1: info}
    before = info.best_frame.copy()
    proc = ClipPostProcessor(detector=object(), storage_root=tmp_path,
                             settings=ProcessingSettings(thumbnail_cropped=cropped))
    clip = tmp_path / "1789000000_animal.mp4"

    assert len(proc._save_track_thumbnails(clip, tracker)) == 1
    results = proc._build_tracked_species_results(tracker)
    assert len(proc._save_thumbnails(clip, results)) == 1
    storage = StorageManager(storage_root=tmp_path / "storage", logs_root=tmp_path / "logs")
    assert len(storage.save_detection_thumbnails(clip, {DOG: [info.get_best_frame()]})) == 1

    assert np.array_equal(info.best_frame, before)
