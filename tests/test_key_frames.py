"""A track's key frame is its best picture, not its surest sighting.

Background (2026-12-21, at the user's request to get the best image of the
animal): the key frame is the card's thumbnail, the alert's photo and the
clip page's picture, and it was the sighting the classifier was surest of. Of
an animal seen well nearly every frame reads 0.95 to 1.00, so on 92 tracks of
49 real clips it showed squirrels and deer from behind or head down beside
side views twice their size, a dog half out of the frame behind the camera's
watermark, a close-up blurred by the dog's own motion. ``key_frames.score``
weighs size, blur and the frame's edges as well; how much confidence still
counts was settled by the pictures that went wrong when it counted for less
(a deer behind a bush or a tree trunk, a rabbit blurred on busy grass, two
raccoons in one box), which is what the ranking tests below pin down.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest
from test_person_shadow_evidence import EVENT_TS, ScriptedDetector, animal

from animaltracker import key_frames
from animaltracker.key_frames import Picture
from animaltracker.postprocess import ClipPostProcessor, build_processing_settings
from animaltracker.tracker import ObjectTracker, TrackInfo

DEER = "mammalia_cetartiodactyla_cervidae_odocoileus_virginianus"
SQUIRREL = "mammalia_rodentia_sciuridae_sciurus_carolinensis"
WIDTH, HEIGHT, FRAMES = 320, 240, 60


def texture(seed: int = 0, size=(HEIGHT, WIDTH)) -> np.ndarray:
    """Fur, leaves: detail at every scale."""
    rng = np.random.default_rng(seed)
    grey = cv2.resize(rng.integers(0, 255, (size[0] // 4, size[1] // 4), np.uint8), size[::-1],
                      interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(np.maximum(grey, rng.integers(0, 255, size, np.uint8) // 2), cv2.COLOR_GRAY2BGR)


def blurred(frame: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(frame, (0, 0), 3)


def picture(size: float, detail: float = 100.0, sides: int = 0) -> Picture:
    return Picture(size=size, sides=sides, detail=detail)


def track_of(*sightings) -> TrackInfo:
    """A track of ``(species, confidence, box, picture)``, each with a frame of its own."""
    info = TrackInfo(track_id=1)
    for i, (species, confidence, box, seen) in enumerate(sightings):
        info.add_classification(species, confidence, None, box, i, np.full((4, 4, 3), i, np.uint8), picture=seen)
    return info


def key_frame_of(info: TrackInfo, species: str = DEER) -> int:
    """Which sighting the key frame shows, by the value its frame was filled with.

    A blur is judged against the animal's other sightings, so the frame
    kept while the track grew may not be the best once it is whole; the
    analysis then reads that one again (``_find_missing_key_frames``), as
    this does.
    """
    missing = info.missing_key_frame()
    if missing is not None:
        info.hold_frame(missing, np.full((4, 4, 3), missing.frame_idx, np.uint8))
    return int(info.get_best_frame_for_species(species)[0][0, 0, 0])


# -- measuring ---------------------------------------------------------------

def test_a_blur_has_less_detail_than_the_same_view_sharp():
    frame = texture()
    box = [100.0, 60.0, 220.0, 180.0]

    assert key_frames.measure(blurred(frame), box).detail < key_frames.measure(frame, box).detail / 4


def test_a_bigger_view_of_the_same_thing_is_not_less_sharp():
    # Measured at the box's own size, a small box seemed the sharper: its
    # edges fill more of it. A dog crossing the snow came closer and lost.
    small = texture(1, (80, 80))
    big = cv2.resize(small, (240, 240), interpolation=cv2.INTER_CUBIC)
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    frame[0:240, 0:240] = big
    frame[0:80, 240:320] = small

    near = key_frames.measure(frame, [0.0, 0.0, 240.0, 240.0])
    far = key_frames.measure(frame, [240.0, 0.0, 320.0, 80.0])
    assert near.size == pytest.approx(3 * far.size)
    assert near.detail > 0.7 * far.detail


@pytest.mark.parametrize("box, sides", [
    ([100.0, 60.0, 220.0, 180.0], 0),
    ([0.0, 60.0, 220.0, 180.0], 1),
    ([100.0, 60.0, 320.0, 240.0], 2),
    ([-5.0, -5.0, 330.0, 250.0], 4),
])
def test_the_edges_a_box_touches_are_counted(box, sides):
    assert key_frames.measure(texture(), box).sides == sides


def test_what_cannot_be_measured_is_no_picture():
    assert key_frames.measure(None, [1.0, 1.0, 9.0, 9.0]) is None
    assert key_frames.measure(texture(), None) is None
    assert key_frames.measure(texture(), [400.0, 300.0, 500.0, 400.0]).size == 0       # beyond the frame
    gray = cv2.cvtColor(texture(), cv2.COLOR_BGR2GRAY)
    assert key_frames.measure(gray, [100.0, 60.0, 220.0, 180.0]).detail > 0


def test_a_box_as_big_as_the_frame_is_measured_like_any_other():
    frame = cv2.resize(texture(2), (2688, 1512), interpolation=cv2.INTER_NEAREST)
    whole = key_frames.measure(frame, [0.0, 0.0, 2688.0, 1512.0])

    patch = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    exact = cv2.Laplacian(cv2.resize(patch, (160, 90), interpolation=cv2.INTER_AREA), cv2.CV_32F).var()
    assert whole.detail == pytest.approx(exact, rel=0.01)


# -- ranking -------------------------------------------------------------------

def test_a_near_sure_side_view_beats_a_sure_one_from_behind():
    info = track_of((DEER, 0.99, [0, 0, 69, 129], picture(94)),       # from behind, tail up
                    (DEER, 0.97, [0, 0, 165, 111], picture(135)))     # side on
    assert key_frame_of(info) == 1


def test_a_much_less_sure_sighting_does_not_win_on_size():
    # The same deer a little bigger behind a bush, read at 0.91 instead of 1.00.
    info = track_of((DEER, 1.00, [0, 0, 193, 135], picture(161)),
                    (DEER, 0.91, [0, 0, 208, 138], picture(169)))
    assert key_frame_of(info) == 0


def test_busy_surroundings_earn_nothing():
    # The deer behind the feeder's pole: its box held nine times the detail of
    # the clear view, and won when detail counted for a picture.
    info = track_of((DEER, 1.00, [0, 0, 162, 162], picture(162, detail=100)),
                    (DEER, 0.96, [0, 0, 170, 170], picture(170, detail=900)),
                    (DEER, 0.60, [0, 0, 60, 60], picture(60, detail=100)))
    assert key_frame_of(info) == 0


def test_a_blur_loses_to_a_sharp_view_of_the_same_size():
    info = track_of((DEER, 0.99, [0, 0, 100, 100], picture(100, detail=20)),
                    (DEER, 0.95, [0, 0, 100, 100], picture(100, detail=400)),
                    (DEER, 0.95, [0, 0, 100, 100], picture(100, detail=380)))
    assert key_frame_of(info) == 1


def test_an_animal_cut_off_by_the_frame_loses_to_a_whole_one():
    info = track_of((DEER, 0.98, [0, 0, 120, 120], picture(120, sides=1)),
                    (DEER, 0.96, [0, 0, 110, 110], picture(110)))
    assert key_frame_of(info) == 1


def test_the_key_frame_is_of_what_the_track_is_named():
    info = track_of((DEER, 0.80, [0, 0, 50, 50], picture(50)),
                    ("animal", 0.95, [0, 0, 300, 300], picture(300)))
    assert key_frame_of(info, DEER) == 0
    assert int(info.get_best_frame()[0][0, 0, 0]) == 1      # the best picture of all


def test_without_pictures_the_surest_sighting_is_the_key_frame():
    # The live tracker measures nothing; it is as it was.
    info = TrackInfo(track_id=1)
    for i, confidence in enumerate((0.6, 0.9, 0.7)):
        info.add_classification(DEER, confidence, None, [0, 0, 10 + i, 10], i)
    assert (info.best_confidence, info.best_bbox) == (0.9, [0, 0, 11, 10])


def test_merged_tracks_keep_the_better_picture_of_the_two():
    host = track_of((DEER, 0.99, [0, 0, 60, 60], picture(60)))
    other = track_of((DEER, 0.95, [0, 0, 200, 200], picture(200)))
    other.species_best_frames[DEER].frame[:] = 7
    ObjectTracker._absorb_track(host, other)

    assert key_frame_of(host) == 7 and int(host.best_frame[0, 0, 0]) == 7


def test_a_better_picture_without_its_frame_is_read_again():
    info = track_of((DEER, 0.99, [0, 0, 60, 60], picture(60)))
    # A sighting the motion link placed: measured, but its frame not kept.
    info.add_classification(DEER, 0.97, None, [0, 0, 200, 200], 5, picture=picture(200))

    missing = info.missing_key_frame()
    assert missing is not None and missing.frame_idx == 5
    info.hold_frame(missing, np.full((4, 4, 3), 5, np.uint8))
    assert key_frame_of(info) == 5 and info.missing_key_frame() is None


def test_a_rename_keeps_the_best_picture():
    info = track_of(("bird", 0.99, [0, 0, 40, 40], picture(40)),
                    (SQUIRREL, 0.90, [0, 0, 150, 150], picture(150)))
    info.rename(DEER)
    assert key_frame_of(info) == 1


def test_taking_out_the_best_picture_falls_back_to_the_next():
    info = track_of((DEER, 0.9, [0, 0, 100, 100], picture(100)),
                    (SQUIRREL, 0.9, [0, 0, 200, 200], picture(200)))
    assert int(info.best_frame[0, 0, 0]) == 1
    info.take_out(lambda c: c.species == SQUIRREL)
    assert int(info.best_frame[0, 0, 0]) == 0 and info.best_picture.size == 100


# -- a clip ------------------------------------------------------------------

def write_clip(tmp_path, frame_at) -> object:
    path = tmp_path / "clips" / "cam1" / "2026" / "12" / "21" / f"{EVENT_TS}_animal.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (WIDTH, HEIGHT))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write mp4v test clips")
    for i in range(FRAMES):
        writer.write(frame_at(i))
    writer.release()
    return path


def key_frame(tmp_path, frame_at, script) -> tuple:
    """The deer's key frame, as (frame, confidence, box), of a clip of ``frame_at(i)``.

    The clip is sampled every second frame: call ``n`` sees frame ``2n``."""
    clip = write_clip(tmp_path, frame_at)
    settings = build_processing_settings(None, {"sample_rate": 2})
    result = ClipPostProcessor(detector=ScriptedDetector(script), storage_root=tmp_path,
                               settings=settings).process_clip(clip, update_filename=False)
    assert result.success and result.new_species == DEER and len(result.thumbnails_saved) == 1
    (kept,) = result.species_results[DEER].key_frames
    return kept


def test_a_clip_shows_the_deer_side_on_not_its_surest_sighting(tmp_path):
    back, side = [130.0, 90.0, 170.0, 150.0], [110.0, 90.0, 210.0, 160.0]
    frame = texture(3)

    def script(call):
        if 1 <= call <= 3:
            return [animal(DEER, 0.99, back)], []
        if 4 <= call <= 6:
            return [animal(DEER, 0.95, side)], []
        return [], []

    assert key_frame(tmp_path, lambda i: frame, script)[2] == side


def test_a_clip_shows_the_deer_sharp_not_blurred(tmp_path):
    box = [110.0, 70.0, 210.0, 170.0]
    sharp = texture(4)
    soft = blurred(sharp)

    def script(call):
        # The deer stands still, and is surest where the camera blurs it.
        return ([animal(DEER, 0.99 if call >= 5 else 0.95, box)], []) if 1 <= call <= 6 else ([], [])

    frame, confidence, kept = key_frame(tmp_path, lambda i: soft if i >= 9 else sharp, script)
    assert kept == box and confidence == pytest.approx(0.95)
    assert key_frames.measure(frame, box).detail > 4 * key_frames.measure(soft, box).detail
