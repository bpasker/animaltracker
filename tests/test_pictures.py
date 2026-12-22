"""The animals' large pictures (``pictures.py``) and their paths (``sightings.py``)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from animaltracker import pictures
from animaltracker.pictures import (
    LARGE, LEAST, SMALL, PictureKeeper, PictureReader, bring_up_to_date, cut_around, picture_of)
from animaltracker.sightings import best_sightings, own_sightings, path_of

DEER = "mammalia_artiodactyla_cervidae"
DOG = "mammalia_carnivora_canidae_canis_familiaris"
RACCOON = "mammalia_carnivora_procyonidae"
DAY = "2026/12/20"


def seen(frame, box, species=DEER, confidence=0.9, event="accepted"):
    return {"frame_idx": frame, "event": event, "species": species, "confidence": confidence, "bbox": list(box)}


def log(*entries, fps=10.0, size=(1600, 1200), **more):
    return {"video": {"fps": fps, "width": size[0], "height": size[1]}, "log_entries": list(entries), **more}


def at(x, y, side=100):
    return (x - side / 2, y - side / 2, x + side / 2, y + side / 2)


# --- which sighting ---------------------------------------------------------

def test_a_close_look_beats_a_sure_distant_one_and_a_whole_animal_half_a_one():
    entries = [seen(10, at(500, 500, 40), confidence=0.99), seen(40, at(800, 600, 300), confidence=0.8),
               seen(70, (0, 0, 320, 300), confidence=0.8)]
    assert [s.frame for s in best_sightings(log(*entries), DEER, 3, 5)] == [40, 70, 10]


def test_the_candidates_are_not_all_of_one_moment():
    entries = [seen(n, at(500, 500, 200 - n)) for n in range(20)]
    assert [s.frame for s in best_sightings(log(*entries), DEER, 3, 5)] == [0, 5, 10]


def test_the_picture_is_of_the_animal_the_clip_is_named_for():
    entries = [seen(1, at(400, 400, 300), DOG), seen(2, at(900, 900, 80), RACCOON)]
    assert [s.frame for s in own_sightings(log(*entries), RACCOON)] == [2]
    assert [s.frame for s in own_sightings(log(*entries), DEER)] == [1, 2], "none by that name: any"


def test_a_name_by_hand_leaves_it_the_same_animal():
    entries = [seen(1, at(400, 400, 300), DOG), seen(2, at(900, 900, 80), RACCOON)]
    named = log(*entries, named={"label": DEER, "was": RACCOON})
    assert [s.frame for s in own_sightings(named, DEER)] == [2]


def test_a_person_is_nobody_s_picture():
    box = at(500, 500, 400)
    entries = [seen(1, at(400, 400, 50)), seen(2, box), seen(2, box, event="person_recognized")]
    assert [s.frame for s in best_sightings(log(*entries), DEER, 3, 1)] == [1]


# --- where it goes ----------------------------------------------------------

def test_the_path_follows_one_animal_past_another():
    entries = []
    for n in range(0, 100, 5):
        entries.append(seen(n, at(200 + 10 * n, 600, 120)))
        entries.append(seen(n, at(1200 - 10 * n, 640, 90), confidence=0.6))
    path = path_of(log(*entries), DEER)
    xs = [x for _, x, _ in path["points"]]
    assert xs == sorted(xs) and xs[0] < 320 and xs[-1] > 1080
    assert path["width"] == 1600 and path["size"] == 120


def test_a_box_far_off_is_somebody_else_until_the_animal_is_long_gone():
    walk = [seen(n, at(300, 300)) for n in range(0, 30, 5)]
    path = path_of(log(*walk, seen(30, at(1500, 1100), confidence=0.5)), DEER)
    assert max(x for _, x, _ in path["points"]) <= 300
    path = path_of(log(*walk, seen(100, at(1500, 1100), confidence=0.5)), DEER)
    assert path["points"][-1] == [10.0, 1500, 1100]


def test_the_path_does_not_shake():
    entries = [seen(n, at(500 + (25 if n % 2 else -25), 500)) for n in range(0, 60)]
    xs = [x for _, x, _ in path_of(log(*entries), DEER)["points"]]
    assert max(xs) - min(xs) <= 12


@pytest.mark.parametrize("empty", [{}, {"log_entries": []}, log(), {"video": {"fps": 0, "width": 9, "height": 9},
                                                                    "log_entries": [seen(1, at(5, 5))]},
                                   {"video": None, "log_entries": [seen(1, at(5, 5))]},
                                   log(seen(1, (5, 5, 5, 5))), log({"event": "accepted", "bbox": [1, 2]})])
def test_without_a_sighting_or_a_size_there_is_no_path(empty):
    assert path_of(empty, DEER) is None


# --- which part of the frame ------------------------------------------------

@pytest.mark.parametrize("box", [at(800, 600, 60), at(800, 600, 500), at(20, 20, 60), at(1580, 1190, 60),
                                 (0, 0, 1600, 1200), (700, 100, 760, 900)])
def test_the_cut_is_five_to_four_inside_the_frame_with_the_animal_in_it(box):
    left, top, right, bottom = cut_around(box, 1600, 1200)
    assert 0 <= left < right <= 1600 and 0 <= top < bottom <= 1200
    assert abs((right - left) / (bottom - top) - 1.25) < 0.01 and right - left >= LEAST
    if box[2] - box[0] < 900 and box[3] - box[1] < 1000:
        assert left <= max(0, box[0]) and right >= min(1600, box[2]) and top <= max(0, box[1]) and bottom >= min(1200, box[3])


def test_a_frame_smaller_than_the_least_is_shown_whole():
    assert cut_around(at(200, 100, 20), 400, 320) == (0, 0, 400, 320)


# --- real files -------------------------------------------------------------

@pytest.fixture(scope="module")
def footage(tmp_path_factory):
    """Thirty frames, each of its own brightness; a chequered animal that is
    sharp from frame 20 on."""
    path = tmp_path_factory.mktemp("footage") / "clip.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1600, 1200))
    if not out.isOpened():
        pytest.skip("this OpenCV cannot write mp4v")
    cells = np.kron(np.indices((10, 10)).sum(axis=0) % 2, np.ones((30, 30))).astype(np.uint8) * 120
    for n in range(30):
        frame = np.full((1200, 1600, 3), 20 + 4 * n, np.uint8)
        animal = cells if n >= 20 else cv2.GaussianBlur(cells, (0, 0), 25)
        frame[450:750, 650:950] += animal[..., None]
        out.write(frame)
    out.release()
    return path


@pytest.fixture
def storage(tmp_path, footage):
    def clip(epoch, label=DEER, *entries, camera="back"):
        path = tmp_path / "clips" / camera / DAY / f"{epoch}_{label}.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(footage, path)
        path.with_suffix(".log.json").write_text(json.dumps(log(*(entries or (
            seen(5, at(800, 600, 300)), seen(25, at(800, 600, 300)))))))
        return path
    return tmp_path, clip


def test_of_the_best_sightings_the_sharpest_is_the_picture(storage):
    _, clip = storage
    path = clip(1797700001)
    image, worth = picture_of(path, json.loads(path.with_suffix(".log.json").read_text()))
    assert image.shape[0] == 500 and image.shape[1] in (624, 625, 626)
    assert abs(int(image[5, 5].mean()) - (20 + 4 * 25)) <= 6 and worth > 0


def test_a_run_makes_what_is_missing_and_takes_away_what_is_not_wanted(storage):
    root, clip = storage
    first, second = clip(1797700001), clip(1797700002)
    assert bring_up_to_date(root, "back") == (2, 0) and bring_up_to_date(root, "back") == (0, 0)
    folder = root / "pictures/back"
    sizes = [cv2.imread(str(folder / f"1797700001{s}.jpg")).shape[1] for s in ("", "-s")]
    assert sizes[0] <= LARGE and sizes[1] <= SMALL and sizes[0] >= sizes[1]
    second.unlink()
    second.with_suffix(".log.json").unlink()
    first.rename(first.with_name(f"1797700001_{RACCOON}.mp4"))
    first.with_suffix(".log.json").rename(first.with_name(f"1797700001_{RACCOON}.log.json"))
    assert bring_up_to_date(root, "back") == (0, 0), "another name is no other picture"
    assert sorted(p.name for p in folder.iterdir()) == ["1797700001-s.jpg", "1797700001.jpg", "pictures.json"]


def test_a_new_analysis_makes_a_new_picture_at_a_new_address(storage):
    root, clip = storage
    path = clip(1797700001)
    bring_up_to_date(root, "back")
    before = PictureReader(root).of("back")["1797700001"][0]
    path.with_suffix(".log.json").write_text(json.dumps(log(seen(8, at(300, 300, 200)), more=1)))
    assert bring_up_to_date(root, "back") == (1, 0)
    assert PictureReader(root).of("back")["1797700001"][0] != before


def test_a_clip_that_cannot_be_read_is_tried_three_times_and_no_more(storage):
    root, clip = storage
    clip(1797700001).write_bytes(b"not a video")
    clip(1797700002)
    assert [bring_up_to_date(root, "back") for _ in range(5)] == [(1, 1), (0, 1), (0, 1), (0, 0), (0, 0)]
    assert list(PictureReader(root).of("back")) == ["1797700002"]


def test_a_log_that_could_not_be_read_once_is_read_the_next_time(storage, monkeypatch):
    """It was taken for an empty one, and the clip noted for good as showing
    nobody; an unreadable index had every picture made again."""
    root, clip = storage
    path = clip(1797700001)
    real = open

    def away(name, *args, **kwargs):
        if str(name) == str(broken):
            raise OSError(5, "Input/output error")
        return real(name, *args, **kwargs)
    monkeypatch.setattr("builtins.open", away)
    broken = path.with_suffix(".log.json")
    assert bring_up_to_date(root, "back") == (0, 1)
    broken = None
    assert bring_up_to_date(root, "back") == (1, 0)
    broken = root / "pictures/back/pictures.json"
    with pytest.raises(OSError):
        bring_up_to_date(root, "back")
    broken = None
    assert bring_up_to_date(root, "back") == (0, 0)


def test_a_clip_with_nobody_in_it_has_none_and_an_unanalysed_one_waits(storage):
    root, clip = storage
    clip(1797700001, DEER, {"event": "detector_filtered"})
    clip(1797700002).with_suffix(".log.json").unlink()
    assert bring_up_to_date(root, "back") == (0, 0) and PictureReader(root).of("back") == {}


def test_a_share_that_does_not_answer_takes_no_picture_away(storage, monkeypatch):
    root, clip = storage
    clip(1797700001)
    bring_up_to_date(root, "back")

    def stale(*args):
        raise OSError("Stale file handle")
    monkeypatch.setattr(pictures.os, "scandir", stale)
    with pytest.raises(OSError):
        bring_up_to_date(root, "back")
    assert (root / "pictures/back/1797700001.jpg").exists()


def test_only_pictures_are_served(storage):
    root, clip = storage
    clip(1797700001)
    bring_up_to_date(root, "back")
    reader = PictureReader(root)
    assert reader.file("back", "1797700001-s.jpg") and reader.file("back", "1797700001.jpg")
    for camera, name in (("back", "pictures.json"), ("back", "../../clips/x.jpg"), ("..", "1797700001.jpg"),
                         (".", "1797700001.jpg"), ("back", "1797700009.jpg"), ("", "1797700001.jpg")):
        assert reader.file(camera, name) is None


def test_the_keeper_runs_when_a_clip_is_new(storage, monkeypatch):
    root, clip = storage
    runs = []
    keeper = PictureKeeper(root)
    monkeypatch.setattr(keeper, "run_command", lambda command: runs.append(command) or True)
    monkeypatch.setattr(pictures.time, "time", lambda: 1797700000.0)
    assert not keeper.check(), "nothing was ever recorded"
    clip(1797700001)
    assert keeper.check() and not keeper.check() and len(runs) == 1
    assert runs[0][1:] == ["-m", "animaltracker.pictures", "--storage", str(root)]
    clip(1797700002, camera="front")
    assert keeper.check()
    monkeypatch.setattr(pictures.time, "time", lambda: 1797700000.0 + 3600)
    assert keeper.check(), "and once an hour, for a clip analysed again"


def test_the_whole_run_as_the_service_starts_it(storage):
    root, clip = storage
    clip(1797700001)
    keeper = PictureKeeper(root)
    assert keeper.check() and Path(root / "pictures/back/1797700001.jpg").exists()
