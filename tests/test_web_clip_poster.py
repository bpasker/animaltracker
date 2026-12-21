"""The clip page's poster: the frame where the animal was seen best, cut to the
video's shape around it.

Background (design pass, 2026-12-21). The player's poster was the first key
frame, a square crop, which sat in the wide player with bars either side. The
whole frame was no better on a phone: a deer 6% of jessDahuaBack's 2688-px
frame was a speck, and the play button sat on it. ``GET /api/poster/<path>``
picks the sighting by confidence for the size of its box, never one of the
people ``animals_in_log`` leaves out, and cuts the frame so the animal is a
third of the picture, off the middle.
"""
from __future__ import annotations

import asyncio
import json

import cv2
import numpy as np
import pytest

from animaltracker.web import (
    POSTER_MAX_WIDTH, POSTER_MIN_SHARE, WebServer, clip_poster_jpeg, poster_crop, poster_sighting,
)

CLIP = "cam1/2026/12/20/1797811445_mammalia_artiodactyla_cervidae.mp4"


def accepted(frame, box, confidence):
    return {"frame_idx": frame, "event": "accepted", "species": "mammalia_artiodactyla_cervidae",
            "confidence": confidence, "bbox": list(box)}


def write_log(path, entries):
    path.write_text(json.dumps({"log_entries": entries}))
    return path


# --- which frame -----------------------------------------------------------------

def test_a_close_clear_look_beats_a_sure_distant_one(tmp_path):
    log = write_log(tmp_path / "x.log.json", [
        accepted(10, (100, 100, 120, 120), 0.99),         # sure, 20 px
        accepted(40, (100, 100, 400, 300), 0.70),         # likely, 300 px
    ])
    assert poster_sighting(log, 100) == (40, (100.0, 100.0, 400.0, 300.0))


def test_a_person_is_never_the_poster(tmp_path):
    big = (0, 0, 800, 600)
    log = write_log(tmp_path / "x.log.json", [
        accepted(5, (10, 10, 60, 60), 0.6),
        accepted(30, big, 0.9),
        {"frame_idx": 30, "event": "person_recognized", "bbox": list(big)},
    ])
    assert poster_sighting(log, 100)[0] == 5


@pytest.mark.parametrize("content", [None, "not json", json.dumps({"log_entries": []}),
                                     json.dumps({"log_entries": [{"event": "accepted", "bbox": [1, 2]}]})])
def test_without_a_sighting_it_is_the_middle_of_the_clip(tmp_path, content):
    log = tmp_path / "x.log.json"
    if content is not None:
        log.write_text(content)
    assert poster_sighting(log, 101) == (50, None)


def test_a_frame_past_the_end_is_the_last(tmp_path):
    log = write_log(tmp_path / "x.log.json", [accepted(500, (0, 0, 50, 50), 0.9)])
    assert poster_sighting(log, 120)[0] == 119


# --- which part of it ------------------------------------------------------------

def test_without_a_box_the_whole_frame():
    assert poster_crop(None, 2688, 1520) == (0, 0, 2688, 1520)


def test_a_small_animal_is_cut_to_the_frame_shape_and_seen():
    # jessDahuaBack's deer, 1797811445: 175 x 118 px of 2688 x 1520.
    box = (1219, 680, 1394, 798)
    left, top, right, bottom = poster_crop(box, 2688, 1520)
    w, h = right - left, bottom - top
    assert abs(w / h - 2688 / 1520) < 0.01                       # no bars in the player
    assert w == round(2688 * POSTER_MIN_SHARE)                   # never cut finer than that
    assert left <= box[0] and right >= box[2] and top <= box[1] and bottom >= box[3]
    across = ((box[0] + box[2]) / 2 - left) / w
    assert abs(across - 1 / 3) < 0.01                            # off the play button


def test_an_animal_on_the_right_sits_on_the_right_third():
    box = (2000, 700, 2100, 800)
    left, _, right, _ = poster_crop(box, 2688, 1520)
    assert abs((2050 - left) / (right - left) - 2 / 3) < 0.01


def test_the_cut_stays_inside_the_frame():
    for box in [(0, 0, 40, 40), (2650, 1490, 2688, 1520), (0, 1480, 30, 1520)]:
        left, top, right, bottom = poster_crop(box, 2688, 1520)
        assert 0 <= left < right <= 2688 and 0 <= top < bottom <= 1520


def test_a_close_animal_keeps_the_whole_frame():
    assert poster_crop((100, 100, 1500, 1100), 1600, 1200) == (0, 0, 1600, 1200)


# --- the picture -----------------------------------------------------------------

def write_clip(path, frames=12, size=(640, 360)):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    if not out.isOpened():
        pytest.skip("this OpenCV cannot write mp4v")
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), i * 20, np.uint8)
        out.write(frame)
    out.release()
    return path


def test_the_picture_is_the_cut_of_the_chosen_frame(tmp_path):
    clip = write_clip(tmp_path / "a.mp4")
    write_log(clip.with_suffix(".log.json"), [accepted(9, (300, 150, 340, 180), 0.9)])
    body = clip_poster_jpeg(clip)
    image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape[1] == round(640 * POSTER_MIN_SHARE)
    assert abs(image.shape[1] / image.shape[0] - 640 / 360) < 0.02
    assert abs(int(image.mean()) - 9 * 20) <= 6                 # frame 9, not the first


def test_a_wide_frame_is_made_smaller(tmp_path):
    clip = write_clip(tmp_path / "a.mp4", frames=3, size=(2688, 1520))
    image = cv2.imdecode(np.frombuffer(clip_poster_jpeg(clip), np.uint8), cv2.IMREAD_COLOR)
    assert image.shape[1] == POSTER_MAX_WIDTH


def test_a_file_that_is_no_video_has_no_poster(tmp_path):
    bad = tmp_path / "a.mp4"
    bad.write_bytes(b"not a video")
    assert clip_poster_jpeg(bad) is None


# --- the endpoint ----------------------------------------------------------------

class Request:
    def __init__(self, path):
        self.match_info = {"path": path}
        self.query = {}


@pytest.fixture
def server(tmp_path):
    return WebServer({}, tmp_path / "storage", tmp_path / "logs", port=0)


def ask(server, path):
    return asyncio.run(server.handle_clip_poster(Request(path)))


def test_the_endpoint_answers_with_a_jpeg(server, tmp_path):
    write_clip(tmp_path / "storage" / "clips" / CLIP)
    response = ask(server, CLIP)
    assert response.status == 200
    assert response.content_type == "image/jpeg"
    assert response.body[:2] == b"\xff\xd8"


@pytest.mark.parametrize("path", ["cam1/2026/12/20/missing.mp4", "../../outside.mp4", "/etc/passwd",
                                  "cam1/2026/12/20/1797811445_mammalia_artiodactyla_cervidae.log.json"])
def test_nothing_but_a_clip_in_the_archive(server, tmp_path, path):
    write_clip(tmp_path / "storage" / "clips" / CLIP)
    (tmp_path / "storage" / "clips" / CLIP).with_suffix(".log.json").write_text("{}")
    (tmp_path / "outside.mp4").write_bytes(b"x")
    assert ask(server, path).status == 404


def test_a_clip_that_cannot_be_read_says_so(server, tmp_path):
    clip = tmp_path / "storage" / "clips" / CLIP
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"not a video")
    assert ask(server, CLIP).status == 422
