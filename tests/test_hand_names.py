"""A clip's name given by hand (``hand_names.py``).

The review of 2026-12-21 found 14 of 51 unusual clips named wrongly, six of
which no reanalysis would put right. What must hold: the clip moves as a
whole, a later analysis leaves the name alone, and the analysis' own name can
be had back.
"""
from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from animaltracker import hand_names
from animaltracker.analysis_recovery import ClipAnalysisRegistry, find_unfinished_clips
from animaltracker.hand_names import NAMES, CannotName, name_clip, named_in_log, own_tracks
from animaltracker.pets import PET_SPECIES, pets_in_log
from animaltracker.species_names import UNIDENTIFIED_KIND, animal_kind
from animaltracker.web import WebServer

CAT = "mammalia_carnivora_felidae_felis_catus"
RACCOON = "mammalia_carnivora_procyonidae"
BIRD = "bird"
DAY = "back/2026/12/20"


def track(track_id, species):
    return {"track_id": track_id, "best_species": species, "first_frame": track_id, "last_frame": track_id + 9}


@pytest.fixture
def storage(tmp_path):
    (tmp_path / "clips" / DAY).mkdir(parents=True)
    pets = tmp_path / "pets/back"
    pets.mkdir(parents=True)
    np.savez(pets / "Spotted dog.npz", looks=np.zeros((1, 2)))
    return tmp_path


def clip(storage, epoch=1797700001, label=CAT, log=None, thumbs=("cat_t0", "bird_t1")):
    path = storage / "clips" / DAY / f"{epoch}_{label}.mp4"
    path.write_bytes(b"video")
    for name in thumbs:
        path.with_name(f"{path.stem}_thumb_{name}.jpg").write_bytes(name.encode())
    path.with_suffix(".log.json").write_text(json.dumps(log if log is not None else {
        "clip": path.name, "tracking_summary": {"tracks": [track(1, CAT), track(2, BIRD)]},
        "thumbnails": [{"file": f"{path.stem}_thumb_{name}.jpg"} for name in thumbs],
        "seen_live": [[1, 5]], "log_entries": []}))
    return path


def files(storage):
    return sorted(p.name for p in (storage / "clips" / DAY).iterdir())


def log_of(path):
    return json.loads(path.with_suffix(".log.json").read_text())


# --- the names there are ----------------------------------------------------

def test_every_name_to_choose_is_the_one_its_clips_will_carry():
    assert all(animal_kind(label) == name for name, label in NAMES.items())
    assert UNIDENTIFIED_KIND not in NAMES and len(NAMES) == len(hand_names._LABELS)
    assert {"Deer", "Raccoon", "Dog", "Coyote", "Fox", "Bird", "Person"} <= set(NAMES)


# --- the clip as a whole ----------------------------------------------------

def test_the_clip_its_pictures_and_its_log_move_together(storage):
    old = clip(storage)
    new = name_clip(old, RACCOON)
    stem = f"1797700001_{RACCOON}"
    assert files(storage) == [f"{stem}.log.json", f"{stem}.mp4", f"{stem}_thumb_bird_t1.jpg", f"{stem}_thumb_cat_t0.jpg"]
    log = log_of(new)
    assert log["clip"] == new.name and log["seen_live"] == [[1, 5]]
    assert [t["file"] for t in log["thumbnails"]] == [f"{stem}_thumb_bird_t1.jpg", f"{stem}_thumb_cat_t0.jpg"]
    named = named_in_log(log)
    assert (named["label"], named["was"], named["pet"]) == (RACCOON, CAT, "") and named["at"]


def test_the_analysis_own_name_can_be_had_back(storage):
    named = name_clip(name_clip(clip(storage), RACCOON), BIRD)
    assert named_in_log(log_of(named))["was"] == CAT, "however often it was named"
    back = name_clip(named, None)
    assert back.name == f"1797700001_{CAT}.mp4" and named_in_log(log_of(back)) is None
    assert len(files(storage)) == 4


def test_without_a_name_there_is_nothing_to_take_back(storage):
    path = clip(storage)
    path.with_suffix(".log.json").unlink()
    assert name_clip(path, None) == path and not path.with_suffix(".log.json").exists()


def test_a_dog_s_own_name_needs_no_other_file_name(storage):
    path = clip(storage, label=PET_SPECIES)
    assert name_clip(path, PET_SPECIES, "Spotted dog") == path
    assert set(pets_in_log(log_of(path)).values()) == {"Spotted dog"}


def test_it_stops_before_it_would_write_over_another_clip(storage):
    first, second = clip(storage), clip(storage, label=RACCOON)
    before = files(storage)
    with pytest.raises(CannotName):
        name_clip(first, RACCOON)
    assert files(storage) == before and second.exists()


def test_a_clip_saved_by_hand_has_no_name_to_change(storage):
    path = storage / "clips/manual_back_1797700001.mp4"
    path.write_bytes(b"video")
    with pytest.raises(CannotName):
        name_clip(path, RACCOON)


@pytest.mark.parametrize("fails", ["copyfile", "rename"])
def test_an_archive_that_cannot_be_written_leaves_the_clip_as_it_was(storage, monkeypatch, fails):
    path = clip(storage)
    before = files(storage)

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(hand_names.shutil if fails == "copyfile" else type(path), fails, full)
    with pytest.raises(OSError):
        name_clip(path, RACCOON)
    assert files(storage) == before and named_in_log(log_of(path)) is None


def test_a_clip_that_waits_for_its_analysis_keeps_the_name_that_is_known_by(storage):
    """The recovery sweep finds it by its name: another one, and nobody would
    ever analyse it."""
    path = clip(storage, label="animal")
    path.with_suffix(".log.json").write_text(json.dumps({"seen_live": [[1, 5]]}))
    assert find_unfinished_clips(storage / "clips", min_age_s=0) == [path]
    with pytest.raises(CannotName):
        name_clip(path, RACCOON)
    assert find_unfinished_clips(storage / "clips", min_age_s=0) == [path]


# --- which of the animals it is ---------------------------------------------

def test_the_name_goes_to_the_animal_the_clip_was_named_for():
    log = {"tracking_summary": {"tracks": [track(1, CAT), track(2, BIRD), track(3, "person")]}}
    assert own_tracks(log, CAT) == {1}
    assert own_tracks(log, RACCOON) == {1, 2}, "none is of that kind: any of the animals, never the person"
    assert own_tracks({}, CAT) == set()


def recognized(track_id, name):
    return {"event": "pet_recognized", "track_id": track_id, "reason": f"Looks like {name}: likeness 0.70"}


def test_what_a_person_said_goes_before_what_the_dog_looked_like():
    log = {"tracking_summary": {"tracks": [track(1, PET_SPECIES)]}, "log_entries": [recognized(1, "Spotted dog")]}
    assert pets_in_log(log) == {1: "Spotted dog"}
    log["named"] = {"label": RACCOON, "pet": "", "was": PET_SPECIES}
    assert pets_in_log(log) == {}
    log["named"] = {"label": PET_SPECIES, "pet": "Golden dog", "was": PET_SPECIES}
    assert pets_in_log(log) == {1: "Golden dog"}


def test_naming_the_raccoon_leaves_the_dog_beside_it_its_name():
    log = {"tracking_summary": {"tracks": [track(1, CAT), track(2, PET_SPECIES)]},
           "log_entries": [recognized(2, "Spotted dog")], "named": {"label": RACCOON, "pet": "", "was": CAT}}
    assert pets_in_log(log) == {2: "Spotted dog"}


# --- over the web -----------------------------------------------------------

def server(storage, registry=None):
    server = WebServer({}, storage, storage / "logs", port=0, analysis_registry=registry)
    server.runtime = SimpleNamespace(general=SimpleNamespace(clip=None))
    return server


def ask(server, *calls):
    async def go():
        async with TestClient(TestServer(server.app)) as client:
            out = []
            for method, path, *body in calls:
                r = await client.request(method, path, **({"json": body[0]} if body else {}))
                out.append((r.status, await r.json()))
            return out
    return asyncio.run(go())


def test_the_page_says_who_it_is_and_follows_the_clip(storage):
    path = clip(storage)
    rel = f"{DAY}/{path.name}"
    registry = ClipAnalysisRegistry()
    (status, answer), = ask(server(storage, registry), ("POST", "/recordings/name", {"path": rel, "animal": "Raccoon"}))
    assert status == 200 and answer == {"path": f"{DAY}/1797700001_{RACCOON}.mp4"}
    assert not registry.active()
    (_, detail), (gone, moved) = ask(server(storage), ("GET", "/api/clip/" + answer["path"]), ("GET", "/api/clip/" + rel))
    assert detail["who"] == "Raccoon" and detail["named"] == {"was": "Cat"}
    assert [t["who"] for t in detail["thumbnails"]] == ["Raccoon", "Bird"]
    assert gone == 404 and moved["renamed_to"] == answer["path"], "an alert's link still finds it"


def test_a_household_dog_can_be_chosen_by_its_name(storage):
    rel = f"{DAY}/{clip(storage).name}"
    (no, _), (status, answer) = ask(
        server(storage), ("POST", "/recordings/name", {"path": rel, "pet": "Golden dog"}),
        ("POST", "/recordings/name", {"path": rel, "pet": "Spotted dog"}))
    assert no == 400, "another camera's dog"
    (_, detail), (_, archive) = ask(server(storage), ("GET", "/api/clip/" + answer["path"]), ("GET", "/api/visits"))
    assert status == 200 and detail["who"] == "Spotted dog" and detail["pets"] == ["Spotted dog"]
    assert [v["who"] for v in archive["visits"]] == ["Spotted dog"]


def test_what_cannot_be_named_is_said_and_touches_nothing(storage):
    path = clip(storage)
    rel = f"{DAY}/{path.name}"
    registry = ClipAnalysisRegistry()
    registry.begin(path, "event")
    before = files(storage)
    answers = ask(
        server(storage, registry),
        ("POST", "/recordings/name", {"path": rel, "animal": "Raccoon"}),
        ("POST", "/recordings/name", {"path": rel, "animal": "Unicorn"}),
        ("POST", "/recordings/name", {"path": rel}),
        ("POST", "/recordings/name", {"path": "../../etc/passwd", "animal": "Raccoon"}),
        ("POST", "/recordings/name", {"path": f"{DAY}/1_x.mp4", "animal": "Raccoon"}))
    assert [status for status, _ in answers] == [409, 400, 400, 403, 404]
    assert all(answer["error"].endswith(".") for _, answer in answers)
    assert files(storage) == before and registry.is_active(path), "the analysis keeps its claim"


def test_a_second_opinion_hides_no_name_and_naming_waits_for_it(storage):
    """The opinion is written in the quarter minute after the alert, which is
    when somebody opens the clip."""
    path = clip(storage)
    rel = f"{DAY}/{path.name}"
    registry = ClipAnalysisRegistry()
    registry.begin(path, "event")
    registry.hand_over(path, "review")
    threading.Timer(0.6, registry.end, [path]).start()
    (_, detail), (_, archive), (status, answer) = ask(
        server(storage, registry), ("GET", "/api/clip/" + rel), ("GET", "/api/visits"),
        ("POST", "/recordings/name", {"path": rel, "animal": "Raccoon"}))
    assert not detail["reprocessing"] and "analysis" not in detail
    assert "analysis" not in archive["visits"][0]["clips"][0]
    assert status == 200 and answer["path"].endswith(f"{RACCOON}.mp4")


def test_a_second_opinion_that_takes_too_long_is_not_waited_for(storage):
    path = clip(storage)
    rel = f"{DAY}/{path.name}"
    registry = ClipAnalysisRegistry()
    registry.begin(path, "review")
    slow = server(storage, registry)
    slow.REVIEW_WAIT_S = 0.3
    ((status, answer), (_, deleted)) = ask(
        slow, ("POST", "/recordings/name", {"path": rel, "animal": "Raccoon"}),
        ("POST", "/recordings/bulk_delete", {"paths": [rel]}))
    assert status == 409 and "Try again" in answer["error"] and path.exists()
    assert deleted["results"][0]["message"] == slow.DELETE_REFUSED_ANALYSING
