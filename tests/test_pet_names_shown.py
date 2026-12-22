"""The household's dogs by name in the web API.

The analysis had told the golden dog from the spotted one in nearly every
clip since ``pets.py`` (2026-12-19), but the name was only in the sidecar's
log, and every card said "Domestic Dog" (UI review, 2026-12-21).
"""
import asyncio
import json
import os

import pytest

from animaltracker import pets
from animaltracker.web import WebServer
from test_pets import analyse, know_the_dog

DOG = pets.PET_SPECIES
DEER = "mammalia_artiodactyla_cervidae"
BASE = 1797000000


class Req:
    def __init__(self, match=None, **query):
        self.query = query
        self.match_info = match or {}


def get(handler, match=None, **query):
    response = asyncio.run(handler(Req(match, **query)))
    return json.loads(response.body)


def recognized(track_id, name):
    return {"frame_idx": -1, "event": "pet_recognized", "species": DOG, "track_id": track_id,
            "reason": f"Looks like {name}: likeness 0.78 in the middle of 11 sightings, 0.67 needed. Read as animal x3"}


def track(track_id, first, last, species=DOG):
    return {"track_id": track_id, "best_species": species, "best_confidence": 0.9,
            "first_frame": first, "last_frame": last}


def write_clip(root, n, species, tracks, entries):
    clip = root / "clips" / "cam1" / "2026" / "12" / "11" / f"{BASE + n}_{species}.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"x")
    os.utime(clip, (BASE + n, BASE + n))
    for i, t in enumerate(tracks):
        clip.with_name(f"{clip.stem}_thumb_{t['best_species']}_t{i}.jpg").write_bytes(b"x")
    clip.with_suffix(".log.json").write_text(json.dumps(
        {"video": {"fps": 10}, "tracking_summary": {"tracks": tracks}, "log_entries": entries}))
    return clip


@pytest.fixture
def server(tmp_path):
    return WebServer({}, tmp_path, tmp_path / "logs", port=0)


def test_the_name_is_read_from_what_the_analysis_writes(tmp_path):
    """The reader and the post-processor's own words, kept in step."""
    know_the_dog(tmp_path, name="Spotted dog")
    analyse(tmp_path, [("mammalia_carnivora_felidae", 0.9)] * 12)
    log = json.loads(next((tmp_path / "clips").rglob("*.log.json")).read_text())

    assert set(pets.pets_in_log(log).values()) == {"Spotted dog"}


@pytest.mark.parametrize("log", [
    None, {}, {"log_entries": None}, {"log_entries": ["x", {"event": "pet_recognized"}]},
    {"log_entries": [dict(recognized(1, "Rex"), event="pet_compared")]},
    {"log_entries": [dict(recognized(1, "Rex"), track_id=None)]},
])
def test_a_log_without_a_dog_in_it_names_none(log):
    assert pets.pets_in_log(log) == {}


def test_every_list_names_the_dog(server, tmp_path):
    write_clip(tmp_path, 0, DOG, [track(2, 90, 200)], [recognized(2, "Golden dog"), recognized(5, "Golden dog")])
    write_clip(tmp_path, 60, DOG, [track(1, 90, 200)], [])               # somebody else's dog
    write_clip(tmp_path, 120, DEER, [track(1, 90, 200, DEER), track(2, 90, 200)], [recognized(2, "Golden dog")])

    listed = get(server.handle_recordings_api)["clips"]
    assert [c.get("pets") for c in listed] == [None, None, ["Golden dog"]], "a deer clip is not the dog's"
    assert listed[2]["species"] == "Domestic Dog", "filters and colours still go by the species"

    day = get(server.handle_day_api, {"date": listed[2]["date"]})["clips"]
    assert {c["path"]: c.get("pets") for c in day} == {c["path"]: c.get("pets") for c in listed}
    beside = get(server.handle_neighbors_api, path=listed[1]["path"])
    assert (beside["prev"].get("pets"), beside["next"]["pets"]) == (None, ["Golden dog"])
    assert [c.get("pets") for c in server._monitor_host_stats()[3]] == [None, None, ["Golden dog"]]


def test_the_clip_page_names_each_track(server, tmp_path):
    clip = write_clip(tmp_path, 0, DOG, [track(2, 90, 200), track(7, 210, 300)], [recognized(2, "Golden dog")])

    detail = server._get_clip_detail(str(clip.relative_to(tmp_path / "clips")))

    assert detail["pets"] == ["Golden dog"]
    assert [t.get("pet") for t in detail["thumbnails"]] == ["Golden dog", None]


def test_a_sidecar_is_read_once_until_it_changes(server, tmp_path, monkeypatch):
    clip = write_clip(tmp_path, 0, DOG, [track(2, 90, 200)], [recognized(2, "Golden dog")])
    reads = []
    read = server._read_sidecar
    monkeypatch.setattr(server, "_read_sidecar", lambda path: reads.append(path) or read(path))
    names = lambda: get(server.handle_recordings_api)["clips"][0].get("pets")  # noqa: E731

    assert [names(), names()] == [["Golden dog"]] * 2
    assert len(reads) == 1
    write_clip(tmp_path, 0, DOG, [track(2, 90, 200)], [recognized(2, "Golden dog"), recognized(3, "Spotted dog")])
    assert names() == ["Golden dog", "Spotted dog"]
    clip.with_suffix(".log.json").unlink()
    assert names() is None
