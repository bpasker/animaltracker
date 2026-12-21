"""Finding the animals that are not the everyday ones.

"I find new and interesting things that aren't the standard dogs and squirrels"
(2026-12-21): over half of 2,148 clips were dogs and squirrels, and a coyote or
a cat was somewhere on page thirty. A clip is unusual when its animal is rare
on the camera that saw it; the archive counts every kind, rarest first.
"""
from __future__ import annotations

import itertools

import pytest

from animaltracker.web import WebServer, mark_sightings

_PORTS = itertools.count(20600)

DOG = "mammalia_carnivora_canidae_canis_familiaris"
CANID = "mammalia_carnivora_canidae"
COYOTE = "mammalia_carnivora_canidae_canis_latrans"
SQUIRREL = "mammalia_rodentia_sciuridae"
GREY = "mammalia_rodentia_sciuridae_sciurus_carolinensis"
RED = "mammalia_rodentia_sciuridae_tamiasciurus_hudsonicus"
RACCOON = "mammalia_carnivora_procyonidae_procyon_lotor"
PERSON = "human"


@pytest.fixture
def server(tmp_path):
    return WebServer({}, tmp_path / "storage", tmp_path / "logs", port=next(_PORTS))


def archive(server, *runs):
    """Clips from (camera, label, how many), marked as a scan marks them."""
    clips = []
    for camera, label, n in runs:
        for _ in range(n):
            filename = f"{1797811445 - len(clips)}_{label}.mp4"
            species, raw = server._parse_species_from_filename(filename)
            clips.append({"path": f"{camera}/{filename}", "camera": camera, "date": "2026-12-20",
                          "filename": filename, "species": species, "raw_species": raw,
                          "thumbnails": []})
    mark_sightings(clips)
    return clips


def unusual(clips):
    return [(c["camera"], c["raw_species"], c["unusual"]) for c in clips if c.get("unusual")]


def test_a_rare_animal_stands_out_and_a_common_one_does_not(server):
    clips = archive(server, ("cam1", DOG, 60), ("cam1", SQUIRREL, 39), ("cam1", COYOTE, 1))
    assert unusual(clips) == [("cam1", COYOTE, "kind")]


def test_what_is_rare_is_asked_of_each_camera(server):
    clips = archive(server, ("yard", RACCOON, 40), ("yard", DOG, 40),
                    ("door", DOG, 80), ("door", RACCOON, 1))
    assert unusual(clips) == [("door", RACCOON, "kind")]


def test_a_rare_species_of_an_everyday_kind_stands_out(server):
    clips = archive(server, ("cam1", SQUIRREL, 60), ("cam1", GREY, 30), ("cam1", RED, 1))
    assert unusual(clips) == [("cam1", RED, "species")]


def test_the_first_clips_to_carry_a_species_are_not_news(server):
    """Labels only began to name one on 2026-12-11."""
    assert unusual(archive(server, ("cam1", SQUIRREL, 90), ("cam1", GREY, 1))) == []


def test_a_new_camera_calls_nothing_unusual(server):
    assert unusual(archive(server, ("cam1", DOG, 15), ("cam1", COYOTE, 1))) == []


def test_people_and_the_unidentified_never_are(server):
    clips = archive(server, ("cam1", DOG, 98), ("cam1", PERSON, 1), ("cam1", "animal", 1))
    assert unusual(clips) == []


def test_the_filters_find_them(server):
    clips = archive(server, ("cam1", DOG, 60), ("cam1", CANID, 20), ("cam1", SQUIRREL, 30),
                    ("cam1", COYOTE, 1))

    def raw(**query):
        return {c["raw_species"] for c in server._filter_clips(clips, query)}

    assert raw(unusual="1") == {COYOTE}
    assert raw(kind="Dog") == {DOG, CANID}
    assert raw(hide="Dog,Squirrel") == {COYOTE}
    assert raw(q="coyote") == {COYOTE}


def test_a_link_to_a_hidden_animal_still_shows_it(server):
    """The clip page links to "the other Dog clips" on a phone that hides them."""
    clips = archive(server, ("cam1", DOG, 5), ("cam1", CANID, 5), ("cam1", SQUIRREL, 5))

    assert len(server._filter_clips(clips, {"hide": "Dog", "kind": "Dog"})) == 10
    assert len(server._filter_clips(clips, {"hide": "Dog", "species": "Domestic Dog"})) == 5
    assert server._filter_clips(clips, {"hide": "Dog", "species": "Dog/Canid"}) == []


def test_the_row_of_animals_is_rarest_first_and_ignores_its_own_choice(server):
    clips = archive(server, ("cam1", DOG, 60), ("cam1", PERSON, 1), ("cam1", SQUIRREL, 30),
                    ("cam1", COYOTE, 1))

    whole = server._animals_seen(clips, {})
    assert [(a["value"], a["count"]) for a in whole["animals"]] == [
        ("Coyote", 1), ("Squirrel", 30), ("Dog", 60), ("Person", 1)]
    assert whole["unusual"]["count"] == 1
    assert server._animals_seen(clips, {"kind": "Dog", "hide": "Squirrel"})["animals"] == whole["animals"]
    # Hidden animals are still offered in the list, and left out of the total.
    assert server._animals_seen(clips, {"hide": "Coyote"})["unusual"]["count"] == 0
