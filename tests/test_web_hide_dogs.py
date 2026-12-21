"""The archive's "Hide dogs" switch hides the household's dogs and nothing else.

A third of the archive was the dog family on 2026-12-21: 268 clips named
Domestic Dog and 462 older ones named for the family alone, from before labels
kept the genus and the dogs were recognised by their looks. ``dogs=hide``
leaves both out. A clip SpeciesNet could not settle between a dog and a coyote
(the genus alone), a coyote, a fox and every other animal stay: hiding the
dogs must never hide a coyote.
"""
from __future__ import annotations

import itertools

import pytest

from animaltracker.species_names import names_a_dog
from animaltracker.web import WebServer

_PORTS = itertools.count(19700)

DOG = "mammalia_carnivora_canidae_canis_familiaris"
CANID = "mammalia_carnivora_canidae"
CANIS = "mammalia_carnivora_canidae_canis"
COYOTE = "mammalia_carnivora_canidae_canis_latrans"
RED_FOX = "mammalia_carnivora_canidae_vulpes_vulpes"
DEER = "mammalia_artiodactyla_cervidae_odocoileus_virginianus"
CAT = "mammalia_carnivora_felidae_felis_catus"


@pytest.fixture
def server(tmp_path):
    return WebServer({}, tmp_path / "storage", tmp_path / "logs", port=next(_PORTS))


def clip(server, label, camera="cam1"):
    filename = f"1797811445_{label}.mp4"
    species, raw = server._parse_species_from_filename(filename)
    return {
        "path": f"{camera}/{filename}",
        "camera": camera,
        "date": "2026-12-20",
        "filename": filename,
        "species": species,
        "raw_species": raw,
        **({"species_group": g} if (g := server._species_group(species, filename)) else {}),
    }


def kept(server, labels, **query):
    clips = [clip(server, label) for label in labels]
    return [c["raw_species"] for c in server._filter_clips(clips, query)]


@pytest.mark.parametrize("label", [DOG, CANID])
def test_the_dogs_are_named_a_dog(label):
    assert names_a_dog(label)


@pytest.mark.parametrize("label", [CANIS, COYOTE, RED_FOX, DEER, CAT, "animal", "mammalia_mammal", ""])
def test_nothing_else_is(label):
    assert not names_a_dog(label)


def test_hide_dogs_leaves_out_the_dog_and_the_bare_family(server):
    labels = [DOG, CANID, CANIS, COYOTE, RED_FOX, DEER, CAT]
    assert kept(server, labels, dogs="hide") == [CANIS, COYOTE, RED_FOX, DEER, CAT]


def test_without_the_switch_every_clip_is_there(server):
    labels = [DOG, CANID, COYOTE, DEER]
    assert kept(server, labels) == labels
    assert kept(server, labels, dogs="") == labels
    assert kept(server, labels, dogs="show") == labels


def test_the_dog_family_chip_still_finds_the_wild_canids(server):
    """"Dog/Canid" is the family's chip, and stands for every canid in it."""
    labels = [DOG, CANID, CANIS, COYOTE, DEER]
    assert kept(server, labels, dogs="hide", species="Dog/Canid") == [CANIS, COYOTE]


def test_it_combines_with_the_other_filters(server):
    clips = [clip(server, DOG, camera="cam1"), clip(server, COYOTE, camera="cam1"),
             clip(server, COYOTE, camera="cam2"), clip(server, DEER, camera="cam1")]
    got = server._filter_clips(clips, {"dogs": "hide", "camera": "cam1"})
    assert [(c["camera"], c["raw_species"]) for c in got] == [("cam1", COYOTE), ("cam1", DEER)]
