"""A clip's name takes more than one stray frame, and that costs no clip.

Background (four clips of the spotted dog in the archive as two Skunks and two
Hawk/Eagles, 2026-12-20): a specific label beat any number of generic ones, so
one "mephitidae" frame among thirteen the species model could only call
"animal" named the clip. Of 31 clips whose name rested on a frame or two, 18
had the wrong one.

The danger is on the other side. An "animal" beside a squirrel the camera
excludes counts as that squirrel, and some cameras exclude "animal" itself, so
taking a stray name away could have the live path delete a clip it kept.
"""
from __future__ import annotations

import random

import numpy as np
import pytest
from test_people import CROW, DEER, DOG, RACCOON, SQUIRREL, analyse, events, fate
from test_person_shadow_evidence import animal

from animaltracker.postprocess import ClipPostProcessor, ProcessingSettings, SpeciesResult
from animaltracker.species_names import family_label, get_common_name, labels_under, pick_species_by_lineage, species_lineage
from animaltracker.tracker import TrackInfo

SKUNK = "mammalia_carnivora_mephitidae"
CAT = "mammalia_carnivora_felidae"
CANID = "mammalia_carnivora_canidae"
COW = "mammalia_artiodactyla_bovidae"
CERVID = "mammalia_artiodactyla_cervidae"
RABBIT = "mammalia_lagomorpha_leporidae"
THRUSH = "bird_passeriformes_turdidae"
HAWK = "bird_accipitriformes_accipitridae"
SNAKE = "reptile_squamata_colubridae"
CARNIVORE = "mammalia_carnivora_carnivorous mammal"
MAMMAL = "mammalia_mammal"
HERE = [150.0, 100.0, 200.0, 140.0]
THERE = [20.0, 190.0, 50.0, 215.0]


def cautious(**ballot):
    return pick_species_by_lineage({label: (count, 0.8) for label, count in ballot["votes"].items()}, cautious=True)


# --- the vote ------------------------------------------------------------------------------

@pytest.mark.parametrize("votes, name", [
    # One frame among many that could not say: the clips this began with.
    ({"animal": 12, SKUNK: 1}, "animal"),
    ({"animal": 11, CARNIVORE: 1, SKUNK: 1}, CARNIVORE),
    ({"animal": 18, CAT: 1, HAWK: 1}, "animal"),
    ({"animal": 49, COW: 1, CAT: 1, MAMMAL: 1}, "animal"),
    # It keeps as much of the name as the rest bears out.
    ({"bird": 26, THRUSH: 1}, "bird"),
    ({MAMMAL: 7, CARNIVORE: 6, SKUNK: 1}, CARNIVORE),
    # A frame is enough where there is little else ...
    ({CERVID: 1}, CERVID),
    ({"animal": 1, DEER: 1}, "mammalia_cetartiodactyla_cervidae"),
    ({"animal": 3, CANID: 1}, CANID),
    ({"animal": 4, CANID: 1}, "animal"),
    # ... unless another frame says otherwise: what both can agree on.
    ({CERVID: 1, RABBIT: 1}, MAMMAL),
    ({CAT: 1, CANID: 1, "animal": 1}, CARNIVORE),
    ({CROW: 1, RABBIT: 1}, "animal"),
    ({THRUSH: 1, CROW: 1}, "bird_passeriformes"),
    # Two that agree need less, though not nothing.
    ({"animal": 20, CERVID: 2}, CERVID),
    ({"animal": 30, CERVID: 2}, "animal"),
    ({"animal": 50, CERVID: 5}, CERVID),
    ({CERVID: 2, RABBIT: 1}, CERVID),
    # From the family down it is the same vote as ever.
    ({"animal": 4, CANID: 1, DOG: 4}, DOG),
    ({DOG: 1, "animal": 1}, CANID),
    ({}, ""),
])
def test_a_name_takes_some_support(votes, name):
    assert cautious(votes=votes) == name


def test_without_caution_one_frame_is_still_enough():
    # What joins the tracks, and what decides when a clip would be deleted.
    assert pick_species_by_lineage({"animal": (30, 0.9), SKUNK: (1, 0.7)}) == SKUNK


def test_whatever_is_voted_the_answer_agrees_with_the_bold_one_or_with_more_frames():
    labels = ["animal", MAMMAL, CARNIVORE, "bird", SKUNK, CAT, CANID, DOG, COW, CERVID, DEER, RABBIT, THRUSH, HAWK, SNAKE]
    stopped = 0
    for number in range(3000):
        dice = random.Random(number)
        votes = {label: (dice.choice([1, 1, 2, 3, 9, 30]), dice.random())
                 for label in dice.sample(labels, dice.randint(1, 5))}
        name, bold = pick_species_by_lineage(votes, cautious=True), pick_species_by_lineage(votes)
        # The same walk, stopped earlier: never another animal than the bold one names.
        assert species_lineage(bold)[:len(species_lineage(name))] == species_lineage(name), votes
        assert name in votes or name == bold or len(species_lineage(name)) < 3, votes
        assert get_common_name(name)
        stopped += name != bold
    assert stopped > 200


# --- a track and a clip -----------------------------------------------------------------------

def track_of(*labels, **kw):
    info = TrackInfo(track_id=1, **kw)
    for i, label in enumerate(labels):
        info.add_classification(label, 0.8 if label == "animal" else 0.6, None, HERE, i, np.full((4, 4, 3), i, np.uint8))
    return info


def test_a_track_is_named_by_hints_until_it_is_whole():
    info = track_of(*["animal"] * 9, SKUNK)
    assert info.get_best_species()[0] == SKUNK
    info.cautious = True
    assert info.get_best_species() == ("animal", 0.8, None)
    assert info.get_best_frame_for_species("animal")[1] == 0.8


def test_a_name_nobody_voted_for_has_a_confidence_and_a_picture():
    info = track_of(CROW, RABBIT, cautious=True)
    species, confidence, _ = info.get_best_species()
    assert (species, confidence) == ("animal", 0.6) and labels_under(species, [CROW, RABBIT]) == []
    assert info.get_best_frame_for_species(species) is not None and info.missing_key_frame() is None

    processor = object.__new__(ClipPostProcessor)
    processor.settings = ProcessingSettings()
    results = {s: SpeciesResult(species=s, confidence=c, count=1, specificity=3) for s, c in ((CROW, .6), (RABBIT, .9))}
    assert processor._select_best_species(results, cautious=True) == ("animal", 0.9)


def walking(read_as, frames, box=HERE, conf=0.8):
    """One animal, read as ``read_as(i)`` in the i-th of its frames."""
    frames = list(frames)
    return lambda call: [animal(read_as(frames.index(call)), conf, box)] if call in frames else []


def clip_of(*animals):
    return lambda call: ([d for seen in animals for d in seen(call)], [])


def odd_one(label, at=5, rest="animal"):
    return lambda i: label if i == at else rest


@pytest.mark.parametrize("stray", [SKUNK, HAWK, COW, CROW])
@pytest.mark.parametrize("tracking", [True, False])
def test_a_stray_frame_does_not_name_the_clip(tmp_path, stray, tracking):
    result = analyse(tmp_path, clip_of(walking(odd_one(stray), range(4, 18))), tracking_enabled=tracking)

    assert result.success and result.new_species == "animal"
    assert result.detection_frames == 14
    # The log still has what the species model read.
    assert sum(e.species == stray for e in events(result, "accepted")) == 1
    if tracking:
        assert list(result.species_results) == ["animal"] and result.tracks_detected == 1
        assert [t["best_species"] for t in result.tracking_summary["tracks"]] == ["animal"]
        assert all(stray not in p.name for p in result.thumbnails_saved) and result.thumbnails_saved
        assert [e.species for e in events(result, "track_consolidated")] == ["animal"]


def test_an_animal_named_now_and_then_keeps_its_name(tmp_path):
    result = analyse(tmp_path, clip_of(walking(lambda i: RACCOON if i % 5 == 2 else "animal", range(2, 26))))
    assert result.new_species == RACCOON


def test_two_frames_that_disagree_name_neither(tmp_path):
    result = analyse(tmp_path, clip_of(walking(odd_one(CERVID, 0, RABBIT), [4, 5])))
    assert result.new_species == MAMMAL


# --- it costs no clip ----------------------------------------------------------------------------

def test_the_animal_beside_an_excluded_one_is_not_taken_for_it(tmp_path):
    """Named "animal" it would count as the squirrel, and go with the squirrel."""
    script = clip_of(walking(odd_one(CANID), range(4, 18)), walking(lambda i: SQUIRREL, range(0, 12), THERE))
    result = analyse(tmp_path, script, exclude=["squirrel"])

    assert fate(result, ["squirrel"], 2) == "kept" and result.new_species == CANID
    # The log has one verdict, not both.
    assert len(events(result, "track_consolidated")) == 2
    assert len(events(result, "species_excluded")) == len({e.species for e in events(result, "species_excluded")})


def test_a_camera_that_excludes_what_has_no_name_keeps_what_had_one(tmp_path):
    result = analyse(tmp_path, clip_of(walking(odd_one(RACCOON), range(4, 18))), exclude=["animal"])
    assert fate(result, ["animal"], 2) == "kept" and family_label(result.new_species) == family_label(RACCOON)


def test_a_snake_is_not_lost_as_a_hose(tmp_path):
    # Six frames of a "reptile" are too few to believe in; of a snake they are not.
    result = analyse(tmp_path, clip_of(walking(odd_one(SNAKE, 2, "reptile"), range(4, 10))))
    assert fate(result, [], 2) == "kept" and result.new_species == SNAKE


def test_one_frame_of_an_excluded_animal_no_longer_deletes_a_clip(tmp_path):
    result = analyse(tmp_path, clip_of(walking(odd_one(SQUIRREL), range(4, 18))), exclude=["squirrel"])
    assert fate(result, ["squirrel"], 2) == "kept" and result.new_species == "animal"


def test_a_clip_of_the_excluded_animal_still_goes(tmp_path):
    result = analyse(tmp_path, clip_of(walking(lambda i: SQUIRREL if i % 3 == 0 else "animal", range(4, 18))),
                     exclude=["squirrel"])
    assert fate(result, ["squirrel"], 2) != "kept"


def test_no_clip_is_deleted_that_a_bold_name_would_keep(tmp_path, monkeypatch):
    labels = [SKUNK, CROW, RACCOON, SQUIRREL, DEER, DOG, CANID, SNAKE, "bird", MAMMAL, "reptile"]
    add_up = ClipPostProcessor._add_up
    kept = renamed = rescued = 0
    for number in range(60):
        dice = random.Random(number)
        animals = []
        for box in dice.sample([HERE, THERE, [250.0, 20.0, 290.0, 60.0]], dice.randint(1, 2)):
            start, length = dice.randint(0, 20), dice.choice([1, 2, 4, 8, 14, 25])
            names = {i: dice.choice(labels) for i in dice.sample(range(length), min(length, dice.choice([0, 1, 1, 2, 4])))}
            rest = dice.choice(["animal", "animal", "animal", "reptile", "bird"])
            animals.append(walking(lambda i, names=names, rest=rest: names.get(i, rest), range(start, start + length), box))
        exclude = dice.sample(["squirrel", "dog", "bird", "animal", "mammal", "raccoon"], dice.randint(0, 2))
        minimum, tracking = dice.choice([1, 2, 2, 5]), dice.random() < 0.8

        def verdict(where, bold):
            with monkeypatch.context() as patch:
                if bold:
                    patch.setattr(ClipPostProcessor, "_add_up",      # neither cautious nor wildlife first
                                  lambda self, *args: add_up(self, *args[:-2], False, False))
                result = analyse(tmp_path / f"{number}{where}", clip_of(*animals), exclude,
                                 min_detection_frames=minimum, tracking_enabled=tracking)
            return result.new_species, fate(result, exclude, minimum)

        (bold_name, before), (name, after) = verdict("bold", True), verdict("new", False)
        if before == "kept":
            kept += 1
            renamed += name != bold_name
            assert after == "kept", number
        rescued += before != "kept" == after
    assert kept > 20 and renamed > 5 and rescued        # the dice did roll some of each
