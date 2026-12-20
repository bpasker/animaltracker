"""Wildlife names a clip the household's dog is in too.

Background (2026-12-20): a deer stood in the brush until the spotted dog ran in
after it, and a rabbit sat on the lawn until the dog came along. Both clips were
named for the dog, which was there on more frames, and the rabbit had gone from
the log altogether: the link had strung its two sightings onto the dog's path,
and the likeness of the rest named them all.

The mistake to fear is the dog itself, which the species model reads as a deer,
a bird or a squirrel for a frame or two now and then. So what does *not* take
the name from the dog is tested here as much as what does. And no clip may be
deleted for it that was kept before.
"""
from __future__ import annotations

import random

import pytest
from test_pets import CAT, COYOTE, DOG, RABBIT, RACCOON, SQUIRREL, analyse, events, know_the_dog

from animaltracker.postprocess import (
    PET_LIKENESS, WILD_CONFIDENCE, WILD_LIKENESS, WILD_SIGHTINGS, WILD_SIGHTINGS_PLENTY, ClipPostProcessor,
    no_animal_in, normalize_species_label, species_matches_exclude,
)
from animaltracker.species_names import could_be_domestic

DEER = "mammalia_artiodactyla_cervidae_odocoileus_virginianus"
CERVID = "mammalia_artiodactyla_cervidae"
COW = "mammalia_artiodactyla_bovidae_bos_taurus"
CANID = "mammalia_carnivora_canidae"
CROW = "bird_passeriformes_corvidae_corvus"
FAR = 5         # at the top of the picture; the dog walks along the bottom
NEAR = 330
UNLIKE = WILD_LIKENESS - 0.1
# Long enough for the dog to be a body length on, too long for the merges that
# go by place: only the link, which follows paths, still makes one track of it.
LATER = [None] * 8
BY_PATH_ONLY = {"spatial_merge_gap": 4}


def dog(frames: int = 12, read_as: str = "animal", y: int = NEAR) -> list:
    return [(read_as, 0.8, y)] * frames


def wild(species: str, frames: int = 2, likeness: float = UNLIKE, confidence: float = 0.9, y: int = FAR) -> list:
    return [(species, likeness, y, confidence)] * frames


def beside_the_dog(tmp_path, *animal, gap: int = 3, **kw):
    know_the_dog(tmp_path)
    return analyse(tmp_path, [*animal, *[None] * gap, *dog()], **kw)


# --- the two clips ----------------------------------------------------------------------

def test_a_deer_the_dog_chased_off_names_the_clip(tmp_path):
    result = beside_the_dog(tmp_path, *wild(DEER))

    assert result.new_species == DEER and result.tracks_detected == 2
    # The dog is still there to be seen, with a picture of its own.
    assert set(result.species_results) == {DEER, DOG}
    assert {p.name.split("_thumb_")[1].rsplit("_t", 1)[0] for p in result.thumbnails_saved} == {DEER, DOG}
    (why,) = events(result, "wildlife_first")
    assert why.species == DOG and DEER in why.reason


def test_a_rabbit_on_the_dog_s_path_is_not_the_dog(tmp_path):
    # Where the dog comes by a moment later, so the link makes one track of them.
    know_the_dog(tmp_path)
    result = analyse(tmp_path, [*wild(RABBIT, y=NEAR), *LATER, *dog(10)], **BY_PATH_ONLY)
    assert events(result, "motion_link")
    assert result.new_species == RABBIT and set(result.species_results) == {RABBIT, DOG}
    assert result.species_results[RABBIT].count == 2 and result.species_results[DOG].count == 10
    assert result.tracks_detected == 2 and len(result.thumbnails_saved) == 2

    # Nothing is made up or lost: every sighting is on one of the two tracks.
    tracks = result.tracking_summary["tracks"]
    assert sum(t["classification_count"] for t in tracks) == 12
    assert {(t["first_frame"], t["last_frame"]) for t in tracks} == {(0, 1), (10, 19)}


def test_its_first_frame_need_not_tell_what_it_is(tmp_path):
    know_the_dog(tmp_path)
    animal = [("animal", UNLIKE, NEAR, 0.9), *wild(RABBIT, y=NEAR), ("mammalia_mammal", UNLIKE, NEAR, 0.9)]
    for clip in ([*animal, *LATER, *dog(10)], [*dog(10), *LATER, *animal]):
        result = analyse(tmp_path, clip, **BY_PATH_ONLY)
        assert result.new_species == RABBIT and result.tracks_detected == 2
        assert result.species_results[DOG].count == 10


def test_one_dog_reading_costs_a_raccoon_nothing(tmp_path):
    result = beside_the_dog(tmp_path, *wild(RACCOON, 3), *wild(DOG, 1), *wild(RACCOON, 3))
    assert result.new_species == RACCOON


def test_it_does_not_matter_who_came_first(tmp_path):
    know_the_dog(tmp_path)
    assert analyse(tmp_path, [*dog(10), *LATER, *wild(RABBIT, y=NEAR)], **BY_PATH_ONLY).new_species == RABBIT
    assert analyse(tmp_path, [*dog(10), None, None, *wild(DEER)]).new_species == DEER


def test_two_wild_animals_settle_it_between_them(tmp_path):
    result = beside_the_dog(tmp_path, *wild(DEER, 2), None, None, *wild(CROW, 5, y=200))
    assert result.new_species == CROW and {DEER, CROW, DOG} <= set(result.species_results)


# --- what does not take the name from the dog -----------------------------------------------

@pytest.mark.parametrize("what, animal", [
    ("one frame", wild(DEER, 1)),
    ("never very sure of it", wild(DEER, confidence=WILD_CONFIDENCE - 0.02)),
    ("too much like the dog", wild(DEER, likeness=WILD_LIKENESS + 0.02)),
    ("two readings that disagree", [*wild(DEER, 1), *wild(RABBIT, 1)]),
    ("three, one of which disagrees", [*wild(DEER, 2), *wild(RABBIT, 1)]),
    ("a cat is no wildlife", wild(CAT, 4)),
    ("nor is a cow", wild(COW, 4)),
    ("it may be a dog", wild(CANID, 4)),
    ("no more than an animal", wild("animal", 4)),
    ("no more than a bird", wild("bird", 4)),
    ("nothing to compare", [(DEER, None, FAR, 0.9)] * 2),
])
def test_the_dog_keeps_the_name(tmp_path, what, animal):
    result = beside_the_dog(tmp_path, *animal)
    assert result.new_species == DOG, what
    assert not events(result, "wildlife_first")


def test_a_dog_read_as_a_deer_is_no_deer(tmp_path):
    # Twice in a bad light, well enough to be sure of it. But the same dog was
    # read as a deer where it does look like itself, so that says nothing.
    know_the_dog(tmp_path)
    clip = [*wild(DEER), None, None, None, *dog(6), (CERVID, 0.8, NEAR), *dog(5)]
    assert analyse(tmp_path, clip).new_species == DOG


def test_a_blur_in_the_middle_of_the_dog_is_the_dog(tmp_path):
    # Read as a deer twice running, and the dog before and after on the same path.
    know_the_dog(tmp_path)
    clip = [*dog(5), *LATER, *wild(DEER, y=NEAR), *LATER, *dog(5)]
    result = analyse(tmp_path, clip, **BY_PATH_ONLY)
    assert result.new_species == DOG and result.tracks_detected == 1
    assert len(events(result, "pet_recognized")) == 1


def test_a_blur_where_the_dog_stands_is_the_dog(tmp_path):
    # At the end of its stay, so nothing follows: but moments later, in its place.
    know_the_dog(tmp_path)
    result = analyse(tmp_path, [*dog(10), None, None, *wild(DEER, y=NEAR)])
    assert result.new_species == DOG and result.tracks_detected == 1


def test_the_dog_s_back_at_the_edge_of_the_picture_is_no_squirrel(tmp_path, monkeypatch):
    # 1793559395: it lay down with only its back in view, and so unlike itself
    # was a squirrel for four frames, one of them at 0.87. In the same box.
    know_the_dog(tmp_path)
    lying = [(DOG, 0.75, NEAR, 0.9, 300)] * 10
    back = [(SQUIRREL, UNLIKE, NEAR + 10, 0.87, 304)] * 4
    elsewhere = [(SQUIRREL, UNLIKE, NEAR + 10, 0.87, 20)] * 4
    later = [None] * 95      # more than the link spans
    assert analyse(tmp_path, [*lying, *later, *back]).new_species == DOG
    assert analyse(tmp_path, [*back, *later, *lying]).new_species == DOG
    assert analyse(tmp_path, [*lying, *later, *elsewhere]).new_species == SQUIRREL

    monkeypatch.setattr("animaltracker.postprocess.WILD_SAME_PLACE", 2.0)
    assert analyse(tmp_path, [*lying, *later, *back]).new_species == SQUIRREL


def test_what_the_dog_was_read_as_proves_nothing_elsewhere(tmp_path):
    # Not very like itself in that frame either, but on its own track.
    know_the_dog(tmp_path)
    blurred = [*dog(5), (SQUIRREL, WILD_LIKENESS + 0.02, NEAR, 0.7), *dog(5)]
    assert analyse(tmp_path, [*wild(SQUIRREL, 3), None, None, None, *blurred]).new_species == DOG
    assert analyse(tmp_path, [*wild(RACCOON, 3), None, None, None, *blurred]).new_species == RACCOON
    # Unless the model is as sure of it as it never is of the dog.
    assert analyse(tmp_path, [*wild(SQUIRREL, 5, confidence=0.97), None, None, None, *blurred]).new_species == SQUIRREL


def test_many_sightings_make_up_for_a_model_that_is_never_sure(tmp_path):
    unsure = WILD_CONFIDENCE - 0.05
    few = wild(SQUIRREL, WILD_SIGHTINGS_PLENTY - 1, confidence=unsure)
    assert beside_the_dog(tmp_path / "few", *few).new_species == DOG
    many = wild(SQUIRREL, WILD_SIGHTINGS_PLENTY, confidence=unsure)
    assert beside_the_dog(tmp_path / "many", *many).new_species == SQUIRREL


def test_an_animal_the_model_is_sure_of_may_resemble_the_dog(tmp_path):
    close = PET_LIKENESS - 0.02
    assert beside_the_dog(tmp_path / "sure", *wild(RACCOON, 6, close, 0.98)).new_species == RACCOON
    assert beside_the_dog(tmp_path / "unsure", *wild(RACCOON, 6, close, 0.9)).new_species == DOG


def test_a_coyote_is_wildlife_and_a_dog_is_not(tmp_path):
    assert beside_the_dog(tmp_path / "coyote", *wild(COYOTE, 4)).new_species == COYOTE
    assert beside_the_dog(tmp_path / "dog", *wild(DOG, 4)).new_species == DOG


def test_without_a_dog_we_know_the_vote_decides(tmp_path):
    # Somebody else's dog, or a camera that was never taught one.
    clip = [*wild(DEER), None, None, None, *[(DOG, 0.3, NEAR)] * 12]
    nobody = analyse(tmp_path, clip)
    know_the_dog(tmp_path)
    assert nobody.new_species == analyse(tmp_path, clip).new_species == DOG


def test_the_animal_alone_is_named_as_ever(tmp_path):
    know_the_dog(tmp_path)
    result = analyse(tmp_path, wild(DEER, 8))
    assert result.new_species == DEER and not events(result, "wildlife_first")


# --- exclusions ---------------------------------------------------------------------------------

def test_an_ignored_animal_does_not_take_the_name(tmp_path):
    # The name would delete the clip, and the dog with it.
    for where, script in (("apart", wild(SQUIRREL, 4)), ("joined", wild(SQUIRREL, 4, y=NEAR))):
        result = beside_the_dog(tmp_path / where, *script, gap=8, exclude=["squirrel"], min_detection_frames=2,
                                **BY_PATH_ONLY)
        assert result.new_species == DOG, where


def test_with_dogs_ignored_the_rabbit_keeps_the_clip(tmp_path):
    know_the_dog(tmp_path)
    clip = [*wild(RABBIT, y=NEAR), *LATER, *dog(10)]
    result = analyse(tmp_path, clip, exclude=["dog"], min_detection_frames=2, **BY_PATH_ONLY)
    assert result.new_species == RABBIT and result.detection_frames == 2


def fate(result, exclude, minimum) -> str:
    """The live path's two deletes."""
    if no_animal_in(result.new_species, result.species_results, result.tracks_detected, result.detection_frames,
                    result.frames_analyzed, minimum, 8):
        return "nothing in it"
    excludes = {normalize_species_label(s) for s in exclude}
    return "excluded" if excludes and species_matches_exclude(result.new_species, excludes) else "kept"


def test_no_clip_is_deleted_for_it(tmp_path, monkeypatch):
    labels = [DEER, RABBIT, RACCOON, SQUIRREL, CROW, COYOTE, CAT, DOG, CANID, "bird", "animal", "animal"]
    kept = renamed = 0
    for number in range(50):
        dice = random.Random(number)
        clip = [None] * 24
        start = dice.randint(0, 16)
        clip[start:start + 8] = [(dice.choice(["animal", CAT, DOG, RACCOON]), 0.8, NEAR, 0.9) for _ in range(8)]
        for _ in range(dice.randint(1, 3)):
            names, y = dice.sample(labels, dice.choice([1, 1, 1, 2])), dice.choice([FAR, FAR, FAR, 170, NEAR])
            likeness, confidence = dice.choice([0.3, 0.5, 0.57, 0.64]), dice.choice([0.7, 0.85, 0.97])
            first = dice.randint(0, 20)
            for i in range(first, min(24, first + dice.choice([1, 2, 3, 5]))):
                clip[i] = (dice.choice(names), likeness, y, confidence)
        exclude = dice.sample(["squirrel", "dog", "cat", "animal", "deer", "bird", "mammal"], dice.randint(0, 2))
        minimum = dice.choice([1, 2, 2, 3, 5])

        def verdict(where, off):
            root = tmp_path / f"{number}{where}"
            know_the_dog(root)
            with monkeypatch.context() as patch:
                if off:
                    patch.setattr(ClipPostProcessor, "_find_wildlife", lambda *args: [])
                result = analyse(root, clip, exclude=exclude, min_detection_frames=minimum)
            return result.new_species, fate(result, exclude, minimum)

        (old_name, before), (name, after) = verdict("old", True), verdict("new", False)
        if before == "kept":
            kept += 1
            renamed += name != old_name
            assert after == "kept", (number, clip, exclude)
    assert kept > 20 and renamed > 3        # the dice did roll some of each


# --- what is domestic ------------------------------------------------------------------------------

@pytest.mark.parametrize("label, domestic", [
    (DOG, True), (CAT, True), (COW, True), ("mammalia_carnivora_felidae", True), (CANID, True), ("animal", True),
    ("mammalia_mammal", True), ("bird", True), ("mammalia_carnivora_canidae_canis", True),
    (COYOTE, False), (DEER, False), (CERVID, False), (RABBIT, False), (RACCOON, False), (CROW, False),
    ("mammalia_carnivora_canidae_vulpes_vulpes", False), ("mammalia_carnivora_felidae_lynx_rufus", False),
    ("bird_galliformes_phasianidae_meleagris_gallopavo", False), ("bird_galliformes_phasianidae", True),
])
def test_what_may_be_somebody_s_animal(label, domestic):
    assert could_be_domestic(label) is domestic


def test_the_limits_leave_room_on_both_sides():
    assert WILD_LIKENESS < PET_LIKENESS and WILD_SIGHTINGS >= 2
