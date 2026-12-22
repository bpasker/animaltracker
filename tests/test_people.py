"""People the detector took for an animal are people, by the others in the clip.

Background (review of 133 labelled clips, 2026-12-19): a sledding party in
the dusk was saved as eight clips of ravens, birds, cattle and a bear. The
same people were recognised in other frames, but in other boxes, so the test
of where a box sits (test_person_shadow.py) says nothing about them. The
mistake to fear is an animal that becomes a person: most clips with people in
them show somebody walking the dog, seen in a hundred frames to the dog's
three. So what keeps its name is tested here as much as what does not, and
that nothing is deleted on this comparison's word.
"""
from __future__ import annotations

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
from test_person_shadow_evidence import (  # noqa: F401 - fresh_slots is a fixture
    CROW, EVENT_TS, FRAMES, HEIGHT, PERSON_BOX, WIDTH, ScriptedDetector, a_person, animal, close_and_wait,
    closing_worker, fresh_slots, wait_for, write_video,
)

from animaltracker import people, pets
from animaltracker.detector import NON_ANIMAL_REASON_PREFIX, Detection
from animaltracker.people import PERSON, PERSON_LIKENESS, PERSON_LIKENESS_ALONE, PET_MARGIN, PeopleSeen
from animaltracker.pipeline import StreamWorker
from animaltracker.postprocess import (
    ClipPostProcessor, build_processing_settings, no_animal_in, normalize_species_label, species_matches_exclude,
)
from animaltracker.species_names import family_label

DOG = pets.PET_SPECIES
SQUIRREL = "mammalia_rodentia_sciuridae_sciurus_carolinensis"
RACCOON = "mammalia_carnivora_procyonidae_procyon_lotor"
DEER = "mammalia_cetartiodactyla_cervidae_odocoileus_virginianus"
BIRD = "aves"
MODEL = "speciesnet-test"
HUMAN = "990ae9dd;mammalia;primates;hominidae;homo;sapiens;human"
A_CAT = "a1b2c3d4;mammalia;carnivora;felidae;felis;catus;domestic cat"
A_RAVEN = "0f0f0f0f;aves;passeriformes;corvidae;corvus;corax;common raven"
BLANK = "f1856211;;;;;;blank"
SIZE = 16
CROUCHING = [200.0, 150.0, 260.0, 210.0]        # nowhere near PERSON_BOX
FEEDER = [20.0, 180.0, 60.0, 210.0]


def look(person: float, pet: float = 0.0, seed: int = 0) -> np.ndarray:
    """A look this much like the clip's people, and this much like the dog."""
    row = np.zeros(SIZE, np.float32)
    row[0], row[1] = person, pet
    row[2 + seed % (SIZE - 2)] = np.sqrt(max(0.0, 1 - person ** 2 - pet ** 2))
    return row * 5.0        # a look's length says nothing


class Seeing(ScriptedDetector):
    """The scripted detector, with a classifier that says what things look like."""

    look_model = MODEL

    def __init__(self, script) -> None:
        super().__init__(script)
        self.pictures: list = []
        self.people = [(look(1.0), HUMAN)]          # what they look like, and to the classifier, in turn

    def looks_and_classes_of(self, frame, boxes):
        self.pictures += [(frame.shape[:2], list(box)) for box in boxes]
        return [self.people[len(self.pictures) % len(self.people)] for _ in boxes]


def seen(species, box, person, pet=0.0, conf=0.8, seed=0):
    found = animal(species, conf, box)
    found.look = look(person, pet, seed)
    return found


class SeeingNobody(Seeing):
    """The same, but its people cannot be compared with: what is made of a
    clip without people.py."""

    def looks_and_classes_of(self, frame, boxes):
        return [(None, "") for _ in boxes]


def a_party(read_as=(CROW, BIRD, RACCOON), frames=range(5, 13), person=0.8, pet=0.0, conf=0.8, also=None,
            standing=lambda call: True):
    """Someone stands about, and crouches elsewhere, read as ``read_as`` in turn."""
    def script(call):
        detections = []
        if call in frames:
            detections.append(seen(read_as[call % len(read_as)], CROUCHING, person, pet, conf, seed=call))
        detections += also(call) if also else []
        return detections, [a_person()] if standing(call) else []
    return script


def analyse(tmp_path, script, exclude=(), camera="cam1", **overrides):
    clip = write_video(tmp_path / "clips" / camera / "2026" / "12" / "12" / f"{EVENT_TS}_animal.mp4")
    detector = script if isinstance(script, ScriptedDetector) else Seeing(script)
    settings = build_processing_settings(None, {"sample_rate": 2, **overrides}, exclude_species=list(exclude))
    return ClipPostProcessor(detector=detector, storage_root=tmp_path, settings=settings).process_clip(
        clip, update_filename=True)


def know_the_dog(root, camera="cam1"):
    pets.save_pet(root, camera, "Spotted dog", [look(0.0, 1.0)] * pets.MIN_LOOKS, ["1"] * pets.MIN_LOOKS, MODEL)


def events(result, event):
    return [e for e in result.processing_log if e.event == event]


# --- a clip of people ---------------------------------------------------------------------

@pytest.mark.parametrize("tracking", [True, False])
def test_people_read_as_three_animals_are_people(tmp_path, tracking):
    result = analyse(tmp_path, a_party(), tracking_enabled=tracking)

    assert result.success and result.new_species == PERSON
    assert result.new_path.name == f"{EVENT_TS}_person.mp4" and result.new_path.exists()
    assert list(result.species_results) == [PERSON]
    # Enough behind it for the live path to keep the clip (see below).
    assert result.detection_frames == 8
    assert not (result.tracking_summary or {}).get("tracks")
    assert result.tracks_detected == (0 if tracking else 1)
    # Pictures of whoever it was, under the clip's name.
    assert result.thumbnails_saved and all(p.exists() and PERSON in p.name for p in result.thumbnails_saved)
    assert all(kf[2] == CROUCHING for kf in result.species_results[PERSON].key_frames)
    # The log keeps what the species model read, and says what became of it.
    assert {e.species for e in events(result, "accepted")} == {CROW, BIRD, RACCOON}
    assert len(events(result, "person_recognized")) == 8
    (why,) = events(result, "people_only")
    assert f"{CROW} x3" in why.reason or f"{CROW} x2" in why.reason
    sidecar = json.loads(result.new_path.with_suffix(".log.json").read_text())
    assert {"person_recognized", "people_only"} <= {e["event"] for e in sidecar["log_entries"]}


def test_nobody_is_called_the_dog(tmp_path):
    # In the dusk a person resembles the dog well enough to be taken for it.
    know_the_dog(tmp_path)
    result = analyse(tmp_path, a_party(read_as=(BIRD,), person=0.70, pet=0.70))

    assert result.new_species == PERSON
    assert not events(result, "pet_recognized")


def test_a_clip_that_had_too_little_to_begin_with_is_left_empty(tmp_path):
    # One frame of somebody read as a crow never kept a clip, and need not now.
    result = analyse(tmp_path, a_party(frames=[7]))

    assert result.species_results == {} and result.detection_frames == 0
    assert events(result, "person_recognized") and not events(result, "people_only")


def test_a_stray_animal_frame_does_not_have_the_clip_deleted(tmp_path):
    # One frame of a squirrel beside them is too few for the live path, which
    # would delete the clip that eight frames of "crow" used to keep.
    result = analyse(tmp_path, a_party(also=lambda call: (
        [seen(SQUIRREL, FEEDER, 0.1, conf=0.6)] if call == 20 else [])))

    assert result.new_species == PERSON and list(result.species_results) == [PERSON]
    assert result.detection_frames == 9


def test_people_recognised_where_they_stood_leave_the_clip_empty(tmp_path):
    # Not this comparison's doing: the box sits on the person's own.
    result = analyse(tmp_path, lambda call: (
        [seen(CROW, PERSON_BOX, 0.8)] if 5 <= call <= 12 else [], [a_person()]))

    assert result.species_results == {} and result.detection_frames == 0


# --- animals among people -----------------------------------------------------------------

def test_the_dog_among_people_is_still_the_dog(tmp_path):
    know_the_dog(tmp_path)
    result = analyse(tmp_path, a_party(
        read_as=(BIRD,), person=0.72, pet=0.60,
        also=lambda call: [seen(BIRD, [20.0 + 5 * call, 180.0, 70.0 + 5 * call, 215.0], 0.55, 0.80, seed=call)]
        if 14 <= call <= 25 else []))

    assert result.new_species == DOG and result.detection_frames == 12
    assert list(result.species_results) == [DOG] and result.tracks_detected == 1
    assert len(events(result, "person_recognized")) == 8 and not events(result, "people_only")
    assert all(PERSON not in p.name for p in result.thumbnails_saved)


def test_one_species_shared_by_an_animal_and_a_person_shows_the_animal(tmp_path):
    result = analyse(tmp_path, a_party(
        read_as=(RACCOON,), conf=0.94,
        also=lambda call: [seen(RACCOON, FEEDER, 0.1, conf=0.6, seed=call)] if 15 <= call <= 20 else []),
        tracking_enabled=False)

    raccoon = result.species_results[RACCOON]
    assert result.new_species == RACCOON and raccoon.count == 6 and raccoon.confidence == pytest.approx(0.6)
    assert raccoon.key_frames and all(kf[2] == FEEDER for kf in raccoon.key_frames)     # not the person's 0.94


def test_an_animal_unlike_the_people_keeps_its_name(tmp_path):
    result = analyse(tmp_path, a_party(read_as=(RACCOON,), person=PERSON_LIKENESS - 0.05))

    assert result.new_species == RACCOON and not events(result, "person_recognized")


def test_a_species_the_model_is_sure_of_stands(tmp_path):
    result = analyse(tmp_path, a_party(read_as=(DEER,), person=0.9, conf=0.97))
    assert result.new_species == DEER

    # Sure that it is a bird, of whatever kind, is not sure of anything.
    result = analyse(tmp_path / "b", a_party(read_as=(BIRD,), person=0.9, conf=0.97))
    assert result.new_species == PERSON


@pytest.mark.parametrize("read_as", [DOG, "mammalia_carnivora_canidae", "mammalia_carnivora_canidae_canis"])
def test_a_visitor_s_dog_stands(tmp_path, read_as):
    # No camera knows it, and beside its people it resembles them somewhat.
    result = analyse(tmp_path, a_party(read_as=(read_as,), person=0.75, conf=0.5))
    assert result.new_species == read_as and result.detection_frames == 8


# --- one track, an animal and a person ------------------------------------------------------

def test_the_dog_somebody_kneels_down_to_is_still_the_dog(tmp_path):
    # One track: the dog, and then whoever bent over it in the same place.
    result = analyse(tmp_path, lambda call: (
        at(range(4, 10), DOG)(call) + at(range(10, 17), "animal", person=0.8)(call), [a_person()]))

    assert result.new_species == DOG and result.detection_frames == 6
    (track,) = result.tracking_summary["tracks"]
    assert track["classification_count"] == 6 and track["last_frame"] == 18
    assert not events(result, "people_only") and len(events(result, "person_recognized")) == 7


def test_the_picture_is_of_the_dog_then(tmp_path):
    # The person was the surer sighting, and the track's best picture.
    result = analyse(tmp_path, lambda call: (
        at(range(4, 10), "animal", conf=0.6)(call)
        + at(range(10, 17), "animal", box=[22.0, 178.0, 62.0, 208.0], person=0.8, conf=0.9)(call), [a_person()]))

    assert result.new_species == "animal" and result.detection_frames == 6 and len(result.thumbnails_saved) == 1
    assert result.confidence == pytest.approx(0.6)
    (track,) = result.tracking_summary["tracks"]
    assert track["best_confidence"] == pytest.approx(0.6)


def test_a_track_forgets_the_pictures_of_what_is_taken_out():
    from animaltracker.tracker import TrackInfo

    # Boxes of one size inside their frames, so the surer is the better picture.
    track, person, dog = TrackInfo(1), [11.0, 11.0, 15.0, 15.0], [3.0, 3.0, 7.0, 7.0]
    for i, (species, confidence, box) in enumerate(
            [(DOG, 0.6, dog), (BIRD, 0.95, person), (DOG, 0.8, person), (RACCOON, 0.5, dog)]):
        track.add_classification(species, confidence, None, box, i, np.full((20, 20, 3), i, np.uint8))
    track.take_out(lambda c: c.bbox is person)

    assert [c.frame_idx for c in track.classifications] == [0, 3] and track.last_seen_frame == 3
    assert list(track.species_best_frames) == [RACCOON]
    assert (track.best_frame[0, 0, 0], track.best_confidence, track.best_bbox) == (3, 0.5, dog)
    assert track.missing_key_frame() is not None        # the dog's is to be read again


def test_a_snapshot_of_the_tracks_goes_its_own_way():
    from animaltracker.tracker import ObjectTracker, TrackClassification, TrackInfo

    tracker = ObjectTracker(keep_unlinked=True)
    tracker.tracks[1] = TrackInfo(1)
    tracker.tracks[1].add_classification(CROW, 0.9, None, FEEDER, 0, np.zeros((4, 4, 3), np.uint8))
    tracker.unlinked.append(TrackClassification(CROW, 0.9, None, FEEDER, 1))
    twin = tracker.snapshot()
    assert twin.tracks[1].best_frame is tracker.tracks[1].best_frame        # 12 MB each

    twin.tracks[1].rename(DOG)
    twin.tracks[1].take_out(lambda c: True)
    twin.unlinked.pop().species = DOG
    del twin.tracks[1]
    assert tracker.tracks[1].get_best_species()[0] == CROW and CROW in tracker.tracks[1].species_best_frames
    assert [c.species for c in tracker.unlinked] == [CROW]


def test_what_the_model_is_sure_of_outlasts_the_rest_of_its_track(tmp_path):
    result = analyse(tmp_path, lambda call: (
        at(range(3, 15), RACCOON, person=0.75, conf=0.97 if call % 3 == 0 else 0.8)(call), [a_person()]))
    assert result.new_species == RACCOON and result.detection_frames == 4


def test_what_could_be_either_goes_by_its_track(tmp_path):
    # Just short of the line, on the track of somebody who is over it...
    def script(people_frames):
        return lambda call: (at(people_frames, "animal", person=0.8)(call) or at(
            range(4, 14), "animal", person=PERSON_LIKENESS_ALONE - 0.05)(call), [a_person()])

    result = analyse(tmp_path, script(range(4, 11)))
    assert result.new_species == PERSON and len(events(result, "person_recognized")) == 10
    # ...and on one that is mostly something else.
    result = analyse(tmp_path / "b", script(range(4, 6)))
    assert result.new_species == "animal" and len(events(result, "person_recognized")) == 2


@pytest.mark.parametrize("person, pet, known, expected", [
    (0.62, 0.65, True, PERSON),     # dogs known: about as much like the people as like the dog
    (0.62, 0.70, True, DOG),        # more like the dog, and enough like it
    (0.60, 0.75, True, DOG),        # more like the dog
    (0.60, 0.00, False, RACCOON),   # no dog to weigh it against: it takes more
    (0.75, 0.00, False, PERSON),
])
def test_the_dog_is_the_other_half_of_the_question(tmp_path, person, pet, known, expected):
    if known:
        know_the_dog(tmp_path)
    result = analyse(tmp_path, a_party(read_as=(RACCOON,), person=person, pet=pet))
    assert result.new_species == expected


def test_where_the_lines_are():
    assert people.is_person(PERSON_LIKENESS, PERSON_LIKENESS + PET_MARGIN - 0.01)
    assert not people.is_person(PERSON_LIKENESS, PERSON_LIKENESS + PET_MARGIN + 0.01)
    assert not people.is_person(PERSON_LIKENESS - 0.01, 0.0)
    assert people.is_person(PERSON_LIKENESS_ALONE, None) and not people.is_person(PERSON_LIKENESS_ALONE - 0.01, None)


# --- who there is to compare with ----------------------------------------------------------

def test_a_person_or_two_is_not_enough_to_compare_with(tmp_path):
    # The odd "person" is the animal itself, sitting up.
    result = analyse(tmp_path, a_party(read_as=(RACCOON,), standing=lambda call: call in (2, 4)))
    assert result.new_species == RACCOON and result.detection_frames == 8

    result = analyse(tmp_path / "b", a_party(read_as=(RACCOON,), standing=lambda call: call in (2, 4, 20)))
    assert result.new_species == PERSON


def test_nor_is_a_family_on_a_single_frame(tmp_path):
    def script(call):
        family = [Detection(species=PERSON, confidence=0.9, bbox=[x, 40.0, x + 30, 120.0]) for x in (10, 50, 90, 130)]
        return (a_party(read_as=(RACCOON,))(call)[0],
                [(one, f"{NON_ANIMAL_REASON_PREFIX}person") for one in family] if call == 2 else [])

    assert analyse(tmp_path, script).new_species == RACCOON


def test_nor_is_one_the_detector_was_not_sure_of(tmp_path):
    def script(call):
        unsure = Detection(species=PERSON, confidence=people.SURE_PERSON - 0.05, bbox=list(PERSON_BOX))
        return a_party(read_as=(RACCOON,))(call)[0], [(unsure, f"{NON_ANIMAL_REASON_PREFIX}person")]

    assert analyse(tmp_path, script).new_species == RACCOON


def test_nor_is_the_dog_taken_for_a_person(tmp_path):
    # Curled up on the step it is a "person" here and there, and then every
    # sighting of it resembles those.
    know_the_dog(tmp_path)
    detector = Seeing(a_party(read_as=(RACCOON, BIRD), person=0.69, pet=0.72))
    detector.people = [(look(1.0), A_CAT)]
    result = analyse(tmp_path, detector)
    assert result.new_species == DOG and result.detection_frames == 8 and detector.pictures

    # Somebody else in the clip is still somebody.
    know_the_dog(tmp_path / "b")
    detector = Seeing(a_party(read_as=(RACCOON, BIRD), person=0.69, pet=0.5))
    detector.people = [(look(0.0, 1.0), A_CAT), (look(1.0), HUMAN)]
    assert analyse(tmp_path / "b", detector).new_species == PERSON


@pytest.mark.parametrize("read_as, expected", [
    (A_RAVEN, PERSON), (BLANK, PERSON), ("", PERSON), (A_CAT, RACCOON),
    ("1;mammalia;primates;cercopithecidae;macaca;arctoides;stump-tailed macaque", PERSON),
    ("2;mammalia;rodentia;;;;rodent", PERSON),
])
def test_in_the_dusk_the_classifier_knows_no_people_either(tmp_path, read_as, expected):
    detector = Seeing(a_party(read_as=(RACCOON,)))
    detector.people = [(look(1.0), read_as)]
    assert analyse(tmp_path, detector).new_species == expected


def test_a_car_is_nobody(tmp_path):
    def script(call):
        car = Detection(species="vehicle", confidence=0.95, bbox=list(PERSON_BOX))
        return a_party(read_as=(RACCOON,))(call)[0], [(car, f"{NON_ANIMAL_REASON_PREFIX}vehicle")]

    detector = Seeing(script)
    assert analyse(tmp_path, detector).new_species == RACCOON and detector.pictures == []


def test_the_classifier_is_asked_only_about_people_with_animals(tmp_path):
    nobody = Seeing(lambda call: ([seen(RACCOON, CROUCHING, 0.9)] if call < 8 else [], []))
    assert analyse(tmp_path, nobody).new_species == RACCOON and nobody.pictures == []

    no_animal = Seeing(lambda call: ([], [a_person()]))
    analyse(tmp_path / "b", no_animal)
    assert no_animal.pictures == []

    both = Seeing(a_party())
    analyse(tmp_path / "c", both)
    height, width = int(PERSON_BOX[3] - PERSON_BOX[1]), int(PERSON_BOX[2] - PERSON_BOX[0])
    assert people.MIN_FRAMES <= len(both.pictures) <= people.PICTURES
    assert set(map(str, both.pictures)) == {str(((height, width), [0, 0, width, height]))}   # the person's own crop


def test_a_detector_without_looks_changes_nothing(tmp_path):
    detector = ScriptedDetector(lambda call: ([animal(RACCOON, 0.8, CROUCHING)] if call < 8 else [], [a_person()]))
    assert analyse(tmp_path, detector).new_species == RACCOON


def test_a_classifier_that_fails_costs_the_comparison_only(tmp_path, caplog):
    class Failing(Seeing):
        def looks_and_classes_of(self, frame, boxes):
            raise RuntimeError("CUDA out of memory")

    result = analyse(tmp_path, Failing(a_party(read_as=(RACCOON,))))
    assert result.success and result.new_species == RACCOON
    assert "CUDA out of memory" in caplog.text


def test_the_filter_for_people_can_be_switched_off(tmp_path):
    result = analyse(tmp_path, a_party(read_as=(RACCOON,)), person_shadow_enabled=False)
    assert result.new_species == RACCOON and result.detection_frames == 8


def test_the_pictures_kept_are_spread_over_the_clip():
    crowd, height = PeopleSeen(), 40
    for i in range(500):
        crowd.add(i, np.full((height, 60, 3), i // 2, np.uint8), [10.0, 5.0, 30.0, 35.0], 0.9)
    kept = [int(p[0, 0, 0]) for _, p in crowd._pictures]
    assert people.PICTURES // 2 <= len(kept) <= people.PICTURES
    assert kept == sorted(kept) and kept[0] < 20 and kept[-1] > 200
    gaps = np.diff(kept)
    assert gaps.max() <= 2 * gaps.min()         # not mostly the last of it
    assert all(p.base is None and p.shape == (30, 20, 3) for _, p in crowd._pictures)     # no frame held on to


def test_a_box_off_the_picture_is_nobody():
    crowd, frame = PeopleSeen(), np.zeros((40, 60, 3), np.uint8)
    for i, box in enumerate([[70, 5, 90, 30], [10, 5, 10.4, 30], None, [-5, -5, 20, 20]]):
        crowd.add(i, frame, box, 0.9)
    assert [p.shape[:2] for _, p in crowd._pictures] == [(20, 20)] and not crowd


def test_looks_that_say_nothing_are_no_one():
    crowd = PeopleSeen()
    for i in range(5):
        crowd.add(i, np.zeros((40, 60, 3), np.uint8), [0, 0, 20, 20], 0.9)
    for answer in (None, np.zeros(SIZE, np.float32), np.full(SIZE, np.nan, np.float32)):
        assert crowd.looks(SimpleNamespace(
            looks_and_classes_of=lambda frame, boxes, a=answer: [(a, HUMAN) for _ in boxes])) is None
    known = crowd.looks(SimpleNamespace(
        looks_and_classes_of=lambda frame, boxes: [(look(1.0), HUMAN) for _ in boxes]))
    assert people.likeness(known, look(0.6)) == pytest.approx(0.6, abs=1e-4)
    assert people.likeness(known, np.zeros(SIZE, np.float32)) == 0.0
    assert people.likeness(known, np.ones(SIZE + 1, np.float32)) == 0.0


# --- nothing is deleted on its word --------------------------------------------------------

def squirrel_at_the_feeder(frames):
    return lambda call: [seen(SQUIRREL, FEEDER, 0.1, conf=0.9, seed=call)] if call in frames else []


def test_beside_an_excluded_animal_they_still_keep_the_clip(tmp_path):
    # Read as a raccoon, the person kept a squirrel's clip where squirrels are
    # excluded. Should it be a raccoon after all, the clip must not be gone.
    script = a_party(read_as=(RACCOON,), also=squirrel_at_the_feeder(range(15, 25)))
    result = analyse(tmp_path, script, exclude=["squirrel"])
    assert result.new_species == PERSON and result.detection_frames >= 2


def test_an_excluded_animal_goes_where_it_went_before(tmp_path):
    # A frame of "raccoon", or any number of "rodent", never saved the clip.
    for i, (read_as, frames) in enumerate([((RACCOON,), [7]), (("mammalia_rodentia",), range(5, 13)),
                                           ((SQUIRREL,), range(5, 13))]):
        script = a_party(read_as=read_as, frames=frames, also=squirrel_at_the_feeder(range(15, 25)))
        assert analyse(tmp_path / str(i), script, exclude=["squirrel"]).new_species == SQUIRREL


def test_a_third_animal_names_the_clip(tmp_path):
    script = a_party(read_as=(SQUIRREL,), also=lambda call: (
        [seen(RACCOON, FEEDER, 0.1, conf=0.9, seed=call)] if 15 <= call < 25 else []))
    result = analyse(tmp_path, script, exclude=["squirrel"])
    assert result.new_species == RACCOON and result.detection_frames == 10


def fate(result, exclude=(), minimum=2) -> str:
    """What the live path does with a clip (``_finalize_event_body``)."""
    if not (result.inference_errors or result.unread_frames) and no_animal_in(
            result.new_species, result.species_results, result.tracks_detected, result.detection_frames,
            result.frames_analyzed, minimum, 8):
        return "deleted"
    excludes = {normalize_species_label(s) for s in exclude}
    return "deleted" if excludes and species_matches_exclude(result.new_species, excludes) else "kept"


@pytest.mark.parametrize("species, frames, sampled, expected", [
    (RACCOON, 1, 30, True), (RACCOON, 2, 30, False), (RACCOON, 1, 1, False),
    ("reptile", 7, 30, True), ("reptile", 8, 30, False), ("Reptilia reptile", 7, 30, True), ("reptile", 3, 7, False),
    ("reptilia_squamata_colubridae", 2, 30, False),
])
def test_the_rule_the_live_path_deletes_by(species, frames, sampled, expected):
    assert no_animal_in(species, {species: object()}, 1, frames, sampled, 2, 8) is expected
    assert no_animal_in(species, {}, 0, frames, sampled, 2, 8) is True


def both_ways(tmp_path, script, exclude=(), minimum=2, pet=False, **settings):
    """The clip's result without people.py, and with it."""
    results = []
    for name, detector in (("without", SeeingNobody(script)), ("with", Seeing(script))):
        if pet:
            know_the_dog(tmp_path / name)
        results.append(analyse(tmp_path / name, detector, exclude=exclude, min_detection_frames=minimum, **settings))
    return results


def at(frames, species, box=FEEDER, person=0.1, conf=0.8):
    return lambda call: [seen(species, box, person, conf=conf, seed=call)] if call in frames else []


HOSE = "reptile"


@pytest.mark.parametrize("tracking", [True, False])
@pytest.mark.parametrize("script, exclude, minimum", [
    # A hose read as a reptile on three frames: fewer than a reptile needs.
    (a_party(read_as=(RACCOON,), also=at(range(18, 21), HOSE)), [], 2),
    # One frame of a squirrel used to leave "animal", its own branch, the name.
    (a_party(read_as=("animal",), also=at([20], SQUIRREL)), ["squirrel"], 2),
    (a_party(read_as=("mammalia_mammal",), also=at([20], DOG)), ["dog"], 2),
    # What is left names a family nobody voted for, and that one is excluded.
    (a_party(read_as=(RACCOON,), also=lambda call: (
        at([18], "mammalia_carnivora_canidae_canis_latrans")(call) + at([19], "animal")(call))), ["dog"], 2),
    # Every sampled frame of a short clip would be needed, and is not.
    (a_party(read_as=(RACCOON,), frames=range(20, 30)), [], 30),
], ids=["reptile", "squirrel", "dog", "family", "short"])
def test_a_clip_that_was_kept_is_kept(tmp_path, script, exclude, minimum, tracking):
    without, result = both_ways(tmp_path, script, exclude, minimum, tracking_enabled=tracking)

    if fate(without, exclude, minimum) == "kept":
        assert fate(result, exclude, minimum) == "kept"
        assert result.new_species == PERSON or not events(result, "people_only")


def test_weighing_the_clip_both_ways_leaves_the_second_untouched(tmp_path, monkeypatch):
    weighed = []
    conclude = ClipPostProcessor._conclude

    def spy(self, tracker, species_results, processing_log, *rest):
        weighed.append((tracker, species_results, processing_log, len(tracker.tracks), dict(species_results)))
        return conclude(self, tracker, species_results, processing_log, *rest)

    monkeypatch.setattr(ClipPostProcessor, "_conclude", spy)
    analyse(tmp_path, a_party(also=at(range(15, 25), RACCOON)))
    (first, second) = weighed
    assert all(a is not b for a, b in zip(first[:3], second[:3]))
    assert all(first[4][name] is not second[4][name] for name in second[4])

    weighed.clear()
    analyse(tmp_path / "b", lambda call: (at(range(15, 25), RACCOON)(call), [a_person()]))
    assert len(weighed) == 1        # nobody among the animals, nothing to weigh twice


def test_no_clip_is_lost_to_it_whatever_is_in_it(tmp_path):
    labels = ["animal", BIRD, "mammalia_mammal", "mammalia_rodentia", CROW, RACCOON, SQUIRREL, DEER, DOG, HOSE,
              "mammalia_carnivora_canidae", "mammalia_carnivora_canidae_canis_latrans"]
    kept = renamed = 0
    for number in range(40):
        dice = random.Random(number)
        read_as = dice.choices(labels, k=dice.randint(1, 4))
        others = [at(dice.sample(range(30), dice.randint(1, 9)), dice.choice(labels),
                     dice.choice([FEEDER, CROUCHING, PERSON_BOX]), dice.choice([0.1, 0.5, 0.8]), dice.choice([0.6, 0.97]))
                  for _ in range(dice.randint(0, 3))]
        start, length = dice.randint(0, 20), dice.randint(1, 14)
        script = a_party(read_as=read_as, frames=range(start, start + length), person=dice.choice([0.6, 0.75]),
                         pet=dice.choice([0.0, 0.6]), conf=dice.choice([0.8, 0.97]),
                         also=lambda call, others=others: [d for other in others for d in other(call)])
        exclude = dice.sample(["squirrel", "dog", "bird", "animal", "rodent"], dice.randint(0, 2))
        minimum = dice.choice([1, 2, 2, 5])
        without, result = both_ways(tmp_path / str(number), script, exclude, minimum, pet=dice.random() < 0.5,
                                    tracking_enabled=dice.random() < 0.8)
        if fate(without, exclude, minimum) == "kept":
            kept += 1
            renamed += result.new_species == PERSON
            assert fate(result, exclude, minimum) == "kept", number
    assert kept > 15 and renamed > 3        # the dice did roll some of each


def finished(worker, notifier):
    return wait_for(lambda: not StreamWorker.analysis_registry.live_busy())


def test_the_live_path_keeps_the_clip_and_alerts_nobody(tmp_path):
    detector = Seeing(a_party())
    worker, storage, notifier = closing_worker(tmp_path, detector)
    day = storage.build_clip_path("cam1", "animal", EVENT_TS).parent

    close_and_wait(worker, lambda: (day / f"{EVENT_TS}_person.mp4").exists())

    assert finished(worker, notifier) and detector.calls == FRAMES // 2
    assert notifier.sent == []
    assert [p.name for p in day.glob("*.mp4")] == [f"{EVENT_TS}_person.mp4"]
    assert (day / f"{EVENT_TS}_person.log.json").exists() and list(day.glob("*_person_thumb*.jpg"))


def test_nor_does_a_camera_that_asks_for_some_animals(tmp_path):
    worker, storage, notifier = closing_worker(tmp_path, Seeing(a_party()))
    worker.camera.include_species = ["person", "deer"]
    day = storage.build_clip_path("cam1", "animal", EVENT_TS).parent

    close_and_wait(worker, lambda: (day / f"{EVENT_TS}_person.mp4").exists())
    assert finished(worker, notifier) and notifier.sent == []


def test_who_does_not_want_them_excludes_person(tmp_path):
    detector = Seeing(a_party())
    worker, storage, notifier = closing_worker(tmp_path, detector)
    worker.camera.exclude_species = ["person"]
    day = storage.build_clip_path("cam1", "animal", EVENT_TS).parent

    close_and_wait(worker, lambda: detector.calls == FRAMES // 2 and not any(day.glob("*.mp4")))
    assert finished(worker, notifier) and notifier.sent == [] and list(day.iterdir()) == []


def test_the_frame_is_as_big_as_the_boxes_assume():
    assert all(0 <= b[0] < b[2] <= WIDTH and 0 <= b[1] < b[3] <= HEIGHT for b in (CROUCHING, FEEDER, PERSON_BOX))
