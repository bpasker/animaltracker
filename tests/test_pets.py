"""The household's own dog is called a dog, whatever the species model read.

Background (review of 133 labelled clips, 2026-12-19): SpeciesNet called the
spotted dog behind jessDahuaBack a cat, a bird, a cow or a deer in 16 of its
32 clips, mostly at night. The numbers its classifier works out before it
picks a label are alike for two pictures of one dog, so ``pets.py`` keeps
those of clips somebody has checked and a track that resembles them is named
a dog. The mistake to fear is the other one, a coyote that becomes the dog,
so what is *not* renamed is tested here as much as what is. It is a real one:
a cat with the dog's patches resembles it more than some of the dog's own
pictures do, and is left a cat because the species model was sure of it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_speciesnet_per_box import (
    DEER, DEER_BOX, DOG as DOG_ANSWER, DOG_BOX, FAINT_BOX, FakeClassifier, _detector, _key, _pixels,
)

from animaltracker import cli, detector as detector_module, pets
from animaltracker.detector import BaseDetector, Detection, SpeciesNetDetector
from animaltracker.postprocess import (
    PET_LIKENESS, PET_LIKENESS_FEW, PET_SIGHTINGS, PET_SIGHTINGS_PLENTY, ClipPostProcessor, SpeciesResult,
    build_processing_settings,
)
from animaltracker.tracker import TrackClassification, TrackInfo

DOG = pets.PET_SPECIES
CAT = "mammalia_carnivora_felidae_felis_catus"
COYOTE = "mammalia_carnivora_canidae_canis_latrans"
RACCOON = "mammalia_carnivora_procyonidae_procyon_lotor"
RABBIT = "mammalia_lagomorpha_leporidae_sylvilagus_floridanus"
SQUIRREL = "mammalia_rodentia_sciuridae_sciurus_carolinensis"
MODEL = "speciesnet-test"
SIZE = 32


def look(likeness: float, seed: int = 0) -> np.ndarray:
    """A look whose likeness to the test dog's pictures is ``likeness``."""
    other = np.zeros(SIZE, np.float32)
    other[1 + seed % (SIZE - 1)] = np.sqrt(1 - likeness ** 2)
    other[0] = likeness
    return other * 7.0          # a look's length says nothing


def know_the_dog(root: Path, camera: str = "cam1", name: str = "Spotted dog", model: str = MODEL) -> Path:
    return pets.save_pet(root, camera, name, [look(1.0)] * pets.MIN_LOOKS, ["1"] * pets.MIN_LOOKS, model)


class _Scripted(BaseDetector):
    """One animal strolling along, read and resembling what the script says."""

    look_model = MODEL

    def __init__(self, sightings, confidence: float = 0.9) -> None:
        self.sightings = sightings      # one (species, likeness[, y[, confidence[, x]]]) a frame, or None
        self.confidence = confidence
        self.calls = 0

    @property
    def backend_name(self) -> str:
        return "scripted"

    def infer(self, frame, conf_threshold=0.5, generic_confidence=None, return_filtered=False):
        n, self.calls = self.calls, self.calls + 1
        found = []
        if n < len(self.sightings) and self.sightings[n]:
            species, likeness, *rest = self.sightings[n]
            x, y = rest[2] if len(rest) > 2 else 60 + 10 * n, rest[0] if rest else 180
            confidence = rest[1] if len(rest) > 1 else self.confidence
            found = [Detection(species=species, confidence=confidence, bbox=[x, y, x + 80, y + 60],
                               taxonomy=species, look=None if likeness is None else look(likeness, n))]
        return (found, []) if return_filtered else found


def _clip(root: Path, frames: int = 12, camera: str = "cam1", epoch: int = 1797000000) -> Path:
    path = root / "clips" / camera / "2026" / "12" / "19" / f"{epoch}_animal.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 400))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write mp4v test clips")
    for i in range(frames):
        writer.write(np.full((400, 640, 3), 15 * i, np.uint8))
    writer.release()
    return path


def analyse(root: Path, sightings, camera: str = "cam1", exclude=(), confidence: float = 0.9, **settings):
    clip = _clip(root, frames=len(sightings), camera=camera)
    return ClipPostProcessor(
        detector=_Scripted(sightings, confidence), storage_root=root,
        settings=build_processing_settings(None, {"sample_rate": 1, **settings}, exclude_species=list(exclude)),
    ).process_clip(clip, update_filename=True, regenerate_thumbnails=True)


def events(result, event: str) -> list:
    return [e for e in result.processing_log if e.event == event]


# --- naming ---------------------------------------------------------------------------

def test_the_dog_read_as_a_cat_is_a_dog(tmp_path):
    know_the_dog(tmp_path)
    result = analyse(tmp_path, [(CAT, 0.8)] * 12)

    assert result.success and result.new_species == DOG
    assert result.new_path.name == f"1797000000_{DOG}.mp4"
    assert result.detection_frames == 12 and result.tracks_detected == 1
    assert list(result.species_results) == [DOG]
    assert len(result.thumbnails_saved) == 1 and DOG in result.thumbnails_saved[0].name
    # The record keeps what the species model said, and why the name differs.
    assert {e.species for e in events(result, "accepted")} == {CAT}
    (why,) = events(result, "pet_recognized")
    assert "Spotted dog" in why.reason and f"{CAT} x12" in why.reason and why.confidence == 0.8
    sidecar = json.loads(result.new_path.with_suffix(".log.json").read_text())
    assert "pet_recognized" in {e["event"] for e in sidecar["log_entries"]}


def test_a_cat_is_still_a_cat(tmp_path):
    know_the_dog(tmp_path)
    result = analyse(tmp_path, [(CAT, PET_LIKENESS - 0.03)] * 12)

    assert result.new_species == CAT
    assert not events(result, "pet_recognized")
    (why,) = events(result, "pet_compared")
    assert "Not close enough to Spotted dog" in why.reason


def test_a_few_pictures_like_the_dog_do_not_make_a_coyote_one(tmp_path):
    know_the_dog(tmp_path)
    result = analyse(tmp_path, [(COYOTE, 0.9 if i in (2, 5, 8, 9) else 0.5) for i in range(12)])

    assert result.new_species == COYOTE


def test_and_a_few_blurs_do_not_unmake_the_dog(tmp_path):
    know_the_dog(tmp_path)
    result = analyse(tmp_path, [(CAT, 0.2 if i in (2, 5, 8, 9) else 0.8) for i in range(12)])

    assert result.new_species == DOG


def test_fewer_sightings_must_be_more_like_it(tmp_path):
    know_the_dog(tmp_path)
    between = (PET_LIKENESS + PET_LIKENESS_FEW) / 2
    few = [(CAT, between)] * (PET_SIGHTINGS - 1)

    assert analyse(tmp_path, few).new_species == CAT
    assert analyse(tmp_path, [(CAT, 0.8)] * (PET_SIGHTINGS - 1)).new_species == DOG
    assert analyse(tmp_path, [(CAT, between)] * PET_SIGHTINGS).new_species == CAT
    assert analyse(tmp_path, [(CAT, between)] * PET_SIGHTINGS_PLENTY).new_species == DOG
    assert PET_SIGHTINGS + 1 == PET_SIGHTINGS_PLENTY


def test_no_dog_is_lost_for_want_of_a_closer_likeness(tmp_path):
    """Where the live path would delete the clip without it, the lower bar stands."""
    know_the_dog(tmp_path)
    between = (PET_LIKENESS + PET_LIKENESS_FEW) / 2
    for sightings, exclude in (([(SQUIRREL, between)] * 3, ["squirrel"]), ([(SQUIRREL, between)] * 8, ["squirrel"]),
                               ([("animal", between)] * 3, ["animal"]), ([("reptile", between)] * 3 + [None] * 9, [])):
        result = analyse(tmp_path, sightings, exclude=exclude)
        assert result.new_species == DOG
        # One verdict in the log, the one that was acted on.
        (why,) = events(result, "pet_recognized") + events(result, "pet_compared")
        assert f"{PET_LIKENESS:.2f} needed" in why.reason
        assert len(events(result, "track_consolidated")) == 1 and len(result.thumbnails_saved) == 1
    # Where it is the dog that goes, a rabbit must not go for one.
    for exclude in ([], ["dog"]):
        assert analyse(tmp_path, [(RABBIT, between)] * 8, exclude=exclude).new_species == RABBIT


def test_a_rabbit_in_a_blur_is_no_dog(tmp_path):
    """Two rabbits of 104 were as close to the dog, over six and eight sightings."""
    between = (PET_LIKENESS + PET_LIKENESS_FEW) / 2

    def read(label, count, likeness=between):
        root = tmp_path / f"{label}-{count}-{likeness}"
        know_the_dog(root)
        return analyse(root, [(label if i < count else "animal", likeness) for i in range(8)])

    result = read(RABBIT, 2)
    assert result.new_species == RABBIT
    (why,) = events(result, "pet_compared")
    assert f"{PET_LIKENESS_FEW:.2f} needed" in why.reason

    # One such reading in eight is a slip, and what is nearer the dog is the dog.
    assert read(RABBIT, 1).new_species == DOG
    assert read(RABBIT, 4, 0.8).new_species == DOG
    # The dogs are read as others of their own order, or as hardly anything, all the time.
    for label in (CAT, RACCOON, "bird", "mammalia_rodentia"):
        assert read(label, 5).new_species == DOG


def test_the_dog_read_as_two_animals_is_one_dog(tmp_path):
    # A "bird" and a "cat" are different animals to the merges.
    # One stretch at the far end of the yard, the next at the near one, so
    # that nothing but the name joins them.
    know_the_dog(tmp_path)
    result = analyse(tmp_path, [("bird", 0.8, 5)] * 6 + [(CAT, 0.8, 330)] * 6)

    assert len(events(result, "pet_recognized")) == 2
    assert (result.new_species, result.tracks_detected) == (DOG, 1)


def test_lone_sightings_of_the_dog_keep_their_picture(tmp_path):
    # Two sightings too far apart for any track: named from the detections.
    know_the_dog(tmp_path)
    result = analyse(tmp_path, [None] + [(CAT, 0.8)] + [None] * 10 + [(CAT, 0.8)], spatial_merge_enabled=False,
                     same_species_merge_gap=1, hierarchical_merge_gap=1)

    assert result.new_species == DOG and result.detection_frames == 2
    assert result.thumbnails_saved and all(DOG in t.name for t in result.thumbnails_saved)


def test_a_camera_that_ignores_dogs_ignores_this_one(tmp_path):
    know_the_dog(tmp_path)
    assert analyse(tmp_path, [(CAT, 0.8)] * 12, exclude=["dog"]).new_species == DOG     # and is deleted by that name

    # A squirrel in the same clip is what the camera is there for.
    both = [(SQUIRREL, 0.1, 5)] * 4 + [(CAT, 0.8, 330)] * 12
    assert analyse(tmp_path, both, exclude=["dog"]).new_species == SQUIRREL
    assert analyse(tmp_path, both, exclude=["squirrel"]).new_species == DOG


def test_the_dog_seen_twice_keeps_a_clip_of_an_ignored_cat(tmp_path):
    # Each of its two sightings is a track of its own, then no track at all,
    # and the log still calls both of them a cat.
    know_the_dog(tmp_path)
    cat_then_dog = [(CAT, 0.1, 340)] * 8 + [(CAT, 0.8, 5)] + [None] * 10 + [(CAT, 0.8, 5)]
    result = analyse(tmp_path, cat_then_dog, exclude=["cat"], min_detection_frames=2, spatial_merge_enabled=False,
                     same_species_merge_gap=1, hierarchical_merge_gap=1)

    assert result.new_species == DOG and result.detection_frames == 2


def test_one_sighting_renamed_must_not_silence_the_other(tmp_path):
    # Two sightings of a visitor beside an ignored squirrel: as two cats they
    # name the clip, as a dog and a cat neither would, and the clip is deleted.
    know_the_dog(tmp_path)
    clip = [(SQUIRREL, 0.1, 340)] * 8 + [(CAT, 0.8, 5)] + [None] * 10 + [(CAT, 0.5, 5)]
    result = analyse(tmp_path, clip, exclude=["squirrel"], min_detection_frames=2, spatial_merge_enabled=False,
                     same_species_merge_gap=1, hierarchical_merge_gap=1)

    assert result.new_species == CAT and result.detection_frames == 2
    assert not events(result, "pet_recognized")
    assert any("one sighting alone" in e.reason for e in events(result, "pet_compared"))


def test_a_coyote_elsewhere_is_no_stretch_of_the_dog(tmp_path):
    know_the_dog(tmp_path)
    clip = [(CAT, 0.8, 340)] * 12 + [None] * 2 + [(COYOTE, 0.4, 5)] * 6
    result = analyse(tmp_path, clip)
    assert result.tracks_detected == 2 and set(result.species_results) == {DOG, COYOTE}
    # With dogs ignored, the coyote is what keeps the clip.
    assert analyse(tmp_path, clip, exclude=["dog"], min_detection_frames=2).new_species == COYOTE


def test_a_poor_stretch_of_the_dog_is_still_the_dog(tmp_path):
    # Too blurred to recognise, but the species model calls it a dog itself.
    know_the_dog(tmp_path)
    result = analyse(tmp_path, [(CAT, 0.8, 340)] * 12 + [None] * 2 + [(DOG, 0.4, 5)] * 6)
    assert (result.new_species, result.tracks_detected) == (DOG, 1)


def test_without_the_dog_a_family_is_joined_as_ever(tmp_path):
    # One coyote, read as a dog for the second half of its visit.
    clip = [(COYOTE, 0.4, 340)] * 12 + [None] * 2 + [(DOG, 0.4, 5)] * 6
    before = analyse(tmp_path, clip)
    know_the_dog(tmp_path)
    after = analyse(tmp_path, clip)
    assert before.tracks_detected == after.tracks_detected == 1 and before.new_species == after.new_species


def test_a_raccoon_on_the_dog_s_heels_is_not_the_dog(tmp_path, monkeypatch):
    # The link makes one track of the two before anybody is recognised.
    know_the_dog(tmp_path)
    clip = [(CAT, 0.8)] * 12 + [(RACCOON, 0.5)] * 7
    result = analyse(tmp_path, clip, exclude=["dog"])
    assert result.tracks_detected == 2 and result.new_species == RACCOON
    # The dog's own blurs are read as what its good pictures are read as too.
    blurred = [(CAT, 0.8)] * 10 + [(RACCOON, 0.8)] + [(RACCOON, 0.5)] * 7
    assert analyse(tmp_path, blurred).new_species == DOG

    # Not told apart (_find_wildlife), the track is left as it was.
    monkeypatch.setattr(ClipPostProcessor, "_find_wildlife", lambda *args: [])
    result = analyse(tmp_path, clip, exclude=["dog"])
    assert result.tracks_detected == 1 and result.new_species == CAT
    (why,) = events(result, "pet_compared")
    assert "With mammalia_carnivora_procyonidae on the same track" in why.reason


def test_a_track_hardly_compared_keeps_its_name(tmp_path):
    know_the_dog(tmp_path)
    assert analyse(tmp_path, [(RACCOON, 0.8 if i in (3, 4, 5) else None) for i in range(12)]).new_species == RACCOON
    assert analyse(tmp_path, [(RACCOON, None if i in (3, 4, 5) else 0.8) for i in range(12)]).new_species == DOG


def test_lone_sightings_alone_count_under_their_new_name(tmp_path):
    # No track at all, so the clip is named from the detections.
    know_the_dog(tmp_path)
    clip = [(SQUIRREL, 0.8, 5)] + [None] * 10 + [(SQUIRREL, 0.8, 5)] + [None] * 10 + [(SQUIRREL, 0.1, 340)]
    result = analyse(tmp_path, clip, exclude=["squirrel"], min_detection_frames=2, spatial_merge_enabled=False,
                     same_species_merge_gap=1, hierarchical_merge_gap=1)

    assert result.new_species == DOG and result.detection_frames == 2


def test_a_moved_vote_takes_every_picture_along():
    def picture(n, confidence):
        return np.full((2, 2, 3), n, np.uint8), confidence, [n, 0, 9, 9]

    processor = object.__new__(ClipPostProcessor)
    per_frame = {
        CAT: SpeciesResult(species=CAT, confidence=0.9, count=3, specificity=5,
                           key_frames=[picture(n, 0.9 - n / 10) for n in range(3)]),
        "bird": SpeciesResult(species="bird", confidence=0.95, count=2, specificity=1,
                              key_frames=[picture(7, 0.95), picture(8, 0.5)]),
    }
    for species, box in [(CAT, 0), (CAT, 1), (CAT, 2), ("bird", 7), ("bird", 8)]:
        processor._move_vote(per_frame, TrackClassification(
            species=species, confidence=0.6, taxonomy=None, bbox=[box, 0, 9, 9], frame_idx=box), DOG)

    assert list(per_frame) == [DOG] and per_frame[DOG].count == 5
    assert [k[2][0] for k in per_frame[DOG].key_frames] == [7, 0, 1, 2, 8]      # the best first, none lost


def test_a_cat_the_species_model_is_sure_of_stays_a_cat(tmp_path):
    # jessDahuaBack, 2026-12-03 00:04: likeness 0.78, read as a cat in all
    # twelve sightings with a median confidence of 0.96.
    know_the_dog(tmp_path)
    result = analyse(tmp_path, [(CAT, 0.78)] * 12, confidence=0.96)
    assert result.new_species == CAT
    (why,) = events(result, "pet_compared")
    assert "sure of mammalia_carnivora_felidae, though it looks like Spotted dog" in why.reason


def test_sure_takes_confidence_agreement_and_enough_sightings(tmp_path):
    know_the_dog(tmp_path)
    assert analyse(tmp_path, [(CAT, 0.78)] * 12, confidence=0.94).new_species == DOG
    assert analyse(tmp_path, [(CAT, 0.78)] * 4, confidence=0.99).new_species == DOG
    once_sure = [(CAT, 0.78, 180, 0.99 if i == 5 else 0.8) for i in range(12)]
    assert analyse(tmp_path, once_sure).new_species == DOG
    wavering = [(CAT if i % 3 else "animal", 0.78) for i in range(12)]
    assert analyse(tmp_path, wavering, confidence=0.99).new_species == DOG
    # Being sure of a canid is no word against the dog.
    assert analyse(tmp_path, [(COYOTE, 0.78)] * 12, confidence=0.99).new_species == DOG


# --- which looks are compared -----------------------------------------------------------

def test_another_camera_s_dog_is_not_looked_for(tmp_path):
    know_the_dog(tmp_path, camera="cam2")
    result = analyse(tmp_path, [(CAT, 0.9)] * 12, camera="cam1")

    assert result.new_species == CAT and not events(result, "pet_compared")


def test_looks_of_another_classifier_mean_nothing(tmp_path, caplog):
    know_the_dog(tmp_path, model="speciesnet-v5")
    result = analyse(tmp_path, [(CAT, 0.9)] * 12)

    assert result.new_species == CAT
    assert "learnt from speciesnet-v5" in caplog.text


def test_a_detector_without_looks_changes_nothing(tmp_path):
    know_the_dog(tmp_path)
    assert analyse(tmp_path, [(CAT, None)] * 12).new_species == CAT


def test_a_file_that_cannot_be_read_costs_no_analysis(tmp_path, caplog):
    path = know_the_dog(tmp_path)
    path.write_bytes(b"not a pet")
    result = analyse(tmp_path, [(CAT, 0.9)] * 12)

    assert result.success and result.new_species == CAT
    assert "Could not read the pet" in caplog.text


def test_a_file_that_could_not_be_read_is_tried_again(tmp_path, monkeypatch):
    know_the_dog(tmp_path)
    load = pets.load_pet

    def stale(_path):
        raise OSError("Stale file handle")
    monkeypatch.setattr(pets, "load_pet", stale)
    assert pets.pets_for(tmp_path, "cam1", MODEL) == []
    monkeypatch.setattr(pets, "load_pet", load)
    assert [p.name for p in pets.pets_for(tmp_path, "cam1", MODEL)] == ["Spotted dog"]
    # Read once, it is not read again.
    monkeypatch.setattr(pets, "load_pet", stale)
    assert [p.name for p in pets.pets_for(tmp_path, "cam1", MODEL)] == ["Spotted dog"]


def test_a_file_with_something_else_in_it_is_no_pet(tmp_path):
    path = know_the_dog(tmp_path)
    np.savez_compressed(path, looks=np.zeros(SIZE), clips=np.array(["1"]), model=np.array(MODEL))
    assert pets.pets_for(tmp_path, "cam1", MODEL) == []


def test_a_write_that_fails_leaves_the_old_pictures(tmp_path, monkeypatch):
    path = know_the_dog(tmp_path)
    before = path.read_bytes()

    def full(out, **_arrays):
        out.write(b"half")
        raise OSError("No space left on device")
    monkeypatch.setattr(pets.np, "savez_compressed", full)
    with pytest.raises(OSError):
        know_the_dog(tmp_path)
    assert path.read_bytes() == before
    assert [p.name for p in pets.pets_for(tmp_path, "cam1", MODEL)] == ["Spotted dog"]


def test_a_pet_learnt_or_forgotten_meanwhile_counts_at_once(tmp_path):
    assert pets.pets_for(tmp_path, "cam1", MODEL) == []
    path = know_the_dog(tmp_path)
    assert [p.name for p in pets.pets_for(tmp_path, "cam1", MODEL)] == ["Spotted dog"]
    pets.save_pet(tmp_path, "cam1", "Spotted dog", [look(0.0, 3)] * 25, ["1"] * 25, MODEL)     # learnt again
    assert len(pets.pets_for(tmp_path, "cam1", MODEL)[0].looks) == 25
    path.unlink()
    assert pets.pets_for(tmp_path, "cam1", MODEL) == []


def test_a_renamed_track_keeps_its_best_picture():
    track = TrackInfo(track_id=1)
    for i, (species, confidence) in enumerate([("bird", 0.6), (CAT, 0.9), ("bird", 0.7)]):
        track.add_classification(species, confidence, species, [i, 0, 9, 9], i, np.full((4, 4, 3), i, np.uint8))
    track.rename(DOG)

    assert {c.species for c in track.classifications} == {DOG} and track.get_best_species()[0] == DOG
    ((frame, confidence, bbox, _picture),) = track.species_best_frames.values()
    assert list(track.species_best_frames) == [DOG]
    assert (int(frame[0, 0, 0]), confidence, bbox) == (1, 0.9, [1, 0, 9, 9])


def test_the_closest_of_two_dogs(tmp_path):
    know_the_dog(tmp_path, name="Spotted dog")
    pets.save_pet(tmp_path, "cam1", "Old dog", [look(0.0, 3)] * 20, ["1"] * 20, MODEL)
    known = pets.pets_for(tmp_path, "cam1", MODEL)

    assert pets.closest(known, look(0.9, 8))[0] == "Spotted dog"
    assert pets.closest(known, look(0.1, 3))[0] == "Old dog"


def test_likeness_takes_more_than_one_picture():
    one_like_it = pets.Pet("x", np.stack([look(1.0) / 7] + [look(0.0, i) / 7 for i in range(20)]), MODEL, ())
    assert one_like_it.likeness(look(1.0)) == pytest.approx(1 / pets.NEAREST)
    assert one_like_it.likeness(np.zeros(SIZE)) == 0.0
    assert one_like_it.likeness(np.ones(SIZE + 1)) == 0.0


# --- learning ---------------------------------------------------------------------------

class _Looker(_Scripted):
    """Sees the dog in every box, but for a stray in the last frame of a clip."""

    def __init__(self) -> None:
        super().__init__([])
        self.seen = []

    def looks_of(self, frame, boxes):
        self.seen.append(round(float(frame.mean())))
        return [look(0.0 if frame.mean() > 100 else 0.95, len(self.seen)) for _ in boxes]


def _checked(root: Path, epoch: int, accepted: int = 10) -> None:
    clip = _clip(root, epoch=epoch, frames=10)
    clip.with_suffix(".log.json").write_text(json.dumps({"log_entries": [
        {"frame_idx": i, "event": "accepted", "species": CAT, "confidence": 0.9, "bbox": [10, 10, 60, 60]}
        for i in range(accepted)
    ] + [{"frame_idx": 3, "event": "detector_filtered", "species": "person", "bbox": [0, 0, 9, 9]}]}))


def test_learning_from_checked_clips(tmp_path):
    for epoch in (1797000001, 1797000002, 1797000003, 1797000004):
        _checked(tmp_path, epoch)
    looker = _Looker()
    before = sorted(p.name for p in (tmp_path / "clips").rglob("*"))
    pet, strays = pets.learn(
        tmp_path, "cam1", "Spotted dog", ["1797000001", "1797000002", "1797000003", "1797000004", "1797000001"],
        lambda: looker)

    assert len(looker.seen) == 4 * pets.LOOKS_PER_CLIP      # spread over the clip, and no clip twice
    assert strays == sum(brightness > 100 for brightness in looker.seen) > 0
    assert len(pet.looks) == len(looker.seen) - strays
    assert pet.model == MODEL and len(set(pet.clips)) == 4
    assert pets.pets_for(tmp_path, "cam1", MODEL)[0].clips == pet.clips
    assert sorted(p.name for p in (tmp_path / "clips").rglob("*")) == before


def test_whoever_walks_the_dog_is_no_picture_of_it(tmp_path):
    _checked(tmp_path, 1797000001)
    log = tmp_path / "clips/cam1/2026/12/19/1797000001_animal.log.json"
    entries = json.loads(log.read_text())["log_entries"]
    people = [{**e, "event": "person_recognized"} for e in entries[:7]]
    log.write_text(json.dumps({"log_entries": entries + people}))
    looker = _Looker()

    assert len(pets.looks_in(log.with_name("1797000001_animal.mp4"), looker)) == 3 == len(looker.seen)


def test_a_whole_clip_of_something_else_is_left_out(tmp_path):
    # Its pictures are alike, but only each other: one clip cannot vouch for itself.
    for epoch in (1797000001, 1797000002, 1797000003, 1797000004, 1797000005):
        _checked(tmp_path, epoch)

    class WrongClipLast(_Looker):
        def looks_of(self, frame, boxes):
            self.seen.append(0)
            return [look(0.95 if len(self.seen) <= 4 * pets.LOOKS_PER_CLIP else 0.1, 3) for _ in boxes]

    epochs = [str(1797000001 + i) for i in range(5)]
    pet, strays = pets.learn(tmp_path, "cam1", "Spotted dog", epochs, WrongClipLast)

    assert strays == pets.LOOKS_PER_CLIP and set(pet.clips) == set(epochs[:4])


def test_what_cannot_be_learnt_says_so(tmp_path):
    _checked(tmp_path, 1797000001)
    with pytest.raises(ValueError, match="too few"):
        pets.learn(tmp_path, "cam1", "Spotted dog", ["1797000001"], _Looker)
    with pytest.raises(ValueError, match="cam1 has no clips for 1797000009"):
        pets.learn(tmp_path, "cam1", "Spotted dog", ["1797000009"], _Looker)
    with pytest.raises(ValueError, match="epoch"):
        pets.learn(tmp_path, "cam1", "Spotted dog", ["../x"], _Looker)
    with pytest.raises(ValueError, match="name"):
        pets.learn(tmp_path, "cam1", "../../etc", ["1797000001"], _Looker)
    assert not (tmp_path / "pets").exists()


def test_a_mistake_costs_no_model(tmp_path):
    # On the server it takes graphics memory from the running service.
    _checked(tmp_path, 1797000001)

    def make_detector():
        raise AssertionError("the model was loaded")
    for name, epochs in (("../etc", ["1797000001"]), ("Spotted dog", []),
                         ("Spotted dog", ["1797000001", "1797000009"])):
        with pytest.raises(ValueError):
            pets.learn(tmp_path, "cam1", name, epochs, make_detector)


def test_the_command(tmp_path, monkeypatch, capsys):
    root = tmp_path / "storage"
    for epoch in (1797000001, 1797000002, 1797000003, 1797000004):
        _checked(root, epoch)
    cfg = tmp_path / "cameras.yml"
    cfg.write_text(f"""general:
  storage_root: {root}
  logs_root: {tmp_path / 'logs'}
  notification: {{pushover_app_token_env: A, pushover_user_key_env: B}}
cameras:
  - {{id: cam1, name: Yard, rtsp: {{uri: 'rtsp://camera/1'}}}}
""")
    monkeypatch.setattr(detector_module, "create_postprocess_detector", lambda _cfg: _Looker())
    monkeypatch.setattr(cli, "_load_secrets", lambda _config: None)

    def run(*words):
        args = cli.build_parser().parse_args(["--config", str(cfg), "pets", *words])
        assert isinstance(args, argparse.Namespace)
        return args.func(args), capsys.readouterr().out

    assert run("list") == (0, "")
    status, said = run("learn", "--camera", "cam1", "--name", "Spotted dog", "1797000001", "1797000002", "1797000003",
                       "1797000004")
    assert status == 0 and "cam1: Spotted dog" in said and "left out" in said
    assert "Spotted dog" in run("list")[1] and "4 clips" in run("list")[1] and "Replaced" not in said
    said = run("learn", "--camera", "cam1", "--name", "Spotted dog", "1797000001", "1797000002", "1797000003",
               "1797000004")[1]
    assert "Replaced cam1: Spotted dog" in said
    # The clips may come first, too; either way there must be some.
    args = cli.build_parser().parse_args(["pets", "learn", "1", "2", "--camera", "cam1", "--name", "x"])
    assert (args.clips, args.camera, args.name) == (["1", "2"], "cam1", "x")
    with pytest.raises(SystemExit):
        run("learn", "--camera", "cam1", "--name", "x")
    capsys.readouterr()
    assert run("learn", "--camera", "cam9", "--name", "x", "1797000001")[0] == 1
    assert run("learn", "--name", "x", "1797000001")[0] == 1
    assert run("forget", "--camera", "cam1", "--name", "Spotted dog")[0] == 0
    assert run("forget", "--camera", "cam1", "--name", "Spotted dog")[0] == 1
    assert run("list") == (0, "")


# --- the detector ------------------------------------------------------------------------

class _Layer:
    def __init__(self):
        self.hook = None

    def register_forward_pre_hook(self, hook):
        self.hook = hook


def _watched(layers, kind="always_crop"):
    det = object.__new__(SpeciesNetDetector)
    model = argparse.Namespace(named_modules=lambda: layers.items())
    det._sn_classifier = argparse.Namespace(model=model, model_info=argparse.Namespace(type_=kind))
    det._watch_looks("v9")
    return det


def test_the_looks_of_a_pass_are_taken_once():
    torch = pytest.importorskip("torch")
    layer = _Layer()
    det = _watched({SpeciesNetDetector.LOOK_LAYER: layer})
    assert det.look_model == "speciesnet-v9"

    layer.hook(None, (torch.arange(6.0).reshape(2, 3),))
    assert [list(x) for x in det._take_looks(2)] == [[0, 1, 2], [3, 4, 5]]
    assert det._take_looks(2) == [None, None]
    layer.hook(None, (torch.zeros(2, 3),))
    assert det._take_looks(3) == [None] * 3         # not this pass's


def test_a_classifier_without_the_layer_recognises_nobody(caplog):
    det = _watched({"something else": _Layer()})
    assert det.look_model is None and det._take_looks(1) == [None]
    assert "cannot be recognised" in caplog.text


def test_nor_does_one_that_looks_at_the_whole_picture():
    # Every box of a frame would have the look of the frame.
    layer = _Layer()
    det = _watched({SpeciesNetDetector.LOOK_LAYER: layer}, kind="full_image")
    assert det.look_model is None and layer.hook is None and det._take_looks(1) == [None]


class _SeeingClassifier(FakeClassifier):
    """Leaves a look behind for each crop it is shown, as the hook would."""

    def batch_predict(self, keys, imgs):
        self.owner._looks = self.torch.tensor([[float(x), float(y)] for _, (x, y) in imgs])
        return super().batch_predict(keys, imgs)


def _seeing(boxes):
    det = _detector(boxes)
    det._sn_classifier = _SeeingClassifier({
        _key(DOG_BOX["bbox"]): (DOG_ANSWER, 0.8), _key(DEER_BOX["bbox"]): (DEER, 0.85),
        _key(FAINT_BOX["bbox"]): (DEER, 0.95)})
    det._sn_classifier.owner, det._sn_classifier.torch = det, pytest.importorskip("torch")
    return det


def test_each_detection_carries_the_look_of_its_own_box():
    frame = np.zeros((1200, 1600, 3), np.uint8)
    found = _seeing([DOG_BOX, DEER_BOX]).infer(frame, conf_threshold=0.3)

    assert len(found) == 2
    for detection, box in zip(found, (DOG_BOX, DEER_BOX)):
        assert detection.look == pytest.approx(_key(box["bbox"]))
    # ...and learning from a known box gives the same one.
    learnt = _seeing([]).looks_of(frame, [_pixels(DOG_BOX), _pixels(DEER_BOX)])
    assert np.allclose(learnt, [d.look for d in found])
    # With what the classifier itself called it, for people.py.
    both = _seeing([]).looks_and_classes_of(frame, [_pixels(DOG_BOX), _pixels(DEER_BOX)])
    assert [read_as for _, read_as in both] == [DOG_ANSWER, DEER]
    assert np.allclose([look for look, _ in both], learnt)


def test_a_box_the_classifier_could_not_read_has_no_class():
    det = _seeing([])
    det._sn_classifier.batch_predict = lambda keys, crops: [{"filepath": key, "failures": ["CLASSIFIER"]} for key in keys]
    assert det.looks_and_classes_of(np.zeros((1200, 1600, 3), np.uint8), [_pixels(DOG_BOX)]) == [(None, "")]


def test_a_verdict_on_several_faint_boxes_is_the_first_one_s_look():
    # It is all the classifier was shown. A night rabbit is often a faint box
    # among others, and one seen ten times had only three looks to compare.
    frame = np.zeros((1200, 1600, 3), np.uint8)
    other = {**FAINT_BOX, "conf": 0.05, "bbox": [0.10, 0.10, 0.05, 0.05]}

    (one,) = _seeing([FAINT_BOX]).infer(frame, conf_threshold=0.3)
    (several,) = _seeing([FAINT_BOX, other]).infer(frame, conf_threshold=0.3)
    assert several.bbox == one.bbox == pytest.approx(_pixels(FAINT_BOX))
    for found in (one, several):
        assert found.look == pytest.approx(_key(FAINT_BOX["bbox"]))


def test_an_animal_placed_in_another_box_than_the_one_looked_at_has_no_look():
    # The crop was of what the detector took for a person; the animal's name
    # goes with the animal's box, which nobody has looked at.
    frame = np.zeros((1200, 1600, 3), np.uint8)
    person = {**FAINT_BOX, "category": "2", "label": "human"}
    animal = {**FAINT_BOX, "conf": 0.05, "bbox": [0.10, 0.10, 0.05, 0.05]}

    (found,) = _seeing([person, animal]).infer(frame, conf_threshold=0.3)
    assert "cervidae" in found.species and found.bbox == pytest.approx(_pixels(animal))
    assert found.look is None


def test_looks_are_taken_before_the_model_is_let_go(monkeypatch):
    # Two analyses share the detector; between them lies only its lock.
    frame = np.zeros((1200, 1600, 3), np.uint8)
    det = _seeing([DOG_BOX])
    held = []

    class Lock:
        def __enter__(self):
            held.append("taken")

        def __exit__(self, *_exc):
            held.append("let go")
    monkeypatch.setattr(type(det), "model_lock", property(lambda _self: Lock()))
    take = det._take_looks
    monkeypatch.setattr(det, "_take_looks", lambda count: (held.append("looks"), take(count))[1], raising=False)

    det.infer(frame, conf_threshold=0.3)
    det.looks_of(frame, [_pixels(DOG_BOX)])
    assert held.count("looks") == 2
    assert all(held[i - 1] == "taken" for i, what in enumerate(held) if what == "looks")
