"""A night rabbit the species model calls a deer is named a rabbit.

Background (2026-12-23): of 45 clips of rabbits jessDahuaBack had filed as deer
in three months, 36 still came out as deer. The votes are the mistake, so the
rule goes by the looks: a "deer" nearer to this camera's own rabbits than to its
own deer is a rabbit (``rabbits.py``). What it must never do is take the name
from a real deer, question any other animal, or cost a clip.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pytest

from animaltracker import cli, detector as detector_module, pets, rabbits
from animaltracker.detector import BaseDetector, Detection
from animaltracker.postprocess import (
    RABBIT_DEER_MARGIN, RABBIT_LIKENESS, RABBIT_MARGIN, RABBIT_MARGIN_ALONE, ClipPostProcessor,
    build_processing_settings, no_animal_in,
)
from animaltracker.postprocess import normalize_species_label, species_matches_exclude

DOG, DEER, RABBIT = pets.PET_SPECIES, rabbits.DEER, rabbits.RABBIT
WHITETAIL = DEER + "_odocoileus_virginianus"
COTTONTAIL = RABBIT + "_sylvilagus_floridanus"
RACCOON = "mammalia_carnivora_procyonidae_procyon_lotor"
SQUIRREL = "mammalia_rodentia_sciuridae_sciurus_carolinensis"
MODEL = "speciesnet-test"
SIZE = 32
EPOCH = 1797000000
CLEAR = RABBIT_MARGIN + 0.1         # well on the rabbits' side
A_DEER = -0.2


def look(margin: float, rabbit: float = 0.7, dog: float = 0.0) -> np.ndarray:
    """A look this much more like the rabbits than like the deer."""
    row = np.zeros(SIZE, np.float32)
    row[0], row[1], row[2] = dog, rabbit - margin, rabbit
    row[3] = np.sqrt(max(0.0, 1 - float((row ** 2).sum())))
    return row * 5.0


def teach(root: Path, camera: str = "cam1", names=("Deer", "Rabbit"), model: str = MODEL) -> None:
    for name in names:
        own = np.eye(SIZE, dtype=np.float32)[{"Deer": 1, "Rabbit": 2}[name]]
        pets.save_pet(root, camera, name, [own] * pets.MIN_LOOKS, ["1"] * pets.MIN_LOOKS, model, rabbits.KEPT)


def know_the_dog(root: Path) -> None:
    pets.save_pet(root, "cam1", "Rex", [np.eye(SIZE, dtype=np.float32)[0]] * pets.MIN_LOOKS,
                  ["1"] * pets.MIN_LOOKS, MODEL)


class Scripted(BaseDetector):
    """What each sampled frame shows: a list of ``(species, look, box, confidence)``."""

    look_model = MODEL
    backend_name = "scripted"

    def __init__(self, frames) -> None:
        self.frames, self.calls = frames, 0

    def infer(self, frame, conf_threshold=0.5, generic_confidence=None, return_filtered=False):
        n, self.calls = self.calls, self.calls + 1
        found = [Detection(species=species, confidence=confidence, bbox=list(box), taxonomy=species, look=how)
                 for species, how, box, confidence in (self.frames[n] if n < len(self.frames) else [])]
        return (found, []) if return_filtered else found


def at(n: int, species: str, how, y: int = 200, x: int = 60, confidence: float = 0.9):
    """An animal strolling along, on frame ``n``."""
    return species, how, (x + 8 * n, y, x + 80 + 8 * n, y + 60), confidence


def strolling(species, how, frames: int = 12, **where):
    """One animal on every frame; ``species`` and ``how`` may change with it."""
    return [[at(n, species(n) if callable(species) else species, how(n) if callable(how) else how, **where)]
            for n in range(frames)]


def analyse(root: Path, frames, camera: str = "cam1", exclude=(), **settings):
    clip = root / "clips" / camera / "2026" / "12" / "19" / f"{EPOCH}_animal.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 400))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write mp4v test clips")
    for i in range(max(2, len(frames))):
        writer.write(np.full((400, 640, 3), (7 * i) % 250, np.uint8))
    writer.release()
    return ClipPostProcessor(
        detector=Scripted(frames), storage_root=root,
        settings=build_processing_settings(None, {"sample_rate": 1, **settings}, exclude_species=list(exclude)),
    ).process_clip(clip, update_filename=True, regenerate_thumbnails=True)


def events(result, event: str) -> list:
    return [e for e in result.processing_log if e.event == event]


# --- naming ---------------------------------------------------------------------------

def test_a_rabbit_read_as_a_deer_is_a_rabbit(tmp_path):
    teach(tmp_path)
    result = analyse(tmp_path, strolling(DEER, look(CLEAR)))

    assert result.success and result.new_species == RABBIT
    assert result.new_path.name == f"{EPOCH}_{RABBIT}.mp4"
    assert list(result.species_results) == [RABBIT] and result.tracks_detected == 1
    assert result.detection_frames == 12
    assert len(result.thumbnails_saved) == 1 and RABBIT in result.thumbnails_saved[0].name
    # The record keeps what the species model said, and why the name differs.
    assert {e.species for e in events(result, "accepted")} == {DEER}
    (why,) = events(result, "rabbit_recognized")
    assert why.species == RABBIT and why.confidence == 0.7
    assert "Looks like this camera's rabbits: +0.13" in why.reason and f"{DEER} x12" in why.reason


@pytest.mark.parametrize("margin, rabbit, said", [
    (A_DEER, 0.6, "Not closer to"),
    (RABBIT_MARGIN - 0.02, 0.7, "Not closer to"),
    (CLEAR, RABBIT_LIKENESS - 0.05, "Too little like"),     # like neither
])
def test_a_deer_stays_a_deer(tmp_path, margin, rabbit, said):
    teach(tmp_path)
    result = analyse(tmp_path, strolling(DEER, look(margin, rabbit)))

    assert result.new_species == DEER and not events(result, "rabbit_recognized")
    (why,) = events(result, "rabbit_compared")
    assert why.reason.startswith(said)


def test_a_few_odd_pictures_of_a_deer_make_no_rabbit(tmp_path):
    teach(tmp_path)
    result = analyse(tmp_path, strolling(DEER, lambda n: look(CLEAR if n % 3 == 0 else -0.05)))
    assert result.new_species == DEER


def test_a_deer_that_took_over_the_rabbits_track_keeps_the_name(tmp_path):
    teach(tmp_path)
    result = analyse(tmp_path, strolling(DEER, lambda n: look(CLEAR if n < 9 else RABBIT_DEER_MARGIN - 0.05)))
    assert result.new_species == DEER
    assert events(result, "rabbit_compared")[0].reason.startswith("With a deer on the same track")


def test_what_the_species_model_did_read_as_a_rabbit_gives_the_name(tmp_path):
    teach(tmp_path)
    result = analyse(tmp_path, strolling(lambda n: COTTONTAIL if n % 3 == 0 else WHITETAIL, look(CLEAR)))
    assert result.new_species == COTTONTAIL


@pytest.mark.parametrize("species", [RACCOON, SQUIRREL, "mammalia_carnivora_felidae_felis_catus", "bird", "animal"])
def test_no_other_animal_is_questioned(tmp_path, species):
    teach(tmp_path)
    result = analyse(tmp_path, strolling(species, look(CLEAR)))
    assert result.new_species == species
    assert not events(result, "rabbit_recognized") and not events(result, "rabbit_compared")


def test_nor_is_one_beside_the_rabbit(tmp_path):
    teach(tmp_path)
    frames = [[at(n, DEER, look(CLEAR), y=320), at(n, DEER, look(A_DEER), y=20)] for n in range(12)]
    result = analyse(tmp_path, frames)
    assert set(result.species_results) == {DEER, RABBIT} and result.tracks_detected == 2


# --- sightings outside a track --------------------------------------------------------

def apart(margin):
    """Three sightings too far from each other to be one animal's track."""
    frames = [[] for _ in range(60)]
    for n, (x, y) in {2: (20, 20), 30: (500, 320), 57: (20, 320)}.items():
        frames[n] = [(DEER, look(margin), (x, y, x + 40, y + 30), 0.9)]
    return frames


@pytest.mark.parametrize("margin, name", [
    (CLEAR, RABBIT), (RABBIT_MARGIN_ALONE + 0.01, RABBIT), (RABBIT_MARGIN_ALONE - 0.01, DEER), (A_DEER, DEER)])
def test_sightings_without_a_track_are_judged_one_by_one(tmp_path, margin, name):
    teach(tmp_path)
    result = analyse(tmp_path, apart(margin))
    assert result.new_species == name
    assert result.detection_frames == 3


# --- who is asked ---------------------------------------------------------------------

@pytest.mark.parametrize("taught", [
    dict(names=()), dict(names=("Deer",)), dict(names=("Rabbit",)), dict(camera="cam2"), dict(model="another")])
def test_a_camera_that_does_not_know_both_goes_by_the_species_model(tmp_path, taught):
    teach(tmp_path, **taught)
    result = analyse(tmp_path, strolling(DEER, look(CLEAR)))
    assert result.new_species == DEER and not events(result, "rabbit_compared")


def test_without_tracks_nothing_changes(tmp_path):
    teach(tmp_path)
    assert analyse(tmp_path, strolling(DEER, look(CLEAR)), tracking_enabled=False).new_species == DEER


def test_a_look_that_could_not_be_made_costs_nothing(tmp_path):
    teach(tmp_path)
    for i, bad in enumerate((None, np.zeros(SIZE, np.float32), np.full(SIZE, np.nan, np.float32),
                             np.ones(SIZE + 1, np.float32))):
        assert analyse(tmp_path / "x" if i else tmp_path, strolling(DEER, bad)).new_species == DEER


# --- beside the household's dog -------------------------------------------------------

def test_the_dog_read_as_a_deer_is_the_dog(tmp_path):
    teach(tmp_path)
    know_the_dog(tmp_path)
    result = analyse(tmp_path, strolling(DEER, look(0.2, rabbit=0.56, dog=0.73)))
    assert result.new_species == DOG and not events(result, "rabbit_recognized")


def test_nor_is_what_may_be_the_dog_a_rabbit(tmp_path):
    # Too little like the dog to be named for it, but more than like a rabbit.
    teach(tmp_path)
    know_the_dog(tmp_path)
    result = analyse(tmp_path, strolling(DEER, look(0.2, rabbit=0.58, dog=0.64)))
    assert result.new_species == DEER
    assert events(result, "rabbit_compared")[0].reason.startswith("More like Rex than")


def test_a_rabbit_read_as_a_deer_names_the_dogs_clip(tmp_path):
    # Wildlife comes before the dog, and under its own name.
    teach(tmp_path)
    know_the_dog(tmp_path)
    frames = [[at(n, "mammalia_carnivora_felidae", look(-0.1, 0.1, dog=0.9), y=20), at(n, DEER, look(CLEAR), y=320)]
              for n in range(12)]
    result = analyse(tmp_path, frames)
    assert result.new_species == RABBIT and set(result.species_results) == {RABBIT, DOG}


# --- nothing is deleted on its word ---------------------------------------------------

def fate(result, exclude, minimum) -> str:
    """What the live path does with a clip (``_finalize_event_body``)."""
    excludes = {normalize_species_label(s) for s in exclude}
    if no_animal_in(result.new_species, result.species_results, result.tracks_detected, result.detection_frames,
                    result.frames_analyzed, minimum, 8):
        return "deleted"
    return "deleted" if excludes and species_matches_exclude(result.new_species, excludes) else "kept"


def test_where_rabbits_are_ignored_its_clip_is_kept_as_a_deer(tmp_path):
    teach(tmp_path)
    result = analyse(tmp_path, strolling(DEER, look(CLEAR)), exclude=["rabbit"])
    assert result.new_species == DEER and fate(result, ["rabbit"], 1) == "kept"


def test_where_deer_are_ignored_a_rabbit_no_longer_goes_with_them(tmp_path):
    teach(tmp_path)
    result = analyse(tmp_path, strolling(DEER, look(CLEAR)), exclude=["deer"])
    assert result.new_species == RABBIT and fate(result, ["deer"], 1) == "kept"
    assert analyse(tmp_path / "b", strolling(DEER, look(A_DEER)), exclude=["deer"]).new_species == DEER


def test_no_clip_is_lost_to_it_whatever_is_in_it(tmp_path):
    labels = ["animal", "bird", "mammalia_mammal", RACCOON, SQUIRREL, DEER, DEER, DEER, WHITETAIL, RABBIT, COTTONTAIL,
              "mammalia_artiodactyla", "mammalia_carnivora_felidae", "reptile"]
    kept = saved = renamed = 0
    for number in range(300):
        dice = random.Random(number)
        frames = [[] for _ in range(24)]
        for _ in range(dice.randint(1, 4)):
            read_as = dice.choices(labels, k=dice.randint(1, 3))
            margin, dog = dice.choice([CLEAR, CLEAR, 0.04, 0.0, A_DEER]), dice.choice([0.0, 0.0, 0.7])
            y, x, start, sure = dice.choice([20, 170, 320]), dice.choice([20, 200, 380]), dice.randint(0, 18), dice.random()
            for n in dice.sample(range(start, 24), dice.randint(1, 24 - start)):
                frames[n].append(at(n, dice.choice(read_as), look(margin, 0.6 if dog else 0.7, dog), y, x, 0.6 + 0.39 * sure))
        exclude = dice.sample(["rabbit", "deer", "squirrel", "animal", "dog", "raccoon"], dice.randint(0, 3))
        minimum = dice.choice([1, 2, 2, 5])
        results = []
        for name in ("without", "with"):
            root = tmp_path / f"{number}{name}"
            if number % 2:
                know_the_dog(root)
            if name == "with":
                teach(root)
            results.append(analyse(root, frames, exclude=exclude, min_detection_frames=minimum))
        before, after = (fate(r, exclude, minimum) for r in results)
        kept += before == "kept"
        saved += (before, after) == ("deleted", "kept")
        renamed += results[0].new_species != results[1].new_species
        assert not (before == "kept" and after == "deleted"), number
    assert kept > 100 and renamed > 20 and saved       # the dice did roll some of each


# --- teaching -------------------------------------------------------------------------

def test_a_clip_taught_as_the_wrong_animal_is_pointed_out():
    def known(name, rows, clips):
        return pets.Pet(name=name, looks=pets._unit(rows), model=MODEL, clips=tuple(clips))
    deer = known("Deer", [look(A_DEER)] * 20 + [look(CLEAR)] * 6, ["1"] * 10 + ["2"] * 10 + ["3"] * 6)
    rabbit = known("Rabbit", [look(CLEAR)] * 20, ["4"] * 10 + ["5"] * 10)
    assert rabbits.DeerAndRabbits(deer, rabbit).doubtful_clips() == [("Deer", "3")]


def test_the_command(tmp_path, monkeypatch, capsys):
    root = tmp_path / "storage"
    cfg = tmp_path / "cameras.yml"
    cfg.write_text(f"""general:
  storage_root: {root}
  logs_root: {tmp_path / 'logs'}
  notification: {{pushover_app_token_env: A, pushover_user_key_env: B}}
cameras:
  - {{id: cam1, name: Yard, rtsp: {{uri: 'rtsp://camera/1'}}}}
""")
    taught = []

    def learn(storage_root, camera, name, clips, make_detector, kept):
        taught.append((name, clips, kept))
        teach(storage_root, camera, [name])
        return pets.load_pet(pets.pets_dir(storage_root, camera, kept) / f"{name}.npz"), 0

    monkeypatch.setattr(pets, "learn", learn)

    def run(*words):
        args = cli.build_parser().parse_args(["--config", str(cfg), "animals", *words])
        return args.func(args), capsys.readouterr().out

    assert run("list") == (0, "")
    assert run("learn", "--camera", "cam1", "--name", "raccoon", "1797000001")[0] == 1 and not taught
    status, said = run("learn", "--camera", "cam1", "--name", "deer", "1797000001", "1797000002")
    assert status == 0 and "until the camera knows both" in said and "few clips" in said
    status, said = run("learn", "--camera", "cam1", "--name", "Rabbit", "1797000003")
    assert status == 0 and "Rabbit, 20 pictures" in said and "until" not in said
    assert taught == [("Deer", ["1797000001", "1797000002"], "animals"), ("Rabbit", ["1797000003"], "animals")]
    assert run("list")[1].count("cam1: ") == 2
    # They are no dogs: not to recognise one by, and not to choose from.
    assert pets.pets_known(root, "cam1") == [] and pets.pets_for(root, "cam1", MODEL) == []
    assert run("forget", "--camera", "cam1", "--name", "rabbit")[0] == 0
    assert rabbits.known_to(root, "cam1", MODEL) is None
