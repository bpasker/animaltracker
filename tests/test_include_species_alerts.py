"""'Detect only these species' chooses the alerts, not what is detected.

The list used to be tested against the live detector's labels, and
MegaDetector has only one, "animal": a camera asked for deer dropped every
box and never recorded again. Now the live path lets "animal" through and
the list is applied to what the analysis finds. A clip of something else is
kept in the archive and sends no alert.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_excluded_species_vote import (  # noqa: F401  (fresh_slots is a fixture)
    BRANCH, CARDINAL, FENCE, FRAMES, LAWN, SQUIRREL, EVENT_TS, ScriptedDetector, animal,
    close_and_wait, closing_worker, fresh_slots, visits, wait_for,
)

from animaltracker.pipeline import StreamWorker
from animaltracker.species_names import species_could_include

# As SpeciesNet's own label file has them (v4.0.2a and v4.0.3a).
DEER = "mammalia_artiodactyla_cervidae"
CANID = "mammalia_carnivora_canidae"


def live_worker(include=(), exclude=()):
    w = object.__new__(StreamWorker)
    w.camera = SimpleNamespace(id="cam1", include_species=list(include), exclude_species=list(exclude))
    w.runtime = SimpleNamespace(general=SimpleNamespace(exclusion_list=[]))
    return w


def passes(worker, *species):
    return [d.species for d in worker._filter_detections([animal(s, 0.9, LAWN) for s in species])]


def test_asking_for_one_animal_does_not_switch_detection_off():
    assert passes(live_worker(include=["Deer"]), "animal") == ["animal"]


def test_excluding_animal_does_not_switch_detection_off():
    assert passes(live_worker(exclude=["Animal"]), "animal") == ["animal"]


def test_a_live_detector_that_names_animals_is_still_filtered():
    worker = live_worker(include=["Deer"])
    assert passes(worker, DEER, "mammalia", SQUIRREL, "bird") == [DEER, "mammalia"]
    assert passes(live_worker(exclude=["squirrel"]), DEER, SQUIRREL) == [DEER]


@pytest.mark.parametrize("label, name, could", [
    ("animal", "deer", True), ("mammalia_mammal", "deer", True),
    ("mammalia_artiodactyla", "deer", True), ("mammalia", DEER.replace("_", " "), True),
    ("bird", "deer", False), ("bird", DEER.replace("_", " "), False), ("mammalia_carnivora", "deer", False),
    (SQUIRREL, "deer", False), ("bird", "Cardinal", True),
    # A label stops at the family: this is all a coyote or a moose ever is.
    (CANID, "coyote", True), (CANID, "red fox", True), (DEER, "moose", True), (SQUIRREL, "fox", False),
    ("bird_galliformes_phasianidae", "wild turkey", True), ("mammalia", "turkey", False),
    # A name nothing knows: anything short of a family might be it.
    ("mammalia", "wombat", True), (DEER, "wombat", False),
])
def test_which_labels_could_be_the_animal_asked_for(label, name, could):
    assert species_could_include(label, name) is could


def test_every_animal_the_settings_page_offers_can_alert():
    src = (Path(__file__).parents[1] / "src/animaltracker/static/views/settings.js").read_text()
    catalog = src[src.index("var SPECIES_CATALOG = ["):]
    groups = re.findall(r"\['[^']+', \[([^\]]*)\]\]", catalog[:catalog.index("\n];")])
    names = [n for g in groups for n in re.findall(r"'([^']+)'", g)]
    assert len(names) > 50
    families = ["mammalia_artiodactyla_x", "mammalia_carnivora_x", "mammalia_rodentia_x", "mammalia_chiroptera",
                "mammalia", "bird", "reptilia", "amphibia", "fish"]
    for name in names:
        if name == "person":        # never an animal clip's species
            continue
        assert sum(species_could_include(f, name) for f in families) < len(families), f"{name} means nothing"


def test_a_family_that_could_be_the_coyote_alerts(tmp_path):
    sent, _ = closed(tmp_path, visits((CANID, LAWN, range(20))), include=["coyote"])
    assert sent == [CANID]


def closed(tmp_path, script, include=(), exclude=()):
    worker, storage, notifier = closing_worker(tmp_path, ScriptedDetector(script), camera_excludes=exclude)
    worker.camera.include_species = list(include)
    day = storage.build_clip_path("cam1", "animal", EVENT_TS).parent
    registry = StreamWorker.analysis_registry
    asked = []                                   # the sweep's "is a live event busy?"
    begin = registry.live_begin
    registry.live_begin = lambda: (asked.append(1), begin())
    try:
        close_and_wait(worker, lambda: bool(asked) and not registry.live_busy())
    finally:
        registry.live_begin = begin
    return [a.species for a in notifier.sent], sorted(p.name for p in day.glob("*.mp4"))


def test_the_animal_asked_for_alerts(tmp_path):
    sent, clips = closed(tmp_path, visits((DEER, LAWN, range(20))), include=["Deer"])
    assert sent == [DEER] and clips == [f"{EVENT_TS}_{DEER}.mp4"]


def test_another_animal_is_kept_and_sends_no_alert(tmp_path):
    sent, clips = closed(tmp_path, visits((CARDINAL, BRANCH, range(20))), include=["Deer"])
    assert sent == [] and clips == [f"{EVENT_TS}_{CARDINAL}.mp4"]


def test_the_animal_asked_for_alerts_from_a_clip_named_for_another(tmp_path):
    sent, _ = closed(tmp_path, visits((CARDINAL, BRANCH, range(30)), (DEER, LAWN, range(8))), include=["Deer"])
    assert sent == [CARDINAL]


def test_a_clip_nobody_could_name_still_alerts(tmp_path):
    sent, _ = closed(tmp_path, visits(("animal", FENCE, range(20))), include=["Deer"])
    assert sent == ["animal"]


def test_excluding_animal_deletes_only_what_the_analysis_could_not_name(tmp_path):
    assert closed(tmp_path / "deer", visits((DEER, LAWN, range(20))), exclude=["Animal"])[0] == [DEER]
    assert closed(tmp_path / "unnamed", visits(("animal", FENCE, range(20))), exclude=["Animal"]) == ([], [])


def test_a_failed_analysis_is_not_a_clip_nobody_could_name(tmp_path):
    def broken(call):
        raise RuntimeError("CUDA out of memory")

    sent, clips = closed(tmp_path, broken, exclude=["Animal"])
    assert sent == ["animal"] and clips == [f"{EVENT_TS}_animal.mp4"]
