"""A clip is named for its species, not only its family.

Until 2026-12-11 the detector cut SpeciesNet's answer off at the family: a
coyote, a red fox and the neighbour's dog were all "Dog/Canid", an ignore list
that named "coyote" did nothing, and an alert asked for coyotes fired for
every dog. The label now keeps genus and species. What must not change with
that is which tracks are one animal (decided at the family, where SpeciesNet
wavers least), and what an ignore list may delete.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from test_excluded_species_vote import (  # noqa: F401  (fresh_slots is a fixture)
    BRANCH, EVENT_TS, FEEDER, FENCE, LAWN, NO_SQUIRRELS, ScriptedDetector, analyse, close_and_wait,
    closing_worker, fresh_slots, visits, wait_for,
)

from animaltracker.detector import SpeciesNetDetector
from animaltracker.notification import AlertTimes, cooldown_for, same_animal
from animaltracker.pipeline import StreamWorker
from animaltracker.postprocess import normalize_species_label, species_matches_exclude
from animaltracker.species_names import (
    _FAMILY_NAMES, COMMON_NAMES_FILE, family_label, get_common_name, labels_under, pick_species_by_lineage,
    species_could_include, species_label, species_lineage, species_matches, species_rank, taxon_display_name,
)
from animaltracker.tracker import ObjectTracker, TrackInfo

STATIC = Path(__file__).parents[1] / "src/animaltracker/static"

CANID = "mammalia_carnivora_canidae"
CANIS = CANID + "_canis"
DOG = CANIS + "_familiaris"
COYOTE = CANIS + "_latrans"
WOLF = CANIS + "_lupus"
RED_FOX = CANID + "_vulpes_vulpes"
BOBCAT = "mammalia_carnivora_felidae_lynx_rufus"
LYNX = "mammalia_carnivora_felidae_lynx_canadensis"
CHIPMUNK = "mammalia_rodentia_sciuridae_tamias_striatus"
FOX_SQUIRREL = "mammalia_rodentia_sciuridae_sciurus_niger"
WHITETAIL = "mammalia_artiodactyla_cervidae_odocoileus_virginianus"
DEER = "mammalia_artiodactyla_cervidae"
TURKEY = "bird_galliformes_phasianidae_meleagris_gallopavo"


def simplified(label: str) -> str:
    return object.__new__(SpeciesNetDetector)._simplify_species_name(label)


def votes(**counts):
    return {globals()[name]: (count, 0.9) for name, count in counts.items()}


# --- the label --------------------------------------------------------------------------

@pytest.mark.parametrize("raw, label, name", [
    ("mammalia;carnivora;canidae;canis;latrans;coyote", COYOTE, "Coyote"),
    ("mammalia;carnivora;canidae;vulpes;vulpes;red fox", RED_FOX, "Red Fox"),          # one name twice
    ("mammalia;carnivora;canidae;canis;;canis species", CANIS, "Dog/Canid"),
    ("mammalia;carnivora;canidae;;;canidae family", CANID, "Dog/Canid"),
    ("mammalia;artiodactyla;cervidae;odocoileus;virginianus;white-tailed deer", WHITETAIL, "White-tailed Deer"),
    ("aves;galliformes;phasianidae;meleagris;gallopavo;wild turkey", TURKEY, "Wild Turkey"),
    ("mammalia;artiodactyla;suidae;sus;scrofa scrofa;domestic pig",
     "mammalia_artiodactyla_suidae_sus_scrofa_scrofa", "Domestic Pig"),
    ("reptilia;squamata;colubridae;pituophis;catenifer catenifer;pacific gophersnake",
     "reptile_squamata_colubridae_pituophis_catenifer_catenifer", "Pacific Gophersnake"),
    ("mammalia;rodentia;;;;rodent", "mammalia_rodentia_rodent", "Rodent"),
    ("mammalia;;;;;mammal", "mammalia_mammal", "Mammal"),
    ("aves;;;;;bird", "bird", "Bird"),
    (";;;;;animal", "animal", "Animal"),
    ("mammalia;primates;hominidae;homo;sapiens;human", "person", "Person"),
])
def test_the_label_keeps_every_level_speciesnet_named(raw, label, name):
    assert simplified("990ae9dd-7a59-4344-afcb-1b7b21368000;" + raw) == label
    assert get_common_name(label) == name


def test_every_species_the_model_can_name_survives_the_round_trip():
    """Its label ranks below its family, shortens to it, and shows a name of its own."""
    lines = COMMON_NAMES_FILE.read_text(encoding="utf-8").splitlines()
    assert len(lines) > 2000
    for line in lines:
        label, name = line.split("\t")
        if "_iguania_" in label:       # one Australian lizard, filed under a suborder
            continue
        assert species_rank(label) >= 5, label
        assert species_rank(family_label(label)) == 3, label
        assert label == normalize_species_label(label)
        assert re.fullmatch(r"\w+", label), label        # it becomes part of a file name
        assert get_common_name(label) and name


def test_a_missing_name_table_costs_only_the_closer_names(monkeypatch, tmp_path, caplog):
    from animaltracker import species_names
    monkeypatch.setattr(species_names, "COMMON_NAMES_FILE", tmp_path / "gone.tsv")
    species_names._common_names.cache_clear()
    try:
        assert get_common_name("mammalia_artiodactyla_cervidae_alces_alces") == "Deer"
        assert get_common_name(COYOTE) == "Coyote"
        assert "No species names" in caplog.text
    finally:
        monkeypatch.undo()
        species_names._common_names.cache_clear()


# --- the vote --------------------------------------------------------------------------

@pytest.mark.parametrize("ballot, winner", [
    (dict(DOG=19, CANID=3), DOG),             # the frames left open do not contradict it
    (dict(DOG=4, CANID=20), DOG),             # close to the camera in four of them
    (dict(COYOTE=2), COYOTE),
    (dict(COYOTE=1), CANID),                  # one frame is no species
    (dict(COYOTE=1, CANID=12), CANID),
    (dict(COYOTE=2, CANID=30), CANID),        # nor are two among so many unsure ones
    (dict(DOG=5, COYOTE=4), CANIS),           # nobody voted for the genus they share
    (dict(DOG=5, RED_FOX=4), CANID),
    (dict(DOG=6, COYOTE=3), DOG),             # two in three
    (dict(WOLF=1, DOG=30), DOG),
    (dict(DOG=3, TURKEY=2), DOG),             # above the family, as before
])
def test_a_species_needs_a_clear_majority_of_its_family(ballot, winner):
    assert pick_species_by_lineage(votes(**ballot)) == winner


def test_a_track_reports_the_family_with_the_best_of_its_species_frames():
    info = TrackInfo(track_id=1, first_seen_frame=0, last_seen_frame=8)
    for i, (species, conf) in enumerate([(DOG, 0.7)] * 5 + [(RED_FOX, 0.95)] * 4):
        info.add_classification(species, conf, frame_idx=i, bbox=[0, 0, 10, 10], taxonomy=species,
                                frame=np.full((4, 4, 3), i, dtype=np.uint8))
    assert info.get_best_species() == (CANID, 0.95, None)
    assert info.get_best_frame_for_species(CANID)[1] == 0.95
    assert info.get_best_frame_for_species(DOG)[1] == 0.7


def test_labels_under_finds_who_voted_for_it():
    assert labels_under(CANID, [DOG, WHITETAIL, CANID, RED_FOX]) == [DOG, CANID, RED_FOX]
    assert labels_under("animal", [DOG, "animal"]) == ["animal"]


# --- tracks: one animal is decided at the family ---------------------------------------

def track(tracker, track_id, species, frames, box=(100, 100, 200, 200)):
    info = TrackInfo(track_id=track_id, first_seen_frame=frames[0], last_seen_frame=frames[-1])
    for f in frames:
        info.add_classification(species, 0.9, frame_idx=f, bbox=list(box), taxonomy=species, frame=None)
    tracker.tracks[track_id] = info


def test_a_dog_called_a_coyote_for_a_moment_is_one_animal():
    tracker = ObjectTracker()
    track(tracker, 1, DOG, range(0, 40))
    track(tracker, 2, COYOTE, range(44, 50))
    assert tracker.merge_similar_tracks() == 1
    (info,) = tracker.tracks.values()
    assert info.get_best_species()[0] == DOG          # 40 of 46


def test_a_species_is_no_better_reason_to_absorb_a_fragment_than_its_family():
    tracker = ObjectTracker()
    assert tracker._get_species_hierarchy(COYOTE) == tracker._get_species_hierarchy(CANID)


# --- clip analysis ---------------------------------------------------------------------

def test_the_clip_is_named_for_the_species(tmp_path):
    result = analyse(tmp_path, visits((COYOTE, LAWN, range(20))), exclude=[], rename=True)
    assert result.new_path.name == f"{EVENT_TS}_{COYOTE}.mp4"
    log = json.loads(result.new_path.with_suffix(".log.json").read_text())
    assert log["tracking_summary"]["tracks"][0]["best_species"] == COYOTE
    assert result.thumbnails_saved


@pytest.mark.parametrize("tracking", [True, False])
def test_a_clip_the_frames_disagree_on_is_named_for_the_family(tmp_path, tracking):
    script = visits((DOG, LAWN, range(0, 20, 2)), (RED_FOX, LAWN, range(1, 20, 2)))
    result = analyse(tmp_path, script, exclude=[], rename=True, tracking_enabled=tracking)
    assert result.new_species == CANID and result.confidence == pytest.approx(0.85)
    assert result.new_path.name == f"{EVENT_TS}_{CANID}.mp4"
    assert result.thumbnails_saved


# --- ignore lists: they delete the clip -------------------------------------------------

@pytest.mark.parametrize("label, name, matches", [
    (COYOTE, "coyote", True), (DOG, "coyote", False), (CANID, "coyote", False), (CANIS, "coyote", False),
    (RED_FOX, "fox", True), (CANID, "fox", False), (FOX_SQUIRREL, "fox", False),
    (DOG, "dog", True), (CANID, "dog", True), (COYOTE, "dog", False), (RED_FOX, "dog", False),
    ("mammalia_rodentia_sciuridae_cynomys_ludovicianus", "dog", False),
    (BOBCAT, "bobcat", True), (BOBCAT, "cat", False), (BOBCAT, "lynx", False), (LYNX, "lynx", True),
    (CHIPMUNK, "squirrel", False), (CHIPMUNK, "chipmunk", True), (FOX_SQUIRREL, "squirrel", True),
    (CHIPMUNK, "mammalia rodentia sciuridae", True),       # prod's cam1 entry keeps its meaning
    ("mammalia_rodentia_sciuridae_marmota_monax", "mammalia rodentia sciuridae", True),
    ("mammalia_rodentia_sciuridae_marmota_monax", "groundhog", True),
    ("mammalia_lagomorpha_leporidae_sylvilagus_floridanus", "rabbit", True),
    ("bird_anseriformes_anatidae_anas_platyrhynchos", "duck", True),
    ("bird_anseriformes_anatidae_branta_canadensis", "duck", False),
    ("bird_piciformes_picidae_colaptes_auratus", "woodpecker", True),
    ("bird_falconiformes_falconidae_falco_sparverius", "falcon", True),
    (TURKEY, "turkey", True), (TURKEY, "bird", True),
    ("bird_cathartiformes_cathartidae_cathartes_aura", "turkey", False),       # the Turkey Vulture
    (WHITETAIL, "deer", True), (WHITETAIL, "elk", False),
    ("mammalia_rodentia_cricetidae_peromyscus_maniculatus", "deer", False),    # the Deer Mouse
    ("bird_charadriiformes_charadriidae_charadrius_vociferus", "deer", False),  # the Killdeer
])
def test_an_ignored_name_takes_that_animal_and_no_other(label, name, matches):
    assert species_matches_exclude(label, {normalize_species_label(name)}) is matches


@pytest.mark.parametrize("script, kept", [
    # What the vote calls a coyote goes, unsure frames and all.
    (visits((COYOTE, LAWN, range(20)), (CANID, FENCE, range(22, 28))), False),
    # Thirty frames of some canid are not a coyote for two of them.
    (visits((COYOTE, FENCE, range(2)), (CANID, LAWN, range(30))), True),
    # Frames that disagree are a canid, and a dog is a dog.
    (visits((COYOTE, LAWN, range(0, 20, 2)), (DOG, LAWN, range(1, 20, 2))), True),
    (visits((COYOTE, FENCE, range(10)), (DOG, LAWN, range(12, 28))), True),
])
@pytest.mark.parametrize("tracking", [True, False])
def test_ignoring_coyotes_deletes_coyotes_only(tmp_path, script, kept, tracking):
    result = analyse(tmp_path, script, exclude=["coyote"], tracking_enabled=tracking)
    assert species_matches_exclude(result.new_species, {"coyote"}) is (not kept), result.new_species


def test_the_live_path_deletes_the_coyote_and_keeps_the_dog(tmp_path):
    for species, left in ((COYOTE, []), (DOG, [f"{EVENT_TS}_{DOG}.mp4"])):
        detector = ScriptedDetector(visits((species, LAWN, range(20))))
        root = tmp_path / species
        worker, storage, notifier = closing_worker(root, detector, camera_excludes=["coyote"])
        day = storage.build_clip_path("cam1", "animal", EVENT_TS).parent
        close_and_wait(worker, lambda: (
            detector.calls >= 30 and sorted(p.name for p in day.glob("*.mp4")) == left))
        assert wait_for(lambda: not StreamWorker.analysis_registry.live_busy())
        assert [a.species for a in notifier.sent] == ([DOG] if left else [])


def test_a_squirrel_family_entry_still_takes_every_squirrel(tmp_path):
    script = visits((CHIPMUNK, FEEDER, range(30)), (TURKEY, BRANCH, range(10, 16)))
    result = analyse(tmp_path, script, exclude=NO_SQUIRRELS)
    assert result.new_species == TURKEY


# --- include lists ----------------------------------------------------------------------

@pytest.mark.parametrize("label, name, could", [
    (COYOTE, "coyote", True), (DOG, "coyote", False), (RED_FOX, "coyote", False),
    (CANID, "coyote", True), (CANIS, "coyote", True), ("animal", "coyote", True),
    (CANIS, "fox", False), (CANID, "fox", True), (DEER, "moose", True), (WHITETAIL, "moose", False),
    (CANID, "wombat", False),
])
def test_asking_for_coyotes_leaves_the_dogs_out(label, name, could):
    worker = object.__new__(StreamWorker)
    worker.camera = SimpleNamespace(id="cam1", include_species=[name])
    assert worker._wants_species(label) is could
    if label != COYOTE:
        assert species_could_include(label, name) is could


# --- the repeat-alert wait --------------------------------------------------------------

def key(species, **settings):
    return cooldown_for(SimpleNamespace(**{"species_cooldowns": [], "cooldown_minutes": 60, **settings}),
                        species).animal


def test_a_deer_and_a_white_tailed_deer_share_the_wait():
    times, now = AlertTimes(), time.time() - 3600
    times.settle(times.claim("cam1", key(DEER), 60, now))
    held = times.claim("cam1", key(WHITETAIL), 60, now + 600)
    assert not held.allowed and held.held_by == "deer"
    # And the other way round.
    times.settle(times.claim("cam2", key(WHITETAIL), 60, now))
    held = times.claim("cam2", key(DEER), 60, now + 600)
    assert not held.allowed and held.held_by == "white tailed deer"


def test_a_dog_does_not_hold_back_the_coyote():
    times, now = AlertTimes(), time.time() - 3600
    times.settle(times.claim("cam1", key(DOG), 60, now))
    coyote = times.claim("cam1", key(COYOTE), 60, now + 600)
    assert coyote.allowed
    times.settle(coyote)
    assert not times.claim("cam1", key(CANID), 60, now + 700).allowed      # it may be either


def test_an_unsure_clip_waits_for_the_alert_still_being_sent():
    """Its family's name and the species' are two timers; a failed alert frees both."""
    times, now = AlertTimes(), time.time() - 3600
    sending = times.claim("cam1", key(COYOTE), 60, now)
    assert not times.claim("cam1", key(CANID), 60, now + 60, wait_s=0).allowed
    times.release(sending)
    assert times.claim("cam1", key(CANID), 60, now + 60, wait_s=0).allowed


def test_the_keys_an_older_version_saved_still_count():
    assert key(DEER) == "deer" and key(CANID) == "dog canid" and key("animal") == "animal"
    assert same_animal("dog canid", key(COYOTE)) and not same_animal("deer", key(COYOTE))


def test_a_listed_animal_keeps_its_own_timer():
    entries = [SimpleNamespace(species="deer", minutes=5)]
    assert key(WHITETAIL, species_cooldowns=entries) == key(DEER, species_cooldowns=entries) == "deer"


# --- names on the settings page ---------------------------------------------------------

@pytest.mark.parametrize("taxon, shown", [
    ("mammalia rodentia sciuridae", "Squirrel family"),
    ("mammalia rodentia sciuridae sciurus niger", "Fox Squirrel"),
    ("mammalia carnivora canidae", "Dog/Canid family"),
    ("mammalia carnivora canidae canis", "Canis (genus)"),
    ("mammalia carnivora procyonidae", "Raccoon Family"),
    ("bird galliformes phasianidae meleagris gallopavo", "Wild Turkey"),
    ("bird galliformes phasianidae", "Turkey/Pheasant family"),       # in Latin on prod, 2026-12-11
    ("mammalia artiodactyla suidae", "Pig family"),
    ("mammalia carnivora mustelidae", "Weasel/Otter family"),
    ("reptile squamata colubridae", "Snake (Colubrid) family"),       # the map says "reptilia"
    ("mammalia carnivora hyaenidae", "Hyaenidae family"),             # not in any yard here
])
def test_a_listed_taxon_says_what_it_covers(taxon, shown):
    assert taxon_display_name(taxon) == shown


def test_the_family_names_are_for_families_the_model_has():
    families = {species_lineage(line.split("\t")[0])[2]
                for line in COMMON_NAMES_FILE.read_text(encoding="utf-8").splitlines()
                if "_iguania_" not in line}
    assert set(_FAMILY_NAMES) <= families


def test_a_family_name_on_the_settings_page_does_not_change_what_is_ignored():
    """"Turkey/Pheasant family" is only a label: ignoring "turkey" deletes turkeys,
    not a clip the analysis could only call Phasianidae."""
    phasianid = "bird_galliformes_phasianidae"
    assert get_common_name(phasianid) == "Bird"
    assert not species_matches_exclude(phasianid, {"turkey"})
    assert species_matches_exclude(TURKEY, {normalize_species_label("bird galliformes phasianidae")})


def test_every_animal_the_settings_page_offers_matches_only_animals_called_that():
    """Run the page's own list over every species the model can name."""
    src = (STATIC / "views/settings.js").read_text()
    catalog = src[src.index("var SPECIES_CATALOG = ["):]
    groups = re.findall(r"\['[^']+', \[([^\]]*)\]\]", catalog[:catalog.index("\n];")])
    names = [n for g in groups for n in re.findall(r"'([^']+)'", g)]
    labels = [line.split("\t")[0] for line in COMMON_NAMES_FILE.read_text(encoding="utf-8").splitlines()]
    found = {name: [l for l in labels if species_matches(l, name)] for name in names}
    nothing = {name for name, hits in found.items() if not hits}
    assert nothing <= {"person", "fish", "bat", "mole"}, nothing       # groups the model names no species of, or few
    families = {name: {species_lineage(l)[2] for l in hits} for name, hits in found.items()}
    assert families["coyote"] == families["wolf"] == families["dog"] == {"canidae"}
    assert families["deer"] <= {"cervidae", "moschidae", "tragulidae"}
    assert families["squirrel"] <= {"sciuridae", "anomaluridae"}
    assert families["turkey"] == {"phasianidae", "megapodiidae"}      # the Australian Brush-turkey
    assert families["duck"] == {"anatidae"}


# --- colours ----------------------------------------------------------------------------

def test_every_bird_is_coloured_as_a_bird():
    """The archive colours a card by its display name; "Mallard" holds no "bird"."""
    script = r"""
      const src = require('fs').readFileSync(process.argv[1], 'utf8')
        .replace(/^import .*$/mg, '').replace(/export /g, '');
      const key = new Function(src + ';return speciesKey')();
      const names = JSON.parse(process.argv[2]);
      console.log(JSON.stringify(names.map(key)));
    """
    expected = {
        "Mallard": "bird", "Wild Turkey": "bird", "Bald Eagle": "bird", "Killdeer": "bird",
        "Great Crested Flycatcher": "bird", "Common Loon": "bird", "Osprey": "bird", "Gray Catbird": "bird",
        "Black-capped Chickadee": "bird", "Eastern Whip-poor-will": "bird", "Chimney Swift": "bird",
        "Mourning Dove": "bird", "Sandhill Crane": "bird", "American Kestrel": "bird",
        "Swift Fox": "fox", "Red Fox": "fox", "Bobcat": "fox", "Coyote": "coyote", "Domestic Dog": "coyote",
        "Gray Wolf": "coyote", "Fox Squirrel": "squirrel", "Eastern Chipmunk": "squirrel", "Groundhog": "squirrel",
        "White-tailed Deer": "deer", "Moose": "deer", "Deer Mouse": "unknown", "American Mink": "opossum",
        "Eastern Cottontail": "rabbit", "Snowshoe Hare": "rabbit", "Raccoon": "raccoon",
        "Turkey/Pheasant family": "bird", "Duck/Goose family": "bird", "Weasel/Otter family": "opossum",
        "Virginia Opossum": "opossum", "Dog/Canid": "coyote", "Squirrel": "squirrel", "Animal": "unknown",
    }
    if not shutil.which("node"):
        pytest.skip("node is not on PATH")
    out = subprocess.run(["node", "-e", script, str(STATIC / "core/format.js"), json.dumps(list(expected))],
                         capture_output=True, text=True, check=True).stdout
    assert dict(zip(expected, json.loads(out))) == expected
