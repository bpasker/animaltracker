"""The archive's filters after clips began to carry full species names.

Older clips say "Deer" where new ones say "White-tailed Deer" (and new ones
still say "Deer" when the analysis could not tell). A saved "Deer" view, the
chip and the calendar's filter must keep finding all of them, while the closer
name finds only its own.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from client_dom import config_payload, run_client
from test_monitor_detector_load import worker
from test_web_json_api import call, make_clip, server  # noqa: F401  (server is a fixture)

WHITETAIL = "mammalia_artiodactyla_cervidae_odocoileus_virginianus"
DEER = "mammalia_artiodactyla_cervidae"
COYOTE = "mammalia_carnivora_canidae_canis_latrans"
DOG = "mammalia_carnivora_canidae_canis_familiaris"
CANID = "mammalia_carnivora_canidae"


@pytest.fixture
def deer_and_dogs(server, tmp_path):  # noqa: F811
    clips = tmp_path / "clips"
    base = time.mktime((2026, 12, 11, 12, 0, 0, 0, 0, -1))
    for i, species in enumerate((WHITETAIL, DEER, COYOTE, DOG, CANID)):
        make_clip(clips, "cam1", base - 600 * i, species)
    server._invalidate_scan_cache()
    return clips


def names(body):
    return sorted(c["species"] for c in body["clips"])


@pytest.mark.parametrize("chip, found", [
    ("Deer", ["Deer", "White-tailed Deer"]),
    ("White-tailed Deer", ["White-tailed Deer"]),
    ("Dog/Canid", ["Coyote", "Dog/Canid", "Domestic Dog"]),
    ("Coyote", ["Coyote"]),
])
def test_a_family_chip_finds_its_species_and_a_species_chip_only_itself(server, deer_and_dogs, chip, found):  # noqa: F811
    _, body = call(server.handle_recordings_api, query={"species": chip})
    assert names(body) == found
    _, day = call(server.handle_day_api, match_info={"date": "2026-12-11"}, query={"species": chip})
    assert names(day) == found


def test_the_counts_on_the_chips_are_what_the_chips_find(server, deer_and_dogs):  # noqa: F811
    _, body = call(server.handle_recordings_api)
    facets = {f["value"]: f for f in body["facets"]["species"]}
    assert {name: f["count"] for name, f in facets.items()} == {
        "Deer": 2, "White-tailed Deer": 1, "Dog/Canid": 3, "Coyote": 1, "Domestic Dog": 1}
    assert {name for name, f in facets.items() if f.get("group")} == {"Deer", "Dog/Canid"}


def test_searching_for_the_family_finds_the_species(server, deer_and_dogs):  # noqa: F811
    for text, found in (("canid", 3), ("coyote", 1), ("white-tailed", 1)):
        _, body = call(server.handle_recordings_api, query={"q": text})
        assert body["total"] == found, text


def test_a_clip_says_its_family_only_when_that_is_another_name(server, deer_and_dogs):  # noqa: F811
    _, body = call(server.handle_recordings_api)
    assert {c["species"]: c.get("species_group") for c in body["clips"]} == {
        "White-tailed Deer": "Deer", "Deer": None, "Coyote": "Dog/Canid", "Domestic Dog": "Dog/Canid",
        "Dog/Canid": None}


def test_a_family_clip_shows_a_photo_of_one_of_its_species(server, tmp_path):  # noqa: F811
    """Two dogs disagreeing name the clip for the family; the photos keep the species."""
    epoch = time.mktime((2026, 12, 11, 12, 0, 0, 0, 0, -1))
    clip = make_clip(tmp_path / "clips", "cam1", epoch, CANID)
    for label, track in (("animal", 1), (COYOTE, 2)):
        clip.with_name(f"{clip.stem}_thumb_{label}_t{track}.jpg").write_bytes(b"jpg")
    server._invalidate_scan_cache()
    _, body = call(server.handle_recordings_api)
    assert COYOTE in body["clips"][0]["thumbnail"]


def test_the_monitor_names_the_animal_in_plain_words(server):  # noqa: F811
    server.workers["cam1"] = running = worker({})
    running.event_state = SimpleNamespace(
        species={COYOTE, "animal"}, duration=3.0, max_confidence=0.9, tracker=None)
    _, body = call(server.handle_get_monitor_data)
    assert body["cameras"][0]["event_species"] == ["Coyote", "Animal"]


def test_the_settings_page_names_the_taxa_on_its_lists(tmp_path):
    squirrels = "mammalia rodentia sciuridae"
    cam = {"id": "cam1", "name": "Front", "rtsp": {"uri": "rtsp://10.0.0.1/cam1"},
           "exclude_species": [squirrels, "coyote"]}
    out = run_client(tmp_path, r"""
      await startApp('/app/settings?section=cam1');
      const chips = byText('section.field', 'Always ignore these species').querySelectorAll('.chip');
      const of = name => chips.find(c => c.dataset.species === name);
      const squirrel = of('mammalia rodentia sciuridae');
      const seen = { squirrel: squirrel.textContent, said: squirrel.getAttribute('aria-label'),
                     coyote: of('coyote').textContent };
      squirrel.click(); seen.off = unsaved();
      squirrel.click(); seen.back = unsaved();
      report(seen);
    """, config=config_payload(tmp_path, cameras=[cam]))
    assert "Squirrel family" in out["squirrel"] and out["said"].startswith("Squirrel family")
    assert "Coyote" in out["coyote"]
    assert (out["off"], out["back"]) == (1, 0)        # still saved as the taxon
