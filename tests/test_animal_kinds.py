"""One everyday name per animal, however far down its analysis got.

The archive listed "Deer" beside "White-tailed Deer" and "Raccoon Family"
beside "Raccoon", and a dog and a coyote it could not tell apart as "Canis".
``animal_kind`` files each clip under the one name a person would look for.
"""
from __future__ import annotations

import pytest

from animaltracker.species_names import UNIDENTIFIED_KIND, animal_kind, archive_name, get_common_name


@pytest.mark.parametrize("label, kind", [
    ("mammalia_artiodactyla_cervidae", "Deer"),
    ("mammalia_artiodactyla_cervidae_odocoileus_virginianus", "Deer"),
    ("mammalia_carnivora_procyonidae", "Raccoon"),
    ("mammalia_carnivora_procyonidae_procyon_lotor", "Raccoon"),
    ("mammalia_rodentia_sciuridae", "Squirrel"),
    ("mammalia_rodentia_sciuridae_sciurus_niger", "Squirrel"),
    ("mammalia_carnivora_felidae_felis_catus", "Cat"),
    ("aves", "Bird"),
    ("aves_passeriformes_corvidae_cyanocitta_cristata", "Bird"),
])
def test_a_family_and_its_everyday_species_are_one_kind(label, kind):
    assert animal_kind(label) == kind


@pytest.mark.parametrize("label, kind", [
    ("mammalia_carnivora_canidae", "Dog"),
    ("mammalia_carnivora_canidae_canis_familiaris", "Dog"),
    ("mammalia_carnivora_canidae_canis", "Dog or coyote"),
    ("mammalia_carnivora_canidae_canis_latrans", "Coyote"),
    ("mammalia_carnivora_canidae_vulpes_vulpes", "Fox"),
])
def test_a_wild_canid_is_never_filed_under_the_dogs(label, kind):
    """Hiding the dogs must never hide a coyote, or one it might be."""
    assert animal_kind(label) == kind


@pytest.mark.parametrize("label", ["", "animal", "mammalia", "mammalia_rodentia"])
def test_what_stops_above_the_family_is_not_identified(label):
    assert animal_kind(label) == UNIDENTIFIED_KIND


def test_the_archive_s_names_are_not_the_alert_s():
    """A typed ignore name is matched against ``get_common_name`` and deletes
    the clip, so the friendlier names must stay out of it."""
    canis = "mammalia_carnivora_canidae_canis"
    assert archive_name(canis) == "Dog or coyote"
    assert get_common_name(canis) != "Dog or coyote"
