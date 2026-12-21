"""Species name mapping from scientific/technical names to common names.

This module provides human-readable common names for species detected by SpeciesNet.
The mapping is hierarchical - it checks for full matches first, then partial matches.
"""

from functools import lru_cache
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple
import logging
import re

LOGGER = logging.getLogger(__name__)

# ``<label>\t<common name>`` for every species SpeciesNet can name. Written by
# scripts/build_species_names.py; corrections belong in SPECIES_MAP below.
COMMON_NAMES_FILE = Path(__file__).resolve().parent / "data" / "species_names.tsv"

# Labels SpeciesNet emits for things that are not wildlife. They are never a
# clip's species, but they are real observations: the post-processor keeps
# their boxes so that an animal label sitting exactly where a person was seen
# a moment earlier can be recognised as that person (see postprocess.py).
NON_ANIMAL_LABELS = frozenset({"person", "human", "vehicle"})

# --- How specific a label is, and which labels agree -------------------------
#
# The detector names an animal by the taxonomy levels SpeciesNet was sure of,
# joined with "_": class, order, family, genus, species
# ("mammalia_carnivora_canidae_canis_latrans"). It stops at the family
# ("mammalia_carnivora_canidae") or the genus when SpeciesNet did; clips from
# before 2026-12-11 all stop at the family, because the rest was cut off. A
# rollup above the family ends with its common name instead
# ("mammalia_carnivora_carnivorous mammal", "mammalia_mammal", "bird"), and
# "animal" names no taxon at all. How specific a label is, and whether two
# labels agree, follow from that path alone. Every consumer ranks labels
# through the functions below rather than from keyword lists: a list scores
# the families it happens to name differently from the ones it forgot, and a
# forgotten family then outranks, or loses to, a label at the very same level
# (cardinalidae scored 2, corvidae 3 and phasianidae 4, so one stray crow
# frame beat forty cardinal frames).

# Labels that name no taxon.
_UNRANKED_LABELS = frozenset({"", "animal", "unknown", "blank", "empty"})

# The class level arrives under two spellings, the taxon ("mammalia") and the
# rollup's common name ("mammal"); "aves" is already mapped to "bird" by the
# detector. One token per class keeps a rollup and its families on one branch.
_CLASS_TOKENS = {
    "mammalia": "mammalia", "mammal": "mammalia",
    "aves": "bird", "bird": "bird",
    "reptilia": "reptile", "reptile": "reptile",
    "amphibia": "amphibian", "amphibian": "amphibian",
    "fish": "fish",
}

# Every zoological family name ends this way (ICZN), and no common name does.
_FAMILY_SUFFIX = "idae"

# ``species_rank`` of a family. Everything that asks "is this the same animal?"
# (stitching tracks, the repeat-alert timer, the archive's filters) asks it at
# this level: SpeciesNet wavers between a dog and a coyote from one frame to
# the next far more than between a dog and a cat.
FAMILY_RANK = 3


def species_label(class_: str, order: str = "", family: str = "", genus: str = "", species: str = "") -> str:
    """The label for a taxon SpeciesNet named down to its genus or species.

    ``("mammalia", "carnivora", "canidae", "canis", "lupus dingo")`` is
    ``"mammalia_carnivora_canidae_canis_lupus_dingo"``: one lowercase token a
    level, a subspecies one level further down, and the class under the name
    every other label uses ("bird", not "aves").
    """
    classes = {"aves": "bird", "reptilia": "reptile", "amphibia": "amphibian"}
    class_ = class_.strip().lower()
    levels = [classes.get(class_, class_), order, family, genus, species]
    return "_".join(token for level in levels
                    for token in re.split(r"[^\w]+|_", level.strip().lower()) if token)


def family_label(species: str) -> str:
    """``species`` cut off at its family: the coyote's label becomes the dog family's.

    A label that names no family is returned as it is, and one that joins
    several animals with "+" is cut part by part.
    """
    parts: List[str] = []
    for part in (species or "").split("+"):
        tokens = part.split("_")
        for i, token in enumerate(tokens):
            if token.strip().lower().endswith(_FAMILY_SUFFIX):
                part = "_".join(tokens[:i + 1])
                break
        if part not in parts:
            parts.append(part)
    return "+".join(parts)


def species_lineage(species: str) -> Tuple[str, ...]:
    """The taxonomy path a species label names, most general level first.

    ``"mammalia_carnivora_canidae"`` is ``("mammalia", "carnivora", "canidae")``;
    the order rollup ``"mammalia_carnivora_carnivorous mammal"`` is
    ``("mammalia", "carnivora")``; ``"mammalia_mammal"`` and ``"mammal"`` are
    ``("mammalia",)``; ``"animal"`` is ``()``. A label is an ancestor of
    another exactly when its lineage is a prefix of the other's, and two
    labels contradict each other when neither is.

    The levels are read by position: class, then order, then a family, which
    is recognised by its suffix. Whatever sits where a taxon should but is
    not one is the rollup's common name and is dropped, so a label with its
    common name and the same label without it have the same lineage. A word
    with no taxonomy at all (YOLO's ``"dog"``) is a branch of its own.
    """
    label = (species or "").strip().lower()
    if "+" in label:
        # Several detections joined into one name: rank it by the first.
        label = label.split("+", 1)[0].strip()
    if label in _UNRANKED_LABELS:
        return ()
    tokens = [t.strip() for t in label.split("_") if t.strip()]
    if not tokens:
        return ()

    head = _CLASS_TOKENS.get(tokens[0], tokens[0])
    lineage: List[str] = [head]
    rest = tokens[1:]
    if not rest or head.endswith(_FAMILY_SUFFIX):
        return tuple(lineage)

    # Order, unless the slot holds the class's own common name
    # ("mammalia_mammal") or the order is missing and a family follows.
    if rest[0].endswith(_FAMILY_SUFFIX):
        lineage.append(rest[0])
        lineage.extend(rest[1:])
        return tuple(lineage)
    if _CLASS_TOKENS.get(rest[0]) == head:
        return tuple(lineage)
    lineage.append(rest[0])

    # Family, or the order rollup's common name ("..._rodentia_rodent").
    if len(rest) > 1 and rest[1].endswith(_FAMILY_SUFFIX):
        lineage.append(rest[1])
        lineage.extend(rest[2:])  # genus, species, subspecies
    return tuple(lineage)


def species_rank(species: str) -> int:
    """How specific a label is: 0 animal, 1 class, 2 order, 3 family, 4+ below.

    Labels at the same taxonomic level always get the same rank, whatever
    family or order they name.
    """
    lineage = species_lineage(species)
    if not lineage:
        return 0
    if len(lineage) < FAMILY_RANK and lineage[-1].endswith(_FAMILY_SUFFIX):
        return FAMILY_RANK  # a family named without its class or order
    return len(lineage)


# What it takes to name an animal more closely than its family: this many
# votes, this share of the votes that went below the family at all, and this
# share of everything the family got.
SPECIES_MIN_VOTES = 2
SPECIES_MIN_SHARE = 2 / 3
SPECIES_MIN_PRESENCE = 1 / 10

# What it takes to name an animal at all, where the vote is ``cautious``: this
# share of everything seen of it, and more when a single frame says so.
NAME_MIN_PRESENCE = 1 / 12
NAME_MIN_PRESENCE_ALONE = 1 / 4


def _rollup_label(lineage: Tuple[str, ...]) -> str:
    """A label for what a vote that stops short of the family is left with, when
    no frame stopped there: "animal", a class or an order. The usual ones are
    spelled as SpeciesNet spells them, or a clip would be listed under two names."""
    label = "_".join(lineage) or "animal"
    return {"mammalia": "mammalia_mammal", "mammalia_carnivora": "mammalia_carnivora_carnivorous mammal",
            "mammalia_rodentia": "mammalia_rodentia_rodent"}.get(label, label)


def pick_species_by_lineage(votes: Mapping[str, Tuple[float, float]], cautious: bool = False) -> str:
    """The label a set of votes agrees on, found by walking down the taxonomy.

    ``votes`` maps each label to ``(count, confidence)``. From the root, the
    walk takes the branch with the most votes (count first, then the best
    confidence) and keeps going while any label lies further down. Two
    things follow:

    * a specific label beats its own generic ancestors however few votes it
      has, because they do not contradict it: five "cervidae" frames among
      fifty "animal" frames are a deer;
    * labels that contradict each other are settled by their votes, at the
      level where they part: forty "cardinalidae" frames beat one "corvidae"
      frame, and forty dog frames beat one turkey frame, whatever the
      confidence of the stray.

    Below the family the bar is higher, because that is where SpeciesNet
    wavers and where a name matters most ("Coyote" in an alert, or on an
    ignore list that deletes the clip). A genus or species needs
    ``SPECIES_MIN_VOTES`` votes, ``SPECIES_MIN_SHARE`` of the votes that went
    below the family and ``SPECIES_MIN_PRESENCE`` of all the family's: two
    "wolf" frames among thirty "canidae" frames are a canid, five dog frames
    against four coyote frames are a canid too, and four sure dog frames are
    a dog although the twenty "canidae" frames beside them, further from the
    camera, left it open. The label returned may then be one nobody voted
    for, the family the votes have in common (``labels_under`` finds who
    voted for it).

    ``cautious`` asks for some support above the family as well, and is how a
    clip gets its name. Without it the first rule knows no limit: one
    "mephitidae" frame among thirteen of a patched dog the model could only
    call "animal" made the clip a Skunk, and one "bovidae" frame among fifty
    of a dog asleep made it Cattle. A name then needs ``NAME_MIN_PRESENCE`` of
    all the votes, ``NAME_MIN_PRESENCE_ALONE`` when one frame alone says it,
    and of two that one frame each speaks for neither is taken. Short of that
    the answer is the last level that had it, down to "animal". Joining tracks
    does not ask for it: there a hint of what the animal is helps, and the
    name is not settled yet.

    Returns ``""`` for no votes. Exact ties go to the label seen first.
    """
    if not votes:
        return ""
    lineages: Dict[str, Tuple[str, ...]] = {label: species_lineage(label) for label in votes}
    prefix: Tuple[str, ...] = ()
    everything = sum(count for count, _ in votes.values())
    family_votes: Optional[float] = None    # set once the walk reaches a family
    while True:
        depth = len(prefix)
        branches: Dict[str, List[float]] = {}
        for label, lineage in lineages.items():
            if len(lineage) <= depth or lineage[:depth] != prefix:
                continue
            count, confidence = votes[label]
            branch = branches.setdefault(lineage[depth], [0.0, 0.0])
            branch[0] += count
            branch[1] = max(branch[1], confidence)
        if not branches:
            break
        best = max(branches, key=lambda token: (branches[token][0], branches[token][1]))
        if any(token.endswith(_FAMILY_SUFFIX) for token in prefix):
            count = branches[best][0]
            named = sum(branch[0] for branch in branches.values())
            if family_votes is None:
                family_votes = sum(votes[label][0] for label, lineage in lineages.items()
                                   if lineage[:len(prefix)] == prefix)
            if (count < SPECIES_MIN_VOTES or count < SPECIES_MIN_SHARE * named
                    or count < SPECIES_MIN_PRESENCE * family_votes):
                break
        elif cautious:
            count = branches[best][0]
            alone = count < 2
            if count < (NAME_MIN_PRESENCE_ALONE if alone else NAME_MIN_PRESENCE) * everything:
                break
            if alone and sum(branch[0] >= count for branch in branches.values()) > 1:
                break
        prefix = prefix + (best,)
    at_node = [label for label, lineage in lineages.items() if lineage == prefix]
    if at_node:
        return max(at_node, key=lambda label: (votes[label][0], votes[label][1]))
    if not any(token.endswith(_FAMILY_SUFFIX) for token in prefix):
        return _rollup_label(prefix)
    # Stopped at a family or genus that only its own species were voted for.
    # Such a label has one token a level, so it can be cut at any of them.
    below = next(label for label, lineage in lineages.items() if lineage[:len(prefix)] == prefix)
    tokens = [t.strip() for t in below.split("+", 1)[0].split("_") if t.strip()]
    return "_".join(tokens[:len(prefix)])


def labels_under(label: str, labels: Iterable[str]) -> List[str]:
    """Those of ``labels`` that name ``label`` itself or something below it."""
    prefix = species_lineage(label)
    return [other for other in labels
            if other == label or (prefix and species_lineage(other)[:len(prefix)] == prefix)]


def could_be_domestic(species: str) -> bool:
    """Whether a label may be somebody's animal: a cat, the neighbour's dog, a cow.

    True of a label that stops short of telling ("felidae", "canidae",
    "animal"), so False means wildlife. Which animals are domestic is the
    model's own word: it calls them "Domestic Cat", "Domestic Cattle".
    """
    lineage = species_lineage(species)
    return any(lineage[:len(domestic)] == domestic[:len(lineage)] for domestic in _domestic_animals())


DOMESTIC_DOG_LABEL = "mammalia_carnivora_canidae_canis_familiaris"


def names_a_dog(species: str) -> bool:
    """Whether a clip named ``species`` is one the archive's "Hide dogs" hides.

    The Domestic Dog, and a clip named for the dog family and nothing below
    it: until labels kept the genus (2026-12-11) and the household's dogs were
    recognised by their looks (2026-12-19), that is what every clip of them
    was called. A genus left undecided between a dog and a coyote, and every
    wild canid, stays in view: hiding the dogs must never hide a coyote.
    """
    lineage = species_lineage(species)
    dog = species_lineage(DOMESTIC_DOG_LABEL)
    return lineage == dog or lineage == dog[:FAMILY_RANK]


@lru_cache(maxsize=1)
def _domestic_animals() -> FrozenSet[Tuple[str, ...]]:
    return frozenset(species_lineage(label)
                     for label, name in (*_common_names().items(), *SPECIES_MAP.items())
                     if name.startswith("Domestic "))


# Mapping from technical names to common names
# Format: lowercase key -> display name
# Keys can be full species names or partial matches (family/genus level)
SPECIES_MAP = {
    # === BIRDS ===
    # Cardinals
    "bird_passeriformes_cardinalidae": "Cardinal",
    "bird_passeriformes_cardinalidae_cardinalis_cardinalis": "Northern Cardinal",
    "bird_passeriformes_cardinalidae_cardinalis": "Cardinal",
    
    # Blue Jays & Corvids
    "bird_passeriformes_corvidae": "Crow/Jay Family",
    "bird_passeriformes_corvidae_cyanocitta_cristata": "Blue Jay",
    "bird_passeriformes_corvidae_cyanocitta": "Blue Jay",
    "bird_passeriformes_corvidae_corvus": "Crow",
    "bird_passeriformes_corvidae_corvus_brachyrhynchos": "American Crow",
    
    # Sparrows
    "bird_passeriformes_passerellidae": "Sparrow",
    "bird_passeriformes_passerellidae_melospiza_melodia": "Song Sparrow",
    "bird_passeriformes_passerellidae_zonotrichia_albicollis": "White-throated Sparrow",
    
    # Finches
    "bird_passeriformes_fringillidae": "Finch",
    "bird_passeriformes_fringillidae_haemorhous_mexicanus": "House Finch",
    "bird_passeriformes_fringillidae_spinus_tristis": "American Goldfinch",
    
    # Thrushes (Robins)
    "bird_passeriformes_turdidae": "Thrush",
    "bird_passeriformes_turdidae_turdus_migratorius": "American Robin",
    "bird_passeriformes_turdidae_turdus": "Robin/Thrush",
    
    # Mockingbirds
    "bird_passeriformes_mimidae": "Mockingbird Family",
    "bird_passeriformes_mimidae_mimus_polyglottos": "Northern Mockingbird",
    
    # Woodpeckers
    "bird_piciformes_picidae": "Woodpecker",
    "bird_piciformes_picidae_melanerpes_carolinus": "Red-bellied Woodpecker",
    "bird_piciformes_picidae_dryobates_pubescens": "Downy Woodpecker",
    
    # Hummingbirds
    "bird_apodiformes_trochilidae": "Hummingbird",
    "bird_apodiformes_trochilidae_archilochus_colubris": "Ruby-throated Hummingbird",
    
    # Doves/Pigeons
    "bird_columbiformes_columbidae": "Dove/Pigeon",
    "bird_columbiformes_columbidae_zenaida_macroura": "Mourning Dove",
    "bird_columbiformes_columbidae_columba_livia": "Rock Pigeon",
    
    # Hawks/Eagles
    "bird_accipitriformes_accipitridae": "Hawk/Eagle",
    "bird_accipitriformes_accipitridae_buteo_jamaicensis": "Red-tailed Hawk",
    "bird_accipitriformes_accipitridae_accipiter_cooperii": "Cooper's Hawk",
    "bird_accipitriformes_accipitridae_buteo_lagopus": "Rough-legged Hawk",
    "bird_accipitriformes_accipitridae_circus_cyaneus": "Northern Harrier",

    # Ducks
    "bird_anseriformes_anatidae_mergus_merganser": "Common Merganser",

    # Gulls
    "bird_charadriiformes_laridae_larus_argentatus": "Herring Gull",
    
    # Owls
    "bird_strigiformes_strigidae": "Owl",
    "bird_strigiformes_strigidae_bubo_virginianus": "Great Horned Owl",
    "bird_strigiformes_strigidae_megascops_asio": "Eastern Screech Owl",
    
    # Wrens
    "bird_passeriformes_troglodytidae": "Wren",
    "bird_passeriformes_troglodytidae_troglodytes_aedon": "House Wren",
    
    # Chickadees/Titmice
    "bird_passeriformes_paridae": "Chickadee/Titmouse",
    "bird_passeriformes_paridae_poecile_carolinensis": "Carolina Chickadee",
    "bird_passeriformes_paridae_baeolophus_bicolor": "Tufted Titmouse",
    
    # Nuthatches
    "bird_passeriformes_sittidae": "Nuthatch",
    "bird_passeriformes_sittidae_sitta_carolinensis": "White-breasted Nuthatch",
    
    # Blackbirds/Grackles
    "bird_passeriformes_icteridae": "Blackbird",
    "bird_passeriformes_icteridae_quiscalus": "Grackle",
    "bird_passeriformes_icteridae_quiscalus_quiscula": "Common Grackle",
    "bird_passeriformes_icteridae_agelaius_phoeniceus": "Red-winged Blackbird",
    
    # Warblers
    "bird_passeriformes_parulidae": "Warbler",
    
    # Generic bird categories
    "bird_passeriformes": "Songbird",
    "bird": "Bird",
    
    # === MAMMALS ===
    # Cats
    "mammalia_carnivora_felidae": "Cat",
    "mammalia_carnivora_felidae_felis_catus": "Domestic Cat",
    "mammalia_carnivora_felidae_lynx_rufus": "Bobcat",
    "mammalia_carnivora_felidae_puma_concolor": "Mountain Lion (Cougar)",
    
    # Dogs/Canids
    "mammalia_carnivora_canidae": "Dog/Canid",
    "mammalia_carnivora_canidae_canis_familiaris": "Domestic Dog",
    "mammalia_carnivora_canidae_canis_latrans": "Coyote",
    "mammalia_carnivora_canidae_canis_lupus": "Gray Wolf",
    "mammalia_carnivora_canidae_vulpes_vulpes": "Red Fox",
    "mammalia_carnivora_canidae_urocyon_cinereoargenteus": "Gray Fox",
    
    # Raccoons
    "mammalia_carnivora_procyonidae": "Raccoon Family",
    "mammalia_carnivora_procyonidae_procyon_lotor": "Raccoon",
    "mammalia_carnivora_procyonidae_procyon": "Raccoon",
    
    # Skunks
    "mammalia_carnivora_mephitidae": "Skunk",
    "mammalia_carnivora_mephitidae_mephitis_mephitis": "Striped Skunk",
    
    # Bears
    "mammalia_carnivora_ursidae": "Bear",
    "mammalia_carnivora_ursidae_ursus_americanus": "Black Bear",
    
    # Deer
    "mammalia_artiodactyla_cervidae": "Deer",
    "mammalia_artiodactyla_cervidae_odocoileus_virginianus": "White-tailed Deer",
    "mammalia_artiodactyla_cervidae_odocoileus": "Deer",
    
    # Bovids (cattle, goats, sheep, bison, antelopes)
    "mammalia_artiodactyla_bovidae": "Bovid (Cattle/Goat/Sheep)",
    "mammalia_artiodactyla_bovidae_bos_taurus": "Cattle",
    "mammalia_artiodactyla_bovidae_bos": "Cattle",
    "mammalia_artiodactyla_bovidae_capra": "Goat",
    "mammalia_artiodactyla_bovidae_capra_hircus": "Domestic Goat",
    "mammalia_artiodactyla_bovidae_ovis": "Sheep",
    "mammalia_artiodactyla_bovidae_ovis_aries": "Domestic Sheep",
    "mammalia_artiodactyla_bovidae_bison": "Bison",
    "mammalia_artiodactyla_bovidae_bison_bison": "American Bison",
    
    # Squirrels
    "mammalia_rodentia_sciuridae": "Squirrel",
    "mammalia_rodentia_sciuridae_sciurus_carolinensis": "Eastern Gray Squirrel",
    "mammalia_rodentia_sciuridae_sciurus_niger": "Fox Squirrel",
    "mammalia_rodentia_sciuridae_tamias_striatus": "Eastern Chipmunk",
    "mammalia_rodentia_sciuridae_tamias": "Chipmunk",
    "mammalia_rodentia_sciuridae_glaucomys_volans": "Southern Flying Squirrel",
    "mammalia_rodentia_sciuridae_glaucomys_sabrinus": "Northern Flying Squirrel",
    "mammalia_rodentia_sciuridae_glaucomys": "Flying Squirrel",
    
    # Generic rodent (order level)
    "mammalia_rodentia_rodent": "Rodent",
    "mammalia_rodentia": "Rodent",
    
    # Rabbits
    "mammalia_lagomorpha_leporidae": "Rabbit",
    "mammalia_lagomorpha_leporidae_sylvilagus_floridanus": "Eastern Cottontail",
    "mammalia_lagomorpha_leporidae_sylvilagus": "Cottontail Rabbit",
    
    # Opossums
    "mammalia_didelphimorphia_didelphidae": "Opossum",
    "mammalia_didelphimorphia_didelphidae_didelphis_virginiana": "Virginia Opossum",
    # SpeciesNet allows its Central American cousin in the northern states,
    # where only the Virginia opossum lives: say no more than is known.
    "mammalia_didelphimorphia_didelphidae_didelphis_marsupialis": "Opossum",

    # Weasels
    "mammalia_carnivora_mustelidae_mustela_erminea": "Ermine (Short-tailed Weasel)",

    # Mice
    "mammalia_rodentia_cricetidae_peromyscus_maniculatus": "Deer Mouse",
    
    # Armadillos
    "mammalia_cingulata_dasypodidae": "Armadillo",
    "mammalia_cingulata_dasypodidae_dasypus_novemcinctus": "Nine-banded Armadillo",
    
    # Groundhogs/Woodchucks
    "mammalia_rodentia_sciuridae_marmota_monax": "Groundhog",
    
    # Primates (probably misclassifications in North America!)
    "mammalia_primates_hylobatidae": "Gibbon (likely misidentified)",
    "mammalia_primates": "Primate",
    
    # Generic carnivore
    "mammalia_carnivora_carnivorous_mammal": "Carnivore (Cat/Dog/Raccoon)",
    "mammalia_carnivora": "Carnivore",
    
    # Generic mammal
    "mammalia": "Mammal",
    
    # === REPTILES ===
    "reptilia_squamata_colubridae": "Snake (Colubrid)",
    "reptilia_squamata_viperidae": "Venomous Snake",
    "reptilia_testudines": "Turtle/Tortoise",
    "reptilia": "Reptile",
    
    # === GENERIC ===
    "animal": "Animal",
    "unknown": "Unknown",
    "blank": "Empty Frame",
}

# Partial match patterns - checked when full match fails
# These are regex patterns matched against the normalized species name
PARTIAL_PATTERNS = [
    (r"cardinalidae", "Cardinal"),
    (r"corvidae", "Crow/Jay"),
    (r"passerellidae", "Sparrow"),
    (r"fringillidae", "Finch"),
    (r"turdidae", "Robin/Thrush"),
    (r"picidae", "Woodpecker"),
    (r"trochilidae", "Hummingbird"),
    (r"columbidae", "Dove/Pigeon"),
    (r"accipitridae", "Hawk/Eagle"),
    (r"strigidae", "Owl"),
    (r"felidae", "Cat"),
    (r"canidae", "Dog/Canid"),
    (r"procyonidae", "Raccoon"),
    (r"cervidae", "Deer"),
    (r"bovidae", "Bovid (Cattle/Goat/Sheep)"),
    (r"sciuridae", "Squirrel"),
    (r"leporidae", "Rabbit"),
    (r"didelphidae", "Opossum"),
    (r"rodentia", "Rodent"),
    (r"carnivora", "Carnivore"),
    (r"artiodactyla", "Hoofed Mammal"),
    (r"lagomorpha", "Rabbit"),
]


@lru_cache(maxsize=1)
def _common_names() -> Dict[str, str]:
    """``COMMON_NAMES_FILE`` as a dict. A missing file costs the closer names only."""
    try:
        lines = COMMON_NAMES_FILE.read_text(encoding="utf-8").splitlines()
    except OSError as err:
        LOGGER.warning("No species names from %s (%s); species show under their family's name",
                       COMMON_NAMES_FILE, err)
        return {}
    return dict(line.split("\t", 1) for line in lines if "\t" in line)


# The class as SPECIES_MAP spells it, for the spellings a label may use.
_MAP_CLASSES = {"reptile": "reptilia", "amphibian": "amphibia", "aves": "bird"}


def get_common_name(species: str) -> str:
    """Get the common name for a species.
    
    Args:
        species: The scientific/technical species name (e.g., "bird_passeriformes_cardinalidae")
        
    Returns:
        Human-readable common name (e.g., "Cardinal")
    """
    if not species:
        return "Unknown"
    
    # Normalize the input
    normalized = species.lower().replace(" ", "_").replace("-", "_")
    
    # Try exact match first, then the model's own name for the species
    if normalized in SPECIES_MAP:
        return SPECIES_MAP[normalized]
    if normalized in _common_names():
        return _common_names()[normalized]
    
    # Try progressively shorter prefixes (most specific to least)
    parts = normalized.split("_")
    if len(parts) > 1:
        parts[0] = _MAP_CLASSES.get(parts[0], parts[0])
    for i in range(len(parts), 0, -1):
        prefix = "_".join(parts[:i])
        if prefix in SPECIES_MAP:
            return SPECIES_MAP[prefix]
    
    # Try partial pattern matching
    for pattern, name in PARTIAL_PATTERNS:
        if re.search(pattern, normalized):
            return name
    
    # Fall back to title-casing the last meaningful part
    for part in reversed(parts):
        if part and part not in ('animal', 'bird', 'mammalia', 'unknown', 'blank'):
            return part.replace("_", " ").title()
    
    # Last resort - just title case the whole thing
    return species.replace("_", " ").title()


_WORDS = re.compile(r"[a-z0-9]+")


def species_words(text: str) -> List[str]:
    """The lowercase words of a name or label: "Dog/Canid" is dog, canid."""
    return _WORDS.findall((text or "").lower())


def species_matches(species: str, name: str) -> bool:
    """Whether a clip's species label is the animal a person named.

    ``name`` is what someone picks or types in the settings: the animal as
    alerts call it ("squirrel", "dog", "raccoon") or a taxon ("sciuridae",
    "rodentia", "mammalia_rodentia"). It matches when it is one of the label's
    taxonomy levels, when the label begins with it, or when it ends one of
    the label's common names (``_name_alternatives``): "squirrel" and "gray
    squirrel" are an Eastern Gray Squirrel, "dog" is "Dog/Canid", "raccoon"
    is "Raccoon Family". The end, because that word says what the animal is:
    "fox" is a Red Fox but not a Fox Squirrel. Whole words only: "cat" is
    not "Bobcat". Where the name does not say it, ``_ALSO_CALLED`` does:
    "rabbit" is an Eastern Cottontail.

    The label's own names only, never its family's: the dog family is called
    "Dog/Canid", and a coyote is still no "dog".
    """
    return species_match_depth(species, name) > 0


# How specific a match by common name is: below any taxonomy level.
_COMMON_NAME_DEPTH = 100

# What people call the animals of a family, genus or order whose own names do
# not say it: an Eastern Cottontail is a rabbit, a Mallard a duck, a Northern
# Flicker a woodpecker. Only words that fit every animal under the taxon
# belong here, because an ignore list that names one deletes the clip: not
# "squirrel" for a chipmunk, "dog" for a coyote or "cat" for a bobcat.
_ALSO_CALLED: Dict[str, Tuple[str, ...]] = {
    # Mammals
    "leporidae": ("rabbit",),
    "marmota": ("groundhog", "woodchuck"),
    "peromyscus": ("mouse",),
    "neotoma": ("rat",),
    "bos": ("cow",),
    "sus": ("pig", "hog"),
    "antilocapra": ("antelope",),
    "tayassuidae": ("javelina", "peccary"),
    "chiroptera": ("bat",),
    # Birds
    "picidae": ("woodpecker",),
    "columbidae": ("dove", "pigeon"),
    "odontophoridae": ("quail",),
    "accipiter": ("hawk",),
    "buteo": ("hawk",),
    "circus": ("hawk",),
    "falco": ("falcon",),
    **{genus: ("duck",) for genus in (
        "aix", "anas", "aythya", "bucephala", "cairina", "dendrocygna", "lophodytes",
        "mareca", "mergus", "spatula")},
    # Reptiles and amphibians
    "testudines": ("turtle", "tortoise"),
    **{family: ("snake",) for family in (
        "boidae", "colubridae", "elapidae", "natricidae", "pythonidae", "viperidae")},
    **{family: ("lizard",) for family in (
        "agamidae", "dactyloidae", "gekkonidae", "helodermatidae", "iguanidae", "lacertidae",
        "phrynosomatidae", "scincidae", "teiidae", "tropiduridae", "varanidae")},
    "anura": ("frog",),
}

# Animals whose name ends in the word for another one.
_NOT_CALLED: Dict[str, str] = {
    "cynomys": "dog",           # prairie dogs
    "nyctereutes": "dog",       # the raccoon dog
    "aplodontiidae": "beaver",  # the mountain beaver
}

# Genera whose name is also the everyday name of one animal in them. Someone
# who picks "lynx" means the lynx, not the bobcat (Lynx rufus) beside it.
AMBIGUOUS_GENERA: FrozenSet[str] = frozenset({"lynx"})


def species_match_depth(species: str, name: str) -> int:
    """How specifically ``name`` names ``species``; 0 when it does not.

    A taxon counts by its level (1 for the class, "bird"; 3 for a family,
    "sciuridae"), the start of the label by its length, and a common name
    ("hawk", "gray squirrel") above every taxon. So among several names that
    all match, the deepest is the one meant for this animal: "hawk" over
    "bird" for a red-tailed hawk.
    """
    want = species_words(name)
    label = species_words(species)
    if not want or not label:
        return 0
    if label[:len(want)] == want:
        return len(want)
    if len(want) == 1:
        lineage = species_lineage(species)
        token = _CLASS_TOKENS.get(want[0], want[0])
        if token in lineage and token not in AMBIGUOUS_GENERA:
            return lineage.index(token) + 1
    taxa = species_lineage(species)
    if len(want) == 1:
        if any(_NOT_CALLED.get(token) == want[0] for token in taxa):
            return 0
        if any(want[0] in _ALSO_CALLED.get(token, ()) for token in taxa):
            return _COMMON_NAME_DEPTH
    if any(words[-len(want):] == want
           for words in _name_alternatives(get_common_name(species))):
        return _COMMON_NAME_DEPTH
    return 0


# Animals the settings page offers whose name is in no label and no entry of
# SPECIES_MAP, by the group SpeciesNet would report them as. Only for telling
# whether a label leaves room for one (``species_could_include``); how specific
# a label is never depends on this list.
_ANIMALS_IN_GROUP = {
    "mammalia_artiodactyla_cervidae": ("moose", "elk"),
    "mammalia_artiodactyla_bovidae": ("cow", "antelope"),
    "mammalia_artiodactyla_suidae": ("pig", "boar", "hog"),
    "mammalia_artiodactyla_tayassuidae": ("javelina", "peccary"),
    "mammalia_artiodactyla_camelidae": ("llama",),
    "mammalia_perissodactyla_equidae": ("horse", "donkey"),
    "mammalia_carnivora_canidae": ("wolf",),
    "mammalia_carnivora_felidae": ("mountain lion", "cougar"),
    "mammalia_carnivora_mustelidae": ("weasel", "otter", "mink", "badger"),
    "mammalia_rodentia_castoridae": ("beaver",),
    "mammalia_rodentia_erethizontidae": ("porcupine",),
    "mammalia_rodentia_muridae": ("mouse", "rat"),
    "mammalia_rodentia_cricetidae": ("mouse", "rat"),
    "mammalia_eulipotyphla_talpidae": ("mole",),
    "mammalia_chiroptera": ("bat",),
    "bird_galliformes_phasianidae": ("turkey", "pheasant", "quail", "chicken"),
    "bird_galliformes_odontophoridae": ("quail",),
    "bird_cathartiformes_cathartidae": ("vulture",),
    "bird_pelecaniformes_ardeidae": ("heron",),
    "bird_anseriformes_anatidae": ("duck", "goose"),
    "reptilia_squamata": ("lizard",),
    "reptilia_crocodylia_alligatoridae": ("alligator",),
    "amphibia": ("frog",),
    "fish": ("fish",),
}


@lru_cache(maxsize=256)
def _branches_named(name: str) -> FrozenSet[Tuple[str, ...]]:
    """The lineages of every animal a person could mean by ``name``."""
    words = species_words(name)
    branches = {species_lineage(label) for label in (*SPECIES_MAP, *_common_names())
                if species_matches(label, name)}
    branches.update(species_lineage(group) for group, animals in _ANIMALS_IN_GROUP.items()
                    if any(words[-len(a.split()):] == a.split() for a in animals))
    named = species_lineage("_".join(words))        # a taxon, as the settings store it
    if named and named[0] in _CLASS_TOKENS.values():
        branches.add(named)
    return frozenset(branches)


def species_could_include(species: str, name: str) -> bool:
    """Whether a label leaves room for the animal a person named.

    The analysis may only have got as far as the family, or short of it:
    "canidae" could be the coyote someone asked for, "mammalia" a deer and
    "animal" anything, but "bird" could not be a deer, nor a clip named for
    the dog a coyote. A name nothing here knows gets the benefit of the doubt
    against any label above family level.
    """
    lineage = species_lineage(species)
    if not lineage:
        return True
    branches = _branches_named(name)
    if not branches:
        return species_rank(species) < FAMILY_RANK
    return any(branch[:len(lineage)] == lineage for branch in branches)


def _name_alternatives(common_name: str) -> List[List[str]]:
    """The words of each name a common name gives the animal.

    "Dog/Canid" names a dog and a canid, "Bovid (Cattle/Goat/Sheep)" a bovid,
    cattle, a goat and a sheep; a trailing "Family" ("Raccoon Family",
    "Crow/Jay Family") only says how broad the label is.
    """
    names = []
    for part in re.split(r"[/()]", common_name or ""):
        words = species_words(part)
        if words and words[-1] == "family":
            words = words[:-1]
        if words:
            names.append(words)
    return names


# What the settings page calls a family that SPECIES_MAP has no name for; the
# archive shows its clips as "Bird", "Rodent" and so on. Only a label: what a
# typed name matches is ``_ALSO_CALLED``'s business. The families SpeciesNet
# can name in the USA; any other shows its Latin name.
_FAMILY_NAMES: Dict[str, str] = {
    # Birds
    "alaudidae": "Lark", "alcedinidae": "Kingfisher", "anatidae": "Duck/Goose", "anhingidae": "Anhinga",
    "aramidae": "Limpkin", "ardeidae": "Heron", "bombycillidae": "Waxwing", "cacatuidae": "Cockatoo",
    "calcariidae": "Longspur", "caprimulgidae": "Nighthawk", "cathartidae": "Vulture",
    "charadriidae": "Plover", "ciconiidae": "Stork", "cracidae": "Chachalaca",
    "cuculidae": "Cuckoo/Roadrunner", "falconidae": "Falcon", "gruidae": "Crane", "hirundinidae": "Swallow",
    "laniidae": "Shrike", "laridae": "Gull", "motacillidae": "Pipit/Wagtail",
    "muscicapidae": "Old World Flycatcher", "odontophoridae": "Quail", "passeridae": "House Sparrow",
    "pelecanidae": "Pelican", "phalacrocoracidae": "Cormorant", "phasianidae": "Turkey/Pheasant",
    "podicipedidae": "Grebe", "psittacidae": "Parrot", "ptiliogonatidae": "Silky-flycatcher",
    "rallidae": "Rail/Coot", "recurvirostridae": "Avocet/Stilt", "regulidae": "Kinglet",
    "scolopacidae": "Sandpiper", "sturnidae": "Starling", "thraupidae": "Tanager",
    "threskiornithidae": "Ibis/Spoonbill", "trochilidae": "Hummingbird", "tyrannidae": "Flycatcher",
    "tytonidae": "Barn Owl",
    # Mammals
    "antilocapridae": "Pronghorn", "aplodontiidae": "Mountain Beaver", "camelidae": "Llama/Camel",
    "castoridae": "Beaver", "cricetidae": "Deer Mouse/Vole", "dipodidae": "Jumping Mouse",
    "equidae": "Horse/Donkey", "erethizontidae": "Porcupine", "heteromyidae": "Kangaroo Rat",
    "muridae": "House Mouse/Rat", "mustelidae": "Weasel/Otter", "myocastoridae": "Nutria",
    "ochotonidae": "Pika", "soricidae": "Shrew", "suidae": "Pig", "tayassuidae": "Peccary",
    # Reptiles and amphibians
    "alligatoridae": "Alligator", "bufonidae": "Toad", "dactyloidae": "Anole", "emydidae": "Pond Turtle",
    "helodermatidae": "Gila Monster", "iguanidae": "Iguana", "natricidae": "Garter Snake",
    "phrynosomatidae": "Spiny Lizard", "testudinidae": "Tortoise",
}


def taxon_display_name(taxon: str) -> str:
    """What a taxon on a species list covers, for the settings page.

    The lists store taxa in words ("mammalia rodentia sciuridae"), and how far
    down one goes decides what it takes with it: "Squirrel family" is every
    squirrel, chipmunk and groundhog, "Fox Squirrel" that one species.
    """
    label = "_".join(species_words(taxon))
    name = get_common_name(label)
    rank = species_rank(label)
    if rank < FAMILY_RANK:
        return name
    if rank > FAMILY_RANK:
        if label in SPECIES_MAP or label in _common_names():
            return name
        return f"{species_lineage(label)[-1].title()} (genus)" if rank == FAMILY_RANK + 1 else name
    class_, _, below = label.partition("_")
    if f"{_MAP_CLASSES.get(class_, class_)}_{below}" not in SPECIES_MAP:     # the name is a broader group's
        family = species_lineage(label)[-1]
        name = _FAMILY_NAMES.get(family, family.title())
    return name if name.lower().endswith("family") else f"{name} family"


# What the archive calls a taxon that ``get_common_name`` only knows by a
# broader group's name. Not in SPECIES_MAP, because the names there are also
# what a typed name matches, and an ignore list that matches deletes the clip.
_ARCHIVE_NAMES: Dict[str, str] = {
    "mammalia_carnivora_canidae_canis": "Dog or coyote",
    "mammalia_carnivora_canidae_vulpes": "Fox",
    "mammalia_carnivora_canidae_urocyon": "Gray Fox",
    "mammalia_rodentia_sciuridae_tamiasciurus": "Red Squirrel",
}


def archive_name(species: str) -> str:
    """The name a clip carries in the archive: ``get_common_name``, except
    where that would hide what was seen. A pheasant-like bird was only "Bird"
    and a pig only "Mammal", among a dozen clips that really were no more
    than that."""
    label = "_".join((species or "").lower().replace("-", "_").split())
    if label in _ARCHIVE_NAMES:
        return _ARCHIVE_NAMES[label]
    name = get_common_name(species)
    if label in SPECIES_MAP or label in _common_names() or species_rank(label) < FAMILY_RANK:
        return name
    family = family_label(label)
    class_, _, below = family.partition("_")
    if f"{_MAP_CLASSES.get(class_, class_)}_{below}" in SPECIES_MAP:
        return name
    return _FAMILY_NAMES.get(species_lineage(family)[-1], name)


# --- Kinds: how the archive sorts its clips for someone browsing them --------

UNIDENTIFIED_KIND = "Not identified"

# Genera whose animals share an everyday name of their own, not their family's.
_KIND_OF_GENUS = {"tamias": "Chipmunk", "neotamias": "Chipmunk", "vulpes": "Fox", "urocyon": "Fox"}
_KIND_OF_FAMILY = {"bovidae": "Cattle/Goat/Sheep"}


def animal_kind(species: str) -> str:
    """The kind of animal a clip is filed under: "Deer", "Bird", "Coyote".

    One entry for each animal a person would tell apart, however far down the
    analysis got: "Deer" is the family and the White-tailed Deer, "Raccoon"
    both "Raccoon Family" and "Raccoon". A mammal whose own name says it is
    something else is its own kind, so a coyote is not filed under the dogs
    nor a groundhog under the squirrels. Birds are one kind, and so is every
    other class. ``UNIDENTIFIED_KIND`` when the label stops above the family.
    """
    lineage = species_lineage(species)
    if not lineage:
        return UNIDENTIFIED_KIND
    if lineage[0] != "mammalia":
        name = get_common_name(lineage[0])
        return "Person" if name == "Human" else name
    if species_rank(species) < FAMILY_RANK:
        return UNIDENTIFIED_KIND
    if names_a_dog(species):
        return "Dog"
    if len(lineage) > FAMILY_RANK and lineage[FAMILY_RANK] in _KIND_OF_GENUS:
        return _KIND_OF_GENUS[lineage[FAMILY_RANK]]
    own = archive_name(species)
    family = _KIND_OF_FAMILY.get(lineage[FAMILY_RANK - 1]) or archive_name(family_label(species))
    if family.endswith(" Family"):
        family = family[:-len(" Family")]
    if lineage[FAMILY_RANK - 1] == "canidae":
        return own              # a wild canid, or a genus left undecided: never "Dog"
    if species_rank(species) == FAMILY_RANK or own == family:
        return family
    if any(species_matches(species, " ".join(words)) for words in _name_alternatives(family)):
        return family
    return own


def format_species_display(species: str, include_scientific: bool = False) -> str:
    """Format a species name for display.
    
    Args:
        species: The scientific/technical species name
        include_scientific: If True, include scientific name in parentheses
        
    Returns:
        Formatted display string
    """
    common = get_common_name(species)
    
    if include_scientific and common.lower() != species.lower().replace("_", " "):
        # Clean up scientific name for display
        scientific = species.replace("_", " ").title()
        return f"{common} ({scientific})"
    
    return common


def add_custom_mapping(technical_name: str, common_name: str) -> None:
    """Add a custom species mapping at runtime.
    
    This can be used to extend the mapping based on user preferences
    or local wildlife.
    
    Args:
        technical_name: The technical/scientific name (will be normalized)
        common_name: The human-readable common name
    """
    normalized = technical_name.lower().replace(" ", "_").replace("-", "_")
    SPECIES_MAP[normalized] = common_name
    _branches_named.cache_clear()


def get_species_icon(species: str) -> str:
    """Get an emoji icon appropriate for the species type.
    
    Args:
        species: The scientific/technical species name
        
    Returns:
        Emoji icon string
    """
    if not species:
        return "❓"
    
    normalized = species.lower().replace(" ", "_").replace("-", "_")
    
    # Check for birds
    if normalized.startswith("bird") or "aves" in normalized:
        return "🐦"
    
    # Check for reptiles and amphibians. Before the mammals, whose words
    # ("cat") turn up inside the Latin names of others ("catenifer").
    if normalized.startswith("reptil") or "squamata" in normalized:
        if "colubridae" in normalized or "viperidae" in normalized or "snake" in normalized:
            return "🐍"
        if "testudines" in normalized or "turtle" in normalized:
            return "🐢"
        return "🦎"
    if "amphibia" in normalized or "frog" in normalized or "toad" in normalized:
        return "🐸"
    
    # Check for specific mammal types
    if "felidae" in normalized or "cat" in normalized:
        return "🐱"
    if "canidae" in normalized or "dog" in normalized or "coyote" in normalized or "fox" in normalized:
        return "🐕"
    if "cervidae" in normalized or "deer" in normalized:
        return "🦌"
    if "ursidae" in normalized or "bear" in normalized:
        return "🐻"
    if "procyonidae" in normalized or "raccoon" in normalized:
        return "🦝"
    if "sciuridae" in normalized or "squirrel" in normalized or "chipmunk" in normalized:
        return "🐿️"
    if "leporidae" in normalized or "rabbit" in normalized or "lagomorpha" in normalized:
        return "🐰"
    if "didelphidae" in normalized or "opossum" in normalized:
        return "🐀"
    if "mephitidae" in normalized or "skunk" in normalized:
        return "🦨"
    if "bovidae" in normalized:
        return "🐄"
    if "rodentia" in normalized:
        return "🐭"
    
    # Check for humans/primates
    if "primates" in normalized or "human" in normalized or "person" in normalized:
        return "🧑"
    
    # Generic mammal
    if normalized.startswith("mammalia") or "mammal" in normalized:
        return "🐾"
    
    # Unknown animal
    if "animal" in normalized or "unknown" in normalized:
        return "❓"
    
    # Default to paw print for any unrecognized animal
    return "🐾"
