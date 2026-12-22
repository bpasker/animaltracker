"""A name given to a clip by hand.

The analysis is wrong about some animals for good (14 of the 51 clips it
called unusual, 2026-12-21), and looking again does not help it. So whoever
knows better can say who it was. A clip's name is its file's name, as an
analysis leaves it (``ClipPostProcessor.process_clip``), so everything that
goes by the name follows: the lists, the yard, the search. The sidecar says
under ``named`` that a person said so and what the analysis had called it, and
a later analysis keeps the name.

``named`` holds ``label`` (the species label the clip carries), ``pet`` (the
household dog's own name, or ""), ``was`` (the analysis' own label) and ``at``.
"""
from __future__ import annotations

import logging
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set

from .species_names import DOMESTIC_DOG_LABEL, NON_ANIMAL_LABELS, animal_kind

LOGGER = logging.getLogger(__name__)

# The animals to choose from, everyday ones first, by the label a clip of one
# is given. The name shown is the label's ``animal_kind``.
_LABELS = (
    "mammalia_artiodactyla_cervidae",
    "mammalia_rodentia_sciuridae",
    "mammalia_lagomorpha_leporidae",
    "mammalia_carnivora_procyonidae",
    "mammalia_didelphimorphia_didelphidae",
    "bird",
    "mammalia_carnivora_felidae_felis_catus",
    DOMESTIC_DOG_LABEL,
    "mammalia_carnivora_canidae_canis_latrans",
    "mammalia_carnivora_canidae_vulpes_vulpes",
    "mammalia_rodentia_sciuridae_tamias_striatus",
    "mammalia_rodentia_sciuridae_marmota_monax",
    "mammalia_carnivora_mephitidae",
    "mammalia_carnivora_felidae_lynx_rufus",
    "mammalia_carnivora_ursidae",
    "mammalia_carnivora_mustelidae",
    "mammalia_carnivora_mustelidae_neovison_vison",
    "mammalia_carnivora_mustelidae_taxidea_taxus",
    "mammalia_carnivora_mustelidae_pekania_pennanti",
    "mammalia_carnivora_canidae_canis_lupus",
    "mammalia_rodentia_castoridae",
    "mammalia_rodentia_cricetidae_ondatra_zibethicus",
    "mammalia_rodentia_erethizontidae",
    "mammalia_rodentia_cricetidae",
    "mammalia_rodentia_muridae",
    "mammalia_artiodactyla_suidae",
    "mammalia_artiodactyla_cervidae_alces_alces",
    "amphibian",
    "reptile",
    "person",
)
NAMES: Dict[str, str] = {animal_kind(label): label for label in _LABELS}

_EPOCH_AND_LABEL = re.compile(r"^(\d{9,10})_(.+)$")


class CannotName(ValueError):
    """Why a clip did not get the name, in words for whoever asked."""


def label_in_name(clip: Path) -> str:
    """The species label a clip's file name carries; "" without one."""
    match = _EPOCH_AND_LABEL.match(Path(clip).stem)
    return match.group(2).split("+")[0] if match else ""


def named_in_log(log: object) -> Optional[dict]:
    """The clip's name by hand, from its log; None when nobody gave it one."""
    named = log.get("named") if isinstance(log, dict) else None
    if not isinstance(named, dict) or not isinstance(named.get("label"), str) or not named["label"]:
        return None
    return {key: str(named.get(key) or "") for key in ("label", "pet", "was", "at")}


def own_tracks(log: object, label: str) -> Set[int]:
    """Which of the log's animals the clip is named for: the tracks whose
    species is of the same kind as ``label``, which is what the analysis called
    the clip; every animal where none is."""
    summary = log.get("tracking_summary") if isinstance(log, dict) else None
    tracks = summary.get("tracks") if isinstance(summary, dict) else None
    animals = {t["track_id"]: str(t.get("best_species") or "") for t in tracks or ()
               if isinstance(t, dict) and isinstance(t.get("track_id"), int)
               and str(t.get("best_species") or "").lower() not in NON_ANIMAL_LABELS}
    kind = animal_kind(label)
    return {i for i, species in animals.items() if animal_kind(species) == kind} or set(animals)


def name_clip(clip: Path, label: Optional[str], pet: str = "") -> Path:
    """Call ``clip`` by ``label``; None gives it back the analysis' own name.

    Returns where the clip is now. The key frames and the sidecar are there
    under the new name before the video is, as after an analysis, so a clip is
    never without them however this ends. Raises ``CannotName`` or OSError.
    """
    import json

    from .analysis_recovery import has_analysis_sidecar, is_unclassified_clip
    from .storage import drop_directory_cache, write_json_atomically

    match = _EPOCH_AND_LABEL.match(clip.stem)
    if not match:
        raise CannotName("a clip you saved yourself keeps its name")
    if is_unclassified_clip(clip) and not has_analysis_sidecar(clip):
        # The recovery sweep knows it by its name, and would never come to it.
        raise CannotName("this clip has not been analyzed yet")
    sidecar = clip.with_suffix(".log.json")
    try:
        with open(sidecar, encoding="utf-8") as f:
            log = json.load(f)
    except FileNotFoundError:
        log = {}
    except ValueError as err:
        raise CannotName("this clip's record cannot be read; reanalyze it first") from err
    if not isinstance(log, dict):
        log = {}

    before = named_in_log(log)
    if label is None and not before:
        return clip
    was = before["was"] if before else label_in_name(clip)
    log.pop("named", None)
    if label is None:
        label = was
    else:
        log["named"] = {"label": label, "pet": pet, "was": was,
                        "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    target = clip.with_name(f"{match.group(1)}_{label}{clip.suffix}")
    if target == clip:
        write_json_atomically(sidecar, log)
        return clip
    if target.exists():
        raise CannotName("another clip already has that name")

    old = _key_frames(clip, log)
    new = [thumb.with_name(target.stem + thumb.name[len(clip.stem):]) for thumb in old]
    log["clip"] = target.name
    if "thumbnails" in log:
        log["thumbnails"] = [{"file": path.name} for path in new]
    made: List[Path] = []
    try:
        for source, copy in zip(old, new):
            made.append(copy)
            shutil.copyfile(source, copy)
        made.append(target.with_suffix(".log.json"))
        write_json_atomically(made[-1], log)
        clip.rename(target)
    except OSError:
        for path in made:
            path.unlink(missing_ok=True)
        raise
    for path in (*old, sidecar):
        try:
            path.unlink(missing_ok=True)
        except OSError as err:
            LOGGER.warning("Named %s but could not remove %s: %s", target.name, path.name, err)
    drop_directory_cache(clip.parent)
    LOGGER.info("[NAMED] %s is %s now%s", clip.name, target.name, f", {pet}" if pet else "")
    return target


def _key_frames(clip: Path, log: dict) -> List[Path]:
    """The clip's key frames: those its log lists and those beside it. A
    listing on the archive's share can be stale, the log's names open by path."""
    prefix = f"{clip.stem}_thumb_"
    names = {path.name for path in clip.parent.iterdir()
             if path.name.startswith(prefix) and path.name.endswith(".jpg")}
    for entry in log.get("thumbnails") or ():
        name = entry.get("file") if isinstance(entry, dict) else None
        if isinstance(name, str) and name.startswith(prefix) and Path(name).name == name:
            names.add(name)
    return [path for path in (clip.with_name(name) for name in sorted(names)) if path.is_file()]
