"""Telling a household's own dog from everything else by how it looks.

SpeciesNet knows species, not individuals, and on a dark camera it is often
wrong about the one animal that comes by every day: the spotted dog behind
jessDahuaBack was a cat, a bird, a cow or a deer in half its clips (2026-12).
Its classifier does see the same dog each time, though. The numbers it boils a
picture down to just before it picks a label (a *look*, ``Detection.look``)
are alike for two pictures of one dog, whatever the label that follows.

So pictures of the dog are kept as looks, taken from clips somebody has
checked (``animaltracker pets learn``), and an animal that resembles them
closely enough is named a dog. Nothing is trained, and the species model is
not changed.

Resembling the dog is not enough. A real cat with the dog's patches resembled
it more than many of the dog's own pictures do (0.78, 2026-12-03). But the
species model was sure of that cat, as it never is of the dog it misreads, so
a sure verdict stands (``ClipPostProcessor._name_pets``). Pictures of the cat
as a counter-example did not settle it: they came no closer than the dog's.

The looks belong to one camera. A dog seen from another angle, under another
camera's infrared, is another picture: measured against both cameras' dogs
together, a coyote came nearly as close as the dogs themselves.

They live in ``<storage_root>/pets/<camera>/<name>.npz``, beside the clips
they came from, so a live event, a reanalysis and the recovery sweep all
compare with the same ones. ``rabbits.py`` keeps the same kind of pictures of
wild animals, under ``animals`` in place of ``pets``: the functions here that
read and write them take that as ``kept``, and nothing else here looks there.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .hand_names import named_in_log, own_tracks
from .people import animals_in_log

if TYPE_CHECKING:
    from .detector import BaseDetector

LOGGER = logging.getLogger(__name__)

# What a recognised pet is called.
PET_SPECIES = "mammalia_carnivora_canidae_canis_familiaris"

# A sighting is scored by the mean of its likeness to this many of the
# nearest pictures: one odd picture among them must not decide alone.
NEAREST = 5
# Fewer pictures than this do not make a dog.
MIN_LOOKS = 20
# Pictures taken from one clip: a minute of the same pose adds nothing.
LOOKS_PER_CLIP = 8
# A picture less like those from the other clips than this shows something
# else, or too little of the dog to know it by.
STRAY_LIKENESS = 0.5


@dataclass(frozen=True)
class Pet:
    """One dog as one camera sees it."""
    name: str
    looks: np.ndarray       # one unit vector a row
    model: str              # the classifier that made them
    clips: Tuple[str, ...]  # the clip each row came from

    def likeness(self, look: np.ndarray) -> float:
        """How much ``look`` resembles this pet: 1 is the same picture."""
        return _likeness(self.looks, look)


def _likeness(looks: np.ndarray, look: np.ndarray) -> float:
    norm = float(np.linalg.norm(look))
    if not len(looks) or looks.shape[1] != len(look) or not np.isfinite(norm) or norm == 0:
        return 0.0
    # einsum and not "@": it stays on this thread. The BLAS behind "@" starts
    # one for every core, which on a small product costs far more than it saves.
    scores = np.einsum("ij,j->i", looks, np.asarray(look, dtype=np.float32) / norm)
    return float(np.sort(scores)[-NEAREST:].mean())


def _unit(looks: Sequence[np.ndarray]) -> np.ndarray:
    rows = np.asarray(looks, dtype=np.float32)
    if rows.ndim != 2:
        raise ValueError("one look for each picture")
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("a picture gave no look")
    return rows / norms


# How the post-processor's ``pet_recognized`` entry says whose track it is.
_RECOGNIZED = re.compile(r"Looks like (.+?): likeness ")


def pets_in_log(log: object) -> Dict[int, str]:
    """The household's dogs a clip's log recognised: ``{track id: name}``.

    Tracks are recognised before they are merged, so an id here may be of a
    track that is part of another one in the summary. Where somebody named the
    clip (``hand_names``), that goes before what the analysis made of the
    animal it was named for.
    """
    entries = log.get("log_entries") if isinstance(log, dict) else None
    found: Dict[int, str] = {}
    for entry in entries if isinstance(entries, list) else ():
        if not isinstance(entry, dict) or entry.get("event") != "pet_recognized":
            continue
        said = _RECOGNIZED.match(str(entry.get("reason") or ""))
        if said and isinstance(entry.get("track_id"), int):
            found[entry["track_id"]] = said.group(1)
    named = named_in_log(log)
    if named is None:
        return found
    if named["was"] == PET_SPECIES:
        found.clear()
    if named["pet"]:
        found.update(dict.fromkeys(own_tracks(log, named["was"]) or (0,), named["pet"]))
    return found


def pets_dir(storage_root: Path, camera_id: str, kept: str = "pets") -> Path:
    return Path(storage_root) / kept / camera_id


def check_name(name: str) -> str:
    """``name`` as a file can carry it; raises ValueError for one it cannot."""
    name = (name or "").strip()
    if not re.fullmatch(r"\w[\w \-]{0,39}", name):
        raise ValueError(f"a pet's name may hold letters, digits, spaces and dashes, up to 40, not {name!r}")
    return name


def save_pet(storage_root: Path, camera_id: str, name: str, looks: Sequence[np.ndarray],
             clips: Sequence[str], model: str, kept: str = "pets") -> Path:
    """Write one pet's looks, replacing what was kept under that name."""
    name = check_name(name)
    if len(looks) < MIN_LOOKS:
        raise ValueError(f"{len(looks)} pictures are too few to know {name} by; {MIN_LOOKS} at least")
    if len(looks) != len(clips):
        raise ValueError("one look and one clip name for each picture")
    rows = _unit(looks)
    folder = pets_dir(storage_root, camera_id, kept)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.npz"
    partial = folder / f".{name}.partial"
    with open(partial, "wb") as out:
        np.savez_compressed(out, looks=rows.astype(np.float16),
                            clips=np.asarray(list(clips), dtype=str), model=np.asarray(model))
    os.replace(partial, path)
    return path


def pets_known(storage_root: Path, camera_id: str) -> List[str]:
    """The names of the dogs a camera was taught (``learn``)."""
    try:
        return sorted(p.stem for p in pets_dir(storage_root, camera_id).glob("*.npz"))
    except OSError:
        return []


def load_pet(path: Path) -> Pet:
    with np.load(path, allow_pickle=False) as data:
        pet = Pet(name=path.stem, looks=data["looks"].astype(np.float32),
                  model=str(data["model"]), clips=tuple(str(c) for c in data["clips"]))
    if pet.looks.ndim != 2:
        raise ValueError("no rows of looks in it")
    return pet


_cache: Dict[Path, Tuple[Tuple, List[Pet]]] = {}
_cache_lock = threading.Lock()


def pets_for(storage_root: Path, camera_id: Optional[str], model: Optional[str],
             kept: str = "pets") -> List[Pet]:
    """The pets ``camera_id`` knows, as ``model`` sees them.

    Read again only when a file changed, so a pet learnt while the service
    runs counts from the next clip on. Looks made by another classifier mean
    nothing to this one and are left out. Never raises: a file that cannot be
    read costs the recognition, not the analysis, and is tried again for the
    next clip (the archive is a network share).
    """
    if not camera_id or not model:
        return []
    folder = pets_dir(storage_root, camera_id, kept)
    try:
        files = sorted(folder.glob("*.npz"))
        stamp = tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    except OSError as e:
        LOGGER.warning("Could not look for the %s %s knows: %s", kept, camera_id, e)
        return []
    with _cache_lock:
        known = _cache.get(folder)
        if known is None or known[0] != stamp:
            pets = []
            for f in files:
                try:
                    pets.append(load_pet(f))
                except Exception as e:  # noqa: BLE001 - see above
                    LOGGER.warning("Could not read the pet in %s: %s: %s", f, type(e).__name__, e)
            known = (stamp, pets)
            if len(pets) == len(files):
                _cache[folder] = known
    usable = [p for p in known[1] if p.model == model]
    for p in known[1]:
        if p.model != model:
            LOGGER.warning("%s was learnt from %s and cannot be recognised by %s; "
                           "run '%s learn' again", p.name, p.model, model, kept)
    return usable


def closest(pets: Sequence[Pet], look: np.ndarray) -> Tuple[str, float]:
    """The pet ``look`` resembles most, and how much."""
    return max(((p.name, p.likeness(look)) for p in pets), key=lambda found: found[1])


def clips_of(storage_root: Path, camera_id: str, epochs: Sequence[str]) -> Dict[str, Path]:
    """Each event's clip. Its name changes with its species; its epoch does not."""
    found: Dict[str, List[Path]] = {epoch: [] for epoch in epochs}
    for epoch in found:
        if not re.fullmatch(r"\d{9,11}", epoch):
            raise ValueError(
                f"a clip is named by its event's epoch (the number its file name starts with), not {epoch!r}")
    # One walk for all of them: the archive is a network share.
    for path in (Path(storage_root) / "clips" / camera_id).rglob("*.mp4"):
        epoch = path.name.split("_", 1)[0]
        if epoch in found and not path.name.endswith(".tmp.mp4"):
            found[epoch].append(path)
    wrong = [f"{len(paths) or 'no'} clips for {epoch}" for epoch, paths in found.items() if len(paths) != 1]
    if wrong:
        raise ValueError(f"{camera_id} has {', '.join(wrong)}")
    return {epoch: paths[0] for epoch, paths in found.items()}


def looks_in(clip: Path, detector, count: int = LOOKS_PER_CLIP) -> List[np.ndarray]:
    """Looks of the animal in ``clip``, from ``count`` of its accepted sightings."""
    with open(clip.with_suffix(".log.json"), encoding="utf-8") as f:
        entries = json.load(f).get("log_entries") or []
    # Not whoever was walking it, read as an animal here and there.
    seen = sorted(((e["frame_idx"], e["bbox"]) for e in animals_in_log(entries)), key=lambda s: s[0])
    if len(seen) > count:
        seen = [seen[i * len(seen) // count] for i in range(count)]
    looks = []
    cap = cv2.VideoCapture(str(clip))
    try:
        for frame_idx, bbox in seen:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if ok:
                looks.extend(look for look in detector.looks_of(frame, [bbox]) if look is not None)
    finally:
        cap.release()
    return looks


def learn(storage_root: Path, camera_id: str, name: str, epochs: Sequence[str],
          make_detector: Callable[[], "BaseDetector"], kept: str = "pets") -> Tuple[Pet, int]:
    """Make ``name`` known to ``camera_id`` from clips that show nothing else,
    in place of whatever it was known by before.

    Returns the pet and how many strays were left out of its pictures. The
    detector is made last: it takes graphics memory the running service needs,
    which a mistyped clip should not cost.
    """
    check_name(name)
    if not epochs:
        raise ValueError("no clips to learn from")
    found = clips_of(storage_root, camera_id, epochs)
    detector = make_detector()
    if not getattr(detector, "look_model", None):
        raise ValueError(f"the {detector.backend_name} detector has no looks to learn from")
    looks: List[np.ndarray] = []
    source: List[str] = []
    for epoch, clip in found.items():
        taken = looks_in(clip, detector)
        LOGGER.info("%s: %d pictures", clip.name, len(taken))
        looks.extend(taken)
        source.extend([epoch] * len(taken))
    if not looks:
        raise ValueError("no pictures in those clips")
    rows, clips = _unit(looks), np.asarray(source)
    keep = [i for i in range(len(rows))
            if _likeness(rows[clips != clips[i]], rows[i]) >= STRAY_LIKENESS]
    path = save_pet(storage_root, camera_id, name, rows[keep], clips[keep].tolist(), detector.look_model, kept)
    return load_pet(path), len(rows) - len(keep)
