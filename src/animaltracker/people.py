"""People the detector took for an animal, told by those it did recognise.

In dim light a person who bends over, kneels or sits down is an "animal" to
the detector, and its picture a raven, a cow or a bear to the classifier. The
same person was mostly seen standing a moment before, and recognised. So what
is left of an animal's picture just before it gets a name (``Detection.look``,
see pets.py) is compared with the people of the same clip: same clothes, same
light. The household's own dogs are the other half of the question, because in
the dusk a person resembles the dog well enough to be taken for it, and the
dog the person: a sighting that resembles the dog clearly more is the dog.

Measured on 832 boxes of 71 clips that hold people, each judged by eye, with
the dogs' pictures of other days only: 223 of 264 people are found, and 4 of
568 animals taken for one, all in a dusk clip of a dog among people that keeps
most of the dog. Adding the people found this way to the ones compared
with finds more of both: after three rounds every sighting of one dog was a
person.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

# What a clip is called that holds people and no animal.
PERSON = "person"

# How sure the detector must be of a person to compare with, and on how many
# sampled frames: the odd one is the animal itself.
SURE_PERSON = 0.7
MIN_FRAMES = 3
# Pictures of people kept from a clip, spread over all of it. Each costs the
# classifier one more crop, on clips with both people and animals only.
PICTURES = 16
# A likeness is the mean over this many of the closest pictures.
NEAREST = 3

# A sighting is a person from this likeness to the clip's people on, unless
# it resembles one of the camera's own dogs by more than the margin on top.
PERSON_LIKENESS = 0.55
PET_MARGIN = 0.05
# A sighting that falls short of either line by no more than this could be
# either, and goes by the track it is on (``could_be_person``).
UNSURE = 0.10
# On a camera that knows no dog there is nothing to weigh the likeness
# against, and it has to say more: at 0.65 a dog among people had 5 of its 21
# sightings taken for a person, at 0.70 two.
PERSON_LIKENESS_ALONE = 0.70


class PeopleSeen:
    """Pictures of the people recognised in one clip."""

    def __init__(self) -> None:
        self._pictures: List[Tuple[int, np.ndarray]] = []     # (frame_idx, crop)
        self._frames: Set[int] = set()
        self._seen = 0
        self._every = 1

    def add(self, frame_idx: int, frame: np.ndarray, bbox, confidence: float) -> None:
        """Keep the picture of a person the detector was sure of.

        Every one at first; whenever there are too many, every other one goes
        and half as many are taken from then on, so that the ones kept are
        spread over the clip however long it turns out to be.
        """
        if confidence < SURE_PERSON or not bbox or not np.all(np.isfinite(bbox)):
            return
        height, width = frame.shape[:2]
        x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1]))
        x2, y2 = min(width, int(round(bbox[2]))), min(height, int(round(bbox[3])))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return
        self._frames.add(frame_idx)
        if self._seen % self._every == 0:
            # A copy: a view would keep the whole frame (12 MB) in memory.
            self._pictures.append((frame_idx, frame[y1:y2, x1:x2].copy()))
            if len(self._pictures) > PICTURES:
                self._pictures = self._pictures[::2]
                self._every *= 2
        self._seen += 1

    def __bool__(self) -> bool:
        return len(self._frames) >= MIN_FRAMES

    def looks(self, detector: Any) -> Optional[np.ndarray]:
        """What ``detector``'s classifier makes of them, one row of length 1
        each; None when too few are left to compare with.

        Less the ones it calls some other mammal. The dog curled up on the
        step was a person to the detector on four frames, and every sighting
        of it resembled those; the classifier read a cat in all four. Of
        3,149 pictures the detector was sure of it read 2,966 as human, and
        nearly all the others, people in the dusk, as nothing or a bird.
        """
        rows, frames = [], set()
        for frame_idx, picture in self._pictures:
            height, width = picture.shape[:2]
            for look, read_as in detector.looks_and_classes_of(picture, [[0, 0, width, height]]):
                if look is not None and not _another_mammal(read_as):
                    rows.append(look)
                    frames.add(frame_idx)
        if len(frames) < MIN_FRAMES:
            return None
        looks = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(looks, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0):
            return None
        return looks / norms


def _another_mammal(read_as: str) -> bool:
    """Whether the classifier's class ("<id>;mammalia;carnivora;felidae;...")
    is a mammal and not a person, who may be read as an ape. One it cannot
    place in a family ("rodent") is a smudge, and says nothing."""
    kind = read_as.split(";")[1:4]
    return len(kind) == 3 and kind[0] == "mammalia" and kind[1] != "primates" and bool(kind[2])


def likeness(looks: np.ndarray, look: np.ndarray) -> float:
    """How much ``look`` resembles the closest of ``looks``; 1 is the same."""
    norm = float(np.linalg.norm(look))
    if looks.shape[1] != len(look) or not np.isfinite(norm) or norm == 0:
        return 0.0
    # einsum and not "@", as in pets.py: it stays on this thread.
    scores = np.einsum("ij,j->i", looks, np.asarray(look, dtype=np.float32) / norm)
    return float(np.sort(scores)[-NEAREST:].mean())


def is_person(person: float, pet: Optional[float], slack: float = 0.0) -> bool:
    """Whether a sighting is one of the people, by its likeness to them and
    to the closest of the camera's own dogs (None: it knows none)."""
    if pet is None:
        return person >= PERSON_LIKENESS_ALONE - slack
    return person >= PERSON_LIKENESS - slack and person >= pet - PET_MARGIN - slack


def could_be_person(person: float, pet: Optional[float]) -> bool:
    """Whether a sighting on the track of one of the people is another of them."""
    return is_person(person, pet, slack=UNSURE)


def animals_in_log(entries: Iterable[Any]) -> List[Dict[str, Any]]:
    """A saved log's accepted detections, without those that are people.

    The log keeps both: "accepted" is what the species model said, and a
    "person_recognized" entry for the same box what became of it.
    """
    entries = [e for e in entries if isinstance(e, dict) and isinstance(e.get("bbox"), list)]
    people = {(e.get("frame_idx"), tuple(e["bbox"])) for e in entries if e.get("event") == "person_recognized"}
    return [e for e in entries if e.get("event") == "accepted"
            and (e.get("frame_idx"), tuple(e["bbox"])) not in people]
