"""Telling a rabbit from a deer by how both look on this camera.

One in eight of the clips jessDahuaBack filed as deer in three months shows a
night rabbit, and most of those 45 still come out as deer when they are added up
today (36, 2026-12-23): SpeciesNet reads a rabbit as a deer frame after frame.
Its votes cannot settle that, being the mistake. What it saw can: the numbers it
boils each picture down to before it picks a label (``Detection.look``, see
``pets.py``) lie nearer to this camera's other rabbits than to its deer.

So pictures of both are kept as looks, from clips somebody has checked
(``animaltracker animals learn``), and an animal the species model calls a deer
is compared with the two. Nothing else is ever questioned, no other animal is
named by it, and a camera that was not taught both goes by the species model.

Measured by replaying clips from one half of the archive with what was learnt
from the other, both ways round: 44 of the 45 are rabbits, all 93 clips that were
filed as rabbits still are, and none of 331 of deer became one. What it is taught
decides that. From rabbits the species model had recognised by itself it caught
only 30 of the 45, so some of those it had taken for deer must be among them, and
from 10 clips of deer instead of 20 it took one or two deer for rabbits.

They live in ``<storage_root>/animals/<camera>/{Deer,Rabbit}.npz``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .pets import Pet, _likeness, pets_for

# What each is called: the family's own label, as an old clip of one has it.
DEER = "mammalia_artiodactyla_cervidae"
RABBIT = "mammalia_lagomorpha_leporidae"
# Where the pictures are kept, and the command that takes them.
KEPT = "animals"
# Clips of each it takes to tell them apart well.
ENOUGH_CLIPS = 20
# The names they go by there.
NAMES: Dict[str, str] = {"Deer": DEER, "Rabbit": RABBIT}


@dataclass(frozen=True)
class Likeness:
    """How one sighting compares with the camera's own animals."""
    margin: float       # how much more it resembles the rabbits than the deer
    rabbit: float       # how much it resembles the rabbits at all


@dataclass(frozen=True)
class DeerAndRabbits:
    """Both animals as one camera sees them."""
    deer: Pet
    rabbit: Pet

    def compare(self, look: np.ndarray) -> Likeness:
        rabbit = self.rabbit.likeness(look)
        return Likeness(margin=rabbit - self.deer.likeness(look), rabbit=rabbit)

    def doubtful_clips(self) -> List[Tuple[str, str]]:
        """``(name, clip)`` of every clip they were learnt from that looks more
        like the other animal, going by the rest: most likely a wrong number."""
        doubtful = []
        for own, other in ((self.deer, self.rabbit), (self.rabbit, self.deer)):
            clips = np.asarray(own.clips)
            for clip in dict.fromkeys(own.clips):
                rest = own.looks[clips != clip]
                if len(rest) and np.median([_likeness(rest, look) - other.likeness(look)
                                            for look in own.looks[clips == clip]]) < 0:
                    doubtful.append((own.name, clip))
        return doubtful


def known_to(storage_root: Path, camera_id: Optional[str], model: Optional[str]) -> Optional[DeerAndRabbits]:
    """The deer and the rabbits ``camera_id`` knows, as ``model`` sees them;
    None unless it knows both. Never raises (``pets_for``)."""
    known = {p.name: p for p in pets_for(storage_root, camera_id, model, KEPT)}
    if not {"Deer", "Rabbit"} <= known.keys():
        return None
    return DeerAndRabbits(deer=known["Deer"], rabbit=known["Rabbit"])
