"""The archive as visits: who came, where and when.

A camera saves a new clip whenever it loses an animal for a moment, so a deer
that stays for half an hour is six clips. Nobody looks for clips; the pages
show visits, and call every animal by one name: its kind, or the household
dog's own. The whole list goes to the browser at once (1,400 visits are 40 kB
packed), which is what lets a search answer while it is being typed.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence
from urllib.parse import quote

from .species_names import FAMILY_RANK, UNIDENTIFIED_KIND, animal_kind, species_rank

# Clips of the same animal on the same camera are one visit while no more than
# this lies between the start of one and the start of the next.
SAME_VISIT_S = 600.0

_EPOCH = re.compile(r"^(\d{9,10})_")


def called(clip: dict, pets: Sequence[str] = ()) -> str:
    """Who a clip is of: the household's own dog by its name, any other animal
    by its kind."""
    return " and ".join(pets) if pets else clip.get("kind") or animal_kind(clip.get("raw_species") or "")


def group(clips: Iterable[dict], pets: Dict[str, list]) -> List[List[dict]]:
    """The visits, newest first, each the clips it was saved in, in order."""
    visits: List[List[dict]] = []
    last: Dict[tuple, List[dict]] = {}
    for clip in sorted(clips, key=lambda c: c["time"].timestamp()):
        key = (clip["camera"], called(clip, pets.get(clip["path"], ())))
        visit = last.get(key)
        if visit and clip["time"].timestamp() - visit[-1]["time"].timestamp() <= SAME_VISIT_S:
            visit.append(clip)
        else:
            last[key] = [clip]
            visits.append(last[key])
    visits.reverse()
    return visits


def picture_url(clip: dict, pictures: Dict[str, tuple]) -> Optional[str]:
    """Where a clip's large picture is; its small size has ``-s`` before the
    ``.jpg``. None while there is none."""
    match = _EPOCH.match(clip["filename"])
    known = pictures.get(match.group(1)) if match else None
    return f"/pictures/{quote(clip['camera'])}/{match.group(1)}.jpg?v={known[0]}" if known else None


def clip_entry(clip: dict, thumbnail: Optional[str], pictures: Dict[str, tuple], analysis: Optional[str]) -> dict:
    """One clip of a visit, as the page needs it: ``path``, ``time``, ``size``,
    and what there is of ``picture``, ``thumb`` and ``analysis``."""
    entry = {"path": clip["path"], "time": clip["time"].isoformat(), "size": clip["size"]}
    picture = picture_url(clip, pictures)
    if picture:
        entry["picture"] = picture
    if thumbnail:
        entry["thumb"] = thumbnail
    if analysis:
        entry["analysis"] = analysis
    return entry


def visit_entry(clips: Sequence[dict], entries: Sequence[dict], pets: Dict[str, list],
                pictures: Dict[str, tuple]) -> dict:
    """One visit: ``who``, ``camera``, its ``clips`` and which of them is
    ``best`` to show, and the closer ``species`` names the clips carry."""
    dogs = pets.get(clips[0]["path"], ())
    who = called(clips[0], dogs)
    visit = {"who": who, "camera": clips[0]["camera"], "clips": list(entries), "best": _best(clips, pictures, entries)}
    if dogs:
        visit["pet"] = True
    closer = sorted({c["species"] for c in clips if _says_more(c)} - {who})
    if closer and not dogs and who != UNIDENTIFIED_KIND:
        visit["species"] = closer
    return visit


def _says_more(clip: dict) -> bool:
    """Whether a clip's species is more than its kind: an Eastern Cottontail
    among the rabbits, a Robin among the birds, but no "Domestic Cat"."""
    raw = clip.get("raw_species") or ""
    rank = species_rank(raw)
    return (rank > FAMILY_RANK or (rank == FAMILY_RANK and not raw.lower().startswith("mammal"))
            ) and not clip["species"].startswith("Domestic ")


def _best(clips: Sequence[dict], pictures: Dict[str, tuple], entries: Sequence[dict]) -> int:
    """The clip that stands for a visit: the one with the best large picture,
    or one with any."""
    def worth(i: int) -> tuple:
        match = _EPOCH.match(clips[i]["filename"])
        known = pictures.get(match.group(1)) if match else None
        return (known is not None, known[1] if known else 0.0, "thumb" in entries[i], -i)
    return max(range(len(clips)), key=worth)
