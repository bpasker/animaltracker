"""Where a clip's animal is, from the clip's own analysis.

The log keeps every box the analysis accepted, about four looks a second. Two
things are read from it: the sightings that would make a good picture of the
animal the clip is named for, and its path through the picture, which the
visit page's video follows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .hand_names import named_in_log
from .key_frames import CUT_OFF, EDGE_MARGIN, SURENESS_POWER
from .people import animals_in_log
from .species_names import animal_kind

Box = Tuple[float, float, float, float]

# Sightings of one animal are strung together from frame to frame. A box
# further off than this many of the animal's own sizes, and as many again for
# every second in between, is somebody else...
REACH, REACH_PER_S = 1.5, 4.0
# ...unless nothing nearer turned up for this long.
LOST_AFTER_S = 3.0
# The path is a mean over about this long, or the picture would shake with
# every box.
SMOOTH_S = 0.5


@dataclass(frozen=True)
class Sighting:
    frame: int
    box: Box
    confidence: float
    species: str

    @property
    def centre(self) -> Tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2

    @property
    def size(self) -> float:
        """The longer side, in pixels."""
        return max(self.box[2] - self.box[0], self.box[3] - self.box[1])


def frame_size(log: dict) -> Tuple[int, int]:
    """``(width, height)`` of the clip's picture; zeros when the log has none."""
    video = log.get("video") if isinstance(log.get("video"), dict) else {}
    try:
        return int(video.get("width") or 0), int(video.get("height") or 0)
    except (TypeError, ValueError):
        return 0, 0


def sightings_in(log: dict) -> List[Sighting]:
    """Every accepted sighting of an animal, people left out, in order."""
    found = []
    for entry in animals_in_log(log.get("log_entries") or []):
        try:
            x1, y1, x2, y2 = (float(v) for v in entry["bbox"][:4])
            seen = Sighting(int(entry["frame_idx"]), (x1, y1, x2, y2), float(entry.get("confidence") or 0),
                            str(entry.get("species") or ""))
        except (KeyError, TypeError, ValueError):
            continue
        if x2 > x1 and y2 > y1 and seen.frame >= 0:
            found.append(seen)
    return sorted(found, key=lambda s: s.frame)


def own_sightings(log: dict, label: str) -> List[Sighting]:
    """The sightings of the animal the clip is named for: a raccoon's, in a
    clip the dog is in as well. All of them where none carries that name, as
    in a clip of the dog, which the species model may call anything."""
    named = named_in_log(log)
    kind = animal_kind(named["was"] if named else label)
    every = sightings_in(log)
    return [s for s in every if animal_kind(s.species) == kind] or every


def worth(sighting: Sighting, width: int, height: int) -> float:
    """How good a picture a sighting is likely to make, before anybody has
    looked at how sharp it is: ``key_frames.score`` without the blur."""
    x1, y1, x2, y2 = sighting.box
    if width and height:
        margin = max(2.0, EDGE_MARGIN * max(width, height))
        sides = (x1 <= margin) + (y1 <= margin) + (x2 >= width - margin) + (y2 >= height - margin)
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
    else:
        sides = 0
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return max(0.0, sighting.confidence) ** SURENESS_POWER * math.sqrt(area) * CUT_OFF ** sides


def best_sightings(log: dict, label: str, most: int, apart: int) -> List[Sighting]:
    """The sightings most likely to make a good picture of the clip's animal,
    best first, no two within ``apart`` frames of each other."""
    width, height = frame_size(log)
    ranked = sorted(own_sightings(log, label), key=lambda s: (-worth(s, width, height), s.frame))
    kept: List[Sighting] = []
    for sighting in ranked:
        if len(kept) >= most:
            break
        if worth(sighting, width, height) > 0 and all(abs(sighting.frame - k.frame) >= apart for k in kept):
            kept.append(sighting)
    return kept


def path_of(log: dict, label: str) -> Optional[dict]:
    """The way the clip's animal goes, for a picture that follows it:
    ``{width, height, size, points: [[seconds, x, y], ...]}`` in the video's
    own pixels; None when the log has no sighting or no frame size."""
    width, height = frame_size(log)
    fps = _fps(log)
    own = own_sightings(log, label)
    if not own or not width or not height or not fps:
        return None
    best = max(own, key=lambda s: worth(s, width, height))
    chain = _follow(best, sightings_in(log), fps)
    points = _smoothed([(s.frame / fps, *s.centre) for s in chain])
    sizes = sorted(s.size for s in chain)
    return {
        "width": width, "height": height,
        "size": round(sizes[int(len(sizes) * 0.7)]),
        "points": [[round(t, 2), round(x), round(y)] for t, x, y in points],
    }


def _fps(log: dict) -> float:
    video = log.get("video") if isinstance(log.get("video"), dict) else {}
    try:
        fps = float(video.get("fps") or 0)
    except (TypeError, ValueError):
        return 0.0
    return fps if math.isfinite(fps) and fps > 0 else 0.0


def _follow(best: Sighting, every: Sequence[Sighting], fps: float) -> List[Sighting]:
    """``best`` and what is most likely the same animal on the other frames."""
    frames: dict = {}
    for sighting in every:
        frames.setdefault(sighting.frame, []).append(sighting)
    times = sorted(frames)
    at = times.index(best.frame)

    def walk(order: Sequence[int]) -> List[Sighting]:
        here, found = best, []
        for frame in order:
            nearest = min(frames[frame], key=lambda s: math.dist(s.centre, here.centre))
            gap = abs(frame - here.frame) / fps
            reach = max(nearest.size, here.size) * (REACH + REACH_PER_S * gap)
            if math.dist(nearest.centre, here.centre) <= reach or gap > LOST_AFTER_S:
                found.append(nearest)
                here = nearest
        return found

    return list(reversed(walk(list(reversed(times[:at]))))) + [best] + walk(times[at + 1:])


def _smoothed(points: Sequence[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
    out = []
    for t, _, _ in points:
        total = x = y = 0.0
        for other, ox, oy in points:
            if abs(other - t) > 4 * SMOOTH_S:
                continue
            weight = math.exp(-((other - t) ** 2) / (2 * SMOOTH_S ** 2))
            total, x, y = total + weight, x + weight * ox, y + weight * oy
        out.append((t, x / total, y / total))
    return out
