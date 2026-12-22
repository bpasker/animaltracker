"""One visit for the yard page: the animal of a clip, cut out of it.

The yard (``yard.py``) shows everybody who came on a day in one picture of the
yard, all at once. For that each clip is boiled down to its best few seconds:
the animal is followed frame by frame, cut out in a small window that moves
with it, and written as a short film with the picture in the upper half and
how much of each pixel is animal in the lower half (the *strip*). Beside it go
the numbers the page draws with: where the animal was at each frame, how dark
that place is, and its way through the whole clip.

The species model looks at two frames a second, so its boxes alone would make
the animal jump. What is between them is followed by comparing each frame with
the *empty yard*: the clip's own background, the middle value of some thirty
frames spread over it, without the places where something was detected.

All positions are given in *yard units*: the camera's picture taken as 2688
wide whatever its resolution, less a strip along the top where cameras write
their clock. So one set of sizes fits every camera, here and on the page.

Everything here is slow and runs in a process of its own (``yard.py``).
"""
from __future__ import annotations

import logging
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .people import animals_in_log
from .yard import FPS, WIDE

LOGGER = logging.getLogger(__name__)

# Bump when a visit made today would come out different; the old ones are
# made again.
VISIT_VERSION = 1

TOP_SHARE = 150 / 1520          # of the height, off the top: the camera's clock
CELL_W, CELL_H = 480, 320       # one animal's window, in pixels of the strip
LONGEST_S, SHORTEST_S = 17.0, 3.0
# A stay longer than this is followed only where it is seen best: a minute of
# video takes about a minute to go through.
FOLLOW_AT_MOST_S = 70.0
# At least this share of the shown frames must hold the animal by its movement
# against the empty yard. A garden ornament taken for a deer never does.
FOLLOWED_ENOUGH = 0.5

_SMALL_W = 672                  # the size frames are compared at
_CHANGED = 13                   # grey levels a pixel must differ by to be "something"
_LUMA = np.float32([.114, .587, .299])     # of a BGR pixel

Box = Tuple[float, float, float, float]


class NoVisit(Exception):
    """This clip has nothing the yard could show; the message says why."""


@dataclass(frozen=True)
class Sighting:
    """One detection: seconds into the clip, how sure, and where (pixels)."""
    t: float
    sure: float
    box: Box


# --- reading a clip -------------------------------------------------------

class Clip:
    """A clip file: its size and rate, and its frames by time."""

    def __init__(self, path) -> None:
        self.path = str(path)
        cap = cv2.VideoCapture(self.path)
        try:
            if not cap.isOpened():
                raise NoVisit("the clip could not be opened")
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
            self.total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        if self.width < 320 or self.height < 240 or not 1 <= self.fps <= 120 or self.total < 10:
            raise NoVisit(f"not a clip to work with ({self.width}x{self.height}, "
                          f"{self.fps:.1f} fps, {self.total} frames)")
        self.seconds = self.total / self.fps
        self.unit = WIDE / self.width                   # yard units to a pixel
        self.top = int(round(self.height * TOP_SHARE))  # pixels cut off the top

    def between(self, t0: float, t1: float, most_fps: float = 22.0) -> Iterator[Tuple[int, float, np.ndarray]]:
        """``(number, seconds, frame)`` from t0 to t1, thinned to ``most_fps``."""
        step = max(1, int(math.ceil(self.fps / most_fps)))
        first = max(0, int(t0 * self.fps))
        first -= first % step
        cap = cv2.VideoCapture(self.path)
        try:
            if first:
                cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            index = first
            while index / self.fps <= t1 and cap.grab():
                if index % step == 0:
                    ok, image = cap.retrieve()
                    if ok:
                        yield index, index / self.fps, image
                index += 1
        finally:
            cap.release()

    def at(self, times: Sequence[float]) -> List[Tuple[float, np.ndarray]]:
        """The frames at some moments; those that cannot be read are left out."""
        cap = cv2.VideoCapture(self.path)
        got = []
        try:
            for t in sorted(times):
                index = min(self.total - 2, max(0, int(t * self.fps)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = cap.read()
                if ok:
                    got.append((index / self.fps, image))
        finally:
            cap.release()
        return got


# --- what the analysis knows ----------------------------------------------

def sightings_in(log: dict, clip: Clip) -> List[Sighting]:
    """The animals the analysis accepted, in order."""
    found = []
    for entry in animals_in_log(log.get("log_entries") or []):
        box = entry.get("bbox")
        if box and isinstance(entry.get("frame_idx"), int):
            found.append(Sighting(entry["frame_idx"] / clip.fps, float(entry.get("confidence") or 0),
                                  tuple(float(v) for v in box)))
    return sorted(found, key=lambda s: s.t)


def people_in(log: dict, clip: Clip) -> List[Sighting]:
    """Where the analysis saw people: by the detector, or by their looks."""
    found = []
    for entry in log.get("log_entries") or []:
        if not isinstance(entry, dict) or not entry.get("bbox"):
            continue
        event, species = entry.get("event"), str(entry.get("species") or "")
        if event == "person_recognized" or (event == "detector_filtered" and species in ("person", "human")):
            found.append(Sighting(entry["frame_idx"] / clip.fps, float(entry.get("confidence") or 0),
                                  tuple(float(v) for v in entry["bbox"])))
    return found


def _size(box) -> float:
    return math.sqrt(max(1.0, box[2] - box[0]) * max(1.0, box[3] - box[1]))


def main_path(seen: Sequence[Sighting], width: int) -> List[Sighting]:
    """One animal's sightings: at most one a frame, the way that holds together.

    A clip may hold two deer, or a squirrel beside the dog. The way through all
    the boxes with the least jumping, the bigger and surer ones preferred, is
    the one shown.
    """
    frames: Dict[float, List[Sighting]] = {}
    for s in seen:
        frames.setdefault(s.t, []).append(s)
    times = sorted(frames)
    cost: List[List[float]] = []
    came: List[List[int]] = []
    for i, t in enumerate(times):
        costs, froms = [], []
        for s in frames[t]:
            own = -math.log(max(s.sure, .05) * _size(s.box) + 1e-3)
            if i == 0:
                costs.append(own)
                froms.append(-1)
                continue
            gap = max(1.0, t - times[i - 1])
            x, y = (s.box[0] + s.box[2]) / 2, (s.box[1] + s.box[3]) / 2
            ways = [cost[-1][j] + 6 * math.hypot(x - (p.box[0] + p.box[2]) / 2, y - (p.box[1] + p.box[3]) / 2)
                    / width / gap for j, p in enumerate(frames[times[i - 1]])]
            j = int(np.argmin(ways))
            costs.append(ways[j] + own)
            froms.append(j)
        cost.append(costs)
        came.append(froms)
    j = int(np.argmin(cost[-1]))
    way = []
    for i in range(len(times) - 1, -1, -1):
        way.append(frames[times[i]][j])
        j = came[i][j]
    way.reverse()
    # A lone box far off its neighbours, there and back, is something else.
    kept = []
    for i, s in enumerate(way):
        if 0 < i < len(way) - 1 and way[i + 1].t - way[i - 1].t < 3:
            a, b = way[i - 1].box, way[i + 1].box
            reach = 2.5 * max(_size(a), _size(b), _size(s.box))
            away = min(math.hypot((s.box[0] + s.box[2] - o[0] - o[2]) / 2, (s.box[1] + s.box[3] - o[1] - o[3]) / 2)
                       for o in (a, b))
            apart = math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
            if away > reach and apart < away / 2:
                continue
        kept.append(s)
    return kept


def _gaps(times: np.ndarray, t: float) -> float:
    return float(np.abs(times - t).min())


def _boxes_at(way: Sequence[Sighting], ts: np.ndarray) -> np.ndarray:
    """The animal's box at each time, in between its sightings as a straight line."""
    at = np.array([s.t for s in way])
    boxes = np.array([s.box for s in way], float)
    return np.stack([np.interp(ts, at, boxes[:, m]) for m in range(4)], 1)


# --- the empty yard -------------------------------------------------------

def empty_yard(clip: Clip, moving: Sequence[Sighting], frames: int = 27) -> np.ndarray:
    """The clip's background: every pixel's middle value over frames spread
    across it, leaving out the places where something was detected.

    The plain middle value has the animal in it when it sat somewhere for half
    the clip, and then it is a ghost when it is there and a hole when it is
    not. So the frames before the first sighting and after the last are asked
    more often, and near a sighting the boxes are not looked at.
    """
    first, last = min(s.t for s in moving), max(s.t for s in moving)
    times = list(np.linspace(.15, clip.seconds - .3, frames))
    if first > 1.5:
        times += list(np.linspace(.3, first - .8, 6))
    if clip.seconds - last > 2:
        times += list(np.linspace(last + 1.2, clip.seconds - .4, 4))
    got = clip.at(times)
    if len(got) < 9:
        raise NoVisit(f"only {len(got)} frames could be read")
    stack = np.stack([image for _, image in got])
    hidden: List[List[Tuple[int, int, int, int]]] = []
    for t, _ in got:
        near = []
        for s in moving:
            if abs(s.t - t) < .9:
                x0, y0, x1, y1 = s.box
                pad = .3 * max(x1 - x0, y1 - y0) + 12
                near.append((max(0, int(x0 - pad)), max(0, int(y0 - pad)),
                             min(clip.width, int(x1 + pad)), min(clip.height, int(y1 + pad))))
        hidden.append(near)
    out = np.empty(stack.shape[1:], np.uint8)
    rows = 64
    for y in range(0, clip.height, rows):
        band = stack[:, y:y + rows]
        out[y:y + rows] = np.median(band, 0).astype(np.uint8)
        touched = [(x0, x1) for near in hidden for x0, y0, x1, y1 in near if y0 < y + rows and y1 > y]
        if not touched:
            continue
        left, right = min(a for a, _ in touched), max(b for _, b in touched)
        part = band[:, :, left:right].astype(np.float32)
        for n, near in enumerate(hidden):
            for x0, y0, x1, y1 in near:
                a, b = max(y0, y) - y, min(y1, y + rows) - y
                if b > a:
                    part[n, a:b, max(0, x0 - left):max(0, x1 - left)] = np.nan
        seen = (~np.isnan(part[..., 0])).sum(0) >= 3        # two frames are no middle
        with np.errstate(all="ignore"):
            middle = _nanmedian(part)
        patch = out[y:y + rows, left:right]
        patch[seen] = np.clip(middle[seen], 0, 255).astype(np.uint8)
    return out


def _nanmedian(part: np.ndarray) -> np.ndarray:
    """``np.nanmedian(part, 0)`` for all-or-nothing pixels, without its warnings."""
    ordered = np.sort(part, 0)                              # NaN sorts last
    count = np.maximum((~np.isnan(part[..., 0])).sum(0), 1)
    low, high = (count - 1) // 2, count // 2
    pick = lambda at: np.take_along_axis(ordered, at[None, :, :, None], 0)[0]
    return (pick(low) + pick(high)) / 2


def is_infrared(yard: np.ndarray) -> bool:
    """A picture without colour: the camera was on its night light."""
    small = cv2.resize(yard, (336, 190), interpolation=cv2.INTER_AREA).astype(np.int16)
    return float(np.abs(small[..., 0] - small[..., 2]).mean() + np.abs(small[..., 1] - small[..., 2]).mean()) < 5.0


def colour_gain(yard: np.ndarray) -> List[float]:
    """R, G, B factors that take half of the camera's colour cast off the ground."""
    middle = np.median(yard[int(yard.shape[0] * .66):].reshape(-1, 3), 0).astype(np.float32)
    middle = np.maximum(middle, 1)
    return [float(v) for v in (1 + (middle.mean() / middle - 1) * .5)[::-1]]


# --- following the animal -------------------------------------------------

@dataclass
class Step:
    """What one frame shows of the animal."""
    index: int
    t: float
    gap: float                  # seconds to the nearest sighting
    expected: np.ndarray        # the box in between the sightings
    found: Optional[np.ndarray]  # the box of what differs from the empty yard
    strength: float
    light: np.ndarray           # how much brighter the whole frame is than the empty yard


def follow(clip: Clip, way: Sequence[Sighting], yard: np.ndarray, t0: float, t1: float) -> List[Step]:
    """The animal in every frame from t0 to t1."""
    scale = clip.width / _SMALL_W
    size = (_SMALL_W, int(round(clip.height / scale)))
    small = lambda image: cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    empty = small(yard)
    top = int(math.ceil(clip.top / scale))
    unit = WIDE / clip.width
    at = np.array([s.t for s in way])
    steps: List[Step] = []
    last: Optional[np.ndarray] = None
    strengths: List[float] = []
    for index, t, image in clip.between(t0, t1):
        frame = small(image)
        apart = frame - empty
        light = np.median(apart[::3, ::3].reshape(-1, 3), 0)
        differs = cv2.GaussianBlur(np.abs(apart - light).max(2), (0, 0), 1.4)
        differs[:top] = 0
        changed = cv2.morphologyEx((differs > _CHANGED).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, labels, stats, centres = cv2.connectedComponentsWithStats(changed)
        gap = _gaps(at, t)
        expected = _boxes_at(way, np.array([t]))[0]
        w, h = expected[2] - expected[0], expected[3] - expected[1]
        area = w * h / scale / scale

        def look(reach: float, x: float, y: float, least: float = 0):
            best = None
            for z in range(1, count):
                left, up, across, down, pixels = stats[z]
                if pixels < max(6, area * .12) or pixels > area * 4:
                    continue
                away = math.hypot(centres[z][0] * scale - x, centres[z][1] * scale - y)
                if away > reach:
                    continue
                part = labels[up:up + down, left:left + across] == z
                strength = float((differs[up:up + down, left:left + across] * part).sum())
                if strength < least:
                    continue
                score = strength * math.exp(-(away / reach) ** 2)
                if best is None or score > best[0]:
                    best = (score, np.array([left, up, left + across, up + down], float) * scale, strength)
            return best

        hit = look(max(w, h) * .55 + min(420, gap * 150) / unit,
                   (expected[0] + expected[2]) / 2, (expected[1] + expected[3]) / 2)
        if hit is None and last is not None and strengths:
            # It ran on while the camera dropped frames.
            hit = look(460 / unit, (last[0] + last[2]) / 2, (last[1] + last[3]) / 2, .45 * float(np.median(strengths)))
        if hit:
            last = hit[1]
            strengths.append(hit[2])
        steps.append(Step(index, t, gap, expected, hit[1] if hit else None, hit[2] if hit else 0.0, light))
    return steps


def busy_minute(way: Sequence[Sighting], t0: float, t1: float) -> Tuple[float, float]:
    """The stretch of a long stay with the most and biggest sightings."""
    if t1 - t0 <= FOLLOW_AT_MOST_S:
        return t0, t1
    big = max(1.0, float(np.percentile([_size(s.box) for s in way], 80)))
    worth = lambda a: sum(s.sure * min(1, _size(s.box) / big) for s in way if a <= s.t <= a + FOLLOW_AT_MOST_S)
    start = max(np.arange(t0, t1 - FOLLOW_AT_MOST_S + 1, 2.0), key=worth)
    return float(start), float(start + FOLLOW_AT_MOST_S)


def best_stretch(steps: Sequence[Step], people: Sequence[Sighting], clip: Clip) -> Tuple[float, float]:
    """The seconds worth showing: the animal followed, close, moving, alone.

    Every frame gets a mark, good or bad, and the stretch with the highest sum
    wins, between SHORTEST_S and LONGEST_S long. So it stops where the animal
    is lost and reaches over a short gap only for something better behind it.
    """
    sizes = [_size(s.found if s.gap > .3 and s.found is not None else s.expected) for s in steps]
    big = max(1.0, float(np.percentile(sizes, 80)))
    beside = np.array([p.t for p in people]) if people else None
    marks = np.zeros(len(steps))
    edge = clip.width * .004
    for i, s in enumerate(steps):
        if s.found is None and s.gap > .45:
            marks[i] = -.8
            continue
        size = min(1.0, sizes[i] / big)
        box = s.expected if s.gap <= .3 or s.found is None else s.found
        mark = (size if s.gap < 1 else .5 * size) + .1
        if s.found is None:
            mark *= .4
        if box[0] < edge or box[2] > clip.width - edge or box[3] > clip.height - edge:
            mark *= .6
        j = max(0, i - 8)
        if i > j and s.t - steps[j].t < 1.5:
            before = steps[j].expected
            speed = math.hypot(s.expected[0] + s.expected[2] - before[0] - before[2],
                               s.expected[1] + s.expected[3] - before[1] - before[3]) / 2 / max(.1, s.t - steps[j].t)
            mark += .35 * min(1.0, speed / (.6 * sizes[i]))
        if beside is not None:
            for p in (people[k] for k in np.flatnonzero(np.abs(beside - s.t) < .7)):
                pad = 40 / clip.unit
                if (p.box[0] - pad < box[2] and p.box[2] + pad > box[0]
                        and p.box[1] - pad < box[3] and p.box[3] + pad > box[1]):
                    mark = -1.0
                    break
        marks[i] = mark
    total = np.r_[0, np.cumsum(marks)]
    ts = np.array([s.t for s in steps])
    best = None
    for i in range(0, len(steps), 3):
        near, far = np.searchsorted(ts, [ts[i] + SHORTEST_S, ts[i] + LONGEST_S])
        if near >= len(steps):
            break
        ends = np.arange(near, min(far, len(steps)), 2)
        if not len(ends):
            ends = np.array([near])
        sums = total[ends + 1] - total[i]
        k = int(np.argmax(sums))
        if best is None or sums[k] > best[0] + 1e-6:
            best = (float(sums[k]), float(ts[i]), float(ts[ends[k]]))
    if best is None:
        raise NoVisit("too short a stay")
    if best[0] <= 0:
        raise NoVisit("never seen well enough")
    return best[1], best[2]


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    n = max(1, int(3 * sigma))
    k = np.exp(-.5 * (np.arange(-n, n + 1) / max(sigma, 1e-3)) ** 2)
    return np.convolve(np.pad(values, n, "edge"), k / k.sum(), "valid")


@dataclass
class Course:
    """The animal's way through the shown seconds, one row for every film frame."""
    start: float
    frames: np.ndarray          # the clip's frame numbers
    middle: np.ndarray          # x, y, width, height, smoothed: what the page's light follows
    reach: np.ndarray           # the box nothing of the animal is outside of
    left: np.ndarray            # where the window is cut, in pixels
    up: np.ndarray
    window: Tuple[int, int]     # its size, in pixels
    light: np.ndarray
    sure: np.ndarray            # whether a sighting is near enough to trust the box


def course(clip: Clip, steps: Sequence[Step], a: float, b: float) -> Course:
    """Smooth what was followed and lay a window over it that never cuts the animal."""
    ts = np.array([s.t for s in steps])
    rate = (len(ts) - 1) / (ts[-1] - ts[0])
    rows, reaches = [], []
    for s in steps:
        width = s.expected[2] - s.expected[0]
        row = s.expected
        if s.found is not None and s.gap > .3 and s.found[2] - s.found[0] < 1.8 * width:
            row = s.found
        elif s.found is None and s.gap > .3:
            row = None
        rows.append(row)
        if s.found is None:
            reaches.append(None if row is None else s.expected)
        elif s.gap < .25:
            reaches.append(np.r_[np.minimum(s.found[:2], s.expected[:2]), np.maximum(s.found[2:], s.expected[2:])])
        else:
            reaches.append(s.found)

    def filled(values):
        known = [i for i, v in enumerate(values) if v is not None]
        if not known:
            raise NoVisit("could not be followed")
        return np.stack([np.interp(ts, ts[known], [values[i][m] for i in known]) for m in range(4)], 1)

    rows, reaches = filled(rows), filled(reaches)
    cx, cy = (rows[:, 0] + rows[:, 2]) / 2, (rows[:, 1] + rows[:, 3]) / 2
    # Where the camera dropped frames the animal jumps, and its light with it.
    jumps = float(np.abs(np.diff(cx)).max(initial=0)) * clip.unit > 70
    quick = (.09 if jumps else .26) * rate
    middle = np.stack([_smooth(cx, quick), _smooth(cy, quick),
                       _smooth(rows[:, 2] - rows[:, 0], .7 * rate), _smooth(rows[:, 3] - rows[:, 1], .7 * rate)], 1)
    reach = np.stack([_smooth(reaches[:, m], (.05 if jumps else .12) * rate) for m in range(4)], 1)
    reach[:, :2] = np.minimum(reach[:, :2], reaches[:, :2])
    reach[:, 2:] = np.maximum(reach[:, 2:], reaches[:, 2:])

    # Begin and end on the animal, three frames running.
    hit = [s.found is not None for s in steps]
    begins = [i for i in range(len(hit) - 2) if hit[i] and hit[i + 1] and hit[i + 2] and ts[i] >= a]
    ends = [i for i in range(2, len(hit)) if hit[i] and hit[i - 1] and hit[i - 2] and ts[i] <= b]
    if begins:
        a = max(a, float(ts[begins[0]]))
    if ends:
        b = min(b, float(ts[ends[-1]]))
    count = int(round((b - a) * FPS))
    if count < SHORTEST_S * FPS:
        raise NoVisit(f"followed for only {max(0.0, b - a):.1f} s")
    t = a + np.arange(count) / FPS
    near = np.array([int(np.argmin(np.abs(ts - x))) for x in t])
    held = np.mean([hit[i] for i in near])
    if held < FOLLOWED_ENOUGH:
        raise NoVisit(f"followed on only {held:.0%} of the frames")

    box = reach[near]
    room, most_w, most_h = 44 / clip.unit, 860 / clip.unit, 600 / clip.unit
    w = min(most_w, np.percentile(box[:, 2] - box[:, 0], 98) + room)
    h = min(most_h, np.percentile(box[:, 3] - box[:, 1], 98) + room)
    shrink = min(1.0, CELL_W / w, CELL_H / h, )
    w, h = int(round(CELL_W / shrink)), int(round(CELL_H / shrink))
    w, h = min(w, clip.width), min(h, clip.height - clip.top)
    left = np.clip((box[:, 0] + box[:, 2]) / 2 - w / 2, 0, clip.width - w).round().astype(int)
    up = np.clip((box[:, 1] + box[:, 3]) / 2 - h / 2, clip.top, clip.height - h).round().astype(int)
    return Course(
        start=a, frames=np.array([steps[i].index for i in near]),
        middle=np.stack([np.interp(t, ts, middle[:, m]) for m in range(4)], 1), reach=box,
        left=left, up=up, window=(w, h), light=np.array([steps[i].light for i in near]),
        sure=np.array([steps[i].gap < .4 for i in near]),
    )


# --- cutting it out -------------------------------------------------------

def cut(image: np.ndarray, yard: np.ndarray, light: np.ndarray, corner: Tuple[int, int],
        reach: np.ndarray, sure: bool, unit: float) -> Tuple[np.ndarray, np.ndarray]:
    """One window of a frame, and how much of each of its pixels is animal (0..1).

    The page paints the window over the same empty yard in the same light, so
    what is around the animal does not show: the cut is made generously, holes
    in it are filled, and where the animal is known to be and does not stand
    out (a dark one under a bush) its box goes in as a soft oval.
    """
    x, y = corner
    h, w = image.shape[:2]
    if np.abs(light).max() < 14:            # the camera brightened as it came near
        image = np.clip(image.astype(np.float32) - light, 0, 255)
    image = image.astype(np.float32)
    differs = cv2.GaussianBlur(np.abs(image - yard).max(2), (0, 0), max(.8, 2.0 / unit))
    odd = lambda v: max(3, int(round(v / unit)) | 1)
    core = cv2.morphologyEx((differs > 16).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((odd(9), odd(9)), np.uint8))
    x0, y0, x1, y1 = reach - np.array([x, y, x, y])
    outlines, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros((h, w), np.uint8)
    for outline in outlines:
        left, up, across, down = cv2.boundingRect(outline)
        if left < x1 and left + across > x0 and up < y1 and up + down > y0:
            cv2.drawContours(solid, [outline], -1, 255, cv2.FILLED)
    solid = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(13), odd(13))))
    mask = cv2.GaussianBlur(solid.astype(np.float32) / 255, (0, 0), max(.8, 3.2 / unit))
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    away = np.hypot(np.maximum(np.maximum(x0 - gx, gx - x1), 0), np.maximum(np.maximum(y0 - gy, gy - y1), 0)) * unit
    mask *= np.clip(1 - (away - 6) / 16, 0, 1)
    if sure and mask.sum() < .12 * (x1 - x0) * (y1 - y0):
        far = np.hypot((gx - (x0 + x1) / 2) / max(1, (x1 - x0) / 2), (gy - (y0 + y1) / 2) / max(1, (y1 - y0) / 2))
        mask = np.maximum(mask, np.clip((1.15 - far) / .3, 0, 1))
    return image, mask


def strip_frame(window: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """A film frame: the window above, its mask below.

    Away from the animal the window is flattened, because nobody will see it
    and grass moving in the wind would take most of the film's bytes.
    """
    if window.shape[:2] != (CELL_H, CELL_W):
        how = cv2.INTER_AREA if window.shape[1] > CELL_W else cv2.INTER_CUBIC
        window = cv2.resize(window, (CELL_W, CELL_H), interpolation=how)
        mask = cv2.resize(mask, (CELL_W, CELL_H), interpolation=cv2.INTER_LINEAR if how == cv2.INTER_CUBIC else how)
    near = cv2.GaussianBlur((cv2.dilate(mask, np.ones((15, 15))) > .02).astype(np.float32), (0, 0), 5)
    near = np.clip(near * 1.2, 0, 1)[..., None]
    flat = cv2.resize(cv2.resize(window, (12, 8), interpolation=cv2.INTER_AREA), (CELL_W, CELL_H),
                      interpolation=cv2.INTER_CUBIC)
    out = np.empty((CELL_H * 2, CELL_W, 3), np.uint8)
    out[:CELL_H] = np.clip(window * near + flat * (1 - near), 0, 255)
    out[CELL_H:] = np.clip(mask * 255, 0, 255).astype(np.uint8)[..., None]
    return out


class Film:
    """Writes frames to an H.264 file through ffmpeg.

    A key frame every ``every`` frames, because the page drags the film back
    and forth under a finger; the colours are tagged, or Safari and Chrome
    each guess.
    """

    def __init__(self, path: Path, width: int, height: int, *, crf: int, every: int = 5, preset: str = "medium"):
        self.path = Path(path)
        self.part = self.path.with_name(f".{self.path.name}.part.mp4")
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-an",
             "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
             "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-bf", "0",
             "-g", str(every), "-keyint_min", str(every), "-sc_threshold", "0", "-threads", "3",
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
             "-movflags", "+faststart", str(self.part)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def add(self, frame: np.ndarray) -> None:
        try:
            self.proc.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError) as err:
            raise RuntimeError(f"ffmpeg stopped: {self._said()}") from err

    def _said(self) -> str:
        try:
            _, said = self.proc.communicate(timeout=20)
        except (subprocess.TimeoutExpired, ValueError, OSError):
            self.proc.kill()
            return "no word from it"
        return (said or b"").decode("utf-8", "replace").strip()[-300:]

    def close(self) -> None:
        """Finish the file and move it to its name; raises if it is no good."""
        said = self._said()
        if self.proc.returncode != 0 or not self.part.exists() or not self.part.stat().st_size:
            self.part.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg could not write {self.path.name}: {said}")
        self.part.replace(self.path)

    def abandon(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            self.proc.communicate(timeout=20)
        except (subprocess.TimeoutExpired, ValueError, OSError):
            pass
        self.part.unlink(missing_ok=True)


# --- one visit ------------------------------------------------------------

def _whole_way(clip: Clip, way: Sequence[Sighting], step: float = .25) -> dict:
    """The animal's way through the whole clip, four times a second, and the
    stretches it is there: for the page's "whole visit"."""
    t0 = max(0.0, way[0].t - .5)
    t1 = max(t0 + 1, min(clip.seconds - .2, way[-1].t + .8))
    fine = np.arange(t0 - 3, t1 + 3, .05)
    boxes = _boxes_at(way, fine)
    ts = np.arange(t0, t1 + step, step)
    take = lambda values, sigma: np.interp(ts, fine, _smooth(values, sigma / .05))
    runs: List[List[float]] = []
    for s in way:
        if runs and s.t - runs[-1][1] < 2.5:
            runs[-1][1] = s.t
        else:
            runs.append([s.t, s.t])
    whole = lambda values: [int(round(float(v))) for v in values]
    return dict(
        t0=round(t0, 2), t1=round(t1, 2),
        x=whole(take((boxes[:, 0] + boxes[:, 2]) / 2, .3) * clip.unit),
        y=whole((take((boxes[:, 1] + boxes[:, 3]) / 2, .35) - clip.top) * clip.unit),
        w=whole(take(boxes[:, 2] - boxes[:, 0], .9) * clip.unit),
        h=whole(take(boxes[:, 3] - boxes[:, 1], .9) * clip.unit),
        runs=[[round(a, 2), round(b, 2)] for a, b in runs])


def _night_light(clip: Clip, yard: np.ndarray, middle: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """How much light goes with a night visitor, frame by frame (the darker the
    spot the more), and how far the visit is turned down so that snow close to
    the camera's lamp does not glare: around the animal, and as a whole clip."""
    scale = clip.width / _SMALL_W
    grey = cv2.resize(cv2.cvtColor(yard, cv2.COLOR_BGR2GRAY), (_SMALL_W, int(round(clip.height / scale))),
                      interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    dim = cv2.GaussianBlur(grey, (0, 0), 70 / clip.unit / scale)
    rows, cols = grey.shape
    spots = [dim[int(np.clip(y / scale, 0, rows - 1)), int(np.clip(x / scale, 0, cols - 1))] for x, y in middle[:, :2]]
    moon = np.clip(.60 / np.maximum(.05, spots) - 1, .42, 1.7)
    gy, gx = np.mgrid[0:rows, 0:cols].astype(np.float32) * scale * clip.unit
    top = int(math.ceil(clip.top / scale))
    around, all_over = [], []
    for i in range(0, len(middle), max(1, len(middle) // 8)):
        x, y, w, h = middle[i] * clip.unit
        big = max(w, h)
        lit = lambda much: np.power(np.clip(grey * (1 + much * moon[i] * np.exp(
            -((gx - x) ** 2 + (gy - y) ** 2) / (150 + 1.5 * big) ** 2)), 0, 1), 1.85)
        near = np.hypot(gx - x, (gy - y) * 1.15) < 150 + .75 * big
        around.append(float(lit(1)[near].mean()) if near.any() else .1)
        all_over.append(float(np.percentile(lit(.7)[top:], 90)))
    return moon, float(np.clip(.50 / max(around), .6, 1)), float(np.clip(.56 / max(1e-3, np.mean(all_over)), .5, 1))


def make_visit(clip_path, log: dict, out: Path, name: str) -> dict:
    """Make ``<name>.strip.mp4``, ``.plate.jpg`` and ``.yard.jpg`` in ``out``;
    returns the visit's record. Raises NoVisit when there is nothing to show."""
    clip = Clip(clip_path)
    seen = sightings_in(log, clip)
    if not seen:
        raise NoVisit("no animal in the analysis")
    people = people_in(log, clip)
    way = main_path(seen, clip.width)
    yard = empty_yard(clip, [*seen, *people])
    t0, t1 = busy_minute(way, max(0.0, way[0].t - 1.2), min(clip.seconds - .1, way[-1].t + 1.5))
    steps = follow(clip, way, yard, t0, t1)
    if len(steps) < SHORTEST_S * 8:
        raise NoVisit(f"only {len(steps)} frames of it could be read")
    a, b = best_stretch(steps, people, clip)
    line = course(clip, steps, a, b)

    w, h = line.window
    film = Film(out / f"{name}.strip.mp4", CELL_W, CELL_H * 2, crf=14, every=15, preset="fast")
    spills, mass = [], []
    try:
        wanted: Dict[int, List[int]] = {}
        for i, index in enumerate(line.frames):
            wanted.setdefault(int(index), []).append(i)
        drawn = 0
        last = None
        for index, _, image in clip.between(line.frames[0] / clip.fps, line.frames[-1] / clip.fps + .01):
            for i in wanted.get(index, ()):
                x, y = int(line.left[i]), int(line.up[i])
                window, mask = cut(image[y:y + h, x:x + w], yard[y:y + h, x:x + w], line.light[i], (x, y),
                                   line.reach[i], bool(line.sure[i]), clip.unit)
                # Is the animal cut off by its own window (not by the picture)?
                spills.append(bool((x > 0 and mask[:, :4].sum() > 45 / clip.unit)
                                   or (x + w < clip.width and mask[:, -4:].sum() > 45 / clip.unit)))
                mass.append(float(mask.sum()) * clip.unit ** 2)
                last = strip_frame(window, mask)
                film.add(last)
                drawn += 1
        if drawn < len(line.frames) * .9:
            raise NoVisit(f"only {drawn} of {len(line.frames)} frames could be cut")
        for _ in range(len(line.frames) - drawn):
            film.add(last)
            spills.append(False)
            mass.append(0.0)
        film.close()
    except BaseException:
        film.abandon()
        raise

    # Take off up to 1.5 s at either end where it runs out of its window.
    first, stop = 0, len(spills)
    while first < 22 and any(spills[first:first + 4]):
        first += 1
    while len(spills) - stop < 22 and any(spills[max(0, stop - 4):stop]):
        stop -= 1
    if stop - first < SHORTEST_S * FPS:
        first, stop = 0, len(spills)

    pick = slice(first, stop)
    middle = line.middle[pick]
    night = is_infrared(yard)
    moon, ex, exw = _night_light(clip, yard, middle) if night else (np.full(len(middle), .42), 1.0, 1.0)
    unit = clip.unit
    tops = clip.top

    # The empty yard around its way, in its own light.
    lap = (150 + .75 * np.maximum(middle[:, 2], middle[:, 3]) * unit) * 1.5 / unit
    x0 = int(max(0, (middle[:, 0] - middle[:, 2] / 2 - lap).min()))
    x1 = int(min(clip.width, (middle[:, 0] + middle[:, 2] / 2 + lap).max()))
    y0 = int(max(tops, (middle[:, 1] - middle[:, 3] / 2 - lap).min()))
    y1 = int(min(clip.height, (middle[:, 1] + middle[:, 3] / 2 + lap).max()))
    plate = yard[y0:y1, x0:x1]
    shrink = min(1.0, 2150 / clip.width)
    if shrink < 1:
        plate = cv2.resize(plate, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    _write_jpeg(out / f"{name}.plate.jpg", plate, 88)
    _write_jpeg(out / f"{name}.yard.jpg", yard, 90)

    ints = lambda values: [int(round(float(v))) for v in values]
    held = [m > .3 * float(np.median(mass)) for m in mass[pick]]
    return dict(
        made=VISIT_VERSION, W=WIDE, H=int(round((clip.height - tops) * unit)), top=int(round(tops * unit)),
        night=int(night), gain=[round(v, 3) for v in colour_gain(yard)], ex=round(ex, 2), exw=round(exw, 2),
        a=round(line.start + first / FPS, 3), first=first, n=stop - first,
        pw=int(round(w * unit)), ph=int(round(h * unit)),
        x=ints(middle[:, 0] * unit), y=ints((middle[:, 1] - tops) * unit),
        w=ints(middle[:, 2] * unit), h=ints(middle[:, 3] * unit),
        ox=ints(line.left[pick] * unit), oy=ints((line.up[pick] - tops) * unit),
        m=[round(float(v), 2) for v in moon],
        crop=ints([x0 * unit, (y0 - tops) * unit, (x1 - x0) * unit, (y1 - y0) * unit]),
        whole=_whole_way(clip, way),
        held=round(float(np.mean(held)), 2), seconds=round(clip.seconds, 1), sightings=len(way),
        size=int(round(float(np.percentile(np.maximum(middle[:, 2], middle[:, 3]), 80)) * unit)),
    )


def _write_jpeg(path: Path, image: np.ndarray, quality: int) -> None:
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"could not write {path.name}")
    part = path.with_name(f".{path.name}.part")
    part.write_bytes(data.tobytes())
    part.replace(path)


# --- the ground everybody walks on ----------------------------------------

_LO = np.float32([13, 9, 7]) / 255          # BGR: bark black ...
_HI = np.float32([222, 212, 203]) / 255     # ... to moonlit silver


def night_ground(yards: Sequence[np.ndarray], infrared: bool) -> np.ndarray:
    """The yard at night, graded the way the page grades its visitors, for
    everybody to walk on. Several empty yards take out what one of them holds.

    Without a night picture (a camera nobody visits after dark) a day picture
    is turned down until it could be one.
    """
    middle = (np.median(np.stack(yards), 0) if len(yards) > 1 else yards[0]).astype(np.float32) / 255
    grey = (middle @ _LUMA)[..., None]
    lit = np.power(grey, 1.85)
    wide = cv2.GaussianBlur(lit[..., 0], (0, 0), 160 * middle.shape[1] / WIDE)
    level = .80 * np.clip(.27 / np.maximum(wide, .01), .70, 1) if infrared \
        else np.minimum(.55, .16 / np.maximum(wide, .01))
    out = np.clip((_LO + (_HI - _LO) * lit * level[..., None]) * 255, 0, 255).astype(np.uint8)
    return out[int(round(middle.shape[0] * TOP_SHARE)):]
