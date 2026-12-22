"""Which sighting of an animal makes the best picture of it.

A track's key frame is the clip's thumbnail, the photo on its alert and the
picture on its page. It used to be the sighting the classifier was surest of,
but of an animal seen well nearly every frame is read at 0.95 to 1.00, so the
choice among them was all but random: a squirrel from behind at half the size
of its side view, a deer with its head down, a dog half out of the frame
behind the camera's watermark, a close-up blurred by the dog's own motion.

A sighting is scored instead by

    confidence ** SURENESS_POWER
    x the size of the box (the square root of its area, in pixels)
    x CUT_OFF for every edge of the frame the box touches
    x min(1, detail / the track's median detail) ** BLUR_POWER

where ``detail`` is how sharp the box is as it is looked at: the variance of
its Laplacian once the box is scaled to ``PICTURE_SIZE``. Measured at the
box's own size a small box seemed sharper than a big one, because its edges
fill more of it; measured at one size, a motion blur and a far-off blob both
rank lowest.

Two things keep it from picking worse pictures than before, each found on
clips that went wrong without it. Busy surroundings are detail too: branches,
a tree trunk or the feeder's pole across a deer, and the leaves behind a
running rabbit, made those the sharpest boxes of their tracks. So detail only
ever counts against a sighting, never for it, and only against the same
animal's other sightings (a raccoon at night measures 3 to 80, a deer by day
600 to 5,000). And the classifier's doubt is what such pictures have in
common: with confidence squared, a rabbit blurred by its own running (0.68),
two raccoons in one box (0.93) and a ghostly white dog still won; cubed, a
0.91 has to be a third bigger than a 1.00 to win, which a side view often is
and the same deer a step further behind a bush is not.

Judged by eye on 92 tracks of 49 clips (2026-12-21): 39 key frames change,
about half of them clearly for the better and two slightly for the worse.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

try:
    import cv2
except ImportError:     # pragma: no cover - every install has it
    cv2 = None

LOGGER = logging.getLogger(__name__)

# The long side, in pixels, a box is scaled to before its sharpness is
# measured: about the size a key frame is looked at.
PICTURE_SIZE = 160
# How much the classifier's doubt counts against a picture (see above).
SURENESS_POWER = 3.0
# What a picture is worth for each edge of the frame its box touches: the
# animal goes on beyond it.
CUT_OFF = 0.7
# A box this close to an edge (a share of the frame's longer side, or two
# pixels) touches it.
EDGE_MARGIN = 0.005
# How much a picture blurrier than the track's median loses: at a quarter of
# the median detail, half its worth.
BLUR_POWER = 0.5
# A big box is shrunk to this many times PICTURE_SIZE before it is measured.
_COARSE = 4


@dataclass(frozen=True)
class Picture:
    """What a sighting's box looks like in its frame."""
    size: float         # square root of the box's area within the frame, px
    sides: int          # edges of the frame the box touches
    detail: float       # variance of the Laplacian at PICTURE_SIZE


def measure(frame: Optional[np.ndarray], bbox: Optional[Sequence[float]]) -> Optional[Picture]:
    """How ``bbox`` looks in ``frame``; None when there is nothing to measure.

    A fraction of a millisecond for a box of any size. Never raises: a picture
    that cannot be measured is no reason to lose a sighting.
    """
    if frame is None or not bbox or len(bbox) < 4 or cv2 is None:
        return None
    try:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        margin = max(2.0, EDGE_MARGIN * max(width, height))
        sides = (x1 <= margin) + (y1 <= margin) + (x2 >= width - margin) + (y2 >= height - margin)
        left, top = max(0, int(round(x1))), max(0, int(round(y1)))
        right, bottom = min(width, int(round(x2))), min(height, int(round(y2)))
        if right - left < 2 or bottom - top < 2:
            return Picture(size=0.0, sides=sides, detail=0.0)
        patch = frame[top:bottom, left:right]
        if max(patch.shape[:2]) > _COARSE * PICTURE_SIZE:
            # A box the size of the frame took 14 ms to measure. Shrunk to
            # four times the size first, the rounding to whole numbers there
            # is averaged away by the last step (about 0.1 of detail).
            coarse = _COARSE * PICTURE_SIZE / max(patch.shape[:2])
            patch = cv2.resize(patch, (max(1, round(patch.shape[1] * coarse)),
                                       max(1, round(patch.shape[0] * coarse))), interpolation=cv2.INTER_AREA)
        if patch.ndim == 3:
            patch = cv2.cvtColor(patch, cv2.COLOR_BGRA2GRAY if patch.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
        patch = patch.astype(np.float32)
        scale = PICTURE_SIZE / max(patch.shape)
        scaled = cv2.resize(
            patch,
            (max(1, round(patch.shape[1] * scale)), max(1, round(patch.shape[0] * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        detail = float(cv2.Laplacian(scaled, cv2.CV_32F).var())
        return Picture(size=math.sqrt((right - left) * (bottom - top)), sides=int(sides),
                       detail=detail if math.isfinite(detail) else 0.0)
    except Exception as e:  # noqa: BLE001 - see the docstring
        LOGGER.debug("Could not measure the picture in %s: %s", bbox, e)
        return None


def typical_detail(pictures: Sequence[Optional[Picture]]) -> float:
    """The median detail of these pictures, against which each one's blur is
    judged; 0 when none was measured."""
    details = sorted(p.detail for p in pictures if p is not None)
    if not details:
        return 0.0
    middle = len(details) // 2
    return details[middle] if len(details) % 2 else (details[middle - 1] + details[middle]) / 2


def score(confidence: float, picture: Optional[Picture], typical: float) -> float:
    """What a sighting is worth as its animal's picture; 0 when not measured.

    ``typical`` is the ``typical_detail`` of the same animal's sightings.
    """
    if picture is None:
        return 0.0
    blur = min(1.0, picture.detail / typical) ** BLUR_POWER if typical > 0 else 1.0
    return max(0.0, confidence) ** SURENESS_POWER * picture.size * CUT_OFF ** picture.sides * blur
