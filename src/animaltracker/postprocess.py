"""Post-processing module for improving clip classifications.

This module provides functionality to reanalyze saved video clips using
the detector to get more accurate species classifications and better
detection thumbnails.

This is the UNIFIED classification engine - both auto-processing after
clip save and manual reanalysis use this same module.
"""
from __future__ import annotations

import collections
import dataclasses
import functools
import itertools
import logging
import os
import re
import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Dict, Tuple

from .detector import BaseDetector, Detection, create_detector, cleanup_gpu_memory, NON_ANIMAL_REASON_PREFIX
from .hand_names import named_in_log
from .people import PERSON, PeopleSeen, could_be_person, is_person, likeness
from .pets import PET_SPECIES, closest, pets_for
from .rabbits import DEER, RABBIT, Likeness, known_to
from .storage import drop_directory_cache, write_json_atomically
from .tracker import ObjectTracker, TrackClassification, TrackInfo, create_tracker
from .species_names import (
    AMBIGUOUS_GENERA, FAMILY_RANK, could_be_domestic, family_label, get_common_name, labels_under,
    pick_species_by_lineage, species_lineage, species_matches, species_rank,
)

LOGGER = logging.getLogger(__name__)


def normalize_species_label(species: str) -> str:
    """A species label or a configured name as the exclusion lists compare
    them: lowercase, words joined by underscores."""
    return species.lower().replace(' ', '_').replace('-', '_').strip()


def species_matches_exclude(species: str, excludes: set) -> bool:
    """Whether ``species`` is one of the excluded species.

    ``excludes`` holds configured names already passed through
    ``normalize_species_label``. One test for every place an exclusion list
    is read: the live detection filter, the post-processor's species vote
    and the check that deletes a clip named for an excluded species.

    Supports:
    - Exact match: "mammalia_rodentia_sciuridae" matches "mammalia_rodentia_sciuridae"
    - Prefix match: "mammalia_rodentia_sciuridae_sciurus" matches "mammalia_rodentia_sciuridae"
    - Token match: "sciuridae" matches a label with token "sciuridae" (not arbitrary substrings)
    - Common name match: "squirrel" and "eastern gray squirrel" match
      "mammalia_rodentia_sciuridae_sciurus_carolinensis" (``species_matches``).
      An animal's own name only: "dog" matches a domestic dog and a canid the
      analysis could not name more closely, never a coyote

    A label broader than an exclusion is not excluded: "mammalia" or
    "mammalia_rodentia" beside an excluded squirrel could be any mammal or
    rodent. It used to count as the squirrel, so a camera that excluded
    squirrels deleted a night deer SpeciesNet could only call "mammalia",
    and the species vote set every mammal aside with it.
    """
    normalized = normalize_species_label(species)
    norm_tokens = normalized.split('_')

    for exclude in excludes:
        exclude_norm = normalize_species_label(exclude)

        # Exact match
        if normalized == exclude_norm:
            return True

        # Detection starts with exclude (hierarchical match)
        # e.g., "mammalia_rodentia_sciuridae_sciurus" starts with "mammalia_rodentia_sciuridae"
        if normalized.startswith(exclude_norm + '_'):
            return True

        # Token match (was substring; substring matched too aggressively,
        # e.g. excluding "bear" would also drop "bearded_dragon").
        if exclude_norm in norm_tokens and exclude_norm not in AMBIGUOUS_GENERA:
            return True

        if species_matches(species, exclude_norm):
            return True

    return False


def _bbox_iou(a: Optional[List[float]], b: Optional[List[float]]) -> float:
    """Intersection over union of two [x1, y1, x2, y2] boxes (0.0 when unusable)."""
    try:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
    except (TypeError, ValueError):
        return 0.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


# Labels of a whole class that static things are read as (a hose, a pipe).
REPTILE_CLASS_LABELS = frozenset({
    "reptile", "reptilia", "reptilia_reptile", "amphibian", "amphibia", "amphibia_amphibian",
})


def no_animal_in(
    species: str,
    species_results: Optional[Dict],
    tracks_detected: int,
    detection_frames: int,
    frames_analyzed: int,
    min_detection_frames: int,
    min_reptile_detection_frames: int,
) -> bool:
    """Whether an analysed clip shows no animal: the live path deletes it.

    Nothing was found, or too little: fewer than ``min_detection_frames``
    sampled frames with it, or than ``min_reptile_detection_frames`` for a
    clip named for a class static things are read as. A clip with fewer
    sampled frames than the minimum is not held to it.

    The one copy of the rule. ``ClipPostProcessor`` asks it too, to see that
    recognising people by their looks costs no clip (``_people_only``).
    """
    if not species_results and tracks_detected == 0:
        return True
    least = max(1, int(min_detection_frames or 1))
    if detection_frames < least <= frames_analyzed:
        return True
    return (normalize_species_label(species or "") in REPTILE_CLASS_LABELS
            and detection_frames < max(least, int(min_reptile_detection_frames or 8)) <= frames_analyzed)


@dataclass
class _Conclusion:
    """What a clip's detections add up to (``ClipPostProcessor._conclude``)."""
    species_results: Dict[str, "SpeciesResult"]
    tracking_summary: Optional[Dict]
    tracker: Optional[ObjectTracker]    # None when no track became an animal
    detection_frames: int
    set_aside: List[str] = field(default_factory=list)
    cautious: bool = False              # whether its names took more than a stray frame


class NonAnimalBoxes:
    """Person/vehicle boxes the detector reported, indexed for the shadow test.

    ``look_alikes`` are the animals' boxes that show one of those people
    (``_people_among``); each is a person's box wherever it sits.

    A person who sits still yields hundreds of near-identical boxes, so the
    whole-clip test runs against a deduplicated list (boxes within IoU 0.95 of
    one already kept are folded into it); the windowed test uses the per-frame
    index.

    The list stays long when someone walks about: no two boxes match, and the
    clip's every detection is compared with all of them. Box by box in Python
    that took 19 s on a clip of 5,400 sampled frames, so the comparison runs
    on ``_corners``, the same boxes as one array.
    """

    DEDUP_IOU = 0.95

    def __init__(self) -> None:
        self.by_frame: Dict[int, List[List[float]]] = {}
        self.look_alikes: set = set()       # (frame_idx, box) of each
        self.unique: List[List[float]] = []
        self._corners = np.zeros((64, 4))   # row i is unique[i]; spare rows follow
        self.count = 0

    def _on_a_unique_box(self, bbox, iou_threshold: float) -> bool:
        """Whether ``_bbox_iou(bbox, kept)`` reaches the threshold for any kept box."""
        if not self.unique:
            return False
        ax1, ay1, ax2, ay2 = self._usable(bbox)
        bx1, by1, bx2, by2 = self._corners[:len(self.unique)].T
        width = np.minimum(ax2, bx2) - np.maximum(ax1, bx1)
        height = np.minimum(ay2, by2) - np.maximum(ay1, by1)
        inter = width * height
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        meets = (width > 0) & (height > 0) & (union > 0)
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=meets)
        return bool((iou >= iou_threshold).any())

    @staticmethod
    def _usable(bbox) -> Tuple[float, float, float, float]:
        """The four corners, or an empty box, which overlaps nothing."""
        try:
            x1, y1, x2, y2 = bbox
            return float(x1), float(y1), float(x2), float(y2)
        except (TypeError, ValueError):
            return 0.0, 0.0, 0.0, 0.0

    def add(self, frame_idx: int, bbox) -> None:
        box = list(bbox)
        self.by_frame.setdefault(frame_idx, []).append(box)
        self.count += 1
        if not self._on_a_unique_box(box, self.DEDUP_IOU):
            if len(self.unique) == len(self._corners):
                self._corners = np.concatenate([self._corners, np.zeros_like(self._corners)])
            self._corners[len(self.unique)] = self._usable(box)
            self.unique.append(box)

    def __bool__(self) -> bool:
        return self.count > 0

    def overlaps(self, bbox, frame_idx: int, iou_threshold: float, window: int) -> bool:
        """Does ``bbox`` sit on a person/vehicle box? ``window`` <= 0 means
        anywhere in the clip; otherwise only within that many raw frames."""
        if self.look_alikes and (frame_idx, tuple(bbox)) in self.look_alikes:
            return True
        if window <= 0:
            return self._on_a_unique_box(bbox, iou_threshold)
        for f in range(frame_idx - window, frame_idx + window + 1):
            for other in self.by_frame.get(f, ()):
                if _bbox_iou(bbox, other) >= iou_threshold:
                    return True
        return False


class PeopleOfClip:
    """The people (and vehicles) one or more looks at a clip have found in it.

    The closer look (``ClipPostProcessor._look_closer``) sees half a second
    around the moments a person was taken for an animal, so it must be told of
    them: on its own it had nobody to compare with, and kept a clip of someone
    crouching as a crow.
    """

    def __init__(self) -> None:
        self.seen = PeopleSeen()
        self.boxes = NonAnimalBoxes()


class ClipReader:
    """Reads the frames of a clip in order, and knows why it stopped.

    OpenCV answers False both at the end of the file and for a read it gave
    up on: it allows one 30 s, and the archive is an NFS share that can stall
    for longer. Taken for the end, a stall cut the analysis short with
    nothing on record, and the live path deleted the clip as a false positive
    when the animal came later than the stall. So when the frames run out
    well before the count in the file's header, the file is opened again: a
    stall has passed by then and reading goes on from the same frame, while a
    header that overstates its clip ends at the same frame twice.

    ``error`` says why the clip could not be read; None when it was read to
    its end. The current capture is ``cap``, which ``release`` closes.
    """

    # A header can be a few frames out; this much of it counts as all of it.
    COMPLETE = 0.98
    # Stalls to read on after before giving the clip up (each costs 30 s).
    MAX_REOPENS = 3

    def __init__(self, path: Path, cap: cv2.VideoCapture) -> None:
        self.path = path
        self.cap = cap
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frames_read = 0
        self.error: Optional[str] = None
        self._reopens = 0
        self._reopened_at: Optional[int] = None

    @property
    def unread_frames(self) -> int:
        """How many frames the header counts beyond those read; 0 when that
        is no more than a header can be out."""
        if self.frames_read >= self.total_frames * self.COMPLETE:
            return 0
        return self.total_frames - self.frames_read

    def release(self) -> None:
        self.cap.release()

    def sampled(self, every: int, within: Optional[List[Tuple[int, int]]] = None,
                ) -> Iterator[Tuple[int, np.ndarray]]:
        """``(frame index, frame)`` for every ``every``-th frame of the clip.

        ``within`` leaves out those outside these stretches (first, last), and
        reading stops after the last of them.

        The frames between are only grabbed: converting them to BGR for
        nobody was a third to a half of the time spent reading a clip.
        """
        while True:
            index = self.frames_read
            if within is not None and all(index > last for _, last in within):
                return
            if index % every or not (within is None or any(a <= index <= b for a, b in within)):
                ok, frame = self.cap.grab(), None
            else:
                ok, frame = self.cap.read()
            if not ok:
                if self._read_on():
                    continue
                return
            self.frames_read += 1
            if frame is not None:
                yield index, frame

    def _read_on(self) -> bool:
        """After a failed read: True to try that frame again, False to stop."""
        stopped_at = self.frames_read
        # A header without a count (0, or negative) promises nothing.
        if stopped_at and stopped_at >= self.total_frames * self.COMPLETE:
            return False
        if self._reopened_at == stopped_at:
            if not stopped_at:
                self.error = "no frame of the clip could be read"
            else:
                LOGGER.warning("%s ends after %d frames; its header says %d",
                               self.path.name, stopped_at, self.total_frames)
            return False
        if self._reopens >= self.MAX_REOPENS:
            self.error = (f"reading the clip kept stopping, the last time at frame "
                          f"{stopped_at} of {self.total_frames}")
            return False
        self._reopens += 1
        self._reopened_at = stopped_at
        LOGGER.warning("Reading %s stopped at frame %d of %d; opening it again",
                       self.path.name, stopped_at, self.total_frames)
        try:
            # Every byte first, by plain reads. They wait a stall out where
            # OpenCV gives up, and raise on an I/O error, so a second stop at
            # the same frame really is the end of the clip.
            with open(self.path, "rb") as fh:
                while fh.read(1 << 20):
                    pass
        except OSError as e:
            self.error = f"the clip could not be read past frame {stopped_at}: {e}"
            return False
        self.cap.release()
        self.cap = cv2.VideoCapture(str(self.path))
        # Frame by frame rather than a seek, which can land beside the frame.
        if not self.cap.isOpened() or not all(self.cap.grab() for _ in range(stopped_at)):
            self.error = f"the clip could not be read again after stopping at frame {stopped_at}"
            return False
        return True


def _verified_write(path: "Path", write_fn, *, min_bytes: int = 1, label: str = "file") -> bool:
    """Run ``write_fn()`` then verify ``path`` exists with at least ``min_bytes``.

    If verification fails, retry once after a short pause. This works around
    occasional silent loss of small writes on some NFS shares (where the
    write call returns success but the file is not durable yet because of
    attribute-cache / negative-dentry races shortly after a rename).

    ``write_fn`` may return ``False`` to signal it failed (e.g. ``cv2.imwrite``);
    any other return value is treated as success.

    Returns ``True`` if the file is present and non-empty after the attempt(s).
    """
    import time

    for attempt in (1, 2):
        wrote_ok = True
        try:
            result = write_fn()
            if result is False:
                wrote_ok = False
                LOGGER.warning(
                    "%s write returned False (attempt %d): %s", label, attempt, path
                )
        except Exception as e:
            wrote_ok = False
            LOGGER.warning(
                "%s write raised on attempt %d for %s: %s", label, attempt, path, e
            )

        if wrote_ok:
            try:
                size = path.stat().st_size
                if size >= min_bytes:
                    if attempt > 1:
                        LOGGER.info(
                            "%s verified after retry: %s (%d bytes)",
                            label, path, size,
                        )
                    return True
                LOGGER.warning(
                    "%s wrote %d bytes (< %d) on attempt %d: %s",
                    label, size, min_bytes, attempt, path,
                )
            except FileNotFoundError:
                LOGGER.warning(
                    "%s missing after write (attempt %d): %s", label, attempt, path
                )
            except Exception as e:
                LOGGER.warning(
                    "%s stat failed (attempt %d) for %s: %s",
                    label, attempt, path, e,
                )

        if attempt == 1:
            time.sleep(0.1)  # brief settle before retry (NFS attr cache)

    LOGGER.error("%s FAILED to persist after retry: %s", label, path)
    return False


# Default configuration values
DEFAULT_SAMPLE_RATE = 3  # Analyze every Nth frame (lower = more accurate tracking)
DEFAULT_CONFIDENCE_THRESHOLD = 0.3  # Minimum confidence for specific species
DEFAULT_GENERIC_CONFIDENCE = 0.5  # Minimum confidence for generic categories
MAX_KEY_FRAMES_PER_SPECIES = 3

# How closely a track must resemble a pet (pets.py) to be that pet, and what
# is asked of a track with fewer than PET_SIGHTINGS to judge by. Measured on
# 211 checked clips of two dogs and 80 of other animals (2026-12), each against
# pictures from other days: 97% of the dogs' clips reach 0.67, and the closest
# raccoon came to 0.65, opossum to 0.64, deer to 0.53. Two cats came closer,
# which is what PET_SURE_* is for.
PET_LIKENESS = 0.67
PET_LIKENESS_FEW = 0.72
PET_SIGHTINGS = 3
# Rabbits come closest, from behind or in a blur (104 clips, 2026-12-20): two
# reached 0.68 and 0.69 over six and eight sightings. So the higher likeness is
# asked of three sightings too (2.6% of the rabbits' pass at 0.67 and 0.3% at
# 0.72, for one in ten of the dogs'), and of a longer track when this much of it
# was read as a family of another order ("leporidae"), which costs the dogs
# nothing: they are read as cats and raccoons all the time, hardly as rabbits.
# Neither is asked where it would have the clip deleted (_conclude).
PET_SIGHTINGS_PLENTY = 4
PET_DOUBT_SHARE = 1 / 4
# The species model's word stands against a likeness when this much of a track
# of at least so many sightings is one other family, and it is this sure of it.
PET_SURE_SIGHTINGS = 5
PET_SURE_SHARE = 0.8
PET_SURE_CONFIDENCE = 0.95

# When what the species model calls a deer is a rabbit (rabbits.py): by how much
# it must resemble this camera's rabbits more than its deer in the middle of a
# track's sightings, by how much where there is a single one to go by, and how
# much it must resemble the rabbits at all, or it is neither. Of 760 sightings
# of deer one got past 0.03 and none past 0.05; of 274 of rabbits filed as deer
# 96% and 91% did (2026-12-23, against pictures from the other half of the
# archive). Two sightings this much more like the deer are a deer on the same
# track, which keeps its name.
RABBIT_MARGIN = 0.03
RABBIT_MARGIN_ALONE = 0.05
RABBIT_LIKENESS = 0.55
RABBIT_DEER_MARGIN = -0.10
RABBIT_DEER_SIGHTINGS = 2

# What it takes to be wildlife for certain in a clip the pet is in as well, and
# so to name it (_find_wildlife): this many sightings of one family, this share
# of those that name a family at all, one of them this confident (or this many
# sightings), and a likeness to the pet below this. Each is there for the pet
# itself, read as a deer, a bird or a squirrel for a frame or two now and then.
# In 232 clips of the dogs (2026-12) eight had a second track of another family:
# the three real animals came to 0.49-0.58 at 0.80 confidence or more, and the
# dogs to 0.59 at 0.77, 0.61, and up from there. On tracks of their own,
# wildlife mostly lies between 0.43 and 0.60; opossums reach 0.65, and pass
# when the species model is sure of them (_sure_of_another).
WILD_SIGHTINGS = 2
WILD_AGREEMENT = 3 / 4
WILD_CONFIDENCE = 0.80
WILD_SIGHTINGS_PLENTY = 5
WILD_LIKENESS = 0.60
# Two animals do not fill the same box, so one that does overlaps the pet's by
# this much, whenever the pet was there, and is the pet: lying at the edge of
# the picture with only its back in view, it was a squirrel for four frames.
WILD_SAME_PLACE = 0.5

# Sampled frames handed to the detector together (BaseDetector.infer_batch),
# so SpeciesNet can classify the crops of several frames in one pass. All of
# them are in memory at once, 12 MB each at 2688x1512, per running job. The
# GPU never gets more than SpeciesNetDetector.CLASSIFIER_BATCH crops at a
# time however many frames this is, so live checks do not wait on it.
INFER_CHUNK_FRAMES = 8

# The closer look (``ClipPostProcessor._look_closer``) at the moments the live
# detector saw something: how far around each one, and how many frames in all
# when the settings put no ceiling on the first look (else half of that).
CLOSER_LOOK_AROUND_S = 0.5
CLOSER_LOOK_FRAMES = 60


def stretches_of(frames: Iterable[int], gap: float) -> List[Tuple[int, int]]:
    """Frame numbers as stretches (first, last), where those no more than ``gap`` apart are one."""
    found: List[Tuple[int, int]] = []
    for frame in sorted(frames):
        if found and frame - found[-1][1] <= gap:
            found[-1] = (found[-1][0], frame)
        else:
            found.append((frame, frame))
    return found


@dataclass
class ProcessingSettings:
    """Unified settings for video classification processing.
    
    These settings control how the classification engine analyzes video clips.
    The same settings structure is used for both auto-processing and manual reanalysis.
    """
    # Detection settings
    sample_rate: int = DEFAULT_SAMPLE_RATE  # Analyze every Nth frame
    # Never look at more than this many frames of a clip (0 = no ceiling).
    # A long clip is what makes a job take the best part of an hour, and the
    # sample rate alone cannot bound it because it is a rate, not a count.
    max_frames: int = 0
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD  # Min confidence for species
    generic_confidence: float = DEFAULT_GENERIC_CONFIDENCE  # Min confidence for "animal", "bird"
    
    # Tracking settings
    tracking_enabled: bool = True
    lost_track_buffer: int = 120  # Frames to keep lost track alive
    
    # Merge settings - for consolidating fragmented tracks
    merge_enabled: bool = True
    same_species_merge_gap: int = 120  # Max frame gap for same-species merge
    spatial_merge_enabled: bool = True  # Merge tracks in similar locations (best!)
    spatial_merge_iou: float = 0.3  # Min IoU overlap to consider same object
    spatial_merge_gap: int = 30  # Max frame gap for spatial matching
    # A track that starts within this many body lengths (longest box side)
    # of where the previous one ended continues it, whatever the IoU: an
    # animal walking away shrinks faster than it moves. Also scales the
    # distance ObjectTracker.link_by_motion follows an animal over. 0 disables
    # both.
    spatial_merge_reach: float = 1.0
    hierarchical_merge_enabled: bool = True  # Merge generic→specific (animal→canidae)
    hierarchical_merge_gap: int = 120  # Max frame gap for hierarchical merge
    min_specific_detections: int = 2  # Min detections for specific track to absorb generic
    single_animal_mode: bool = False  # Aggressive merge: assume only 1 animal in video

    # Person-shadow filter. SpeciesNet sometimes labels a person "bird" or
    # "rodent" — for a frame or two, or for ten seconds at a stretch — and
    # those boxes sit exactly where it called the same object a person at
    # another moment of the clip. A detection is a "shadow" when its box
    # overlaps a person/vehicle box from the clip by at least
    # ``person_shadow_iou``; ``person_shadow_window`` = 0 looks at the whole
    # clip (a person and an animal never trade the exact same box within one
    # event), > 0 restricts the match to that many raw frames either side. A
    # track that is mostly shadows is dropped before the species vote, and so
    # is a per-frame species whose every detection was one.
    person_shadow_enabled: bool = True
    person_shadow_iou: float = 0.6
    person_shadow_window: int = 0
    person_shadow_min_fraction: float = 0.5
    
    # Species the clip's camera excludes: its exclude_species plus
    # general.exclusion_list, as configured. An excluded animal is still
    # tracked and keeps its key frame, but it has no vote in the clip's
    # species, so a squirrel on the feeder all clip long no longer names (and
    # gets deleted) the clip a cardinal visited. The clip is named for an
    # excluded animal only when the others do not add up to
    # ``min_detection_frames`` sampled frames, the live path's bar for a real
    # animal, and that name is what makes the live path delete it.
    exclude_species: List[str] = field(default_factory=list)
    min_detection_frames: int = 2
    min_reptile_detection_frames: int = 8   # the same for a clip named no closer than "reptile"

    # Output settings
    max_thumbnails: int = MAX_KEY_FRAMES_PER_SPECIES
    thumbnail_cropped: bool = True  # Crop to detection area (True) or full frame with bbox (False)
    save_processing_log: bool = True
    
    def to_dict(self) -> Dict:
        """Convert settings to dictionary for JSON serialization."""
        return {
            "sample_rate": self.sample_rate,
            "max_frames": self.max_frames,
            "confidence_threshold": self.confidence_threshold,
            "generic_confidence": self.generic_confidence,
            "tracking_enabled": self.tracking_enabled,
            "lost_track_buffer": self.lost_track_buffer,
            "merge_enabled": self.merge_enabled,
            "same_species_merge_gap": self.same_species_merge_gap,
            "spatial_merge_enabled": self.spatial_merge_enabled,
            "spatial_merge_iou": self.spatial_merge_iou,
            "spatial_merge_gap": self.spatial_merge_gap,
            "spatial_merge_reach": self.spatial_merge_reach,
            "hierarchical_merge_enabled": self.hierarchical_merge_enabled,
            "hierarchical_merge_gap": self.hierarchical_merge_gap,
            "min_specific_detections": self.min_specific_detections,
            "single_animal_mode": self.single_animal_mode,
            "person_shadow_enabled": self.person_shadow_enabled,
            "person_shadow_iou": self.person_shadow_iou,
            "person_shadow_window": self.person_shadow_window,
            "person_shadow_min_fraction": self.person_shadow_min_fraction,
            "exclude_species": list(self.exclude_species),
            "min_detection_frames": self.min_detection_frames,
            "min_reptile_detection_frames": self.min_reptile_detection_frames,
            "max_thumbnails": self.max_thumbnails,
            "thumbnail_cropped": self.thumbnail_cropped,
            "save_processing_log": self.save_processing_log,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "ProcessingSettings":
        """Create settings from dictionary, using defaults for missing keys."""
        return cls(
            sample_rate=data.get("sample_rate", DEFAULT_SAMPLE_RATE),
            max_frames=data.get("max_frames", 0),
            confidence_threshold=data.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD),
            generic_confidence=data.get("generic_confidence", DEFAULT_GENERIC_CONFIDENCE),
            tracking_enabled=data.get("tracking_enabled", True),
            lost_track_buffer=data.get("lost_track_buffer", 120),
            merge_enabled=data.get("merge_enabled", True),
            same_species_merge_gap=data.get("same_species_merge_gap", 120),
            spatial_merge_enabled=data.get("spatial_merge_enabled", True),
            spatial_merge_iou=data.get("spatial_merge_iou", 0.3),
            spatial_merge_gap=data.get("spatial_merge_gap", 30),
            spatial_merge_reach=data.get("spatial_merge_reach", 1.0),
            hierarchical_merge_enabled=data.get("hierarchical_merge_enabled", True),
            hierarchical_merge_gap=data.get("hierarchical_merge_gap", 120),
            min_specific_detections=data.get("min_specific_detections", 2),
            single_animal_mode=data.get("single_animal_mode", False),
            person_shadow_enabled=data.get("person_shadow_enabled", True),
            person_shadow_iou=data.get("person_shadow_iou", 0.6),
            person_shadow_window=data.get("person_shadow_window", 0),
            person_shadow_min_fraction=data.get("person_shadow_min_fraction", 0.5),
            exclude_species=list(data.get("exclude_species") or []),
            min_detection_frames=data.get("min_detection_frames", 2),
            min_reptile_detection_frames=data.get("min_reptile_detection_frames", 8),
            max_thumbnails=data.get("max_thumbnails", MAX_KEY_FRAMES_PER_SPECIES),
            thumbnail_cropped=data.get("thumbnail_cropped", True),
            save_processing_log=data.get("save_processing_log", True),
        )


def excluded_species_for(runtime, camera_id: Optional[str]) -> List[str]:
    """What a camera excludes: its exclude_species plus general.exclusion_list.

    For the callers that have a clip's camera id rather than its worker (a
    reanalysis, the recovery sweep, the CLI). A camera the configuration no
    longer has gets the global list alone; no configuration, nothing.
    """
    if runtime is None:
        return []
    names = list(getattr(runtime.general, 'exclusion_list', None) or [])
    for camera in getattr(runtime, 'cameras', None) or []:
        if getattr(camera, 'id', None) == camera_id:
            return list(getattr(camera, 'exclude_species', None) or []) + names
    return names


def build_processing_settings(
    clip_cfg,
    overrides: Optional[Dict] = None,
    exclude_species: Optional[List[str]] = None,
) -> ProcessingSettings:
    """The post-processor settings the configuration asks for.

    One mapping for every caller — a live event, a reanalysis from the clip
    page and the recovery sweep — so a clip analysed later comes out the same
    as it would have at the time. ``clip_cfg`` is ``general.clip`` (any object
    with those attributes, or None for the defaults); ``overrides`` are
    ``ProcessingSettings`` field names, as the reanalysis dialog sends them.
    ``exclude_species`` is what the clip's camera excludes (see
    ``excluded_species_for``), which decides the name of a clip with an
    excluded animal in it.
    """
    def get(name, default):
        return getattr(clip_cfg, name, default) if clip_cfg is not None else default

    merge_gap = get('track_merge_gap', 120)
    values = {
        'sample_rate': get('sample_rate', DEFAULT_SAMPLE_RATE),
        'max_frames': get('post_analysis_frames', 0),
        'confidence_threshold': get('post_analysis_confidence', DEFAULT_CONFIDENCE_THRESHOLD),
        'generic_confidence': get('post_analysis_generic_confidence', DEFAULT_GENERIC_CONFIDENCE),
        'tracking_enabled': get('tracking_enabled', True),
        'merge_enabled': True,
        'same_species_merge_gap': merge_gap,
        'spatial_merge_enabled': get('spatial_merge_enabled', True),
        'spatial_merge_iou': get('spatial_merge_iou', 0.3),
        'spatial_merge_gap': 30,
        'spatial_merge_reach': get('spatial_merge_reach', 1.0),
        'hierarchical_merge_enabled': get('hierarchical_merge_enabled', True),
        'hierarchical_merge_gap': merge_gap,
        'single_animal_mode': get('single_animal_mode', False),
        'thumbnail_cropped': get('thumbnail_cropped', True),
        'min_detection_frames': max(1, int(get('min_detection_frames', 2) or 1)),
        'min_reptile_detection_frames': max(1, int(get('min_reptile_detection_frames', 8) or 8)),
        'exclude_species': list(exclude_species or []),
    }
    for key, value in (overrides or {}).items():
        values[key] = value
    _check_processing_values(values)
    return ProcessingSettings.from_dict(values)


def _check_processing_values(values: Dict) -> None:
    """Refuse values an analysis could only fail on, before it starts.

    A reanalysis can run for most of an hour; a bad override from the clip
    page's dialog should cost a 400 now, not a 500 then.
    """
    rate = values.get('sample_rate')
    if isinstance(rate, bool) or not isinstance(rate, int) or rate < 0:
        raise ValueError(f"sample_rate must be a whole number, 0 (automatic) or more, not {rate!r}")
    for name in ('confidence_threshold', 'generic_confidence'):
        value = values.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a number between 0 and 1, not {value!r}")
    frames = values.get('min_detection_frames')
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise ValueError(f"min_detection_frames must be a whole number, 1 or more, not {frames!r}")
    names = values.get('exclude_species')
    if not isinstance(names, (list, tuple)) or not all(isinstance(n, str) for n in names):
        raise ValueError(f"exclude_species must be a list of species names, not {names!r}")


@dataclass
class SpeciesResult:
    """Result of species detection from post-processing."""
    species: str
    confidence: float
    count: int  # Number of times detected
    specificity: int  # Higher = more specific identification
    taxonomy: Optional[str] = None
    # Top detection frames for this species: (frame, confidence, bbox)
    key_frames: List[Tuple] = field(default_factory=list)


@dataclass
class ProcessingLogEntry:
    """A single log entry from processing."""
    frame_idx: int
    event: str  # "detection", "filtered", "tracked", "selected", etc.
    species: str
    confidence: float
    reason: Optional[str] = None  # Why filtered, selected, etc.
    track_id: Optional[int] = None
    bbox: Optional[List[float]] = None


@dataclass 
class PostProcessResult:
    """Result of post-processing a video clip."""
    original_path: Path
    new_path: Optional[Path]  # None if unchanged
    original_species: str
    new_species: str
    confidence: float
    species_results: Dict[str, SpeciesResult]
    thumbnails_saved: List[Path]
    frames_analyzed: int
    total_frames: int
    raw_detections: int = 0  # Total detections before filtering
    filtered_detections: int = 0  # Detections filtered out
    processing_log: List[ProcessingLogEntry] = field(default_factory=list)
    tracking_summary: Optional[Dict] = None  # Track consolidation info
    settings_used: Optional[ProcessingSettings] = None  # Settings that produced this result
    tracks_detected: int = 0  # Number of unique animals/tracks
    # Sampled frames on which the detector raised. A result with any of these
    # is no proof that the clip is empty: the caller must not delete on it.
    inference_errors: int = 0
    # Frames the clip's header counts past the point where reading ended, if
    # that was well short of it. Nobody has seen them: the same rule holds.
    unread_frames: int = 0
    # Sampled frames with a detection that stands behind a species in this
    # result: frames of the tracks that survived (or, without tracking, of
    # the accepted detections that are not a person's shadow). This is what
    # ``min_detection_frames`` is measured against. None from code that does
    # not compute it.
    detection_frames: Optional[int] = None
    success: bool = True
    error: Optional[str] = None


class ClipPostProcessor:
    """Unified post-processor for analyzing and classifying video clips.
    
    This is the SINGLE engine used for both:
    - Auto-processing after a clip is saved from real-time detection
    - Manual reanalysis via the web UI "Reanalyze" button
    
    Using the same engine ensures consistent results regardless of how
    processing is triggered.
    """
    
    def __init__(
        self,
        detector: BaseDetector,
        storage_root: Path,
        settings: Optional[ProcessingSettings] = None,
        # Legacy parameters for backward compatibility
        sample_rate: Optional[int] = None,
        confidence_threshold: Optional[float] = None,
        generic_confidence: Optional[float] = None,
        tracking_enabled: Optional[bool] = None,
    ):
        """Initialize the post-processor.
        
        Args:
            detector: Detection backend to use for analysis
            storage_root: Root directory for clip storage
            settings: ProcessingSettings instance (preferred)
            
            Legacy parameters (deprecated, use settings instead):
            sample_rate: Analyze every Nth frame
            confidence_threshold: Minimum confidence for specific species
            generic_confidence: Minimum confidence for generic categories
            tracking_enabled: Use object tracking
        """
        self.detector = detector
        self.storage_root = storage_root
        
        # Use provided settings or create from legacy parameters
        if settings:
            self.settings = settings
        else:
            # Build settings from legacy parameters with defaults
            self.settings = ProcessingSettings(
                sample_rate=sample_rate if sample_rate is not None else DEFAULT_SAMPLE_RATE,
                confidence_threshold=confidence_threshold if confidence_threshold is not None else DEFAULT_CONFIDENCE_THRESHOLD,
                generic_confidence=generic_confidence if generic_confidence is not None else DEFAULT_GENERIC_CONFIDENCE,
                tracking_enabled=tracking_enabled if tracking_enabled is not None else True,
            )
        
        # Expose settings as instance attributes for backward compatibility
        self.sample_rate = self.settings.sample_rate
        self.tracking_enabled = self.settings.tracking_enabled
        self.confidence_threshold = self.settings.confidence_threshold
        self.generic_confidence = self.settings.generic_confidence
        self.thumbnail_cropped = self.settings.thumbnail_cropped
        
        # Terms to filter out
        self.invalid_terms = {
            'unknown', 'blank', 'empty', 'no cv result', 'no_cv_result', 
            'vehicle', 'human', 'person'
        }
        self.generic_terms = {'animal', 'bird', 'mammal', 'aves', 'rodent'}
    
    def process_clip(
        self, 
        clip_path: Path,
        update_filename: bool = True,
        regenerate_thumbnails: bool = True,
        seen_live: Optional[List[Tuple[int, int]]] = None,
    ) -> PostProcessResult:
        """Process a single video clip to improve its classification.
        
        Args:
            clip_path: Path to the video file
            update_filename: Whether to rename the file if species changes
            regenerate_thumbnails: Whether to create new detection thumbnails
            seen_live: The stretches (first, last frame) in which the live
                detector saw an animal; None takes what the clip's log from
                an earlier analysis says (see ``_look_closer``)
            
        Returns:
            PostProcessResult with details of the processing
        """
        LOGGER.info("Post-processing clip: %s", clip_path)
        LOGGER.info("Settings: confidence_threshold=%.2f, generic_confidence=%.2f, tracking=%s, sample_rate=%d, spatial_iou=%.2f",
                   self.confidence_threshold, self.generic_confidence, self.tracking_enabled, self.sample_rate, self.settings.spatial_merge_iou)
        
        if not clip_path.exists():
            return PostProcessResult(
                original_path=clip_path,
                new_path=None,
                original_species="",
                new_species="",
                confidence=0.0,
                species_results={},
                thumbnails_saved=[],
                frames_analyzed=0,
                total_frames=0,
                success=False,
                error=f"File not found: {clip_path}"
            )
        
        # Parse original species from filename
        original_species = self._parse_species_from_filename(clip_path.name)
        
        # Open video and analyze frames
        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            return PostProcessResult(
                original_path=clip_path,
                new_path=None,
                original_species=original_species,
                new_species=original_species,
                confidence=0.0,
                species_results={},
                thumbnails_saved=[],
                frames_analyzed=0,
                total_frames=0,
                success=False,
                error=f"Could not open video: {clip_path}"
            )
        
        processing_log: List[ProcessingLogEntry] = []
        tracking_summary: Optional[Dict] = None
        video_metadata: Dict = {}
        tracker = None
        reader = ClipReader(clip_path, cap)
        total_frames = reader.total_frames
        people_of_clip = PeopleOfClip()
        
        try:
            species_results, raw_detection_count, filtered_count, processing_log, tracking_summary, video_metadata, tracker = \
                self._analyze_video(reader, people_of_clip=people_of_clip)
            # The frames the detector was really shown. This used to be worked
            # out from the configured sample rate, which the analysis itself
            # treats as "choose for me" when it is 0 (and, without tracking,
            # when it is 1): a rate of 0 ran the whole analysis and then died
            # here on a division by zero, with nothing written, and without
            # tracking the figure overstated what had been looked at, which
            # the false-positive gates downstream rely on.
            frames_analyzed = int(video_metadata.get("frames_inferred") or 0)
            
        finally:
            reader.release()

        # A frame that could not be read, or that the detector raised on,
        # says nothing about what was in it.
        # When that is most of the clip the analysis has not happened: report
        # it as failed and touch nothing, so the clip keeps its name and its
        # old key frames, no sidecar claims it is finished, and the recovery
        # sweep tries it again. This used to come back as a successful "no
        # animal", which the live path acts on by deleting the clip: choosing
        # YOLO as the post-processing detector did it to every event, and a
        # CUDA out-of-memory error did it to whichever clip it hit. A stalled
        # archive did it to clips whose animal came after the stall.
        inference_errors = int(video_metadata.get("inference_errors", 0) or 0)
        frames_inferred = int(video_metadata.get("frames_inferred", 0) or 0)

        def failed(error: str) -> PostProcessResult:
            LOGGER.error("Post-processing of %s failed: %s", clip_path.name, error)
            return PostProcessResult(
                original_path=clip_path,
                new_path=None,
                original_species=original_species,
                new_species=original_species,
                confidence=0.0,
                species_results={},
                thumbnails_saved=[],
                frames_analyzed=frames_inferred,
                total_frames=total_frames,
                processing_log=processing_log,
                settings_used=self.settings,
                inference_errors=inference_errors,
                unread_frames=reader.unread_frames,
                success=False,
                error=error,
            )

        if reader.error:
            return failed(reader.error)
        if inference_errors and inference_errors * 2 >= frames_inferred:
            return failed(
                f"the detector failed on {inference_errors} of {frames_inferred} sampled frames"
                f" ({video_metadata.get('first_inference_error', 'unknown error')})"
            )
        if inference_errors:
            LOGGER.warning(
                "Post-processing of %s: the detector failed on %d of %d sampled frames (%s); "
                "the result stands on the rest",
                clip_path.name, inference_errors, frames_inferred,
                video_metadata.get("first_inference_error", "unknown error"),
            )
        
        if seen_live is None:
            seen_live = self._read_seen_live(clip_path)
        # A clip nobody could see all of is kept whatever was found in it.
        if seen_live and not (inference_errors or reader.unread_frames):
            found = (species_results, raw_detection_count, filtered_count, processing_log,
                     tracking_summary, video_metadata, tracker)
            found, errors, error = self._look_closer(clip_path, seen_live, found, people_of_clip)
            inference_errors += errors
            if error:
                return failed(error)
            (species_results, raw_detection_count, filtered_count, processing_log,
             tracking_summary, video_metadata, tracker) = found
            frames_analyzed = int(video_metadata.get("frames_inferred") or 0)

        # Count how many frames had no animal detected (blank frames)
        blank_frame_count = sum(1 for entry in processing_log 
                                if entry.event == "detector_filtered" and entry.reason == "no_animal_detected")
        
        if raw_detection_count == 0 and blank_frame_count > 0:
            LOGGER.info(
                "Analysis: %d raw detections (SpeciesNet found no animals in %d/%d sampled frames)",
                raw_detection_count, blank_frame_count, frames_analyzed
            )
        else:
            LOGGER.info(
                "Analysis: %d raw detections, %d filtered out, %d valid species",
                raw_detection_count, filtered_count, len(species_results)
            )
        
        # PTZ decisions the pipeline parked in a sidecar of this clip (a
        # failed first analysis leaves nothing else there; a reanalysis finds
        # them at the end of the old log). Read before any rename: they are
        # under the old name.
        carried_ptz_decisions = self._read_ptz_decisions(clip_path)
        named = named_in_log(self._read_sidecar(clip_path))

        # Determine best species classification. Species set aside because
        # the camera excludes them have no vote (see _weigh_exclusions).
        set_aside = set(video_metadata.get("species_set_aside") or ())
        new_species, confidence = self._select_best_species(
            {name: result for name, result in species_results.items() if name not in set_aside},
            cautious=bool(video_metadata.get("cautious_names")))
        
        if not new_species:
            new_species = original_species
            confidence = 0.0
        if named:
            # Somebody said who it is. That stands, and the log keeps what
            # this analysis would have called the clip.
            named["was"] = new_species
            new_species = named["label"]
        
        # Where the clip is going, if it is going anywhere. The key frames and
        # the log are written under that name FIRST and the clip is renamed
        # LAST, because the rename is what tells the recovery sweep this clip
        # is finished. Renaming first left a window of a few seconds in which
        # a restart (every deploy is one, and a restart abandons a running
        # analysis) produced a clip named for its species with no key frames
        # and no sidecar: the sweep only looks at clips that still carry the
        # generic name, so it showed "No frame" for good. Killed the other way
        # round, the clip still has its generic name and no sidecar of its
        # own, which is exactly what the sweep picks up and redoes.
        rename_to = None
        if update_filename and new_species != original_species and new_species:
            rename_to = self._planned_clip_path(clip_path, new_species)
        working_path = rename_to if rename_to is not None else clip_path
        
        # Regenerate thumbnails with best detection frames
        thumbnails_saved = []
        if regenerate_thumbnails:
            if tracker and tracker.active_track_count > 0:
                # Use per-track thumbnails when tracking is enabled
                # This ensures each track gets its own thumbnail with correct time range
                thumbnails_saved = self._save_track_thumbnails(working_path, tracker, video_metadata.get('fps', 15.0))
            elif species_results:
                # Fallback to species-based thumbnails when tracking is disabled
                thumbnails_saved = self._save_thumbnails(working_path, species_results)
            else:
                # No valid detections - extract sample frames from video as fallback
                LOGGER.info("No valid detections found, extracting sample frames as fallback")
                thumbnails_saved = self._extract_sample_frames(
                    working_path, num_samples=3, source=clip_path)
        
        # Save processing log as JSON alongside the clip. It names the
        # thumbnails written above so readers can find them without trusting
        # a directory listing (see drop_directory_cache).
        log_saved = self._save_processing_log(
            working_path, processing_log, tracking_summary, video_metadata,
            thumbnails=thumbnails_saved if regenerate_thumbnails else None,
            ptz_decisions=carried_ptz_decisions,
            seen_live=seen_live,
            named=named,
        )
        if not log_saved:
            # Most likely the archive is full. Renamed without its log, the
            # clip would count as finished and never be analysed again, so it
            # keeps its name and any log and key frames it had, and the sweep
            # tries it again. Key frames filed under the name it did not take
            # go; those written in place replaced the old ones and stay.
            drop_directory_cache(clip_path.parent)
            if rename_to is not None:
                self._remove_thumbnails(rename_to)
            return failed("the processing log could not be written")

        # Everything this run produced is on disk under the new name: commit.
        new_path = None
        if rename_to is not None:
            new_path = self._rename_clip(
                clip_path, new_species, carry_thumbnails=not regenerate_thumbnails,
            )
            if new_path is None:
                # The outputs sit under a name the clip did not take. The clip
                # keeps its generic name and has no sidecar of its own, so the
                # sweep will run it again and write over them.
                LOGGER.warning(
                    "Analysis of %s finished but the clip could not be renamed to %s; "
                    "leaving it for the recovery sweep",
                    clip_path.name, working_path.name,
                )
                working_path = clip_path
            else:
                # The log under the old name describes a file that no longer
                # exists, and everything in it has been carried over.
                try:
                    clip_path.with_suffix('.log.json').unlink(missing_ok=True)
                except OSError as e:
                    LOGGER.warning("Failed to remove superseded processing log for %s: %s",
                                   clip_path.name, e)
        drop_directory_cache(working_path.parent)
        
        # Count unique tracks (animals) detected
        # Tracks that resolved to an animal. (A person's shadow track is gone by
        # now; anything else non-animal is counted in total_tracks only.)
        if tracking_summary:
            tracks_detected = tracking_summary.get("animal_tracks", tracking_summary.get("total_tracks", 0))
        else:
            tracks_detected = len(species_results)
        
        LOGGER.info(
            "Post-processing complete: %s -> %s (%.1f%% confidence, %d tracks, %d species found)",
            original_species, new_species, confidence * 100, tracks_detected, len(species_results)
        )
        
        return PostProcessResult(
            original_path=clip_path,
            new_path=new_path,
            original_species=original_species,
            new_species=new_species,
            confidence=confidence,
            species_results=species_results,
            thumbnails_saved=thumbnails_saved,
            frames_analyzed=frames_analyzed,
            total_frames=total_frames,
            raw_detections=raw_detection_count,
            filtered_detections=filtered_count,
            processing_log=processing_log,
            tracking_summary=tracking_summary,
            settings_used=self.settings,
            tracks_detected=tracks_detected,
            inference_errors=inference_errors,
            unread_frames=reader.unread_frames,
            detection_frames=video_metadata.get("detection_frames"),
            success=True,
        )
    
    def _look_closer(
        self, clip_path: Path, seen_live: List[Tuple[int, int]], found: tuple, people_of_clip: PeopleOfClip,
    ) -> Tuple[tuple, int, Optional[str]]:
        """Look again where the live detector saw something, before a clip is given up.

        The analysis samples a clip evenly, so an animal that crosses the
        picture in two seconds is on a handful of the frames it sees. Named on
        only one of them it falls short of ``min_detection_frames``, and the
        live path deletes the clip: the household's own dog and a squirrel
        went that way in one day (2026-12-19). The live detector had seen both
        several times, so its sightings say where to look closely. The bar
        stays what it is; only the frames it is measured on change.

        ``found`` is what ``_analyze_video`` returned. It comes back as it is
        unless the live path would delete the clip for want of an animal, and
        unless the closer look finds one it would keep the clip for: this can
        save a clip and never cost one, and no other clip is touched. People
        are not a find, or everyone who walks past would be kept; nor is a
        generic label ("rodent") where the even look saw an excluded animal
        that fits it. Where the live detector saw something for so long that
        there are no more frames to spend on it than the even look had, there
        is nothing closer to see.

        Returns the result to go by, on how many frames the detector raised,
        and an error where the clip could not be looked at: that says nothing
        about what is in it.
        """
        metadata = found[5]
        if not self._verdict(found)[0]:
            return found, 0, None
        around = int(round(metadata["fps"] * CLOSER_LOOK_AROUND_S))
        end = metadata["total_frames"] - 1
        within = stretches_of(
            (frame for first, last in seen_live if first <= end
             for frame in range(max(0, first - around), min(end, last + around) + 1)), gap=1)
        if not within or self._closer_look_stride(within) >= metadata["actual_sample_rate"]:
            return found, 0, None
        reader = ClipReader(clip_path, cv2.VideoCapture(str(clip_path)))
        try:
            if not reader.cap.isOpened():
                return found, 0, "the clip could not be opened for a closer look"
            closer = self._analyze_video(reader, within, people_of_clip)
        finally:
            reader.release()
        looked = closer[5]
        frames, errors = looked["frames_inferred"], looked["inference_errors"]
        if reader.error or errors * 2 >= max(1, frames):
            return found, errors, reader.error or (
                f"the detector failed on {errors} of {frames} frames of the closer look")
        # Held to the minimums even where it had fewer frames than they ask.
        nothing, excluded, name = self._verdict(closer, max(frames, metadata.get("frames_inferred") or 0))
        kept = not (nothing or excluded or name == PERSON or self._could_be_excluded(name, found[0]))
        LOGGER.info(
            "[CLOSER_LOOK] %s: %d of %d evenly spaced frames showed an animal; of %d where the live detector "
            "saw one, %d do (%s): %s", clip_path.name, metadata.get("detection_frames") or 0,
            metadata.get("frames_inferred") or 0, frames, looked.get("detection_frames") or 0, name,
            "going by those" if kept else "no reason to keep the clip")
        if not kept:
            return found, errors, None
        looked["first_look"] = {key: metadata.get(key) for key in (
            "actual_sample_rate", "frames_inferred", "detection_frames")}
        closer[3].append(ProcessingLogEntry(
            frame_idx=-1, event="closer_look", species=name, confidence=0.0,
            reason=f"{metadata.get('detection_frames') or 0} of {metadata.get('frames_inferred') or 0} evenly "
                   f"spaced frames showed an animal, too few to go by. Looked at {frames} where the live "
                   f"detector saw one: {looked.get('detection_frames') or 0} do",
        ))
        return closer, errors, None

    def _verdict(self, found: tuple, frames: Optional[int] = None) -> Tuple[bool, bool, str]:
        """Of what ``_analyze_video`` returned: whether the live path would
        delete the clip for want of an animal, whether for an excluded one,
        and the clip's name."""
        species_results, _, _, _, tracking_summary, metadata, tracker = found
        end = _Conclusion(
            species_results, tracking_summary, tracker, metadata.get("detection_frames") or 0,
            list(metadata.get("species_set_aside") or ()), bool(metadata.get("cautious_names")))
        if frames is None:
            frames = int(metadata.get("frames_inferred") or 0)
        return (*self._goes(end, frames), self._name_of(end))

    def _could_be_excluded(self, name: str, species: Iterable[str]) -> bool:
        """Whether ``name`` is a label above the family for an excluded animal among ``species``."""
        excludes = {normalize_species_label(s) for s in self.settings.exclude_species}
        lineage = species_lineage(name)
        return species_rank(name) < FAMILY_RANK and any(
            species_lineage(s)[:len(lineage)] == lineage
            for s in species if excludes and species_matches_exclude(s, excludes))

    def _closer_look_stride(self, within: List[Tuple[int, int]]) -> int:
        """Every how many frames the closer look samples these stretches."""
        ceiling = int(getattr(self.settings, 'max_frames', 0) or 0)
        spend = max(1, ceiling // 2) if ceiling > 0 else CLOSER_LOOK_FRAMES
        return max(1, -(-sum(last - first + 1 for first, last in within) // spend))

    @staticmethod
    def _read_sidecar(clip_path: Path) -> dict:
        """The clip's current log; empty when there is none to read."""
        import json

        try:
            with open(clip_path.with_suffix('.log.json'), 'r') as f:
                data = json.load(f)
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    @classmethod
    def _read_ptz_decisions(cls, clip_path: Path) -> Optional[list]:
        """The PTZ decisions recorded in the clip's current sidecar, if any."""
        decisions = cls._read_sidecar(clip_path).get('ptz_decisions')
        return decisions if isinstance(decisions, list) and decisions else None

    @classmethod
    def _read_seen_live(cls, clip_path: Path) -> List[Tuple[int, int]]:
        """Where the live detector saw an animal, from the clip's current sidecar.

        A reanalysis needs it too: without it, a clip only the closer look
        found the animal in would lose its name.
        """
        try:
            return [(int(first), int(last)) for first, last in cls._read_sidecar(clip_path).get('seen_live') or ()]
        except (TypeError, ValueError):
            return []

    def _save_processing_log(
        self,
        clip_path: Path,
        processing_log: List[ProcessingLogEntry],
        tracking_summary: Optional[Dict],
        video_metadata: Optional[Dict] = None,
        thumbnails: Optional[List[Path]] = None,
        ptz_decisions: Optional[list] = None,
        seen_live: Optional[List[Tuple[int, int]]] = None,
        named: Optional[dict] = None,
    ) -> bool:
        """Save processing log as JSON file alongside clip. False if it could not be.

        The log says the clip's analysis is finished, so it appears whole or
        not at all, and one already there survives a failure.

        ``thumbnails`` are the files written for this clip in this run; their
        names go into the log's ``thumbnails`` list. ``None`` (thumbnails not
        regenerated) leaves the key out so a stale list is never recorded.
        ``ptz_decisions`` are the event's PTZ decisions from an earlier
        sidecar; they go last, where the pipeline appends them, so writing
        the log again does not lose them. ``seen_live`` are the stretches in
        which the live detector saw an animal, for the next analysis. ``named``
        is the name somebody gave the clip (``hand_names``).
        """
        from dataclasses import asdict
        
        log_path = clip_path.with_suffix('.log.json')
        
        # Calculate summary statistics from processing log. A frame can carry
        # several entries (one per box SpeciesNet judged, one per track), so
        # count frames, not entries.
        blank_frames = len({
            e.frame_idx for e in processing_log
            if e.event == "detector_filtered" and e.reason == "no_animal_detected"
        })
        detection_frames = len({
            e.frame_idx for e in processing_log if e.event in ("tracked", "detection")
        })
        filtered_frames = len({
            e.frame_idx for e in processing_log
            if e.event == "detector_filtered" and e.reason != "no_animal_detected"
        })
        non_animal_frames = len({
            e.frame_idx for e in processing_log
            if e.event == "detector_filtered" and (e.reason or "").startswith(NON_ANIMAL_REASON_PREFIX)
        })
        
        # What the detector was shown; the count worked out from the file's
        # header is only what was planned.
        video = video_metadata or {}
        frames_analyzed = video.get("frames_inferred", video.get("frames_to_analyze", 0))

        try:
            log_data = {
                "clip": str(clip_path.name),
                "timestamp": str(Path(clip_path.stem).name.split('_')[0]) if '_' in clip_path.stem else "",
                "settings": self.settings.to_dict(),  # Full settings object
                "detector_type": type(self.detector).__name__,
                "video": video,
                "analysis_summary": {
                    "frames_analyzed": frames_analyzed,
                    "frames_with_detections": detection_frames,
                    "frames_with_no_animal": blank_frames,
                    "frames_filtered_other": filtered_frames,
                    "frames_with_non_animal": non_animal_frames,
                    "detection_rate_pct": round(100 * detection_frames / max(1, frames_analyzed), 1) if video else 0,
                },
                "tracking_summary": tracking_summary,
            }
            if thumbnails is not None:
                log_data["thumbnails"] = [{"file": Path(p).name} for p in thumbnails]
            if seen_live:
                log_data["seen_live"] = [list(stretch) for stretch in seen_live]
            if named:
                log_data["named"] = named
            log_data["log_entries"] = [asdict(entry) for entry in processing_log]
            if ptz_decisions:
                log_data["ptz_decisions"] = ptz_decisions
            
            def _do_write():
                write_json_atomically(log_path, log_data)
                return True

            if not _verified_write(log_path, _do_write, min_bytes=2, label="processing log"):
                return False
            try:
                size = log_path.stat().st_size
            except Exception:
                size = -1
            LOGGER.info("Saved processing log: %s (%d bytes)", log_path, size)
            return True
        except Exception as e:
            LOGGER.warning("Failed to save processing log: %s", e)
            return False

    def _inferred_frames(
        self, reader: ClipReader, every: int, within: Optional[List[Tuple[int, int]]] = None,
    ) -> Iterator[Tuple[int, np.ndarray, object]]:
        """``(frame index, frame, answer)`` for each sampled frame, in order.

        The detector sees ``INFER_CHUNK_FRAMES`` at a time; an answer is what
        ``infer`` returns for the frame, or the exception it raised there.
        """
        # A detector that is not a BaseDetector may offer ``infer`` alone.
        infer_batch = getattr(self.detector, "infer_batch", None) or functools.partial(
            BaseDetector.infer_batch, self.detector)
        sampled = reader.sampled(every, within)
        while True:
            chunk = list(itertools.islice(sampled, INFER_CHUNK_FRAMES))
            if not chunk:
                return
            answers = infer_batch(
                [frame for _, frame in chunk],
                conf_threshold=self.confidence_threshold,
                generic_confidence=self.generic_confidence,
                # Request filtered detections to log them
                return_filtered=True,
            )
            for (frame_idx, frame), answer in zip(chunk, answers):
                yield frame_idx, frame, answer
            del chunk   # or these frames stay in memory while the next are read

    def _camera_of(self, clip_path: Path) -> Optional[str]:
        """The camera ``clip_path`` was recorded on."""
        try:
            return Path(clip_path).relative_to(Path(self.storage_root) / "clips").parts[0]
        except (ValueError, IndexError):
            return None

    def _pets_of(self, clip_path: Path) -> list:
        """The pets known to the camera ``clip_path`` was recorded on."""
        return pets_for(self.storage_root, self._camera_of(clip_path), getattr(self.detector, "look_model", None))

    def _like_rabbits(
        self, clip_path: Path, looks: Dict[Tuple, np.ndarray], species: Iterable[str],
    ) -> Dict[Tuple, Likeness]:
        """How each sighting compares with the rabbits and the deer its camera
        knows; nothing in a clip without a deer, which has none to question."""
        if not looks or not any(family_label(s) == DEER for s in species):
            return {}
        known = known_to(self.storage_root, self._camera_of(clip_path), getattr(self.detector, "look_model", None))
        return {key: known.compare(look) for key, look in looks.items()} if known else {}

    def _analyze_video(
        self, 
        reader: ClipReader,
        within: Optional[List[Tuple[int, int]]] = None,
        people_of_clip: Optional[PeopleOfClip] = None,
    ) -> Tuple[Dict[str, SpeciesResult], int, int, List[ProcessingLogEntry], Optional[Dict], Dict, Optional['ObjectTracker']]:
        """Analyze video frames and collect species detections.
        
        Samples the whole clip evenly, or with ``within`` only these
        stretches (first, last frame) of it, as closely as
        ``_closer_look_stride`` allows. ``people_of_clip`` holds the people
        an earlier look found, and takes in those this one finds.

        Uses object tracking (if enabled) to consolidate classifications for 
        the same animal across frames, producing one species per tracked object.
        
        Returns:
            (species_results dict, raw_detection_count, filtered_count, processing_log, tracking_summary, video_metadata, tracker)
        """
        cap = reader.cap
        total_frames = reader.total_frames
        # Get video FPS and calculate sample rate
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        
        # When tracking is enabled, sample more frequently for better track continuity
        # Without tracking, we can sample less frequently since we just need species votes
        if self.tracking_enabled:
            # For tracking, default to every 3rd frame (~5-10 fps effective) to give
            # ByteTrack enough visual overlap. Honor an explicit config override so
            # users can trade tracking quality for speed (e.g. sample_rate=5 cuts
            # SpeciesNet inference cost ~40% with negligible quality loss for normal
            # animal motion).
            actual_sample_rate = self.sample_rate if self.sample_rate and self.sample_rate > 0 else 3
        else:
            # For non-tracking: ~1 frame per second is fine
            smart_sample_rate = max(1, min(int(fps), 30))
            actual_sample_rate = self.sample_rate if self.sample_rate > 1 else smart_sample_rate
        
        # "Frames to analyse": a ceiling on the whole clip, on top of the rate.
        # It was read from the config and thrown away, so a long clip had no
        # bound at all.
        max_frames = int(getattr(self.settings, 'max_frames', 0) or 0)
        if max_frames > 0 and total_frames > 0:
            needed = -(-total_frames // max_frames)   # ceil
            if needed > actual_sample_rate:
                LOGGER.info(
                    "Sampling every %d frames instead of every %d: %d frames capped to %d",
                    needed, actual_sample_rate, total_frames, max_frames,
                )
                actual_sample_rate = needed

        if within is not None:
            actual_sample_rate = self._closer_look_stride(within)

        effective_fps = fps / actual_sample_rate
        
        # Build video metadata for logging
        video_metadata = {
            "fps": fps,
            "total_frames": total_frames,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            "actual_sample_rate": actual_sample_rate,
            "effective_fps": effective_fps,
            "duration_seconds": total_frames / fps if fps > 0 else 0,
            "frames_to_analyze": (total_frames + actual_sample_rate - 1) // actual_sample_rate
            if within is None else sum(b // actual_sample_rate - (a - 1) // actual_sample_rate for a, b in within),
        }
        
        LOGGER.info("Video fps=%.1f, sample_rate=%d (effective %.1f fps, tracking=%s)", 
                   fps, actual_sample_rate, effective_fps, self.tracking_enabled)
        
        # Create tracker if enabled, using settings for buffer size
        tracker = create_tracker(
            enabled=self.tracking_enabled, 
            frame_rate=effective_fps,
            lost_track_buffer=self.settings.lost_track_buffer,
            keep_unlinked=True,
        )
        if tracker:
            LOGGER.info("Object tracking enabled for post-processing (lost_buffer=%d)", 
                       self.settings.lost_track_buffer)
        
        # (frame_idx, box) -> the pet that sighting resembles most, and how much
        pets = self._pets_of(reader.path) if tracker else []
        resembles: Dict[Tuple, Tuple[str, float]] = {}
        # What the detector was sure is a person, and every animal's look, to
        # tell the people it took for one.
        people_of_clip = people_of_clip or PeopleOfClip()
        people = people_of_clip.seen
        looks: Dict[Tuple, np.ndarray] = {}

        species_results: Dict[str, SpeciesResult] = {}
        raw_detection_count = 0
        filtered_count = 0
        processing_log: List[ProcessingLogEntry] = []
        non_animal_boxes = people_of_clip.boxes  # person/vehicle boxes, for the shadow test
        non_animal_boxes.look_alikes = set()     # an earlier look's are not this one's
        frames_inferred = 0   # sampled frames handed to the detector
        inference_errors = 0  # ...on which it raised
        first_error: Optional[str] = None
        
        for frame_idx, frame, infer_result in self._inferred_frames(reader, actual_sample_rate, within):
            frames_inferred += 1
            try:
                if isinstance(infer_result, Exception):
                    raise infer_result

                # Handle both return formats (with/without filtered)
                if isinstance(infer_result, tuple):
                    detections, detector_filtered = infer_result
                else:
                    detections = infer_result
                    detector_filtered = []

                raw_detection_count += len(detections) + len(detector_filtered)

                # Log detector-level filtering (exotic species, etc.)
                for det, reason in detector_filtered:
                    processing_log.append(ProcessingLogEntry(
                        frame_idx=frame_idx,
                        event="detector_filtered",
                        species=det.species,
                        confidence=det.confidence,
                        reason=reason,
                        bbox=det.bbox,
                    ))
                    filtered_count += 1
                    if reason.startswith(NON_ANIMAL_REASON_PREFIX) and det.bbox:
                        non_animal_boxes.add(frame_idx, det.bbox)
                        if det.species == PERSON and self.settings.person_shadow_enabled:
                            people.add(frame_idx, frame, det.bbox, det.confidence)

                for det in detections:
                    if det.look is not None and det.bbox:
                        looks[(frame_idx, tuple(det.bbox))] = det.look
                        if pets:
                            resembles[(frame_idx, tuple(det.bbox))] = closest(pets, det.look)

                if tracker:
                    # ALWAYS update tracker, even with empty detections.
                    # This keeps ByteTrack's internal frame counter synchronized
                    # so lost_track_buffer and Kalman filter predictions work correctly.
                    # Without this, blank frames don't advance the counter,
                    # corrupting track association for subsequent detections.
                    tracked = tracker.update(detections, frame, frame_idx=frame_idx)
                    # No copy of the frame is kept here: TrackInfo already
                    # holds each track's best frames, and a list of every
                    # sampled frame grew to tens of GB on a long clip.
                    
                    # Log tracking assignments
                    for track_id, det in tracked.items():
                        processing_log.append(ProcessingLogEntry(
                            frame_idx=frame_idx,
                            event="tracked",
                            species=det.species,
                            confidence=det.confidence,
                            track_id=track_id,
                            reason=f"Assigned to track {track_id}",
                        ))

                # Still process detections for non-tracked fallback
                valid, filtered, filter_log = self._process_detections_with_log(
                    detections, frame, species_results, frame_idx
                )
                filtered_count += filtered
                processing_log.extend(filter_log)

            except Exception as e:
                # Counted, not just logged: a frame the detector could not
                # judge is not a frame without an animal (see process_clip).
                inference_errors += 1
                if first_error is None:
                    first_error = f"{type(e).__name__}: {e}"
                    LOGGER.warning("Detection failed on frame %d: %s", frame_idx, e, exc_info=True)
                else:
                    LOGGER.warning("Detection failed on frame %d: %s", frame_idx, e)
                processing_log.append(ProcessingLogEntry(
                    frame_idx=frame_idx,
                    event="error",
                    species="",
                    confidence=0.0,
                    reason=str(e),
                ))

        video_metadata["frames_read"] = reader.frames_read
        video_metadata["frames_inferred"] = frames_inferred
        video_metadata["inference_errors"] = inference_errors
        if first_error is not None:
            video_metadata["first_inference_error"] = first_error
        
        # Person-shadow filter first, so no merge below can fold a shadow
        # fragment into a real animal's track.
        shadow_tracks = 0
        shadow_track_boxes: set = set()   # (frame_idx, bbox) of every detection in a dropped track
        cap = reader.cap

        rabbits = self._like_rabbits(reader.path, looks, species_results) if tracker else {}

        def conclude(tracker, species_results, log, cap) -> _Conclusion:
            return self._conclude(
                tracker, species_results, log, non_animal_boxes, shadow_track_boxes, shadow_tracks,
                resembles, cap, fps, actual_sample_rate, frames_inferred, raw_detection_count, rabbits)

        before = None
        alike: List[ProcessingLogEntry] = []
        if self.settings.person_shadow_enabled and non_animal_boxes:
            if tracker:
                shadow_tracks, shadow_log = self._drop_person_shadow_tracks(
                    tracker, non_animal_boxes, dropped_boxes=shadow_track_boxes)
                processing_log.extend(shadow_log)
            alike = self._people_among(people, looks, pets, resembles, processing_log, tracker)
        if alike:
            LOGGER.info("%d of %d detections look like the people in the clip; "
                        "weighing it with them first, then without", len(alike), len(looks))
            before = conclude(
                tracker.snapshot() if tracker else None,
                self._copies(species_results), list(processing_log), None)
            processing_log.extend(alike)
            non_animal_boxes.look_alikes = {(e.frame_idx, tuple(e.bbox)) for e in alike}
            if tracker:
                shadow_tracks += self._take_out_people(tracker, non_animal_boxes)
                # A track may be a shadow now that its other sightings are gone.
                more, shadow_log = self._drop_person_shadow_tracks(
                    tracker, non_animal_boxes, dropped_boxes=shadow_track_boxes)
                shadow_tracks += more
                processing_log.extend(shadow_log)

        end = conclude(tracker, species_results, processing_log, cap)
        if before is not None:
            end = self._people_only(before, end, alike, processing_log, shadow_tracks, frames_inferred, cap)
        video_metadata["detection_frames"] = end.detection_frames
        video_metadata["cautious_names"] = end.cautious
        if end.set_aside:
            video_metadata["species_set_aside"] = end.set_aside
        return (end.species_results, raw_detection_count, filtered_count, processing_log,
                end.tracking_summary, video_metadata, end.tracker)

    def _conclude(
        self,
        tracker: Optional[ObjectTracker],
        species_results: Dict[str, SpeciesResult],
        processing_log: List[ProcessingLogEntry],
        non_animal_boxes: NonAnimalBoxes,
        shadow_track_boxes: set,
        shadow_tracks: int,
        resembles: Dict[Tuple, Tuple[str, float]],
        cap: Optional[cv2.VideoCapture],
        fps: float,
        sample_stride: int,
        frames_inferred: int,
        raw_detection_count: int,
        rabbits: Dict[Tuple, Likeness],
    ) -> _Conclusion:
        """From tracks and per-frame votes to the animals in the clip.

        Works on what it is given: the tracks are joined, ``species_results``
        loses its shadows and ``processing_log`` grows. ``_analyze_video``
        runs it a second time, on copies, when people were recognised by
        their looks. Without ``cap`` no key frame is read from the clip.

        It asks for ``cautious`` names first, which take more than a stray
        frame and call a blur no dog. That must cost no clip, and could: an
        "animal" beside an excluded squirrel counts as the squirrel, some
        cameras exclude "animal", and a dog not recognised has been read as
        anything. So where the live path would delete the clip on those
        names, it gets the ones it would have had without the caution, and
        goes only if it goes on them as well.

        Before either, wildlife gets the name where the pet is in the clip too
        (``_find_wildlife``), on the same condition: where that would lose the
        clip it is added up without it.

        And before all of those, the same with a rabbit taken for a deer called
        a rabbit (``_name_rabbits``). It is asked with each of the cautious
        ones and not instead: a clip those keep and the last would not must
        still get to them.
        """
        if self.settings.person_shadow_enabled and non_animal_boxes:
            dropped_species = self._drop_person_shadow_species(
                species_results, processing_log, non_animal_boxes, cap,
                shadow_track_boxes=shadow_track_boxes)
            if dropped_species:
                processing_log.append(ProcessingLogEntry(
                    frame_idx=-1, event="person_shadow", species=", ".join(dropped_species),
                    confidence=0.0,
                    reason=(f"Dropped {len(dropped_species)} per-frame species whose every "
                            f"detection sat on a person/vehicle box"
                            + (" or looks like the clip's people" if non_animal_boxes.look_alikes else "")),
                ))

        if tracker:
            processing_log.extend(self._link_tracks(tracker, fps, sample_stride))

        so_far = len(processing_log)
        rules = [(True, False, False), (False, False, False)]
        if tracker and resembles:
            rules.insert(0, (True, True, False))
        if tracker and rabbits:
            rules = [(True, wildlife, True) for cautious, wildlife, _ in rules if cautious] + rules
        for cautious, wildlife, by_looks in rules:
            del processing_log[so_far:]
            last = not cautious
            end = self._add_up(
                tracker.snapshot() if tracker and not last else tracker,
                species_results if last else self._copies(species_results),
                processing_log, non_animal_boxes, shadow_track_boxes, shadow_tracks, resembles, cap,
                frames_inferred, raw_detection_count, rabbits if by_looks else {}, cautious, wildlife)
            if not any(self._goes(end, frames_inferred)):
                break
        return end

    @staticmethod
    def _copies(species_results: Dict[str, SpeciesResult]) -> Dict[str, SpeciesResult]:
        """Results that can be changed without touching these. They share the frames."""
        return {name: dataclasses.replace(result, key_frames=list(result.key_frames))
                for name, result in species_results.items()}

    def _add_up(
        self,
        tracker: Optional[ObjectTracker],
        species_results: Dict[str, SpeciesResult],
        processing_log: List[ProcessingLogEntry],
        non_animal_boxes: NonAnimalBoxes,
        shadow_track_boxes: set,
        shadow_tracks: int,
        resembles: Dict[Tuple, Tuple[str, float]],
        cap: Optional[cv2.VideoCapture],
        frames_inferred: int,
        raw_detection_count: int,
        rabbits: Dict[Tuple, Likeness],
        cautious: bool,
        wildlife: bool,
    ) -> _Conclusion:
        """Name the linked tracks, merge them, and weigh what the camera excludes.

        ``cautious`` asks more of a likeness to a pet (``_hard_to_tell``) and
        of every final name (``pick_species_by_lineage``), ``wildlife`` has
        the pet stand back for a wild animal (``_find_wildlife``), and with
        ``rabbits`` a deer that looks like one is one (``_name_rabbits``); see
        ``_conclude``.
        """
        wild: set = set()       # sightings, as (frame, box)
        pets: set = set()
        if tracker:
            if resembles:
                if wildlife:
                    wild = self._find_wildlife(tracker, resembles, cautious)
                processing_log.extend(self._name_pets(tracker, resembles, species_results, cautious))
                pets = {self._sighting(c) for info in tracker.tracks.values() if info.is_pet
                        for c in info.classifications}
            if rabbits:
                processing_log.extend(self._name_rabbits(tracker, rabbits, resembles, species_results))
            processing_log.extend(self._merge_tracks(tracker))
            # From here on: what joins two tracks goes by any hint of a name.
            for info in tracker.tracks.values():
                info.cautious = cautious

        # If tracking was used and we have tracked objects, build results from tracks
        tracking_summary = None
        if tracker and tracker.active_track_count > 0:
            self._find_missing_key_frames(tracker, species_results, cap)
            tracked_results, track_log, tracking_summary = self._build_tracked_species_results_with_log(
                tracker
            )
            processing_log.extend(track_log)
            tracking_summary["person_shadow_tracks"] = shadow_tracks

            if tracked_results:
                LOGGER.info("Tracking consolidated %d detections into %d tracked objects",
                           raw_detection_count, len(tracked_results))
                detection_frames, set_aside = self._weigh_exclusions(
                    tracked_results, processing_log, non_animal_boxes, shadow_track_boxes,
                    frames_inferred, tracker=tracker)
                if wild and pets:
                    set_aside = self._name_for_wildlife(
                        tracker, wild, pets, tracked_results, set_aside, processing_log)
                return _Conclusion(
                    tracked_results, tracking_summary, tracker, detection_frames, set_aside, cautious)
            # Every track resolved to a non-animal. The tracker has explained
            # each detection, so the per-frame votes below must not resurrect
            # them as a species.
            LOGGER.info("Tracking found %d object(s) but none is an animal", tracker.active_track_count)
            return _Conclusion({}, tracking_summary, None, 0, cautious=cautious)

        if shadow_tracks:
            # Every track was a person's shadow; leave that on record.
            tracking_summary = {"total_tracks": 0, "animal_tracks": 0, "tracks": [],
                                "person_shadow_tracks": shadow_tracks}

        # Fallback to non-tracked results
        detection_frames, set_aside = self._weigh_exclusions(
            species_results, processing_log, non_animal_boxes, shadow_track_boxes, frames_inferred,
            tracker=tracker)
        for result in species_results.values():
            result.key_frames = result.key_frames[:MAX_KEY_FRAMES_PER_SPECIES]
        return _Conclusion(species_results, tracking_summary, None, detection_frames, set_aside, cautious)

    def _link_tracks(
        self, tracker: ObjectTracker, fps: float, sample_stride: int,
    ) -> List[ProcessingLogEntry]:
        """Follow each animal from one sighting to the next by where it was going.

        Places the detections ByteTrack left out (``ObjectTracker.
        link_by_motion``). Runs after the person-shadow filter, or a person's
        boxes would be strung onto the dog beside them, and before the merges,
        which then have whole tracks to judge by.
        """
        settings = self.settings
        tracker.keep_apart = self._exclusion_boundary()
        lone = len(tracker.unlinked)
        joined = tracker.link_by_motion(
            fps, sample_stride, reach=settings.spatial_merge_reach if settings.spatial_merge_enabled else 0)
        if not joined:
            return []
        return [ProcessingLogEntry(
            frame_idx=-1, event="motion_link", species="", confidence=0.0,
            reason=f"Made {joined} joins along the animals' paths, with {lone} detections "
                   f"that had no track to place",
        )]

    def _name_pets(
        self,
        tracker: ObjectTracker,
        resembles: Dict[Tuple, Tuple[str, float]],
        per_frame: Dict[str, SpeciesResult],
        cautious: bool = False,
    ) -> List[ProcessingLogEntry]:
        """Call the household's own dogs dogs, whatever the species model read.

        Judged a track at a time, on the middle one of its sightings: a
        single one can resemble the dog by chance, and the dog itself is now
        and then a blur. A species model that is sure of another animal is
        believed (``_sure_of_another``), and a track that another animal
        walked into is left as it was (``_another_among``): a name for all of
        it would take that animal's away, and where dogs are excluded delete
        it. So is a track hardly any of which could be compared. One sighting
        alone, beside other tracks, names nothing: it has no vote by itself,
        and taken from the family it was read as, the rest of that family may
        have none either.

        Runs after the link, which makes the tracks whole, and before the
        merges, which would keep the dog's stretch as a "bird" apart from its
        stretch as a "cat". ``per_frame`` follows, so the key frames it holds
        are found under the new name.

        Only the name changes. The sightings, their confidence and what is
        measured against ``min_detection_frames`` stay as they are, and the
        log's "accepted" entries still say what the species model said.
        """
        log: List[ProcessingLogEntry] = []
        recognized: List[Tuple[TrackInfo, str]] = []
        for track_id, info in tracker.tracks.items():
            judged = self._judge_pet(info, resembles, cautious)
            if judged is None:
                continue
            verdict, name, likeness, sightings, needed = judged
            info.is_pet = verdict == "Looks like"
            read_as = collections.Counter(c.species for c in info.classifications)
            log.append(ProcessingLogEntry(
                frame_idx=-1, event="pet_recognized" if info.is_pet else "pet_compared",
                species=PET_SPECIES if info.is_pet else info.get_best_species()[0],
                confidence=round(likeness, 3), track_id=track_id,
                reason=f"{verdict} {name}: likeness {likeness:.2f} in the middle of {sightings} "
                       f"sightings, {needed:.2f} needed. Read as "
                       + ", ".join(f"{species} x{count}" for species, count in read_as.most_common()),
            ))
            if info.is_pet:
                recognized.append((info, f"looks like {name} ({likeness:.2f} over {sightings} sightings)"))

        if len(recognized) == 1 and len(tracker.tracks) > 1 and len(recognized[0][0].classifications) == 1:
            entry = next(e for e in log if e.event == "pet_recognized")
            entry.event, entry.species = "pet_compared", recognized[0][0].get_best_species()[0]
            entry.reason += ". Not renamed: one sighting alone, beside other tracks"
            return log
        for info, why in recognized:
            for c in info.classifications:
                self._move_vote(per_frame, c, PET_SPECIES)
            info.rename(PET_SPECIES)
            LOGGER.info("Track %d %s", info.track_id, why)
        return log

    @staticmethod
    def _sighting(c: TrackClassification) -> Tuple:
        """What tells one sighting from every other, as ``resembles`` is keyed."""
        return c.frame_idx, tuple(c.bbox or ())

    def _judge_pet(
        self, info: TrackInfo, resembles: Dict[Tuple, Tuple[str, float]], cautious: bool,
    ) -> Optional[Tuple[str, str, float, int, float]]:
        """``(verdict, pet, likeness, sightings compared, likeness needed)`` of one
        track, or None when there is nothing to compare. "Looks like" is a yes."""
        found = [resembles[key] for key in map(self._sighting, info.classifications) if key in resembles]
        if not found:
            return None
        name = collections.Counter(name for name, _ in found).most_common(1)[0][0]
        likeness = float(np.median([score for _, score in found]))
        few = len(found) < PET_SIGHTINGS or cautious and self._hard_to_tell(info, len(found))
        needed = PET_LIKENESS_FEW if few else PET_LIKENESS
        sure = self._sure_of_another(info)
        other = self._another_among(info, resembles)
        verdict = ("Not close enough to" if likeness < needed
                   else "Too few pictures to compare with" if 2 * len(found) < len(info.classifications)
                   else f"The species model is sure of {sure}, though it looks like" if sure
                   else f"With {other} on the same track, though it looks like" if other
                   else "Looks like")
        return verdict, name, likeness, len(found), needed

    def _name_rabbits(
        self,
        tracker: ObjectTracker,
        rabbits: Dict[Tuple, Likeness],
        resembles: Dict[Tuple, Tuple[str, float]],
        per_frame: Dict[str, SpeciesResult],
    ) -> List[ProcessingLogEntry]:
        """Call the rabbits the species model took for deer rabbits (``rabbits.py``).

        Only what it calls a deer is asked about, and only whether it is a
        rabbit. A track is judged on the middle one of its sightings, unless
        some are plainly a deer's: then a deer came along the same path, and
        the name stays. A sighting outside every track is judged alone, since
        two of them can name a clip.

        The dog has been read as a deer too, and lies between the two: one in
        six of its pictures passes for a rabbit there. So this runs after the
        pets are named, and what resembles a pet more than the rabbits, if not
        enough to be named for it, is left alone: that leaves one in two
        hundred, and of the rabbits none was nearer the dog. It runs before the
        merges, so that the rabbit's stretch as a "deer" joins its stretch as a
        rabbit. As with a pet only the name changes, and the log's "accepted"
        entries still say what the species model said.
        """
        log: List[ProcessingLogEntry] = []

        def judge(sightings: List[TrackClassification], label: str, track_id: Optional[int]) -> Optional[str]:
            """The rabbit's name, if that is what these are, and why in the log."""
            found = [rabbits[key] for key in map(self._sighting, sightings) if key in rabbits]
            if not found:
                return None
            margin = float(np.median([f.margin for f in found]))
            likeness = float(np.median([f.rabbit for f in found]))
            needed = RABBIT_MARGIN if len(found) > 1 else RABBIT_MARGIN_ALONE
            deer = sum(f.margin <= RABBIT_DEER_MARGIN for f in found)
            pet = [resembles[key] for key in map(self._sighting, sightings) if key in resembles]
            verdict = ("Not closer to" if margin < needed
                       else "Too little like" if likeness < RABBIT_LIKENESS
                       else "Too few pictures to compare with" if 2 * len(found) < len(sightings)
                       else "With a deer on the same track, though closer to" if deer >= RABBIT_DEER_SIGHTINGS
                       else f"More like {pet[0][0]} than" if pet and np.median([p[1] for p in pet]) > likeness
                       else "Looks like")
            is_rabbit = verdict == "Looks like"
            read_as = collections.Counter(c.species for c in sightings)
            name = RABBIT
            if is_rabbit:
                own = {s: (n, 0.0) for s, n in read_as.items() if family_label(s) == RABBIT}
                name = pick_species_by_lineage(own) if own else RABBIT
            log.append(ProcessingLogEntry(
                frame_idx=sightings[0].frame_idx if track_id is None else -1,
                event="rabbit_recognized" if is_rabbit else "rabbit_compared",
                species=name if is_rabbit else label, confidence=round(likeness, 3), track_id=track_id,
                reason=f"{verdict} this camera's rabbits: {margin:+.2f} against its deer in the middle of "
                       f"{len(found)} sightings, {needed:+.2f} needed. Read as "
                       + ", ".join(f"{species} x{count}" for species, count in read_as.most_common()),
            ))
            return name if is_rabbit else None

        for track_id, info in tracker.tracks.items():
            label = info.get_best_species()[0]
            if info.is_pet or family_label(label) != DEER:
                continue
            name = judge(info.classifications, label, track_id)
            if name:
                for c in info.classifications:
                    self._move_vote(per_frame, c, name)
                info.rename(name)
                LOGGER.info("Track %d, read as a deer, looks like this camera's rabbits", track_id)
        for lone in tracker.unlinked:
            if family_label(lone.species) == DEER and judge([lone], lone.species, None):
                self._move_vote(per_frame, lone, RABBIT)
                lone.species, lone.taxonomy = RABBIT, None
        return log

    def _find_wildlife(
        self, tracker: ObjectTracker, resembles: Dict[Tuple, Tuple[str, float]], cautious: bool,
    ) -> set:
        """The sightings, as (frame, box), of every animal that is wildlife for certain.

        The dog has the run of the yard and most of the frames, so a deer it
        chased off and a rabbit that had sat there until it came were both
        filed as the dog (2026-12-20). The rabbit had even gone from the log:
        the link had made one track of the two, and the likeness of the rest
        named it all. So a stretch of a track that is another animal, with
        what is left recognised as the pet, becomes a track of its own here.

        For certain, because the mistake to fear is the dog itself, read as a
        deer (the ``WILD_*`` constants). A family the pet was read as in a
        sighting that does look like it, anywhere in the clip, proves nothing.
        """
        key = self._sighting

        def alike(c: TrackClassification) -> Optional[float]:
            return resembles[key(c)][1] if key(c) in resembles else None

        def like_the_pet(c: TrackClassification) -> bool:
            return (alike(c) or 0.0) >= PET_LIKENESS

        def unlike_the_pet(c: TrackClassification) -> bool:
            return alike(c) is not None and alike(c) < WILD_LIKENESS

        def by_family(sightings: Iterable[TrackClassification]) -> Dict[str, List[TrackClassification]]:
            """Those that name a family or something in it."""
            families: Dict[str, List[TrackClassification]] = {}
            for c in sightings:
                if species_rank(c.species) >= FAMILY_RANK:
                    families.setdefault(family_label(c.species), []).append(c)
            return families

        def is_sure(info: TrackInfo, sightings: List[TrackClassification]) -> bool:
            return self._sure_of_another(dataclasses.replace(info, classifications=sightings)) is not None

        def is_wild(sightings: List[TrackClassification], sure: bool) -> bool:
            """Whether most of these that name a family name one wild animal's, for certain."""
            families = by_family(sightings)
            family, seen = max(families.items(), key=lambda kv: len(kv[1]), default=(None, []))
            if not seen or len(seen) < WILD_AGREEMENT * sum(map(len, families.values())):
                return False
            votes = collections.Counter(c.species for c in seen)
            if could_be_domestic(pick_species_by_lineage({s: (n, 0.0) for s, n in votes.items()})):
                return False
            compared = [score for score in map(alike, seen) if score is not None]
            return sure or (
                len(compared) >= WILD_SIGHTINGS and float(np.median(compared)) < WILD_LIKENESS
                and (max(c.confidence for c in seen) >= WILD_CONFIDENCE or len(seen) >= WILD_SIGHTINGS_PLENTY))

        def stretch_of_another(info: TrackInfo) -> List[TrackClassification]:
            """A wild animal's part of a track the rest of which is the pet.

            All of what comes before the pet, or after it: with the pet on the
            same path on either side, what is in between is the pet in a blur.
            The cut is where the looks change. A frame that names nobody, left
            on the wrong side of it, has the merges join the two again.
            """
            in_order = sorted(info.classifications, key=lambda c: c.frame_idx)
            for seen in by_family(info.classifications).values():
                first, last = min(c.frame_idx for c in seen), max(c.frame_idx for c in seen)
                for rest in ([c for c in in_order if c.frame_idx > last],
                             [c for c in reversed(in_order) if c.frame_idx < first]):
                    rest = list(itertools.dropwhile(unlike_the_pet, rest))
                    others = {key(c) for c in rest}
                    stretch = [c for c in info.classifications if key(c) not in others]
                    sure = is_sure(info, stretch)
                    if (len(rest) < 2 or not is_wild(stretch, sure)
                            or not sure and any(map(like_the_pet, stretch))):
                        continue
                    judged = self._judge_pet(dataclasses.replace(info, classifications=rest), resembles, cautious)
                    if judged is not None and judged[0] == "Looks like":
                        return stretch
            return []

        pet: List[TrackClassification] = []
        others: List[Tuple[int, List[TrackClassification], bool]] = []
        for track_id, info in tracker.tracks.items():
            animal = stretch_of_another(info)
            judged = None if animal else self._judge_pet(info, resembles, cautious)
            if animal or judged is not None and judged[0] == "Looks like":
                apart = {key(c) for c in animal}
                pet.extend(c for c in info.classifications if key(c) not in apart)
            else:
                pet.extend(filter(like_the_pet, info.classifications))
            animal = animal or info.classifications
            sure = is_sure(info, animal)
            if is_wild(animal, sure):
                others.append((track_id, animal, sure))

        pet_read_as = set(by_family(pet))

        def is_the_pet_again(animal: List[TrackClassification]) -> bool:
            """In the pet's own place, or read as the pet itself was."""
            in_its_place = sum(any(_bbox_iou(c.bbox, p.bbox) >= WILD_SAME_PLACE for p in pet) for c in animal)
            return 2 * in_its_place >= len(animal) or not pet_read_as.isdisjoint(by_family(animal))

        wild: set = set()
        for track_id, animal, sure in others:
            if not sure and is_the_pet_again(animal):
                continue
            sightings = {key(c) for c in animal}
            if len(animal) < len(tracker.tracks[track_id].classifications):
                tracker.split_track(track_id, lambda c: key(c) in sightings)
            wild |= sightings
        return wild

    def _name_for_wildlife(
        self,
        tracker: ObjectTracker,
        wild: set,
        pets: set,
        species_results: Dict[str, SpeciesResult],
        set_aside: List[str],
        processing_log: List[ProcessingLogEntry],
    ) -> List[str]:
        """The species with no vote in the clip's name: with wildlife beside the
        pet, every other one.

        Asked of the tracks as the merges left them. They go by place, and
        what they join to the pet's track after all (a body length from it and
        two seconds away) is the pet. Nor has an animal a name to give that the
        camera excludes, or the clip would be deleted.
        """
        excludes = {normalize_species_label(s) for s in self.settings.exclude_species}
        names = set()
        for info in tracker.tracks.values():
            species, sightings = info.get_best_species()[0], {self._sighting(c) for c in info.classifications}
            if sightings & pets or not sightings & wild:
                continue
            if (species in species_results and species not in set_aside and not could_be_domestic(species)
                    and species_rank(species) >= FAMILY_RANK
                    and not (excludes and species_matches_exclude(species, excludes))):
                names.add(species)
        if not names:
            return set_aside
        waiting = [s for s in species_results if s not in names and s not in set_aside]
        for species in waiting:
            processing_log.append(ProcessingLogEntry(
                frame_idx=-1, event="wildlife_first", species=species,
                confidence=species_results[species].confidence,
                reason=f"No vote in the clip's name beside {', '.join(sorted(names))}: wildlife comes "
                       f"before the household's pets",
            ))
        LOGGER.info("Naming the clip for %s rather than for the pet", ", ".join(sorted(names)))
        return [*set_aside, *waiting]

    @staticmethod
    def _another_among(info: TrackInfo, resembles: Dict[Tuple, Tuple[str, float]]) -> Optional[str]:
        """A family read in several sightings unlike the pet, and in none like it.

        The link joins what moves on from where the other left off, unless
        their labels differ from the order up. A raccoon that followed the dog
        read as a cat became one track with it.
        """
        like, unlike = set(), collections.Counter()
        for c in info.classifications:
            found = resembles.get((c.frame_idx, tuple(c.bbox or ())))
            if found is None or species_rank(c.species) < FAMILY_RANK:
                continue
            if found[1] >= PET_LIKENESS:
                like.add(family_label(c.species))
            else:
                unlike[family_label(c.species)] += 1
        return next((family for family, count in unlike.most_common()
                     if count >= PET_SIGHTINGS and family not in like), None)

    @staticmethod
    def _hard_to_tell(info: TrackInfo, sightings: int) -> bool:
        """Whether a likeness to the pet says less of this track than it usually does.

        Because there is little to go on, or because a fair part of it was
        read as a family well away from the pet's.
        """
        if sightings < PET_SIGHTINGS_PLENTY:
            return True
        order = species_lineage(PET_SPECIES)[:FAMILY_RANK - 1]
        unlike = sum(species_rank(c.species) >= FAMILY_RANK
                     and species_lineage(c.species)[:FAMILY_RANK - 1] != order for c in info.classifications)
        return unlike >= PET_DOUBT_SHARE * len(info.classifications)

    @staticmethod
    def _sure_of_another(info: TrackInfo) -> Optional[str]:
        """The family the species model is sure this track belongs to, if not the pet's.

        Two real cats came as close to the spotted dog as the dog itself; it
        was 0.96 and 0.97 sure of them. The surest it was of a wrong family
        over five sightings of the dog was 0.94, so the bar has little room
        on either side.
        """
        if len(info.classifications) < PET_SURE_SIGHTINGS:
            return None
        families: Dict[str, List[float]] = {}
        for c in info.classifications:
            if species_rank(c.species) >= FAMILY_RANK:
                families.setdefault(family_label(c.species), []).append(c.confidence)
        family, seen = max(families.items(), key=lambda kv: len(kv[1]), default=(None, []))
        if family is None or family == family_label(PET_SPECIES):
            return None
        unanimous = len(seen) >= PET_SURE_SHARE * len(info.classifications)
        return family if unanimous and float(np.median(seen)) >= PET_SURE_CONFIDENCE else None

    def _move_vote(self, per_frame: Dict[str, SpeciesResult], sighting: TrackClassification, species: str) -> None:
        """Count one sighting for ``species`` instead, its key frame included."""
        old = per_frame.get(sighting.species)
        if old is None or sighting.species == species:
            return
        new = per_frame.setdefault(species, SpeciesResult(
            species=species, confidence=0.0, count=0, specificity=self._calculate_specificity(species)))
        new.count += 1
        new.confidence = max(new.confidence, sighting.confidence)
        moved = [k for k in old.key_frames if k[2] == sighting.bbox]
        # All of them, over the limit too: another track's only picture may be
        # among them (_find_missing_key_frames).
        new.key_frames = sorted(new.key_frames + moved, key=lambda k: k[1], reverse=True)
        old.key_frames = [k for k in old.key_frames if k[2] != sighting.bbox]
        old.count -= 1
        if old.count <= 0:
            del per_frame[sighting.species]

    def _exclusion_boundary(self) -> Optional[Callable[[TrackInfo, TrackInfo], bool]]:
        """Which tracks must stay two because the camera excludes one of the animals.

        A detection counts for the species of the track it ends up in, and a
        clip named for an excluded animal is deleted. So where place alone
        would join the two, an excluded animal's track never takes in one that
        shows another animal, by enough frames to keep the clip on its own
        (``min_detection_frames``): twelve frames of a dog went into the
        forty-three of a squirrel that way, and the clip with them. Labels on
        one branch may be one animal and are not kept apart: an "animal" beside
        the squirrel, or the first frame of a fox, which alone is no more than
        "canidae" and so what excluding "dog" excludes. The passes that go by
        species still join a family's tracks (a dog and the coyote it was read
        as) when they follow closely.
        """
        excludes = {normalize_species_label(s) for s in self.settings.exclude_species}
        if not excludes:
            return None
        needed = max(1, int(self.settings.min_detection_frames or 1))

        def stay_apart(one: TrackInfo, other: TrackInfo) -> bool:
            first, second = one.get_best_species()[0], other.get_best_species()[0]
            if species_matches_exclude(first, excludes) == species_matches_exclude(second, excludes):
                return False
            if species_matches_exclude(second, excludes):
                other, first, second = one, second, first
            # ``first`` is the excluded one now, ``second`` the species of ``other``.
            if all(a == b for a, b in zip(species_lineage(first), species_lineage(second))):
                return False
            named = set(labels_under(second, {c.species for c in other.classifications}))
            return len({c.frame_idx for c in other.classifications if c.species in named}) >= needed

        return stay_apart

    def _find_missing_key_frames(
        self,
        tracker: ObjectTracker,
        per_frame: Dict[str, SpeciesResult],
        cap: Optional[cv2.VideoCapture],
    ) -> None:
        """Get each track's key frame where its best sighting came without one.

        The detections ``_link_tracks`` places are kept without their frames:
        at 12 MB each, a long clip of them would be gigabytes. And which of a
        track's sightings makes its best picture (``key_frames``) is only
        settled once the track is whole, because a blur is judged against the
        animal's other sightings. ``per_frame`` holds the most confident
        frames of each label, which is sometimes where the missing one is;
        otherwise it is read from the clip again, at most one a track. A clip
        that cannot be read again leaves the best frame there is of the
        track, so no animal goes without a picture for that.
        """
        held = {(species, tuple(bbox)): (frame, conf)
                for species, result in per_frame.items()
                for frame, conf, bbox in result.key_frames if bbox}

        for info in tracker.tracks.values():
            sighting = info.missing_key_frame()
            if sighting is None:
                continue
            frame, conf = held.get((sighting.species, tuple(sighting.bbox)), (None, None))
            if frame is None or conf != sighting.confidence:
                frame = self._frame_at(cap, sighting.frame_idx)
            if frame is None and info.best_frame is None:
                others = [c for c in info.classifications
                          if c.bbox and (c.species, tuple(c.bbox)) in held]
                if others:
                    sighting = max(others, key=info.picture_ranking())
                    frame = held[(sighting.species, tuple(sighting.bbox))][0]
            if frame is not None:
                info.hold_frame(sighting, frame)

    @staticmethod
    def _frame_at(cap: Optional[cv2.VideoCapture], frame_idx: int) -> Optional[np.ndarray]:
        """One frame of the clip, for a key frame; None if it cannot be read."""
        if cap is None:
            return None
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
        except Exception as e:  # noqa: BLE001 - a seek that fails costs a key frame, not the analysis
            LOGGER.debug("Could not re-read frame %d for a key frame: %s", frame_idx, e)
            return None
        return frame if ok else None

    def _merge_tracks(self, tracker: ObjectTracker) -> List[ProcessingLogEntry]:
        """Stitch the remaining fragments back into one track per animal.

        Runs the merge passes in order and returns a log entry for each pass
        that changed something. The order matters: the spatial passes need
        no species agreement; the same-species and hierarchical passes build
        the long tracks; and only once those exist can a one-frame fragment
        sitting inside one of them (a dog read as "felidae" for a single
        frame) be seen for what it is, a minority vote and not a second
        animal. The two closing passes absorb only tracks with fewer than
        ``min_specific_detections`` classifications, so a real second animal
        that stayed for a while keeps its own track.
        """
        log: List[ProcessingLogEntry] = []

        def note(event: str, reason: str) -> None:
            log.append(ProcessingLogEntry(
                frame_idx=-1, event=event, species="", confidence=0.0, reason=reason,
            ))

        settings = self.settings
        weak_limit = max(1, int(settings.min_specific_detections))

        if settings.spatial_merge_enabled:
            # FIRST pass: Spatial merge - most reliable!
            # If an object appears in the same location across frames, it's the same object
            # regardless of species classification changes
            spatial_merged = tracker.merge_spatially_adjacent_tracks(
                iou_threshold=settings.spatial_merge_iou,
                max_frame_gap=settings.spatial_merge_gap,
                reach=settings.spatial_merge_reach,
            )
            if spatial_merged > 0:
                note("spatial_merge",
                     f"Merged {spatial_merged} tracks based on spatial continuity "
                     f"(IoU≥{settings.spatial_merge_iou} or centre within "
                     f"{settings.spatial_merge_reach} body lengths, gap≤{settings.spatial_merge_gap})")

            # Merge spurious parallel tracks (overlapping in time but same location)
            # ByteTrack sometimes creates duplicate tracks when briefly losing an object
            overlap_merged = tracker.merge_overlapping_same_location_tracks(
                iou_threshold=settings.spatial_merge_iou
            )
            if overlap_merged > 0:
                note("overlap_merge",
                     f"Merged {overlap_merged} spurious parallel tracks (same location, overlapping time)")

            # Merge tracks that fill gaps in larger tracks' detection timelines
            # If a smaller track exists entirely within a gap of a larger track, merge them
            gap_merged = tracker.merge_gap_filling_tracks(
                iou_threshold=settings.spatial_merge_iou,
                reach=settings.spatial_merge_reach,
                reach_frames=settings.spatial_merge_gap,
            )
            if gap_merged > 0:
                note("gap_fill_merge",
                     f"Merged {gap_merged} tracks that filled detection gaps in larger tracks")

        if settings.merge_enabled:
            # Second pass: Merge fragmented tracks with the SAME species
            # This handles cases where ByteTrack loses a track due to movement
            # but later detections are clearly the same species
            merged_count = tracker.merge_similar_tracks(
                max_frame_gap=settings.same_species_merge_gap
            )
            if merged_count > 0:
                note("tracks_merged",
                     f"Merged {merged_count} fragmented tracks with same species "
                     f"(gap≤{settings.same_species_merge_gap})")

            # Third pass: Merge GENERIC tracks into more SPECIFIC tracks
            # E.g., "animal" track absorbed into "canidae" track if temporally adjacent
            # This only merges hierarchically compatible species (animal->mammal->canidae)
            if settings.hierarchical_merge_enabled:
                hierarchical_merged = tracker.merge_hierarchical_tracks(
                    max_frame_gap=settings.hierarchical_merge_gap,
                    min_specific_detections=settings.min_specific_detections,
                )
                if hierarchical_merged > 0:
                    note("hierarchical_merge",
                         f"Absorbed {hierarchical_merged} generic tracks into specific species tracks "
                         f"(gap≤{settings.hierarchical_merge_gap})")

            # Fourth pass: the gap-fill again, now that the passes above have
            # built the long tracks. A fragment inside a gap of one of them is
            # the same animal read differently for that moment. Only fragments
            # below min_specific_detections are absorbed.
            if settings.spatial_merge_enabled:
                late_gap_merged = tracker.merge_gap_filling_tracks(
                    max_detections=weak_limit - 1,
                    iou_threshold=settings.spatial_merge_iou,
                    reach=settings.spatial_merge_reach,
                    reach_frames=settings.spatial_merge_gap,
                )
                if late_gap_merged > 0:
                    note("gap_fill_merge",
                         f"Merged {late_gap_merged} tracks with fewer than {weak_limit} detections "
                         f"that filled gaps in the stitched tracks")

            # Fifth pass: a fragment the gap-fill cannot reach (no gap around
            # it, or a parallel duplicate) that a longer compatible track spans
            # in time and overlaps in space becomes a minority vote of that
            # track instead of a species of its own.
            weak_merged = tracker.merge_weak_tracks(min_detections=weak_limit)
            if weak_merged > 0:
                note("weak_track_merge",
                     f"Absorbed {weak_merged} tracks with fewer than {weak_limit} detections "
                     f"into the longer compatible track spanning them")

            # Last: Single animal mode - aggressively merge ALL non-overlapping tracks
            # Use this when you're sure there's only one animal in the video
            if settings.single_animal_mode:
                non_overlap_merged = tracker.merge_non_overlapping_tracks()
                if non_overlap_merged > 0:
                    note("single_animal_merge",
                         f"Single-animal mode: merged {non_overlap_merged} non-overlapping tracks into 1")

        # What is still a single detection is no animal of its own, but it
        # has its vote in the clip's name (_tracked_species_votes).
        tracker.set_aside_lone_detections()
        return log

    @staticmethod
    def _tracked_species_votes(tracker: ObjectTracker) -> Dict[str, Tuple[int, float]]:
        """``{species: (detections, best confidence)}`` over the tracks.

        Each track resolves to one species (``TrackInfo.get_best_species``)
        and brings all of its detections to it, so two dog tracks of 40 and
        36 detections are 76 detections of a dog. The count used to come from
        ``get_unique_species()``, which has already folded the tracks into
        one entry per species: every count was 1, and the clip's species fell
        to whichever track had the single most confident frame, a
        two-detection misread included.

        A detection that belongs to no track votes for its own label. It had
        no say at all while any track existed: an opossum passing at a trot
        was left to five "animal" frames, and a dog to a "bird" that sat
        still long enough to be tracked. One that nothing else in the clip
        agrees with, to the family, has no vote: a label beats the generic
        ones however few frames it has, so a single stray "reptile" beside an
        animal seen in seven frames would name the clip, and delete it.
        """
        votes: Dict[str, Tuple[int, float]] = {}
        for track_info in tracker.tracks.values():
            species, confidence, _ = track_info.get_best_species()
            if not species:
                continue
            count, best = votes.get(species, (0, 0.0))
            votes[species] = (count + len(track_info.classifications), max(best, confidence))
        seen = collections.Counter(
            family_label(c.species)
            for c in itertools.chain(tracker.unlinked,
                                     *(t.classifications for t in tracker.tracks.values())))
        for lone in tracker.unlinked:
            family = family_label(lone.species)
            if tracker.tracks and sum(seen[f] for f in labels_under(family, seen)) < 2:
                continue
            count, best = votes.get(lone.species, (0, 0.0))
            votes[lone.species] = (count + 1, max(best, lone.confidence))
        return votes

    def _build_tracked_species_results(
        self,
        tracker: ObjectTracker,
    ) -> Dict[str, SpeciesResult]:
        """Build species results from tracked objects.
        
        Each tracked object votes for its best species based on all classifications
        it received across frames. This consolidates Dog/Mammal/Cat into one species.
        """
        species_results: Dict[str, SpeciesResult] = {}
        
        # One entry per species the tracks resolved to, with the detections
        # behind it (see _tracked_species_votes).
        for species, (count, confidence) in self._tracked_species_votes(tracker).items():
            # Filter invalid species
            species_lower = species.lower()
            if species_lower in self.invalid_terms:
                continue
            if 'no cv result' in species_lower:
                continue
            if len(species) > 30 and species.count('-') >= 3:
                continue
            
            species_results[species] = SpeciesResult(
                species=species,
                confidence=confidence,
                count=count,
                specificity=self._calculate_specificity(species),
                taxonomy=None,
                key_frames=[],
            )
        
        # Get key frames for each tracked species
        for track_id, track_info in tracker.tracks.items():
            best_species_data = track_info.get_best_species()
            if not best_species_data or not best_species_data[0]:
                continue
            
            best_species = best_species_data[0]  # (species, confidence, taxonomy)
            if best_species not in species_results:
                continue
            
            result = species_results[best_species]
            # Get the best frame for this track
            best_frame_data = track_info.get_best_frame()
            if best_frame_data:
                frame, conf, bbox = best_frame_data
                self._update_key_frames(result, frame, conf, bbox)
        
        return species_results
    
    def _build_tracked_species_results_with_log(
        self,
        tracker: ObjectTracker,
    ) -> Tuple[Dict[str, SpeciesResult], List[ProcessingLogEntry], Dict]:
        """Build species results from tracked objects with detailed logging."""
        species_results: Dict[str, SpeciesResult] = {}
        log_entries: List[ProcessingLogEntry] = []
        
        # Build tracking summary
        tracking_summary = {
            "total_tracks": len(tracker.tracks),
            "tracks": [],
        }
        
        # One entry per species the tracks resolved to, with the detections
        # behind it (see _tracked_species_votes).
        for species, (count, confidence) in self._tracked_species_votes(tracker).items():
            # Filter invalid species
            species_lower = species.lower()
            if species_lower in self.invalid_terms:
                log_entries.append(ProcessingLogEntry(
                    frame_idx=-1, event="track_filtered", species=species,
                    confidence=confidence, reason="Invalid term"
                ))
                continue
            if 'no cv result' in species_lower:
                log_entries.append(ProcessingLogEntry(
                    frame_idx=-1, event="track_filtered", species=species,
                    confidence=confidence, reason="No CV result"
                ))
                continue
            if len(species) > 30 and species.count('-') >= 3:
                log_entries.append(ProcessingLogEntry(
                    frame_idx=-1, event="track_filtered", species=species,
                    confidence=confidence, reason="UUID-like identifier"
                ))
                continue
            
            species_results[species] = SpeciesResult(
                species=species,
                confidence=confidence,
                count=count,
                specificity=self._calculate_specificity(species),
                taxonomy=None,
                key_frames=[],
            )
        
        # Get key frames and build track details
        animal_tracks = 0
        for track_id, track_info in tracker.tracks.items():
            best_species_data = track_info.get_best_species()
            if not best_species_data or not best_species_data[0]:
                continue
            
            best_species, best_conf, taxonomy = best_species_data
            if best_species in species_results:
                animal_tracks += 1
            
            # Collect all classifications for this track
            all_classifications = {}
            for c in track_info.classifications:
                if c.species not in all_classifications:
                    all_classifications[c.species] = {"count": 0, "max_conf": 0}
                all_classifications[c.species]["count"] += 1
                all_classifications[c.species]["max_conf"] = max(
                    all_classifications[c.species]["max_conf"], c.confidence
                )
            
            track_detail = {
                "track_id": track_id,
                "best_species": best_species,
                "best_confidence": round(best_conf, 3),
                "first_frame": track_info.first_seen_frame,
                "last_frame": track_info.last_seen_frame,
                "frames_seen": track_info.last_seen_frame - track_info.first_seen_frame + 1,
                "classification_count": len(track_info.classifications),
                "all_classifications": all_classifications,
            }
            tracking_summary["tracks"].append(track_detail)
            
            log_entries.append(ProcessingLogEntry(
                frame_idx=-1,
                event="track_consolidated",
                species=best_species,
                confidence=best_conf,
                track_id=track_id,
                reason=f"Selected from {len(all_classifications)} candidates: {list(all_classifications.keys())}"
            ))
            
            if best_species in species_results:
                result = species_results[best_species]
                # Use get_best_frame_for_species to get a frame that matches the selected species
                # This is important after track merging where the overall best frame might be
                # from a different (more generic) classification like "animal"
                best_frame_data = track_info.get_best_frame_for_species(best_species)
                if not best_frame_data:
                    # Fall back to overall best frame if no species-specific frame
                    best_frame_data = track_info.get_best_frame()
                if best_frame_data:
                    frame, conf, bbox = best_frame_data
                    self._update_key_frames(result, frame, conf, bbox)
        
        tracking_summary["animal_tracks"] = animal_tracks
        return species_results, log_entries, tracking_summary
    
    # ------------------------------------------------------------------
    # Person-shadow filter
    # ------------------------------------------------------------------

    def _is_person_shadow(
        self,
        bbox: Optional[List[float]],
        frame_idx: Optional[int],
        non_animal_boxes: NonAnimalBoxes,
    ) -> bool:
        """True when an animal box overlaps a person/vehicle box from the clip
        (the whole clip, or ``person_shadow_window`` raw frames either side)."""
        if not bbox or frame_idx is None or frame_idx < 0 or not non_animal_boxes:
            return False
        return non_animal_boxes.overlaps(
            bbox, frame_idx,
            float(self.settings.person_shadow_iou),
            int(self.settings.person_shadow_window),
        )

    def _people_among(
        self,
        people: PeopleSeen,
        looks: Dict[Tuple, np.ndarray],
        pets: list,
        resembles: Dict[Tuple, Tuple[str, float]],
        processing_log: List[ProcessingLogEntry],
        tracker: Optional[ObjectTracker],
    ) -> List[ProcessingLogEntry]:
        """The detections that show one of the clip's people, a log entry each.

        Someone who bends over or sits down in the dusk is an "animal" here
        and a person a second earlier, in another box: eight clips of a
        sledding party (2026-12-12) were saved as ravens, birds and cattle.
        Each accepted detection is compared with the people of its own clip
        (people.py). One that could be either goes by its track: it is one of
        them too when most of that track is.

        Two things the species model says stand. One is a species it is sure
        of, as in ``_sure_of_another``. The other is a dog: it read 2 of 264
        people as one, and 335 of 568 animals seen with people, among them a
        visitor's dog that no camera knows.

        Runs before the dogs are named, which a person in the dusk resembles.
        """
        if not people or not looks:
            return []
        try:
            seen = people.looks(self.detector)
        except Exception as e:  # noqa: BLE001 - costs this comparison, not the analysis
            LOGGER.warning("Could not compare the clip's animals with its people: %s", e)
            return []
        if seen is None:
            return []

        compared: Dict[Tuple, Tuple[float, str, Optional[float]]] = {}
        for entry in processing_log:
            key = (entry.frame_idx, tuple(entry.bbox or ()))
            if entry.event != "accepted" or key not in looks or self._stands(entry):
                continue
            name, pet = resembles.get(key, ("", 0.0)) if pets else ("", None)
            compared[key] = (likeness(seen, looks[key]), name, pet)
        alike = {key for key, (like, _, pet) in compared.items() if is_person(like, pet)}
        if not alike:
            return []

        by_track = set()
        for info in (tracker.tracks.values() if tracker else ()):
            boxes = {(c.frame_idx, tuple(c.bbox)) for c in info.classifications if c.bbox}
            if boxes and len(boxes & alike) / len(boxes) >= float(self.settings.person_shadow_min_fraction):
                by_track |= {key for key in (boxes & set(compared)) - alike
                             if could_be_person(compared[key][0], compared[key][2])}

        log: List[ProcessingLogEntry] = []
        for entry in processing_log:
            key = (entry.frame_idx, tuple(entry.bbox or ()))
            if entry.event != "accepted" or key not in alike | by_track:
                continue
            like, name, pet = compared[key]
            log.append(ProcessingLogEntry(
                frame_idx=entry.frame_idx, event="person_recognized", species=entry.species,
                confidence=round(like, 3), bbox=entry.bbox,
                reason=("Looks like the clip's people" if key in alike else
                        "On the track of one of the clip's people, and not unlike them")
                       + f": likeness {like:.2f}" + (f", {pet:.2f} to {name}" if name else ""),
            ))
        return log

    @staticmethod
    def _stands(entry: ProcessingLogEntry) -> bool:
        """Whether the species model's word for a sighting beats a likeness to people."""
        return species_rank(entry.species) >= FAMILY_RANK and (
            entry.confidence >= PET_SURE_CONFIDENCE
            or family_label(entry.species) == family_label(PET_SPECIES))

    @staticmethod
    def _take_out_people(tracker: ObjectTracker, non_animal_boxes: NonAnimalBoxes) -> int:
        """Take the sightings that are people off their tracks; how many tracks that emptied.

        Not the whole track, as for a shadow: one that holds the dog and then
        whoever knelt down beside it is still the dog's.
        """
        emptied = 0
        for track_id, info in list(tracker.tracks.items()):
            def shows_person(c: TrackClassification) -> bool:
                return bool(c.bbox) and (c.frame_idx, tuple(c.bbox)) in non_animal_boxes.look_alikes

            if not any(map(shows_person, info.classifications)):
                continue
            info.take_out(shows_person)
            if not info.classifications:
                del tracker.tracks[track_id]
                emptied += 1
        return emptied

    def _name_of(self, end: _Conclusion) -> str:
        """The name a clip gets on this."""
        return self._select_best_species(
            {name: r for name, r in end.species_results.items() if name not in end.set_aside},
            cautious=end.cautious)[0] or "animal"

    def _goes(self, end: _Conclusion, frames_inferred: int) -> Tuple[bool, bool]:
        """Whether the live path would delete the clip on this: for want of an
        animal, and for an excluded one."""
        species = self._name_of(end)
        summary = end.tracking_summary
        tracks = (summary.get("animal_tracks", summary.get("total_tracks", 0)) if summary
                  else len(end.species_results))
        excludes = {normalize_species_label(s) for s in self.settings.exclude_species}
        return (no_animal_in(species, end.species_results, tracks, end.detection_frames, frames_inferred,
                             self.settings.min_detection_frames, self.settings.min_reptile_detection_frames),
                bool(excludes) and species_matches_exclude(species, excludes))

    def _people_only(
        self,
        before: _Conclusion,
        end: _Conclusion,
        alike: List[ProcessingLogEntry],
        processing_log: List[ProcessingLogEntry],
        shadow_tracks: int,
        frames_inferred: int,
        cap: Optional[cv2.VideoCapture],
    ) -> _Conclusion:
        """``end``, unless it costs the clip that ``before`` would have kept.

        ``_people_among`` may be wrong, and the live path deletes a clip with
        no animal in it, or with an excluded one. So where taking its people
        for people would have the clip deleted, and not doing so
        (``before``) would not, it is called "person" and kept, without an
        alert. One that would have gone either way still goes.
        """
        nothing, excluded = self._goes(end, frames_inferred)
        nothing_before, excluded_before = self._goes(before, frames_inferred)
        if not (nothing or excluded):
            return end
        # The live path keeps a clip with nothing in it that it could not read
        # to the end, but not one named for an excluded animal.
        if excluded_before or (nothing_before and not excluded):
            return end

        keys = {(e.frame_idx, tuple(e.bbox)) for e in alike}
        sightings = [e for e in processing_log
                     if e.event == "accepted" and e.bbox and (e.frame_idx, tuple(e.bbox)) in keys]
        result = SpeciesResult(species=PERSON, confidence=max(e.confidence for e in sightings),
                               count=len(sightings), specificity=0)
        self._rebuild_key_frames(result, sightings, NonAnimalBoxes(), cap)
        read_as = collections.Counter(e.species for e in sightings)
        processing_log.append(ProcessingLogEntry(
            frame_idx=-1, event="people_only", species=PERSON, confidence=result.confidence,
            reason=f"{len(sightings)} detection(s) show people, read as "
                   + ", ".join(f"{species} x{count}" for species, count in read_as.most_common())
                   + ". What is left is "
                   + (f"{end.detection_frames} sampled frame(s) of {', '.join(sorted(end.species_results))}, "
                      if end.species_results else "nothing, ")
                   + "for which the clip would be deleted",
        ))
        LOGGER.info("What would have named this clip is people (%d detections): keeping it as \"%s\"",
                    len(sightings), PERSON)
        summary = None if end.tracking_summary is None and before.tracking_summary is None else {
            "total_tracks": 0, "animal_tracks": 0, "tracks": [], "person_shadow_tracks": shadow_tracks}
        return _Conclusion({PERSON: result}, summary, None, before.detection_frames)

    def _shadow_scope(self) -> str:
        window = int(self.settings.person_shadow_window)
        return "anywhere in the clip" if window <= 0 else f"within {window} frames"

    def _drop_person_shadow_tracks(
        self,
        tracker: ObjectTracker,
        non_animal_boxes: NonAnimalBoxes,
        dropped_boxes: Optional[set] = None,
    ) -> Tuple[int, List[ProcessingLogEntry]]:
        """Remove tracks that are mostly a person's (or a vehicle's) shadow.

        Returns (tracks_removed, log_entries). ``dropped_boxes``, when given,
        receives ``(frame_idx, bbox)`` for every detection of the removed
        tracks, the ones that did not overlap the person included, so none of
        them is later counted as evidence of an animal (``_evidence_frames``).
        """
        removed = 0
        log_entries: List[ProcessingLogEntry] = []
        min_fraction = float(self.settings.person_shadow_min_fraction)
        for track_id in list(tracker.tracks.keys()):
            info = tracker.tracks[track_id]
            total = 0
            shadows = 0
            for c in info.classifications:
                if not c.bbox:
                    continue
                total += 1
                if self._is_person_shadow(c.bbox, c.frame_idx, non_animal_boxes):
                    shadows += 1
            if not total or shadows / total < min_fraction:
                continue
            species, confidence, _ = info.get_best_species()
            reason = (
                f"person shadow: {shadows}/{total} detections sit on a person/vehicle box "
                f"(IoU>={self.settings.person_shadow_iou}, {self._shadow_scope()})"
            )
            LOGGER.info("Dropping track %d (%s): %s", track_id, species, reason)
            log_entries.append(ProcessingLogEntry(
                frame_idx=-1, event="track_filtered", species=species,
                confidence=confidence, track_id=track_id, reason=reason,
            ))
            if dropped_boxes is not None:
                dropped_boxes.update(
                    (c.frame_idx, tuple(c.bbox)) for c in info.classifications if c.bbox)
            del tracker.tracks[track_id]
            removed += 1
        # A lone detection is judged on its own. None may be linked to an
        # animal's track later, or vote.
        tracker.unlinked = [
            c for c in tracker.unlinked
            if not self._is_person_shadow(c.bbox, c.frame_idx, non_animal_boxes)
        ]
        return removed, log_entries

    def _evidence_frames(
        self,
        processing_log: List[ProcessingLogEntry],
        non_animal_boxes: NonAnimalBoxes,
        shadow_track_boxes: set,
        counts: Optional[Callable[[ProcessingLogEntry], bool]] = None,
    ) -> int:
        """Sampled frames with an accepted detection that may be an animal.

        This is what ``min_detection_frames`` is measured against. It is the
        count the live path used to take from the log itself, every frame with
        an accepted detection, less the detections that are a person's shadow
        and the ones that belonged to a track dropped as one. With those left
        in, someone walking past (a dozen shadow frames) plus one stray
        "squirrel" frame elsewhere cleared a minimum of two and alerted as a
        squirrel. A track's first detection is counted like the rest, although
        ByteTrack only reports a track from its second match, so a visit of
        exactly the minimum length still passes.

        ``counts``, when given, is asked about every detection that passes
        those tests (``_weigh_exclusions`` counts the animals that are not
        excluded).
        """
        frames = set()
        for entry in processing_log:
            if entry.event != "accepted" or entry.frame_idx < 0:
                continue
            if entry.bbox and (entry.frame_idx, tuple(entry.bbox)) in shadow_track_boxes:
                continue
            if self._is_person_shadow(entry.bbox, entry.frame_idx, non_animal_boxes):
                continue
            if counts is not None and not counts(entry):
                continue
            frames.add(entry.frame_idx)
        return len(frames)

    def _weigh_exclusions(
        self,
        species_results: Dict[str, SpeciesResult],
        processing_log: List[ProcessingLogEntry],
        non_animal_boxes: NonAnimalBoxes,
        shadow_track_boxes: set,
        frames_inferred: int,
        tracker: Optional[ObjectTracker] = None,
    ) -> Tuple[int, List[str]]:
        """The clip's evidence frames, and the species with no vote in its name.

        An animal the camera excludes (``settings.exclude_species``) has no
        vote in the clip's species. It used to take part like any other: a
        squirrel at the feeder for forty frames outvoted the cardinal that
        visited for twelve, named the clip, and the live path deleted it as
        excluded, cardinal and all. The generic labels on the excluded
        animal's own branch of the taxonomy ("animal", "mammal", "rodent"
        beside a squirrel) are set aside with it: the vote reads them as that
        animal, and left in they would name the squirrel's clip "Animal" and
        alert. From the family down that takes the vote's word for it: thirty
        "canidae" frames beside two of an excluded coyote are some canid, not
        a coyote to delete.

        The animals that are left name the clip when they add up to
        ``min_detection_frames`` sampled frames (the live path's bar for a
        real animal, or every frame of a clip shorter than that); those frames
        are then the evidence reported. Otherwise the clip is named for the
        excluded animals, as before, which is what makes the live path delete
        it: one stray "bird" frame in a squirrel's clip is not a bird. A
        detection counts for the species of the track it ended up in, and one
        outside every track for its own label.

        Returns ``(detection_frames, set_aside)``. With no excluded animal in
        the clip that is ``_evidence_frames`` and nothing, exactly as before.
        """
        excludes = {normalize_species_label(s) for s in self.settings.exclude_species}
        excluded = [s for s in species_results if excludes and species_matches_exclude(s, excludes)]
        if not excluded:
            return self._evidence_frames(processing_log, non_animal_boxes, shadow_track_boxes), []

        excluded_branches = [species_lineage(s) for s in excluded]

        def generic_of_excluded(label: str) -> bool:
            lineage = species_lineage(label)
            if not any(branch[:len(lineage)] == lineage for branch in excluded_branches):
                return False
            if species_rank(label) < FAMILY_RANK:
                return True
            under = {name: species_results[name] for name in labels_under(label, species_results)}
            return species_matches_exclude(self._select_best_species(under)[0], excludes)

        def votes(label: str) -> bool:
            return not species_matches_exclude(label, excludes) and not generic_of_excluded(label)

        track_species: Dict[Tuple, str] = {}
        if tracker is not None:
            for info in tracker.tracks.values():
                species = info.get_best_species()[0]
                for c in info.classifications:
                    if c.bbox:
                        track_species[(c.frame_idx, tuple(c.bbox))] = species
            # One outside every track may have been recognised (_name_pets);
            # the log's entry still has what the species model called it.
            for c in tracker.unlinked:
                if c.bbox:
                    track_species[(c.frame_idx, tuple(c.bbox))] = c.species

        def counts(entry: ProcessingLogEntry) -> bool:
            return votes(track_species.get((entry.frame_idx, tuple(entry.bbox or ())), entry.species))

        kept = [s for s in species_results if votes(s)]
        kept_frames = self._evidence_frames(
            processing_log, non_animal_boxes, shadow_track_boxes, counts=counts)
        needed = min(max(1, int(self.settings.min_detection_frames or 1)), max(1, frames_inferred))
        generic = "a generic label on an excluded animal's branch, counted as that animal"

        if kept and kept_frames >= needed:
            set_aside = [s for s in species_results if s not in kept]
            detection_frames = kept_frames
            reasons = {s: "excluded on this camera, so no vote in the clip's species"
                          if s in excluded else generic for s in set_aside}
            LOGGER.info(
                "Leaving %s out of the species vote (the camera excludes %s); "
                "%d sampled frame(s) of other animals remain",
                ", ".join(set_aside), ", ".join(excluded), kept_frames,
            )
        else:
            set_aside = [s for s in species_results if s not in excluded]
            detection_frames = self._evidence_frames(processing_log, non_animal_boxes, shadow_track_boxes)
            reasons = {s: "excluded on this camera, with nothing else in the clip to name it for"
                       for s in excluded}
            for s in set_aside:
                reasons[s] = generic if generic_of_excluded(s) else (
                    f"{kept_frames} sampled frame(s) of animals that are not excluded, "
                    f"{needed} needed to name the clip beside the excluded ones")
            LOGGER.info(
                "Every animal in the clip is excluded on this camera (%s): the rest "
                "adds up to %d sampled frame(s), %d needed",
                ", ".join(excluded), kept_frames, needed,
            )

        for species, reason in reasons.items():
            processing_log.append(ProcessingLogEntry(
                frame_idx=-1, event="species_excluded", species=species,
                confidence=species_results[species].confidence, reason=reason,
            ))
        return detection_frames, set_aside

    def _drop_person_shadow_species(
        self,
        species_results: Dict[str, SpeciesResult],
        processing_log: List[ProcessingLogEntry],
        non_animal_boxes: NonAnimalBoxes,
        cap: Optional[cv2.VideoCapture] = None,
        shadow_track_boxes: Optional[set] = None,
    ) -> List[str]:
        """Rebuild the per-frame (non-tracked) species votes without shadows.

        A species whose every detection sat on a person is removed. One that
        keeps some detections is rebuilt from those alone: its count, its
        confidence and its key frames. Only the count used to be corrected,
        so a bird seen once beside a person who was read as "bird" a dozen
        times went out at the shadow's 0.93, with three crops of the person
        as its key frames.

        ``shadow_track_boxes`` are the detections of tracks dropped as a
        person's shadow (``_drop_person_shadow_tracks``). A track is dropped
        when most of it sits on the person, so some of its detections do not
        overlap one on their own; left in, those named the clip when every
        track had been dropped ("bird" from a person, with no evidence frame
        to show for it) and the recovery sweep kept it.

        Returns the species that had no detection left and were removed.
        """
        kept: Dict[str, List[ProcessingLogEntry]] = {}
        shadows = 0
        for entry in processing_log:
            if entry.event != "accepted" or entry.frame_idx < 0 or not entry.bbox:
                continue
            if (shadow_track_boxes and (entry.frame_idx, tuple(entry.bbox)) in shadow_track_boxes) \
                    or self._is_person_shadow(entry.bbox, entry.frame_idx, non_animal_boxes):
                shadows += 1
                continue
            kept.setdefault(entry.species, []).append(entry)
        dropped: List[str] = []
        for species in list(species_results.keys()):
            entries = kept.get(species, [])
            if not entries:
                del species_results[species]
                dropped.append(species)
                continue
            result = species_results[species]
            result.count = len(entries)
            if shadows:
                result.confidence = max(e.confidence for e in entries)
                self._rebuild_key_frames(result, entries, non_animal_boxes, cap)
        return dropped

    def _rebuild_key_frames(
        self,
        result: SpeciesResult,
        entries: List[ProcessingLogEntry],
        non_animal_boxes: NonAnimalBoxes,
        cap: Optional[cv2.VideoCapture],
    ) -> None:
        """Key frames of ``result`` from its non-shadow detections only.

        The frames kept while the clip was read are the most confident ones,
        shadows included, and which detections are shadows is only known once
        the whole clip has been seen. The real detections' frames may have
        been displaced by then, so they are read again from the clip.
        """
        look_alikes = {box for _, box in non_animal_boxes.look_alikes}

        def is_shadow(bbox) -> bool:
            # Key frames carry no frame index; any of the species' shadow
            # boxes identifies one.
            return bool(bbox) and (tuple(bbox) in look_alikes or non_animal_boxes.overlaps(
                bbox, 0, float(self.settings.person_shadow_iou), 0))

        frames = [kf for kf in result.key_frames if not is_shadow(kf[2])]
        # Each surviving key frame accounts for one detection with its box
        # and confidence; the others are read again, best first.
        unused = sorted(entries, key=lambda e: e.confidence, reverse=True)
        for kf in frames:
            match = next((e for e in unused
                          if list(e.bbox) == list(kf[2] or []) and e.confidence == kf[1]), None)
            if match is not None:
                unused.remove(match)
        if cap is not None and len(frames) < MAX_KEY_FRAMES_PER_SPECIES:
            for entry in unused:
                if len(frames) >= MAX_KEY_FRAMES_PER_SPECIES:
                    break
                frame = self._frame_at(cap, entry.frame_idx)
                if frame is not None:
                    frames.append((frame, entry.confidence, list(entry.bbox)))
        frames.sort(key=lambda kf: kf[1], reverse=True)
        result.key_frames = frames[:MAX_KEY_FRAMES_PER_SPECIES]

    def _process_detections_with_log(
        self,
        detections: List[Detection],
        frame,
        species_results: Dict[str, SpeciesResult],
        frame_idx: int,
    ) -> Tuple[int, int, List[ProcessingLogEntry]]:
        """Process detections from a single frame with logging.
        
        Returns:
            (valid_count, filtered_count, log_entries)
        """
        valid_count = 0
        filtered_count = 0
        log_entries: List[ProcessingLogEntry] = []
        
        for det in detections:
            species = det.species
            species_lower = species.lower()
            
            # Filter out invalid detections
            if species_lower in self.invalid_terms:
                log_entries.append(ProcessingLogEntry(
                    frame_idx=frame_idx, event="filtered", species=species,
                    confidence=det.confidence, reason="Invalid term",
                    bbox=det.bbox
                ))
                filtered_count += 1
                continue
            if 'no cv result' in species_lower:
                log_entries.append(ProcessingLogEntry(
                    frame_idx=frame_idx, event="filtered", species=species,
                    confidence=det.confidence, reason="No CV result",
                    bbox=det.bbox
                ))
                filtered_count += 1
                continue
            # Skip UUID-like strings
            if len(species) > 30 and species.count('-') >= 3:
                log_entries.append(ProcessingLogEntry(
                    frame_idx=frame_idx, event="filtered", species=species,
                    confidence=det.confidence, reason="UUID-like identifier",
                    bbox=det.bbox
                ))
                filtered_count += 1
                continue
            
            valid_count += 1
            log_entries.append(ProcessingLogEntry(
                frame_idx=frame_idx, event="accepted", species=species,
                confidence=det.confidence, bbox=det.bbox
            ))
            
            # Calculate specificity score
            specificity = self._calculate_specificity(species)
            
            if species not in species_results:
                species_results[species] = SpeciesResult(
                    species=species,
                    confidence=det.confidence,
                    count=1,
                    specificity=specificity,
                    taxonomy=det.taxonomy,
                    key_frames=[],
                )
            else:
                result = species_results[species]
                result.count += 1
                result.confidence = max(result.confidence, det.confidence)
            
            # Track key frames for this species
            result = species_results[species]
            self._update_key_frames(result, frame, det.confidence, det.bbox)
        
        return valid_count, filtered_count, log_entries

    def _process_detections(
        self,
        detections: List[Detection],
        frame,
        species_results: Dict[str, SpeciesResult],
    ) -> Tuple[int, int]:
        """Process detections from a single frame and update results.
        
        Returns:
            (valid_count, filtered_count)
        """
        valid_count = 0
        filtered_count = 0
        
        for det in detections:
            species = det.species
            species_lower = species.lower()
            
            # Filter out invalid detections
            if species_lower in self.invalid_terms:
                LOGGER.debug("Filtered out invalid term: %s", species)
                filtered_count += 1
                continue
            if 'no cv result' in species_lower:
                LOGGER.debug("Filtered out 'no cv result': %s", species)
                filtered_count += 1
                continue
            # Skip UUID-like strings
            if len(species) > 30 and species.count('-') >= 3:
                LOGGER.debug("Filtered out UUID-like: %s", species)
                filtered_count += 1
                continue
            
            valid_count += 1
            
            # Calculate specificity score
            specificity = self._calculate_specificity(species)
            
            if species not in species_results:
                species_results[species] = SpeciesResult(
                    species=species,
                    confidence=det.confidence,
                    count=1,
                    specificity=specificity,
                    taxonomy=det.taxonomy,
                    key_frames=[],
                )
            else:
                result = species_results[species]
                result.count += 1
                result.confidence = max(result.confidence, det.confidence)
            
            # Track key frames for this species
            result = species_results[species]
            self._update_key_frames(result, frame, det.confidence, det.bbox)
        
        return valid_count, filtered_count
    
    def _update_key_frames(
        self,
        result: SpeciesResult,
        frame,
        confidence: float,
        bbox: List[float],
    ) -> None:
        """Update key frames for a species, keeping top N by confidence."""
        frames = result.key_frames
        
        # Check if this detection is better than what we have
        min_conf = min((f[1] for f in frames), default=0.0)
        
        if len(frames) < MAX_KEY_FRAMES_PER_SPECIES or confidence > min_conf:
            frames.append((frame.copy(), confidence, bbox))
            # Sort by confidence descending and keep top N
            frames.sort(key=lambda x: x[1], reverse=True)
            result.key_frames = frames[:MAX_KEY_FRAMES_PER_SPECIES]
    
    def _calculate_specificity(self, species: str) -> int:
        """Specificity score for a species name: its taxonomy depth.

        0 "animal", 1 class ("bird", "mammalia_mammal"), 2 order
        ("mammalia_rodentia_rodent"), 3 family ("mammalia_carnivora_canidae"),
        4+ below family. The same scale the tracker uses
        (``species_names.species_rank``); this one used to count the words in
        the label, which put an order rollup level with a family.
        """
        return species_rank(species)
    
    def _select_best_species(
        self, 
        species_results: Dict[str, SpeciesResult],
        cautious: bool = False,
    ) -> Tuple[str, float]:
        """Select the best species classification from results.

        The results vote with their detection counts, and the votes are read
        as a walk down the taxonomy (``species_names.pick_species_by_lineage``):

        1. a specific label beats its own generic ancestors (canidae > mammal
           > animal), however few detections it has;
        2. labels that contradict each other are settled by detection count,
           then confidence: a deer seen in thirty frames beats a lid read as
           a duck in four, whatever the duck's confidence;
        3. a genus or species needs a clear majority. Without one the clip is
           named for the family, which need not be in ``species_results``;
        4. a ``cautious`` vote takes no name at all from a stray detection.

        Returns (species_name, confidence).
        """
        if not species_results:
            return "", 0.0

        best_species = pick_species_by_lineage({
            name: (result.count, result.confidence)
            for name, result in species_results.items()
        }, cautious=cautious)
        if not best_species:
            return "", 0.0
        behind = [species_results[name]
                  for name in labels_under(best_species, species_results) or species_results]
        confidence = max(result.confidence for result in behind)

        LOGGER.debug("Selected '%s' (specificity=%d, count=%d, conf=%.2f) from %d candidates",
                    best_species, self._calculate_specificity(best_species),
                    sum(result.count for result in behind), confidence, len(species_results))
        
        return best_species, confidence
    
    def _parse_species_from_filename(self, filename: str) -> str:
        """Extract species from clip filename."""
        # Remove extension
        name = filename.rsplit('.', 1)[0]
        
        # Format: timestamp_species.mp4
        parts = name.split('_', 1)
        if len(parts) < 2:
            return 'Unknown'
        
        return parts[1]
    
    @staticmethod
    def _planned_clip_path(clip_path: Path, new_species: str) -> Optional[Path]:
        """Where ``_rename_clip`` would put this clip, or None if it would not.

        Used to write the key frames and the log under the clip's final name
        before the rename commits to it (see ``process_clip``).
        """
        parts = clip_path.stem.split('_', 1)
        if len(parts) < 2 or not parts[0].isdigit():
            # Only a clip the pipeline named, "<epoch>_<label>", carries its
            # identity in the part this keeps. A manual clip is
            # "manual_<camera>_<epoch>", so the old rule took "manual" for the
            # timestamp and turned it into "manual_<species>.mp4": the camera
            # and the time were gone, the archive read the species' first word
            # as the camera, a second manual clip of the same species could
            # not be renamed at all, and the clip page's follow-the-rename
            # lookup keys on the epoch. Its species is recorded in the
            # sidecar and its key frames either way; only the rename is
            # skipped.
            LOGGER.info("Not renaming %s: its name does not start with an event timestamp",
                        clip_path.name)
            return None
        clean_species = new_species.replace(' ', '_').replace('/', '_')
        new_path = clip_path.parent / f"{parts[0]}_{clean_species}{clip_path.suffix}"
        if new_path == clip_path:
            return None
        try:
            if new_path.exists():
                LOGGER.warning("Cannot rename: %s already exists", new_path)
                return None
        except OSError:
            return None
        return new_path

    def _rename_clip(
        self, clip_path: Path, new_species: str, carry_thumbnails: bool = True,
    ) -> Optional[Path]:
        """Rename clip file with new species classification.

        Key frames still under the old name come from an earlier run. They
        follow the clip when this run kept the old ones
        (``carry_thumbnails``), and are removed when it made its own, which
        are already under the new name: carried over, a reanalysis that
        changed the species showed the old run's "Dog" crops beside the new
        "Cat" ones, and nothing ever swept them because their clip exists.

        Returns new path if renamed, None if failed.
        """
        try:
            new_path = self._planned_clip_path(clip_path, new_species)
            if new_path is None:
                return None
            
            # Rename the clip
            clip_path.rename(new_path)
            LOGGER.info("Renamed clip: %s -> %s", clip_path.name, new_path.name)
            
            # Thumbnails this run wrote are already under the new name (they
            # are written before the rename).
            if carry_thumbnails:
                self._rename_thumbnails(clip_path, new_path)
            else:
                self._remove_thumbnails(clip_path)
            
            return new_path
            
        except Exception as e:
            LOGGER.error("Failed to rename clip %s: %s", clip_path, e, exc_info=True)
            return None
    
    @staticmethod
    def _remove_thumbnails(clip_path: Path) -> None:
        """Delete the key frames filed under this clip name."""
        for thumb in clip_path.parent.glob(f"{clip_path.stem}_thumb_*.jpg"):
            try:
                thumb.unlink()
            except OSError as e:
                LOGGER.warning("Failed to remove old thumbnail %s: %s", thumb, e)

    def _rename_thumbnails(self, old_clip_path: Path, new_clip_path: Path) -> None:
        """Rename existing thumbnails to match new clip name."""
        old_stem = old_clip_path.stem
        new_stem = new_clip_path.stem
        clip_dir = old_clip_path.parent
        
        for thumb in clip_dir.glob(f"{old_stem}_thumb_*.jpg"):
            # Extract the thumbnail suffix (species info)
            suffix = thumb.name[len(old_stem):]
            new_thumb_name = f"{new_stem}{suffix}"
            new_thumb_path = clip_dir / new_thumb_name
            
            try:
                if new_thumb_path.exists():
                    # This run already wrote a key frame there (they go under
                    # the clip's new name before the rename). A leftover from
                    # an earlier run must not replace a fresh one.
                    thumb.unlink(missing_ok=True)
                    continue
                thumb.rename(new_thumb_path)
            except Exception as e:
                LOGGER.warning("Failed to rename thumbnail %s: %s", thumb, e)
    
    def _save_thumbnails(
        self,
        clip_path: Path,
        species_results: Dict[str, SpeciesResult],
    ) -> List[Path]:
        """Save detection thumbnails for all species.
        
        Returns list of saved thumbnail paths.
        """
        saved = []
        clip_stem = clip_path.stem
        clip_dir = clip_path.parent
        
        # First, remove old thumbnails for this clip
        for old_thumb in clip_dir.glob(f"{clip_stem}_thumb_*.jpg"):
            try:
                old_thumb.unlink()
            except Exception as e:
                LOGGER.warning("Failed to remove old thumbnail %s: %s", old_thumb, e)
        
        # Save new thumbnails
        for species, result in species_results.items():
            if not result.key_frames:
                continue
            
            # Clean species name for filename
            clean_species = species.replace(' ', '_').replace('/', '_').lower()
            
            for idx, (frame, confidence, bbox) in enumerate(result.key_frames):
                # Build thumbnail path
                if idx == 0:
                    thumb_name = f"{clip_stem}_thumb_{clean_species}.jpg"
                else:
                    thumb_name = f"{clip_stem}_thumb_{clean_species}_{idx}.jpg"
                
                thumb_path = clip_path.parent / thumb_name
                
                try:
                    # Crop or annotate based on config
                    if self.thumbnail_cropped:
                        output_frame = self._crop_to_detection(frame, bbox)
                    else:
                        output_frame = self._annotate_frame(
                            frame, species, confidence, bbox, 
                            idx + 1 if len(result.key_frames) > 1 else None
                        )
                    
                    # Save thumbnail with verify+retry (NFS-safe)
                    if _verified_write(
                        thumb_path,
                        lambda: cv2.imwrite(str(thumb_path), output_frame),
                        min_bytes=512,
                        label="thumbnail",
                    ):
                        saved.append(thumb_path)
                        LOGGER.info("Saved thumbnail: %s", thumb_path)
                    else:
                        LOGGER.error("Failed to save thumbnail: %s", thumb_path)
                    
                except Exception as e:
                    LOGGER.error("Failed to save thumbnail %s: %s", thumb_path, e, exc_info=True)
        
        LOGGER.info("Saved %d thumbnails for %s", len(saved), clip_path.name)
        return saved
    
    def _save_track_thumbnails(
        self,
        clip_path: Path,
        tracker: 'ObjectTracker',
        fps: float = 15.0,
    ) -> List[Path]:
        """Save one thumbnail per track with track-specific naming.
        
        This ensures each tracked animal gets its own thumbnail, even if
        multiple tracks have the same species. The thumbnail filename includes
        the track index to keep them unique.
        
        Args:
            clip_path: Path to the video clip
            tracker: Object tracker with track data
            fps: Video FPS for time calculations
            
        Returns:
            List of saved thumbnail paths
        """
        saved = []
        clip_stem = clip_path.stem
        clip_dir = clip_path.parent
        
        # First, remove old thumbnails for this clip
        for old_thumb in clip_dir.glob(f"{clip_stem}_thumb_*.jpg"):
            try:
                old_thumb.unlink()
            except Exception as e:
                LOGGER.warning("Failed to remove old thumbnail %s: %s", old_thumb, e)
        
        # Get all tracks sorted by first_seen_frame for consistent ordering
        tracks_sorted = sorted(
            tracker.tracks.items(),
            key=lambda x: x[1].first_seen_frame
        )
        
        # Save one thumbnail per track
        for track_idx, (track_id, track_info) in enumerate(tracks_sorted):
            best_species_data = track_info.get_best_species()
            if not best_species_data or not best_species_data[0]:
                LOGGER.debug("Track %d has no best species, skipping thumbnail", track_id)
                continue
            
            best_species, best_conf, taxonomy = best_species_data
            
            # Get the best frame for this species
            best_frame_data = track_info.get_best_frame_for_species(best_species)
            if not best_frame_data:
                best_frame_data = track_info.get_best_frame()
            
            if not best_frame_data:
                LOGGER.warning("Track %d (%s) has no frame data for thumbnail", track_id, best_species)
                continue
            
            frame, conf, bbox = best_frame_data
            
            # Validate frame data
            if frame is None:
                LOGGER.warning("Track %d (%s) has None frame, skipping thumbnail", track_id, best_species)
                continue
            
            # Clean species name for filename
            clean_species = best_species.replace(' ', '_').replace('/', '_').lower()
            
            # Include track index in filename to keep tracks separate
            # Format: clipname_thumb_species_t0.jpg, clipname_thumb_species_t1.jpg
            thumb_name = f"{clip_stem}_thumb_{clean_species}_t{track_idx}.jpg"
            thumb_path = clip_dir / thumb_name
            
            try:
                # Crop or annotate based on config
                if self.thumbnail_cropped:
                    output_frame = self._crop_to_detection(frame, bbox)
                else:
                    output_frame = self._annotate_frame(
                        frame, best_species, conf, bbox,
                        detection_num=track_idx + 1 if len(tracks_sorted) > 1 else None
                    )
                
                if output_frame is None:
                    LOGGER.error("Failed to process frame for track %d (%s)", track_id, best_species)
                    continue
                
                # Save thumbnail with verify+retry (some NFS shares silently
                # drop tiny writes that occur right after a rename in the same
                # directory; verify the file landed and retry once if not).
                if _verified_write(
                    thumb_path,
                    lambda: cv2.imwrite(str(thumb_path), output_frame),
                    min_bytes=512,
                    label="track thumbnail",
                ):
                    saved.append(thumb_path)
                    LOGGER.info(
                        "Saved track thumbnail: %s (track %d, frames %d-%d)",
                        thumb_path, track_id,
                        track_info.first_seen_frame, track_info.last_seen_frame,
                    )
                else:
                    LOGGER.error(
                        "Failed to save track thumbnail: %s (output shape: %s, dtype: %s)",
                        thumb_path,
                        output_frame.shape if output_frame is not None else 'None',
                        output_frame.dtype if output_frame is not None else 'None',
                    )
                    
            except Exception as e:
                LOGGER.error("Failed to save track thumbnail %s: %s (frame shape: %s, bbox: %s)", 
                            thumb_path, e, 
                            frame.shape if frame is not None else 'None',
                            bbox, exc_info=True)
        
        LOGGER.info("Saved %d track thumbnails for %s", len(saved), clip_path.name)
        return saved

    def _extract_sample_frames(
        self,
        clip_path: Path,
        num_samples: int = 3,
        source: Optional[Path] = None,
    ) -> List[Path]:
        """Extract sample frames from video when no detections are found.
        
        This provides fallback thumbnails so the user can see what's in the video.
        Frames are taken at 25%, 50%, and 75% through the video.

        ``clip_path`` names the thumbnails; ``source`` is the file to read them
        from, which is not the same thing while an analysis is writing its
        outputs under the name the clip is about to take (see ``process_clip``).
        """
        saved = []
        clip_stem = clip_path.stem
        clip_dir = clip_path.parent
        read_from = source if source is not None else clip_path
        
        # First, remove old thumbnails for this clip
        for old_thumb in clip_dir.glob(f"{clip_stem}_thumb_*.jpg"):
            try:
                old_thumb.unlink()
            except Exception as e:
                LOGGER.warning("Failed to remove old thumbnail %s: %s", old_thumb, e)
        
        cap = cv2.VideoCapture(str(read_from))
        if not cap.isOpened():
            LOGGER.error("Could not open video for frame extraction: %s", read_from)
            return saved
        
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames <= 0:
                LOGGER.warning("Video has no frames: %s", clip_path)
                return saved
            
            # Sample at 25%, 50%, 75% of video
            sample_positions = [0.25, 0.5, 0.75]
            
            for idx, pos in enumerate(sample_positions[:num_samples]):
                frame_num = int(total_frames * pos)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                
                ret, frame = cap.read()
                if not ret:
                    continue
                
                # Build thumbnail path
                thumb_name = f"{clip_stem}_thumb_sample_{idx}.jpg"
                thumb_path = clip_path.parent / thumb_name
                
                try:
                    # Add a label indicating this is a sample frame (no detection)
                    annotated = frame.copy()
                    label = f"Frame {frame_num}/{total_frames} (no detection)"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.5
                    thickness = 1
                    
                    # Put label at bottom of frame
                    h, w = frame.shape[:2]
                    (text_width, text_height), _ = cv2.getTextSize(
                        label, font, font_scale, thickness
                    )
                    
                    # Semi-transparent background
                    cv2.rectangle(
                        annotated,
                        (0, h - text_height - 10),
                        (text_width + 10, h),
                        (0, 0, 0),
                        -1
                    )
                    cv2.putText(
                        annotated, label, (5, h - 5),
                        font, font_scale, (255, 255, 255), thickness
                    )
                    
                    # Save thumbnail with verify+retry (NFS-safe)
                    if _verified_write(
                        thumb_path,
                        lambda: cv2.imwrite(str(thumb_path), annotated),
                        min_bytes=512,
                        label="sample thumbnail",
                    ):
                        saved.append(thumb_path)
                        LOGGER.info("Saved sample frame thumbnail: %s", thumb_path)
                    else:
                        LOGGER.error("Failed to save sample thumbnail: %s", thumb_path)
                    
                except Exception as e:
                    LOGGER.error("Failed to save sample thumbnail %s: %s", thumb_path, e, exc_info=True)
        
        finally:
            cap.release()
        
        LOGGER.info("Extracted %d sample frames for %s", len(saved), clip_path.name)
        return saved
    
    def _crop_to_detection(
        self,
        frame,
        bbox: Optional[List[float]],
        padding_percent: float = 0.25,
        min_size: int = 200,
    ):
        """Crop frame to detection bounding box with padding.
        
        Args:
            frame: The video frame to crop
            bbox: Bounding box [x1, y1, x2, y2] or None
            padding_percent: How much padding to add around the detection (0.25 = 25%)
            min_size: Minimum width/height of cropped area in pixels (expands if smaller)
            
        Returns:
            Cropped frame, or original frame if no valid bbox
        """
        if frame is None:
            LOGGER.error("_crop_to_detection received None frame")
            return None
        
        if not hasattr(frame, 'copy') or not hasattr(frame, 'shape'):
            LOGGER.error("_crop_to_detection received invalid frame type: %s", type(frame))
            return None
            
        if len(frame.shape) < 2:
            LOGGER.error("_crop_to_detection received invalid frame shape: %s", frame.shape)
            return None
        
        frame_height, frame_width = frame.shape[:2]
        
        if not bbox:
            # No bbox, return full frame
            return frame
        
        x1, y1, x2, y2 = [int(coord) for coord in bbox]
        
        # Calculate padding based on bbox size
        bbox_width = x2 - x1
        bbox_height = y2 - y1
        pad_x = int(bbox_width * padding_percent)
        pad_y = int(bbox_height * padding_percent)
        
        # Apply padding while staying within frame bounds
        crop_x1 = max(0, x1 - pad_x)
        crop_y1 = max(0, y1 - pad_y)
        crop_x2 = min(frame_width, x2 + pad_x)
        crop_y2 = min(frame_height, y2 + pad_y)
        
        # Calculate current crop size
        crop_width = crop_x2 - crop_x1
        crop_height = crop_y2 - crop_y1
        
        # Expand to minimum size if needed (centered on detection)
        if crop_width < min_size:
            extra = min_size - crop_width
            crop_x1 = max(0, crop_x1 - extra // 2)
            crop_x2 = min(frame_width, crop_x1 + min_size)
            # Adjust x1 if x2 hit the boundary
            if crop_x2 - crop_x1 < min_size:
                crop_x1 = max(0, crop_x2 - min_size)
        
        if crop_height < min_size:
            extra = min_size - crop_height
            crop_y1 = max(0, crop_y1 - extra // 2)
            crop_y2 = min(frame_height, crop_y1 + min_size)
            # Adjust y1 if y2 hit the boundary
            if crop_y2 - crop_y1 < min_size:
                crop_y1 = max(0, crop_y2 - min_size)
        
        # Ensure we still have a valid crop area
        if (crop_x2 - crop_x1) < 10 or (crop_y2 - crop_y1) < 10:
            # Something went wrong, use full frame
            return frame
        
        # Crop the frame to the detection area
        cropped = frame[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        
        return cropped

    def _annotate_frame(
        self,
        frame,
        species: str,
        confidence: float,
        bbox: Optional[List[float]],
        detection_num: Optional[int] = None,
    ):
        """Annotate frame with bounding box and label."""
        if frame is None:
            LOGGER.error("_annotate_frame received None frame")
            return None
        
        if not hasattr(frame, 'copy') or not hasattr(frame, 'shape'):
            LOGGER.error("_annotate_frame received invalid frame type: %s", type(frame))
            return None
            
        if len(frame.shape) < 2:
            LOGGER.error("_annotate_frame received invalid frame shape: %s", frame.shape)
            return None
            
        annotated = frame.copy()
        
        if bbox:
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Build label
            if detection_num:
                label = f"{species} #{detection_num} ({confidence:.0%})"
            else:
                label = f"{species} ({confidence:.0%})"
            
            # Draw label background and text
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            (text_width, text_height), _ = cv2.getTextSize(
                label, font, font_scale, thickness
            )
            
            cv2.rectangle(
                annotated,
                (x1, y1 - text_height - 10),
                (x1 + text_width + 4, y1),
                (0, 255, 0),
                -1
            )
            cv2.putText(
                annotated, label, (x1 + 2, y1 - 5),
                font, font_scale, (0, 0, 0), thickness
            )
        
        return annotated


def process_all_clips(
    storage_root: Path,
    detector: BaseDetector,
    camera_filter: Optional[List[str]] = None,
    update_filenames: bool = True,
    regenerate_thumbnails: bool = True,
    sample_rate: Optional[int] = None,
    settings: Optional[ProcessingSettings] = None,
    exclusions_for: Optional[Callable[[Optional[str]], List[str]]] = None,
) -> List[PostProcessResult]:
    """Process all clips in storage to improve classifications.
    
    Args:
        storage_root: Root storage directory
        detector: Detection backend
        camera_filter: Only process clips from these cameras (None = all)
        update_filenames: Whether to rename files when species changes
        regenerate_thumbnails: Whether to regenerate detection thumbnails
        sample_rate: Analyze every Nth frame; overrides ``settings`` when given
        settings: The post-processor settings, as ``build_processing_settings``
            makes them from the configuration; the defaults when None
        exclusions_for: What a camera id excludes (``excluded_species_for``),
            so each clip is named with its own camera's exclusions
        
    Returns:
        List of PostProcessResult for each clip processed, without the key
        frames and the processing log: both are on disk by then, and kept for
        every clip of the archive they came to 12 MB a clip
    """
    clips_dir = storage_root / 'clips'
    if not clips_dir.exists():
        LOGGER.warning("Clips directory not found: %s", clips_dir)
        return []
    
    processors: Dict[Optional[str], ClipPostProcessor] = {}

    def processor_for(camera_id: Optional[str]) -> ClipPostProcessor:
        if camera_id not in processors:
            camera_settings = settings
            if settings is not None and exclusions_for is not None:
                camera_settings = dataclasses.replace(
                    settings, exclude_species=list(exclusions_for(camera_id)))
            processors[camera_id] = ClipPostProcessor(
                detector=detector,
                storage_root=storage_root,
                settings=camera_settings,
                sample_rate=sample_rate,
            )
        return processors[camera_id]

    results = []
    clips_processed = 0

    # Find all clip files
    for clip_path in clips_dir.rglob('*.mp4'):
        # Camera ID is first directory under clips/
        rel_path = clip_path.relative_to(clips_dir)
        camera_id = rel_path.parts[0] if rel_path.parts else None
        # Skip if camera filter is set and this camera isn't included
        if camera_filter and camera_id and camera_id not in camera_filter:
            continue

        result = processor_for(camera_id).process_clip(
            clip_path,
            update_filename=update_filenames,
            regenerate_thumbnails=regenerate_thumbnails,
        )
        for species_result in result.species_results.values():
            species_result.key_frames = []
        result.processing_log = []
        results.append(result)
        clips_processed += 1

        # Periodically clear GPU memory to prevent VRAM accumulation
        if clips_processed % 10 == 0:
            cleanup_gpu_memory()
            LOGGER.debug("GPU memory cleaned after %d clips", clips_processed)
    
    # Final GPU cleanup after batch processing
    cleanup_gpu_memory()

    # Summary
    successful = sum(1 for r in results if r.success)
    updated = sum(1 for r in results if r.new_path is not None)
    LOGGER.info(
        "Post-processing complete: %d/%d clips processed, %d updated",
        successful, len(results), updated
    )

    return results
