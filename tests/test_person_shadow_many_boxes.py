"""The whole-clip person-shadow test stays quick when the person moves.

Background (code review, 2026-12-11): every detection of the clip was compared
box by box in Python with every distinct person box, 19 seconds on a clip of
5,400 sampled frames with someone walking about. The comparison now runs on
one array, and must give the answers the box-by-box test gave.
"""
from __future__ import annotations

import numpy as np
import pytest

import animaltracker.postprocess as postprocess
from animaltracker.postprocess import NonAnimalBoxes, _bbox_iou


class BoxByBox:
    """The test as it was."""

    def __init__(self):
        self.by_frame, self.unique = {}, []

    def add(self, frame_idx, bbox):
        box = list(bbox)
        self.by_frame.setdefault(frame_idx, []).append(box)
        if not any(_bbox_iou(box, kept) >= 0.95 for kept in self.unique):
            self.unique.append(box)

    def overlaps(self, bbox, frame_idx, iou_threshold, window):
        if window <= 0:
            return any(_bbox_iou(bbox, other) >= iou_threshold for other in self.unique)
        return any(_bbox_iou(bbox, other) >= iou_threshold
                   for f in range(frame_idx - window, frame_idx + window + 1)
                   for other in self.by_frame.get(f, ()))


def walk(rng, n):
    """A person's boxes: they stand, they move, the box breathes a little."""
    x, y = 300.0, 200.0
    for i in range(n):
        if rng.random() < 0.4:
            x, y = x + rng.normal(0, 25), y + rng.normal(0, 10)
        w, h = 90 + rng.normal(0, 2), 220 + rng.normal(0, 3)
        yield i * 3, [x, y, x + w, y + h]


@pytest.mark.parametrize("seed", range(4))
def test_the_answers_are_those_of_the_box_by_box_test(seed):
    rng = np.random.default_rng(seed)
    new, old = NonAnimalBoxes(), BoxByBox()
    for frame_idx, box in walk(rng, 400):
        new.add(frame_idx, box)
        old.add(frame_idx, box)
    assert new.unique == old.unique and len(new.unique) > 64      # past the array's first size

    answers = []
    for frame_idx, (x1, y1, x2, y2) in walk(np.random.default_rng(seed + 100), 400):
        box = [x1 + rng.normal(0, 8), y1, x2, y2 + rng.normal(0, 30)]
        for iou in (0.0, 0.3, 0.6, 0.95):
            for window in (0, -1, 5, 90):
                answers.append(new.overlaps(box, frame_idx, iou, window))
                assert answers[-1] == old.overlaps(box, frame_idx, iou, window)
    assert True in answers and False in answers


@pytest.mark.parametrize("bbox", [None, [], [1, 2, 3], [5, 5, 5, 5], [9, 9, 1, 1], "box", 7])
def test_a_box_that_is_none_overlaps_nothing(bbox):
    boxes = NonAnimalBoxes()
    assert not boxes.overlaps([0, 0, 10, 10], 0, 0.0, 0)          # nothing to overlap yet
    boxes.add(0, [0, 0, 10, 10])
    assert not boxes.overlaps(bbox, 0, 0.1, 0)
    assert not boxes.overlaps(bbox, 0, 0.1, 3)
    if isinstance(bbox, (list, str)):
        boxes.add(1, bbox)                                        # kept, as before, and harmless
        assert boxes.count == 2 and len(boxes.unique) == 2
        assert boxes.overlaps([0, 0, 10, 10], 0, 0.9, 0)
        assert not boxes.overlaps([50, 50, 60, 60], 0, 0.1, 0)


def test_the_whole_clip_test_compares_no_boxes_in_python(monkeypatch):
    compared = []
    monkeypatch.setattr(postprocess, "_bbox_iou", lambda a, b: compared.append(1) or 0.0)
    boxes = NonAnimalBoxes()
    for i in range(200):
        boxes.add(i, [i * 50.0, 0.0, i * 50.0 + 40.0, 80.0])

    assert len(boxes.unique) == 200
    assert boxes.overlaps([100.0, 0.0, 140.0, 80.0], 0, 0.6, 0)
    assert compared == []
