"""An animal hidden for a while is still one animal when another passes by.

Background (code review, 2026-12-11): ``merge_similar_tracks`` walks the tracks
of a species in order and joins each to the one before it when the gap is
short. A track that came and went inside a gap of the main one took the main
one's place in that walk, so the main track's own continuation had nothing
close enough to join and was counted as another animal.
"""
from __future__ import annotations

from animaltracker.tracker import ObjectTracker, TrackInfo

DOG = "mammalia_carnivora_canidae"


def track(track_id, frames, x=100.0):
    info = TrackInfo(track_id=track_id, first_seen_frame=frames[0])
    for f in frames:
        info.add_classification(DOG, 0.9, None, [x, 100.0, x + 100.0, 180.0], f)
    return info


def merged(*tracks, gap=120):
    tracker = object.__new__(ObjectTracker)
    tracker.tracks = {t.track_id: t for t in tracks}
    tracker.merge_similar_tracks(max_frame_gap=gap)
    return {tid: (t.first_seen_frame, t.last_seen_frame, len(t.classifications))
            for tid, t in tracker.tracks.items()}


def hidden_for_a_while():
    """Out of sight from frame 200 to 300."""
    return track(1, [*range(0, 201, 5), *range(300, 601, 5)])


def test_a_visitor_in_the_gap_does_not_split_the_main_track():
    visitor = track(2, [*range(230, 261, 5)], x=1500.0)
    rest = track(3, [*range(660, 801, 5)])

    assert merged(hidden_for_a_while(), rest) == {1: (0, 800, 131)}
    assert merged(hidden_for_a_while(), visitor, rest) == {1: (0, 800, 131), 2: (230, 260, 7)}


def test_a_track_that_overlaps_and_lasts_longer_is_the_one_continued():
    # Seen in the main track's gap and again after its end: what follows is
    # nearest to it, as before.
    longer = track(2, [*range(232, 261, 5), *range(602, 1000, 5)], x=1500.0)
    rest = track(3, [*range(1050, 1101, 5)], x=1500.0)

    assert merged(hidden_for_a_while(), longer, rest) == {1: (0, 600, 102), 2: (232, 1100, 97)}


def test_a_gap_that_is_too_long_still_starts_a_new_animal():
    first, second, third = track(1, [0, 5, 10]), track(2, [500, 505]), track(3, [600, 605])

    assert merged(first, second, third) == {1: (0, 10, 3), 2: (500, 605, 4)}
