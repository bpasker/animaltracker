"""An animal on the move is one animal, and every sighting of it has a vote.

Background (review of 133 labelled clips, 2026-12-19): ByteTrack continues a
track only where one box overlaps the next. A clip's analysis samples a few
frames a second, one every 2.6 s of a five minute clip, and an animal that
covers its own length in between never overlaps itself. 22% of the accepted
detections on jessDahuaBack were on no track, and while any track existed they
had no say in the clip's name: an opossum crossing the yard was filed as
"Animal", a rabbit as a deer and a dog as a bird, each against most of its own
frames. ``ObjectTracker.link_by_motion`` follows the animal by distance and
heading instead, and what still stands alone votes without counting as one
more animal.

Distance alone is not enough. The first version joined two different animals,
one leaving as the other came, in two out of three made-up clips, so the
limits on the other side are tested here as much as the links.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pytest

import animaltracker.pipeline
from animaltracker.detector import NON_ANIMAL_REASON_PREFIX, BaseDetector, Detection
from animaltracker.postprocess import ClipPostProcessor, ProcessingSettings, build_processing_settings
from animaltracker.tracker import ObjectTracker, TrackClassification, TrackInfo

FIXTURES = Path(__file__).parent / "fixtures"
FPS = 15.0
DOG = "mammalia_carnivora_canidae_canis_familiaris"
CAT = "mammalia_carnivora_felidae_felis_catus"
FOX = "mammalia_carnivora_canidae_vulpes_vulpes"
SQUIRREL = "mammalia_rodentia_sciuridae"
OPOSSUM = "mammalia_didelphimorphia_didelphidae"


def box(x: float, y: float = 500.0, size: float = 100.0) -> list:
    """A box of ``size`` pixels, its centre at (x, y)."""
    return [x - size / 2, y - size / 2, x + size / 2, y + size / 2]


def linked(sightings, stride: int = 15, fps: float = FPS, **kwargs) -> ObjectTracker:
    """Run ``(sample number, species, box)`` sightings through the tracker and the link."""
    tracker = ObjectTracker(frame_rate=fps / stride, keep_unlinked=True)
    by_sample = defaultdict(list)
    for sample, species, bbox in sightings:
        by_sample[sample].append(Detection(species=species, confidence=0.9, bbox=list(bbox)))
    for sample in range(max(by_sample) + 1):
        tracker.update(by_sample.get(sample, []), None, frame_idx=sample * stride)
    tracker.link_by_motion(fps, stride, **kwargs)
    return tracker


def members(tracker: ObjectTracker) -> list:
    """The species seen in each track, longest track first."""
    return sorted(([c.species for c in t.classifications] for t in tracker.tracks.values()),
                  key=len, reverse=True)


# --- following one animal ------------------------------------------------------------

def test_an_animal_that_never_overlaps_itself_is_one_track():
    # Two body lengths between samples a second apart: a trot.
    trot = [(i, DOG, box(300 + 200 * i)) for i in range(2, 8)]

    alone = ObjectTracker(frame_rate=1.0)
    for sample, species, bbox in trot:
        alone.update([Detection(species=species, confidence=0.9, bbox=bbox)], None, frame_idx=sample * 15)
    assert sum(len(t.classifications) for t in alone.tracks.values()) <= 1      # what it used to get

    tracker = linked(trot)
    assert [len(m) for m in members(tracker)] == [6]
    assert tracker.unlinked == []
    info = next(iter(tracker.tracks.values()))
    assert (info.first_seen_frame, info.last_seen_frame) == (30, 105)


def test_a_dog_read_as_a_cat_on_its_way_is_still_the_dog():
    # Same order, different family: how SpeciesNet wavers, not a contradiction.
    tracker = linked([(0, DOG, box(300)), (1, CAT, box(500)), (2, DOG, box(700)), (3, "animal", box(900))])

    assert members(tracker) == [[DOG, CAT, DOG, "animal"]]


def test_the_allowance_is_measured_in_body_lengths():
    # 250 px in a second is a step for a 100 px animal and a leap for a 40 px one.
    assert len(linked([(0, DOG, box(300)), (1, DOG, box(550))]).tracks) == 1
    assert len(linked([(0, DOG, box(300, size=40)), (1, DOG, box(550, size=40))]).tracks) == 2


def test_heading_extends_the_reach_of_an_animal_at_speed():
    # 320 px after a second out of sight is too far from a standstill...
    assert len(linked([(0, DOG, box(300)), (2, DOG, box(300 + 420))]).tracks) == 2
    # ...and where the dog was going when it was last seen on the run.
    running = [(0, DOG, box(300)), (1, DOG, box(500)), (3, DOG, box(500 + 420))]
    assert [len(m) for m in members(linked(running))] == [3]


def test_neither_the_distance_nor_the_heading_grows_for_ever():
    # Six seconds on it may be four body lengths away, not ten...
    assert len(linked([(0, DOG, box(300)), (6, DOG, box(300 + 390))]).tracks) == 1
    assert len(linked([(0, DOG, box(300)), (6, DOG, box(300 + 600))]).tracks) == 2
    # ...and nobody is still running where they were headed six seconds ago.
    assert len(linked([(0, DOG, box(300)), (1, DOG, box(500)), (7, DOG, box(500 + 1200))]).tracks) == 2


def test_someone_who_comes_after_a_long_absence_is_another_visit():
    near = [(0, DOG, box(300)), (1, DOG, box(310)), (1 + 14, DOG, box(320)), (2 + 14, DOG, box(330))]
    assert len(linked(near).tracks) == 2
    near = [(0, DOG, box(300)), (1, DOG, box(310)), (1 + 10, DOG, box(500)), (2 + 10, DOG, box(510))]
    assert len(linked(near).tracks) == 1


def test_a_long_clip_is_followed_at_its_own_pace():
    # Five minutes sampled every 39 frames: 2.6 s from one look to the next,
    # more than the raw-frame limits of the merge passes ever allowed.
    walk = [(i, OPOSSUM, box(300 + 220 * i)) for i in range(5)]

    assert [len(m) for m in members(linked(walk, stride=39))] == [5]


def test_the_track_keeps_bytetrack_s_number():
    # The log's "tracked" entries name it. Here a lone sighting comes first
    # and takes the others in (ByteTrack only starts a track at once in the
    # very first frame).
    sightings = [(1, DOG, box(300))] + [(i, DOG, box(500 + 5 * i)) for i in range(3, 8)]
    tracker = ObjectTracker(frame_rate=1.0, keep_unlinked=True)
    numbered = set()
    for sample in range(8):
        found = [Detection(species=s, confidence=0.9, bbox=b) for i, s, b in sightings if i == sample]
        numbered |= set(tracker.update(found, None, frame_idx=sample * 15))
    tracker.link_by_motion(FPS, 15)

    assert len(tracker.tracks) == 1
    track_id, info = next(iter(tracker.tracks.items()))
    assert track_id in numbered and info.track_id == track_id


# --- keeping two animals apart ---------------------------------------------------------

def test_two_animals_side_by_side_stay_two():
    # A doe and her fawn at a trot, the fawn a step ahead in its own lane. The
    # doe's next step lands nearer to where the fawn was than to where she was
    # herself, so taking the nearest pair first swaps them at every sample.
    doe = [(i, DOG, box(300 + 110 * i, 500)) for i in range(6)]
    fawn = [(i, DOG, box(410 + 110 * i, 601)) for i in range(6)]
    tracker = linked(doe + fawn)

    lanes = sorted([c.bbox[1] for c in info.classifications] for info in tracker.tracks.values())
    assert lanes == [[450.0] * 6, [551.0] * 6]


@pytest.mark.parametrize("sample", [4, 7])      # on the way, and in the last frame it is seen in
def test_a_track_still_in_view_takes_no_second_box_of_a_frame(sample):
    dog = [(i, DOG, box(300 + 5 * i)) for i in range(8)]
    tracker = linked(dog + [(sample, "animal", box(425))])

    assert members(tracker) == [[DOG] * 8, ["animal"]]


def test_a_squirrel_that_comes_out_when_the_dog_has_left_is_not_the_dog():
    dog = [(i, DOG, box(300 + 100 * i)) for i in range(4)]
    squirrel = [(i, SQUIRREL, box(800 + 60 * (i - 5), size=60)) for i in range(5, 9)]

    assert members(linked(dog + squirrel)) == [[DOG] * 4, [SQUIRREL] * 4]


@pytest.mark.parametrize("wait, stride", [(4, 15), (8, 15), (3, 39)])
def test_an_unnamed_first_sighting_does_not_lead_the_rest_astray(wait, stride):
    # "animal" contradicts nothing. Taken by itself it went to the dog, and
    # the opossum after it had a track to continue.
    dog = [(i, DOG, box(300 + 100 * i)) for i in range(4)]
    start = 3 + wait
    opossum = [(start + i, "animal" if i < 2 else OPOSSUM, box(800 + 80 * i)) for i in range(6)]

    assert members(linked(dog + opossum, stride=stride)) == [["animal"] * 2 + [OPOSSUM] * 4, [DOG] * 4]


def test_one_stray_crow_frame_does_not_make_a_stretch_of_the_dog_a_crow():
    dog = [(i, DOG, box(300 + 5 * i)) for i in range(4)]
    stretch = [(5 + i, "bird_passeriformes_corvidae" if i == 2 else "animal", box(420 + 5 * i)) for i in range(6)]

    assert [len(m) for m in members(linked(dog + stretch))] == [10]


def test_a_box_of_another_size_altogether_is_another_animal():
    assert len(linked([(0, "animal", box(300, size=300)), (1, "animal", box(320, size=60))]).tracks) == 2


# --- the switches ------------------------------------------------------------------------

def test_reach_zero_joins_nothing():
    trot = [(i, DOG, box(300 + 200 * i)) for i in range(4)]

    assert all(len(m) == 1 for m in members(linked(trot, reach=0)))


def test_the_live_tracker_keeps_no_leftovers():
    # It runs for the life of the process; nothing would ever empty the list.
    tracker = ObjectTracker(frame_rate=15)
    for i in range(50):
        tracker.update([Detection(species=DOG, confidence=0.9, bbox=box(300 + 400 * (i % 4)))], None)

    assert list(tracker.unlinked) == []
    pipeline = Path(animaltracker.pipeline.__file__).read_text(encoding="utf-8")
    assert "create_tracker(" in pipeline and "keep_unlinked" not in pipeline


def test_a_dropped_track_s_number_is_not_given_to_another():
    tracker = ObjectTracker(frame_rate=1.0, keep_unlinked=True)
    for sample in range(4):
        tracker.update([Detection(species="bird", confidence=0.9, bbox=box(300))], None, frame_idx=sample * 15)
    (dropped,) = tracker.tracks
    del tracker.tracks[dropped]                 # what the person-shadow filter does
    for sample in range(4, 8):
        tracker.update([Detection(species=DOG, confidence=0.9, bbox=box(200 * sample, 900))], None,
                       frame_idx=sample * 15)
    tracker.link_by_motion(FPS, 15)

    assert dropped not in tracker.tracks


# --- real clips, through the analysis ------------------------------------------------------

class _Replay(BaseDetector):
    """Answers each sampled frame with what production's detector found in it."""

    def __init__(self, clip: dict) -> None:
        self.by_frame = defaultdict(lambda: ([], []))
        for e in clip["log_entries"]:
            found = Detection(species=e["species"], confidence=e["confidence"], bbox=list(e["bbox"]))
            if e["event"] == "accepted":
                self.by_frame[e["frame_idx"]][0].append(found)
            else:
                self.by_frame[e["frame_idx"]][1].append((found, e["reason"]))
        self.frames = iter(range(0, clip["video"]["total_frames"], clip["video"]["actual_sample_rate"]))

    @property
    def backend_name(self) -> str:
        return "replay"

    def infer(self, frame, conf_threshold=0.5, generic_confidence=None, return_filtered=False):
        return self.by_frame[next(self.frames)]


class _Reader:
    """Stands in for ClipReader: the right number of frames, nothing in them."""

    error = None
    unread_frames = 0
    path = Path("clip.mp4")

    def __init__(self, video: dict) -> None:
        self.total_frames = self.frames_read = video["total_frames"]
        self.cap = self
        self.video = video

    def get(self, prop):
        return {cv2.CAP_PROP_FPS: self.video["fps"], cv2.CAP_PROP_FRAME_WIDTH: self.video["width"],
                cv2.CAP_PROP_FRAME_HEIGHT: self.video["height"]}.get(prop, 0)

    def set(self, *_):
        return True

    def read(self):
        return True, np.zeros((4, 4, 3), np.uint8)

    def sampled(self, every, within=None):
        for i in range(0, self.total_frames, every):
            yield i, np.zeros((4, 4, 3), np.uint8)


def analyse(clip: dict, tmp_path, **overrides):
    """(clip name, tracks, detection frames, tracker, log) as production would have it."""
    processor = ClipPostProcessor(
        detector=_Replay(clip), storage_root=tmp_path,
        settings=ProcessingSettings.from_dict({**clip["settings"], **overrides}),
    )
    species, _, _, log, summary, video, tracker = processor._analyze_video(_Reader(clip["video"]))
    set_aside = set(video.get("species_set_aside") or ())
    name, _ = processor._select_best_species({s: r for s, r in species.items() if s not in set_aside})
    return name, (summary or {}).get("animal_tracks", 0), video["detection_frames"], tracker, log


def clip_fixture(timestamp: int) -> dict:
    return json.loads((FIXTURES / f"clip_{timestamp}_accepted.json").read_text())


def test_the_opossum_is_an_opossum(tmp_path):
    # jessDahuaBack, 2026-12-16 17:11: 8 of its 17 frames said so, and the
    # only track ByteTrack made of it held none of them.
    name, animals, frames, _, _ = analyse(clip_fixture(1797462715), tmp_path)

    assert (name, animals, frames) == (OPOSSUM, 1, 17)


def test_the_dog_is_not_a_bird(tmp_path):
    # jessDahuaBack, 2026-12-17 06:12: 15 dog frames beside one "bird" and one
    # "corvidae", all of one dog.
    name, animals, _, _, _ = analyse(clip_fixture(1797509538), tmp_path)

    assert (name, animals) == (DOG, 1)


def test_the_rabbit_is_not_a_deer(tmp_path):
    # jessDahuaBack, 2026-12-12 01:18, sampled every 2.6 s.
    name, _, _, _, _ = analyse(clip_fixture(1797059889), tmp_path)

    assert name.startswith("mammalia_lagomorpha_leporidae")


def _made_up(entries, total_frames=300, stride=15, **settings) -> dict:
    return {
        "video": {"fps": FPS, "total_frames": total_frames, "width": 2688, "height": 1512,
                  "actual_sample_rate": stride},
        # The merge gaps are production's.
        "settings": {"sample_rate": stride, "min_detection_frames": 2, "same_species_merge_gap": 60,
                     "hierarchical_merge_gap": 60, **settings},
        "log_entries": [
            {"frame_idx": sample * stride, "species": species, "confidence": confidence, "bbox": bbox,
             "event": "detector_filtered" if species == "person" else "accepted",
             "reason": f"{NON_ANIMAL_REASON_PREFIX}person" if species == "person" else None}
            for sample, species, confidence, bbox in entries
        ],
    }


def test_lone_detections_vote_but_are_no_animals_of_their_own(tmp_path):
    squirrel = [(i, SQUIRREL, 0.9, box(300 + 5 * i)) for i in range(8)]
    stray = [(1, "bird", 0.8, box(2000, 100)), (7, "bird", 0.7, box(2000, 1400))]
    name, animals, frames, tracker, _ = analyse(_made_up(squirrel + stray), tmp_path)

    assert (name, animals, frames) == (SQUIRREL, 1, 8)
    assert [t.get_best_species()[0] for t in tracker.tracks.values()] == [SQUIRREL]
    assert [c.species for c in tracker.unlinked] == ["bird", "bird"]
    assert ClipPostProcessor._tracked_species_votes(tracker) == {SQUIRREL: (8, 0.9), "bird": (2, 0.8)}

    # One frame nothing else agrees with has no say.
    tracker.unlinked = tracker.unlinked[:1]
    assert ClipPostProcessor._tracked_species_votes(tracker) == {SQUIRREL: (8, 0.9)}


def test_an_excluded_squirrel_is_still_deleted_beside_one_stray_bird(tmp_path):
    squirrel = [(i, SQUIRREL, 0.9, box(300 + 5 * i)) for i in range(8)]
    stray = [(4, "bird", 0.8, box(2000, 100))]
    name, *_ = analyse(_made_up(squirrel + stray, exclude_species=["squirrel"]), tmp_path)

    assert name == SQUIRREL         # the name the live path deletes it by


def test_a_bird_too_quick_to_be_tracked_outlives_an_excluded_squirrel(tmp_path):
    squirrel = [(i, SQUIRREL, 0.9, box(300 + 5 * i)) for i in range(8)]
    bird = [(i, "bird", 0.8, box(1200 + 600 * (i % 2), 100 + 150 * i, size=50)) for i in range(2, 6)]
    name, _, frames, _, _ = analyse(_made_up(squirrel + bird, exclude_species=["squirrel"]), tmp_path)

    assert (name, frames) == ("bird", 4)


def test_a_person_s_shadow_is_neither_linked_nor_counted(tmp_path):
    # Read as a bird now and then on the way past, a stride apart, so no track
    # was ever made of it. The dog walks beside them.
    path = [box(300 + 220 * i, 400, size=200) for i in range(6)]
    person = [(i, "person", 0.9, path[i]) for i in range(6)]
    shadow = [(i, "bird", 0.95, path[i]) for i in (1, 3, 5)]
    dog = [(i, DOG, 0.8, box(300 + 220 * i, 620)) for i in (0, 2, 4)]
    name, animals, frames, tracker, _ = analyse(_made_up(person + shadow + dog), tmp_path)

    assert (name, animals, frames) == (DOG, 1, 3)
    assert all(c.species == DOG for t in tracker.tracks.values() for c in t.classifications)
    assert not tracker.unlinked


def test_a_shadow_goes_also_when_bytetrack_tracked_nothing(tmp_path):
    path = [box(300 + 220 * i, 400, size=200) for i in range(7)]
    person = [(i, "person", 0.9, path[i]) for i in range(7)]
    shadow = [(i, "bird", 0.95, path[i]) for i in (1, 3, 5)]
    dog = [(i, DOG, 0.8, box(300 + 220 * i, 620)) for i in (2, 4, 6)]
    name, animals, frames, tracker, _ = analyse(_made_up(person + shadow + dog), tmp_path)

    assert (name, animals, frames) == (DOG, 1, 3)
    assert all(c.species == DOG for t in tracker.tracks.values() for c in t.classifications)


@pytest.mark.parametrize("stray", ["reptile", SQUIRREL])
def test_one_stray_frame_does_not_name_an_unnamed_animal_s_clip(tmp_path, stray):
    # A label beats the generic ones however few frames it has. Under seven
    # frames of "animal" that would delete the clip: a reptile needs eight,
    # and the squirrel is excluded.
    animal = [(i, "animal", 0.9, box(300 + 5 * i, size=150)) for i in range(7)]
    clip = _made_up(animal + [(3, stray, 0.6, box(2200, 1200, 60))], exclude_species=["squirrel"])

    assert analyse(clip, tmp_path)[0] == "animal"


@pytest.mark.parametrize("who", [CAT, FOX, "mammalia_carnivora_procyonidae_procyon_lotor"])
@pytest.mark.parametrize("wait, away", [(5, 250), (8, 350)])
def test_whoever_follows_an_excluded_animal_keeps_the_clip(tmp_path, who, wait, away):
    # A clip named for an excluded animal is deleted, so the longer track of
    # the dog must not take in the few frames of the next animal.
    dog = [(i, DOG, 0.9, box(300 + 20 * i)) for i in range(8)]
    other = [(7 + wait + i, who, 0.85, box(440 + away + 20 * i)) for i in range(4)]
    name, animals, frames, _, _ = analyse(_made_up(dog + other, exclude_species=["dog"]), tmp_path)
    assert (name, animals, frames) == (who, 2, 4)


def test_nor_does_the_spatial_merge_fold_it_into_the_excluded_one(tmp_path):
    # jessDahuaBack, 2026-11-30: twelve frames of a dog, and a squirrel's
    # forty-three from less than a body length away.
    dog = [(i, DOG, 0.9, box(300)) for i in range(5)]
    squirrel = [(6 + i, SQUIRREL, 0.9, box(390 + 3 * i)) for i in range(13)]

    assert analyse(_made_up(dog + squirrel), tmp_path)[:2] == (SQUIRREL, 1)
    name, animals, frames, _, _ = analyse(_made_up(dog + squirrel, exclude_species=["squirrel"]), tmp_path)
    assert (name, animals, frames) == (DOG, 2, 5)


def test_a_stretch_of_the_excluded_animal_nobody_could_name_is_still_that_animal(tmp_path):
    squirrel = [(i, SQUIRREL, 0.9, box(300 + 120 * i)) for i in range(5)]
    unnamed = [(5 + i, "animal", 0.9, box(900 + 120 * i)) for i in range(5)]
    name, animals, *_ = analyse(_made_up(squirrel + unnamed, exclude_species=["squirrel"]), tmp_path)

    assert (name, animals) == (SQUIRREL, 1)


def test_spatial_merge_switched_off_links_nothing_but_still_counts_the_votes(tmp_path):
    still = [(i, "animal", 0.9, box(300)) for i in range(4)]
    away = [(6 + i, OPOSSUM, 0.9, box(900 + 200 * i)) for i in range(4)]
    name, _, _, tracker, log = analyse(
        _made_up(still + away, spatial_merge_enabled=False, merge_enabled=False), tmp_path)

    assert name == OPOSSUM and not any(e.event == "motion_link" for e in log)
    assert len(tracker.unlinked) >= 3


# --- key frames ----------------------------------------------------------------------------

class _Trotting(BaseDetector):
    """An animal that jumps its own length and more between any two frames."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def backend_name(self) -> str:
        return "scripted"

    def infer(self, frame, conf_threshold=0.5, generic_confidence=None, return_filtered=False):
        x = 60 + 70 * (self.calls % 8)
        confidence = 0.95 if self.calls == 5 else 0.8
        found = [Detection(species=OPOSSUM, confidence=confidence, bbox=box(x, 200, size=40), taxonomy=OPOSSUM)]
        if self.calls == 0:
            found = []          # so ByteTrack, which starts no track later on one sighting, has none
        self.calls += 1
        return (found, []) if return_filtered else found


def _clip(path: Path, frames: int) -> Path:
    """Frame n is a flat grey of brightness 20n."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 400))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write mp4v test clips")
    for i in range(frames):
        writer.write(np.full((400, 640, 3), 20 * i, np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize("per_frame, seek", [(True, True), (True, False), (False, True)])
def test_a_track_of_lone_detections_gets_its_best_frame(tmp_path, monkeypatch, per_frame, seek):
    # Out of the frames kept for each label, without going back to the clip,
    # or from the clip again.
    if not per_frame:
        monkeypatch.setattr(ClipPostProcessor, "_update_key_frames", _without_the_best)
    if not seek:
        monkeypatch.setattr(ClipPostProcessor, "_frame_at", staticmethod(lambda cap, idx: pytest.fail("read again")))
    clip = _clip(tmp_path / "clips" / "cam1" / "2026" / "12" / "19" / "1797000000_animal.mp4", 8)
    processor = ClipPostProcessor(
        detector=_Trotting(), storage_root=tmp_path,
        settings=build_processing_settings(None, {"sample_rate": 1}),
    )
    result = processor.process_clip(clip, update_filename=False, regenerate_thumbnails=True)

    assert result.success and (result.new_species, result.tracks_detected) == (OPOSSUM, 1)
    assert len(result.thumbnails_saved) == 1
    # The sixth frame, where it was surest, not whichever was read last.
    assert abs(float(cv2.imread(str(result.thumbnails_saved[0])).mean()) - 100) < 6


# The frame the detector is surest of, at brightness 100, is not kept.
def _without_the_best(self, result, frame, confidence, bbox, _keep=ClipPostProcessor._update_key_frames):
    if frame.mean() < 94 or confidence < 0.9:
        _keep(self, result, frame, confidence, bbox)


def test_a_clip_that_cannot_be_read_again_still_gets_a_picture(tmp_path, monkeypatch):
    # The best sighting's frame is nowhere, so the best there is of the animal.
    monkeypatch.setattr(ClipPostProcessor, "_update_key_frames", _without_the_best)
    monkeypatch.setattr(ClipPostProcessor, "_frame_at", staticmethod(lambda cap, idx: None))
    clip = _clip(tmp_path / "clips" / "cam1" / "2026" / "12" / "19" / "1797000000_animal.mp4", 8)
    result = ClipPostProcessor(
        detector=_Trotting(), storage_root=tmp_path,
        settings=build_processing_settings(None, {"sample_rate": 1}),
    ).process_clip(clip, update_filename=False, regenerate_thumbnails=True)

    assert (result.new_species, len(result.thumbnails_saved)) == (OPOSSUM, 1)


def test_the_key_frame_shows_the_species_the_track_is_called():
    info = TrackInfo(track_id=1)
    for frame_idx, species, confidence in ((0, "animal", 0.99), (15, OPOSSUM, 0.7), (30, OPOSSUM, 0.8)):
        info.add_classification(species, confidence, None, box(300 + frame_idx), frame_idx)

    sighting = info.missing_key_frame()
    assert (sighting.species, sighting.frame_idx) == (OPOSSUM, 30)

    frame = np.full((4, 4, 3), 7, np.uint8)
    info.hold_frame(sighting, frame)
    assert info.get_best_frame_for_species(OPOSSUM) == (frame, 0.8, box(330))
    assert info.missing_key_frame() is None


def test_a_lone_detection_holds_no_frame():
    frame = np.zeros((400, 640, 3), np.uint8)
    tracker = ObjectTracker(frame_rate=15, keep_unlinked=True)
    for i in range(6):
        tracker.update([Detection(species=DOG, confidence=0.9, bbox=box(60 + 90 * i, size=40))], frame, frame_idx=i)

    assert len(tracker.unlinked) >= 5
    assert all(type(c) is TrackClassification for c in tracker.unlinked)        # it has no field for one
    assert sum(t.best_frame is not None for t in tracker.tracks.values()) <= 1
