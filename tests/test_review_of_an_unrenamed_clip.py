"""A clip that stays "animal" gets its second opinion too.

The review claims the clip in the registry, and the event that had just
alerted still held the claim on that name. Only a clip the analysis renamed
was free, so the ones nobody could name, which need the review most, were
always "busy (event)".
"""
from __future__ import annotations

import threading

from test_excluded_species_vote import (  # noqa: F401  (fresh_slots is a fixture)
    EVENT_TS, FENCE, CARDINAL, BRANCH, ScriptedDetector, closing_worker, close_and_wait, fresh_slots, visits, wait_for,
)

from animaltracker import pipeline
from animaltracker.analysis_recovery import ClipAnalysisRegistry


def reviewed(tmp_path, monkeypatch, script):
    registry = ClipAnalysisRegistry()
    monkeypatch.setattr(pipeline.StreamWorker, "analysis_registry", registry)
    monkeypatch.setattr(pipeline.StreamWorker, "_review_workers", pipeline.AnalysisWorkers("t-review"))
    monkeypatch.setattr(pipeline, "review_enabled", lambda cfg: True)
    started, finish, seen = threading.Event(), threading.Event(), []

    def review(path, cfg, camera_id, species):
        seen.append((path.name, species))
        started.set()
        finish.wait(5)

    monkeypatch.setattr(pipeline, "review_and_record", review)
    worker, storage, notifier = closing_worker(tmp_path, ScriptedDetector(script))
    worker.notifier.send = lambda ctx, **kw: True            # it reached someone
    try:
        close_and_wait(worker, started.is_set)
        assert wait_for(lambda: not registry.live_busy())     # the event is done with it
        held = [(p["path"].rsplit("/", 1)[1], p["source"]) for p in registry.active()]
    finally:
        finish.set()
    assert wait_for(lambda: registry.active() == []), "the claim ends with the review"
    return seen, held


def test_a_clip_that_kept_its_name_is_reviewed_and_held_meanwhile(tmp_path, monkeypatch):
    name = f"{EVENT_TS}_animal.mp4"
    seen, held = reviewed(tmp_path, monkeypatch, visits(("animal", FENCE, range(20))))
    assert seen == [(name, "animal")] and held == [(name, "review")]


def test_a_renamed_clip_is_reviewed_as_before(tmp_path, monkeypatch):
    name = f"{EVENT_TS}_{CARDINAL}.mp4"
    seen, held = reviewed(tmp_path, monkeypatch, visits((CARDINAL, BRANCH, range(20))))
    assert seen == [(name, CARDINAL)] and held == [(name, "review")]


def test_a_clip_someone_else_holds_is_still_left_alone(tmp_path):
    registry = ClipAnalysisRegistry()
    assert registry.hand_over(tmp_path / "1_animal.mp4", "review") is False
