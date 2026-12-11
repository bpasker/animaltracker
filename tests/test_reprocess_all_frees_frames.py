"""Reprocessing the whole archive does not collect every clip's key frames.

Background (code review, 2026-12-11): ``process_all_clips`` returns a result
per clip, and each held its full-size key frames and its whole log, about 12
MB a clip at 2688x1512. The command prints names and counts; the frames and
the log are on disk.
"""
from __future__ import annotations

import gc
import weakref

from test_postprocess_inference_failures import (
    DOG, FRAMES, ScriptedDetector, dog, processor, write_video,
)

from animaltracker.postprocess import ClipPostProcessor, build_processing_settings, process_all_clips


def test_the_results_keep_what_the_command_reports_and_nothing_heavy(tmp_path, monkeypatch):
    for epoch in (1789000000, 1789000100):
        write_video(tmp_path / "clips" / "cam1" / "2026" / "09" / "10" / f"{epoch}_animal.mp4")
    frames = []
    one_clip = ClipPostProcessor.process_clip

    def watched(self, *args, **kwargs):
        result = one_clip(self, *args, **kwargs)
        kept = [f for r in result.species_results.values() for f, _, _ in r.key_frames]
        assert kept and result.processing_log
        frames.extend(weakref.ref(f) for f in kept)
        return result

    monkeypatch.setattr(ClipPostProcessor, "process_clip", watched)

    results = process_all_clips(tmp_path, ScriptedDetector(lambda call: dog()),
                                settings=build_processing_settings(None, {"sample_rate": 1}))
    gc.collect()

    assert len(frames) >= 2 and [f() for f in frames] == [None] * len(frames)
    assert [r.processing_log for r in results] == [[], []]
    assert [(r.success, r.new_species, r.frames_analyzed) for r in results] == [(True, DOG, FRAMES)] * 2
    assert [r.species_results[DOG].count for r in results] == [FRAMES] * 2
    assert all(len(r.thumbnails_saved) == 1 and r.new_path.exists() for r in results)


def test_one_clip_on_its_own_still_returns_them(tmp_path):
    clip = write_video(tmp_path / "clips" / "cam1" / "2026" / "09" / "10" / "1789000000_animal.mp4")

    result = processor(tmp_path, ScriptedDetector(lambda call: dog())).process_clip(clip)

    assert result.processing_log and result.species_results[DOG].key_frames
