"""A clip whose log could not be written has not been analysed.

Background (code review, 2026-12-11): the processing log was written in place
and its failure ignored. On a full archive that left a few bytes of
``.log.json``, the clip was renamed for its species anyway, and both tell the
recovery sweep the job is done, so the clip kept a broken log for good. The
log now appears whole or not at all, and without it the clip keeps its name
and the analysis counts as failed.
"""
from __future__ import annotations

import errno
import json
import os
import stat

import pytest
from test_postprocess_inference_failures import (
    DOG, EVENT_TS, ScriptedDetector, close_and_wait, closing_worker, dog, make_clip, processor,
)

from animaltracker.analysis_recovery import find_unfinished_clips, has_analysis_sidecar
from animaltracker.pipeline import StreamWorker
from animaltracker.postprocess import ClipPostProcessor
from animaltracker.storage import StorageManager

SQUIRREL = "mammalia_rodentia_sciuridae"


@pytest.fixture(autouse=True)
def fresh_slots():
    StreamWorker._postprocess_semaphore = None
    StreamWorker._postprocess_limit = 2
    yield
    StreamWorker._postprocess_semaphore = None


@pytest.fixture
def full_archive(monkeypatch):
    """Every log gets a few bytes in and then finds no space. Returns the
    list of attempts; assign ``failures`` to let later ones through."""
    class Disk(list):
        failures = 99

    attempts, real = Disk(), json.dump

    def dump(data, fh, **kwargs):
        attempts.append(fh.name)
        if len(attempts) <= attempts.failures:
            fh.write('{"clip": "178900')
            fh.flush()
            raise OSError(errno.ENOSPC, "No space left on device")
        real(data, fh, **kwargs)

    monkeypatch.setattr(json, "dump", dump)
    return attempts


def sees_a_dog():
    return ScriptedDetector(lambda call: dog())


def files(clip):
    return {p.name: p.read_bytes() for p in clip.parent.iterdir()}


def test_a_first_analysis_without_its_log_leaves_the_clip_for_the_sweep(tmp_path, full_archive):
    clip = make_clip(tmp_path)

    result = processor(tmp_path, sees_a_dog()).process_clip(clip)

    assert result.success is False and "log" in result.error
    assert result.new_path is None and result.new_species == "animal"
    assert list(files(clip)) == [clip.name]     # no rename, no partial log, no key frames for a dog
    assert find_unfinished_clips(tmp_path / "clips", min_age_s=0) == [clip]


def test_a_reanalysis_without_its_log_leaves_the_clip_as_it_was(tmp_path, full_archive):
    full_archive.failures = 0
    clip = processor(tmp_path, ScriptedDetector(lambda call: squirrel())).process_clip(
        make_clip(tmp_path)).new_path
    before = files(clip)
    assert len(before) == 3                     # the clip, its log and a key frame
    full_archive.failures = 99

    result = processor(tmp_path, sees_a_dog()).process_clip(clip)

    assert result.success is False
    assert files(clip) == before


def squirrel():
    detection = dog()[0]
    detection.species = detection.taxonomy = SQUIRREL
    return [detection]


def test_a_reanalysis_that_keeps_the_name_keeps_the_old_log(tmp_path, full_archive):
    full_archive.failures = 0
    clip = processor(tmp_path, sees_a_dog()).process_clip(make_clip(tmp_path)).new_path
    log = clip.with_suffix(".log.json")
    before = log.read_bytes()
    full_archive.failures = 99

    assert processor(tmp_path, sees_a_dog()).process_clip(clip).success is False

    assert log.read_bytes() == before
    assert not [name for name in files(clip) if name.endswith(".tmp")]


def test_a_write_that_fails_once_is_tried_again(tmp_path, full_archive):
    full_archive.failures = 1

    result = processor(tmp_path, sees_a_dog()).process_clip(make_clip(tmp_path))

    assert result.success is True and len(full_archive) == 2
    assert json.loads(result.new_path.with_suffix(".log.json").read_text())["clip"] == f"{EVENT_TS}_{DOG}.mp4"


def test_the_live_path_keeps_the_clip_and_alerts(tmp_path, monkeypatch, full_archive):
    # Nothing found and no log: the clean "no animal" that deletes a clip needs both.
    worker, storage, notifier = closing_worker(tmp_path, monkeypatch, ScriptedDetector(lambda call: []))
    clip = storage.build_clip_path("cam1", "animal", EVENT_TS)

    close_and_wait(worker, lambda: len(notifier.sent) == 1)

    assert notifier.sent[0].species == "animal" and clip.exists()
    assert find_unfinished_clips(storage.storage_root / "clips", min_age_s=0) == [clip]


# --- the temporary file ----------------------------------------------------------------

def test_other_users_can_read_the_log(tmp_path):
    clip = make_clip(tmp_path)
    proc = processor(tmp_path, ScriptedDetector(lambda call: []))
    log = clip.with_suffix(".log.json")
    plain = tmp_path / "plain"
    plain.write_text("x")

    proc.process_clip(clip)
    assert stat.S_IMODE(log.stat().st_mode) == stat.S_IMODE(plain.stat().st_mode)

    os.chmod(log, 0o664)                        # set by hand: a reanalysis keeps it
    proc.process_clip(clip)
    assert stat.S_IMODE(log.stat().st_mode) == 0o664


def test_a_log_stranded_half_written_is_taken_for_nothing(tmp_path, monkeypatch):
    storage = StorageManager(storage_root=tmp_path / "storage", logs_root=tmp_path / "logs")
    clip = make_clip(storage.storage_root)

    class Killed(BaseException):
        pass

    def killed(*args):
        raise Killed

    with monkeypatch.context() as kill:
        kill.setattr(os, "replace", killed)
        kill.setattr("pathlib.Path.unlink", lambda *a, **k: None)      # a kill cleans nothing up
        with pytest.raises(Killed):
            processor(storage.storage_root, sees_a_dog()).process_clip(clip)
    stray, = [p for p in clip.parent.iterdir() if p.name.endswith(".tmp")]

    assert not has_analysis_sidecar(clip)
    assert not has_analysis_sidecar(clip.with_name(f"{EVENT_TS}_{DOG}.mp4"))
    assert find_unfinished_clips(storage.storage_root / "clips", min_age_s=0) == [clip]

    # The next attempt writes over it.
    result = processor(storage.storage_root, sees_a_dog()).process_clip(clip)
    assert result.success and not stray.exists()

    # With the clip gone, one neither counts as its log nor keeps retention
    # from the key frames and the log that are left.
    stray.write_text('{"clip": ')
    result.new_path.unlink()
    group, = storage.find_leftovers()
    assert sorted(p.suffix for p in group.files) == [".jpg", ".json"] and stray not in group.files


def test_an_empty_log_records_no_analysis(tmp_path):
    # What the pipeline's own write of the PTZ decisions leaves on a full
    # archive, and what an analysis used to.
    clip = make_clip(tmp_path)
    clip.with_suffix(".log.json").write_bytes(b"")

    assert has_analysis_sidecar(clip) is False
    assert find_unfinished_clips(tmp_path / "clips", min_age_s=0) == [clip]


def test_saving_the_log_says_whether_it_did(tmp_path, full_archive):
    clip = make_clip(tmp_path)
    proc: ClipPostProcessor = processor(tmp_path, sees_a_dog())

    assert proc._save_processing_log(clip, [], None, {}) is False
    full_archive.failures = 0
    assert proc._save_processing_log(clip, [], None, {}) is True
