"""``review`` asks again about a clip whose last review failed."""
from __future__ import annotations

import argparse

import pytest

from animaltracker import cli, review


@pytest.fixture
def archive(tmp_path, monkeypatch):
    root = tmp_path / "storage"
    day = root / "clips" / "cam1" / "2026" / "12" / "11"
    day.mkdir(parents=True)
    stored = {"1_fox.mp4": None, "2_fox.mp4": {"error": "connection refused"}, "3_fox.mp4": {"real_animal": True}}
    for name in stored:
        (day / name).write_bytes(b"mp4")
        (day / name).with_suffix(".log.json").write_text("{}")
    cfg = tmp_path / "cameras.yml"
    cfg.write_text(f"general:\n  storage_root: {root}\n  logs_root: {tmp_path / 'logs'}\n  notification:\n    pushover_app_token_env: A\n    pushover_user_key_env: B\ncameras: []\n")
    asked = []
    monkeypatch.setattr(review, "read_sidecar", lambda p: {"review": stored[p.name]})
    monkeypatch.setattr(review, "write_review", lambda p, r: True)

    def answer(p, c):
        asked.append(p.name)
        return {"error": "timed out"} if p.name.startswith("1_") else {"real_animal": True}

    monkeypatch.setattr(review, "review_clip", answer)

    def run(**kw):
        asked.clear()
        args = dict(config=str(cfg), clip=None, camera=None, days=1.0, limit=0, force=False, summary=False)
        assert cli.cmd_review(argparse.Namespace(**{**args, **kw})) == 0
        return sorted(asked)
    return run


def test_a_failed_review_is_asked_again_and_not_counted_as_done(archive, capsys):
    assert archive() == ["1_fox.mp4", "2_fox.mp4"]
    assert "Reviewed 1 clip(s)" in capsys.readouterr().out.splitlines()[-1]


def test_the_limit_counts_clips_that_need_a_review(archive, capsys):
    assert archive(limit=1) == ["2_fox.mp4"]        # newest first, and 3 has its verdict
    assert archive(force=True) == ["1_fox.mp4", "2_fox.mp4", "3_fox.mp4"]


def test_zoom_calibrate_never_fails_with_success():
    import inspect
    import re
    assert not re.search(r"^\s+return$", inspect.getsource(cli.cmd_zoom_calibrate), re.M)
