"""A write of a clip's log that fails leaves the log that was there."""
from __future__ import annotations

import json

import pytest

from animaltracker import storage


def test_a_full_archive_leaves_the_old_log_whole(tmp_path, monkeypatch):
    path = tmp_path / "1_deer.log.json"
    path.write_text('{"tracking_summary": {"1": "deer"}}')
    path.chmod(0o640)

    def half_then_full(data, f, **kwargs):
        f.write('{"tracking_summ')
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(storage.json, "dump", half_then_full)
        with pytest.raises(OSError):
            storage.write_json_atomically(path, {"ptz_decisions": [1]})
    assert json.loads(path.read_text()) == {"tracking_summary": {"1": "deer"}}
    assert [p.name for p in tmp_path.iterdir()] == [path.name]

    storage.write_json_atomically(path, {"ptz_decisions": [1]})
    assert json.loads(path.read_text()) == {"ptz_decisions": [1]}
    assert path.stat().st_mode & 0o777 == 0o640
