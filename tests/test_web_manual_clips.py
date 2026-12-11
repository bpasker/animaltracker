"""Manual clips: which camera, and what saving one answers.

``save_manual_clip`` writes ``clips/manual_<camera>_<epoch>.mp4``. The archive
took the camera to be the second piece between underscores, so "front_yard"
became "front", a camera that does not exist, and the clip's own page said
"unknown" and named the camera as the species.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from animaltracker.web import WebServer, manual_clip_camera


@pytest.fixture
def server(tmp_path):
    srv = WebServer({}, tmp_path, tmp_path / "logs", port=0)
    (tmp_path / "clips").mkdir(exist_ok=True)
    return srv


@pytest.mark.parametrize("name, camera", [
    ("manual_cam1_1789385669.mp4", "cam1"),
    ("manual_front_yard_1789385669.mp4", "front_yard"),
    ("manual_cam_2_1789385669.mp4", "cam_2"),
    ("1789385669_bird.mp4", None),
    ("manual_cam1.mp4", None),
])
def test_the_camera_is_read_from_the_name(name, camera):
    assert manual_clip_camera(name) == camera


@pytest.mark.parametrize("camera", ["cam1", "front_yard"])
def test_the_archive_and_the_clip_page_agree(server, camera):
    name = f"manual_{camera}_1789385669.mp4"
    (server.storage_root / "clips" / name).write_bytes(b"x")

    listed = server._scan_recordings()[0]
    detail = server._get_clip_detail(name)

    assert listed["camera"] == detail["camera"] == camera
    assert listed["species"] == detail["species"] == "Manual clip"
    assert listed["raw_species"] == detail["raw_species"] == "manual"


# --- POST /save_clip ----------------------------------------------------------

def save(server, result):
    server.workers = {"cam1": SimpleNamespace(save_manual_clip=lambda: result)}
    request = SimpleNamespace(match_info={"camera_id": "cam1"}, query={})
    response = asyncio.run(server.handle_save_clip(request))
    return response.status, json.loads(response.body)


def test_saving_answers_with_how_much_was_saved(server):
    status, body = save(server, SimpleNamespace(filename="manual_cam1_1789385669.mp4", seconds=22.5172))

    assert status == 200
    assert body["filename"] == body["path"] == "manual_cam1_1789385669.mp4"
    assert body["seconds"] == 22.5


def test_nothing_written_is_an_error(server):
    status, body = save(server, None)

    assert status == 500 and "No clip was written" in body["error"]
