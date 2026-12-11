"""A reanalysed clip shows its new key frames.

A reanalysis that names the same species writes its key frames under the names
the old ones had. The clip page kept showing the old pictures: the URL was the
same, and with no Cache-Control a browser keeps an image for a share of its
age, most of a day for a clip a week old.
"""
import asyncio
import os

import pytest
from aiohttp.test_utils import TestClient, TestServer

from animaltracker.web import WebServer

REL = "cam1/2026/09/07/1788792747_bird.mp4"
THUMB = "cam1/2026/09/07/1788792747_bird_thumb_bird_t0.jpg"


@pytest.fixture
def server(tmp_path):
    srv = WebServer({}, tmp_path, tmp_path / "logs", port=0)
    for rel in (REL, THUMB):
        path = tmp_path / "clips" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"first")
    return srv


def test_the_url_changes_when_the_key_frame_is_rewritten(server):
    frame = server.storage_root / "clips" / THUMB
    os.utime(frame, ns=(1_788_792_800_000_000_000, 1_788_792_800_000_000_000))
    first = server._get_clip_detail(REL)
    frame.write_bytes(b"second")
    os.utime(frame, ns=(1_788_999_000_000_000_123, 1_788_999_000_000_000_123))
    second = server._get_clip_detail(REL)

    assert first["thumbnails"][0]["url"] == f"/clips/{THUMB}?v=1788792800000000000"
    assert second["thumbnails"][0]["url"] == f"/clips/{THUMB}?v=1788999000000000123"
    # The poster is one of them, and the path stays a path.
    assert second["thumbnail"] == second["thumbnails"][0]["url"]
    assert second["thumbnails"][0]["path"] == THUMB


def test_a_key_frame_that_is_gone_keeps_its_bare_url(server, monkeypatch):
    listed = server._get_thumbnails_for_clip(server.storage_root / "clips" / REL)
    (server.storage_root / "clips" / THUMB).unlink()
    monkeypatch.setattr(server, "_get_thumbnails_for_clip", lambda *a, **k: listed)

    assert server._get_clip_detail(REL)["thumbnails"][0]["url"] == f"/clips/{THUMB}"


def test_key_frames_are_revalidated_and_clips_are_left_alone(server):
    async def run():
        async with TestClient(TestServer(server.app)) as client:
            frame = await client.get(f"/clips/{THUMB}")
            clip = await client.get(f"/clips/{REL}")
            again = await client.get(f"/clips/{THUMB}", headers={"If-None-Match": frame.headers["ETag"]})
            return frame.headers.get("Cache-Control"), clip.headers.get("Cache-Control"), again.status

    assert asyncio.run(run()) == ("no-cache", None, 304)
