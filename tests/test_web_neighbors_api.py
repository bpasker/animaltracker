"""GET /api/recordings/neighbors: the clips either side of one, in the list
/api/recordings gives for the same filters and order.

The clip page downloaded 500 clips to find two.
"""
import asyncio
import json
import os

import pytest

from animaltracker.web import WebServer

BASE = 1788792700


class Req:
    def __init__(self, **query):
        self.query = query
        self.match_info = {}


@pytest.fixture
def server(tmp_path):
    srv = WebServer({}, tmp_path, tmp_path / "logs", port=0)
    for i in range(8):
        camera, species = ("cam1", "cam2")[i % 2], ("bird", "deer")[i // 2 % 2]
        clip = tmp_path / "clips" / camera / "2026" / "09" / "07" / f"{BASE + i}_{species}.mp4"
        clip.parent.mkdir(parents=True, exist_ok=True)
        clip.write_bytes(b"x" * (100 + (i * 37) % 8))
        os.utime(clip, (BASE + i, BASE + i))
    return srv


def get(handler, **query):
    response = asyncio.run(handler(Req(**query)))
    return response.status, json.loads(response.body)


@pytest.mark.parametrize("query", [
    {}, {"sort": "oldest"}, {"sort": "species"}, {"sort": "camera"}, {"sort": "largest"},
    {"camera": "cam2"}, {"species": "Bird", "sort": "oldest"}, {"q": "deer", "camera": "cam1"},
])
def test_they_are_the_neighbours_in_the_archive_list(server, query):
    listed = get(server.handle_recordings_api, **query)[1]["clips"]
    assert len(listed) >= 2

    for i, clip in enumerate(listed):
        status, body = get(server.handle_neighbors_api, path=clip["path"], **query)
        assert status == 200
        body.pop("sighting")
        assert body == {
            "prev": listed[i - 1] if i else None,
            "next": listed[i + 1] if i + 1 < len(listed) else None,
            "index": i, "total": len(listed),
        }


def test_a_clip_outside_the_list_has_none(server):
    path = f"cam1/2026/09/07/{BASE}_bird.mp4"

    status, body = get(server.handle_neighbors_api, path=path, camera="cam2")

    assert status == 200
    body.pop("sighting")
    assert body == {"prev": None, "next": None, "index": None, "total": 4}


def test_it_says_how_often_this_animal_is_seen_on_this_camera(server):
    """The line under the clip page's name, which leads to the others."""
    _, body = get(server.handle_neighbors_api, path=f"cam1/2026/09/07/{BASE}_bird.mp4", q="deer")

    # Counted on the camera, whatever the list being paged through holds.
    assert body["sighting"] == {
        "by": "kind", "name": "Bird", "count": 2, "unusual": False, "plain": False}


def test_a_path_is_required(server):
    status, body = get(server.handle_neighbors_api)

    assert status == 400 and body["error"]


def test_the_route_is_not_swallowed_by_another(server):
    route = [r.resource.canonical for r in server.app.router.routes()
             if r.handler == server.handle_neighbors_api]

    assert route and set(route) == {"/api/recordings/neighbors"}
