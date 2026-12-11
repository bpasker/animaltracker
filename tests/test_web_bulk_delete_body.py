"""POST /recordings/bulk_delete answers a malformed ``paths`` with a 400.

A number was a 500, and a string was taken apart into one path per letter.
"""
import asyncio

import pytest

from animaltracker.web import WebServer


class Req:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


@pytest.mark.parametrize("paths", [5, "cam1/a.mp4", {"cam1/a.mp4": True}, True, None, []])
def test_paths_must_be_a_list_with_something_in_it(tmp_path, paths):
    server = WebServer({}, tmp_path, tmp_path / "logs", port=0)

    response = asyncio.run(server.handle_bulk_delete(Req({"paths": paths})))

    assert response.status == 400
