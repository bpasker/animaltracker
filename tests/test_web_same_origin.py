"""A page on another site cannot make the web UI change anything.

There is no login, and a browser lets any page send a plain POST to any
address, so a page open in a browser on the same network could delete clips,
save settings or restart the service. The app's own requests have to keep
working: over plain http on a LAN address the browser sends Origin with a POST
but no Sec-Fetch-Site, and behind a reverse proxy the Host header may not be
the one in the address bar.
"""
import asyncio
import json
import logging
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

from animaltracker.web import WebServer

LAN = {"Host": "192.168.1.50:8080"}


@pytest.fixture
def server(tmp_path):
    return WebServer({}, tmp_path, tmp_path / "logs", port=0)


def send(server, headers, method="POST", path="/recordings/bulk_delete"):
    reached = []

    async def handler(request):
        reached.append(request)
        return web.Response(text="done")

    request = make_mocked_request(method, path, headers=headers)
    response = asyncio.run(server._same_origin_middleware(request, handler))
    assert (response.status == 200) == bool(reached), "a refused request must not reach its handler"
    return response


@pytest.mark.parametrize("headers", [
    {**LAN, "Origin": "http://192.168.1.50:8080"},                       # the app on the LAN
    {**LAN, "Origin": "http://192.168.1.50:8080", "Sec-Fetch-Site": "same-origin"},
    {**LAN, "Sec-Fetch-Site": "none"},                                   # typed by the user
    LAN,                                                                 # curl, a script
    {"Host": "yard.local", "Origin": "http://yard.local"},               # the default port
    {"Host": "Yard.local:443", "Origin": "https://yard.local"},
    {"Host": "[fd00::5]:8080", "Origin": "http://[fd00::5]:8080"},
    # A reverse proxy that rewrites Host, or drops the port from it.
    {"Host": "127.0.0.1:8080", "X-Forwarded-Host": "cams.example.net", "Origin": "https://cams.example.net"},
    {"Host": "127.0.0.1:8080", "X-Forwarded-Host": "cams.example.net, inner", "Origin": "https://cams.example.net"},
    {"Host": "cams.example.net", "Origin": "https://cams.example.net:8443"},
])
def test_the_app_s_own_requests_go_through(server, headers):
    assert send(server, headers).status == 200


@pytest.mark.parametrize("headers", [
    {**LAN, "Origin": "https://evil.example"},
    {**LAN, "Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
    {**LAN, "Sec-Fetch-Site": "cross-site"},                             # no Origin, still says so
    {**LAN, "Origin": "http://192.168.1.50:9000"},                       # another service on the host
    {**LAN, "Origin": "http://192.168.1.50:9000", "Sec-Fetch-Site": "same-site"},
    {**LAN, "Origin": "null"},                                           # a sandboxed frame, a local file
    {**LAN, "Origin": "http://192.168.1.50:8080.evil.example"},
    {**LAN, "Origin": ""},
])
@pytest.mark.parametrize("method", ["POST", "DELETE"])
def test_another_site_is_refused(server, headers, method, caplog):
    with caplog.at_level(logging.WARNING, logger="animaltracker.web"):
        response = send(server, headers, method)

    assert response.status == 403
    assert "another site" in json.loads(response.body)["error"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and repr(headers.get("Origin")) in warnings[0]


def test_the_configured_web_address_counts_as_this_server(server):
    """The address the alerts link to is the one people open."""
    headers = {"Host": "10.0.0.2:8080", "Origin": "https://cams.example.net"}
    assert send(server, headers).status == 403

    server.runtime = SimpleNamespace(general=SimpleNamespace(
        notification=SimpleNamespace(web_base_url="https://cams.example.net/")))

    assert send(server, headers).status == 200


def test_reading_is_never_refused(server):
    for method in ("GET", "HEAD", "OPTIONS"):
        assert send(server, {**LAN, "Origin": "https://evil.example"}, method).status == 200


def test_a_plain_post_from_another_site_deletes_nothing(server):
    clip = server.storage_root / "clips" / "cam1" / "1788792747_bird.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"x")
    body = json.dumps({"paths": ["cam1/1788792747_bird.mp4"]})

    async def run():
        async with TestClient(TestServer(server.app)) as client:
            own = f"http://{client.host}:{client.port}"
            # text/plain is what a browser sends across sites without asking.
            refused = await client.post("/recordings/bulk_delete", data=body,
                                        headers={"Origin": "https://evil.example", "Content-Type": "text/plain"})
            survived = clip.exists()
            accepted = await client.post("/recordings/bulk_delete", data=body, headers={"Origin": own})
            return refused.status, survived, accepted.status

    assert asyncio.run(run()) == (403, True, 200)
    assert not clip.exists()
