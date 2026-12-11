"""Clips keep their order through the hour that repeats in autumn.

On 2026-11-01 US Central time goes from 1:59 back to 1:00. Two times in one
zone compare by their wall clock, so a clip from 1:10 the second time round
sorted as older than one from 1:50 the first time, forty minutes before it
passed as twenty after.
"""
import asyncio
import json
import os
from zoneinfo import ZoneInfo

import pytest

from animaltracker import web as web_mod
from animaltracker.web import WebServer

BACK = 1793516400                                        # 2026-11-01 07:00 UTC, 2 am CDT = 1 am CST
EPOCHS = [BACK - 600, BACK + 600, BACK + 1800, BACK + 4200]   # 1:50 CDT, 1:10, 1:30, 2:10 CST


class Req:
    def __init__(self, date=None, **query):
        self.query = query
        self.match_info = {"date": date}


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(web_mod, "CENTRAL_TZ", ZoneInfo("America/Chicago"))
    srv = WebServer({}, tmp_path, tmp_path / "logs", port=0)
    day = tmp_path / "clips" / "cam1" / "2026" / "11" / "01"
    day.mkdir(parents=True)
    for epoch in EPOCHS:
        clip = day / f"{epoch}_bird.mp4"
        clip.write_bytes(b"x")
        os.utime(clip, (epoch, epoch))
    return srv


def order(clips):
    return [int(c["path"].rsplit("/", 1)[1].split("_")[0]) for c in clips]


def test_the_archive_is_newest_first(server):
    assert order(server._scan_recordings()) == EPOCHS[::-1]


def test_oldest_first_is_its_reverse(server):
    body = json.loads(asyncio.run(server.handle_recordings_api(Req(sort="oldest"))).body)

    assert order(body["clips"]) == EPOCHS


def test_a_day_runs_in_the_order_things_happened(server):
    body = json.loads(asyncio.run(server.handle_day_api(Req(date="2026-11-01"))).body)

    assert order(body["clips"]) == EPOCHS
