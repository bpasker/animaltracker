"""The archive as visits (``visits.py``, ``GET /api/visits``)."""
from __future__ import annotations

import asyncio
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from animaltracker.analysis_recovery import ClipAnalysisRegistry
from animaltracker.web import WebServer

DEER = "mammalia_artiodactyla_cervidae"
WHITETAIL = "mammalia_artiodactyla_cervidae_odocoileus_virginianus"
DOG = "mammalia_carnivora_canidae_canis_familiaris"
CANIS = "mammalia_carnivora_canidae_canis"
RACCOON = "mammalia_carnivora_procyonidae_procyon_lotor"
ROBIN = "aves_passeriformes_turdidae_turdus_migratorius"
BASE = int(time.mktime((2026, 12, 20, 21, 0, 0, 0, 0, -1)))


@pytest.fixture
def archive(tmp_path):
    def clip(after_s, label=DEER, camera="back", dog=None, thumb=True, analysed=True, picture=None, size=1000):
        epoch = BASE + after_s
        folder = tmp_path / "clips" / camera / time.strftime("%Y/%m/%d", time.localtime(epoch))
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{epoch}_{label}.mp4"
        path.write_bytes(b"x" * size)
        if thumb:
            path.with_name(f"{path.stem}_thumb_{label}_t0.jpg").write_bytes(b"\xff\xd8\xff")
        if analysed:
            log = {"tracking_summary": {"tracks": [{"track_id": 1, "best_species": label}]}, "log_entries": [
                {"event": "pet_recognized", "track_id": 1, "reason": f"Looks like {dog}: likeness 0.70"}] if dog else []}
            path.with_suffix(".log.json").write_text(json.dumps(log))
        if picture:
            index = tmp_path / "pictures" / camera / "pictures.json"
            index.parent.mkdir(parents=True, exist_ok=True)
            known = json.loads(index.read_text()) if index.exists() else {}
            known[str(epoch)] = {"from": [1, 5_000_000, 9], "worth": picture}
            index.write_text(json.dumps(known))
            (index.parent / f"{epoch}.jpg").write_bytes(b"\xff\xd8\xff")
        return path
    return tmp_path, clip


def ask(tmp_path, *calls, registry=None, cameras=None):
    server = WebServer({}, tmp_path, tmp_path / "logs", port=0, analysis_registry=registry)
    server.runtime = cameras or SimpleNamespace(general=SimpleNamespace(clip=None), cameras=[])

    async def go():
        async with TestClient(TestServer(server.app)) as client:
            out = []
            for path, headers in calls:
                r = await client.get(path, headers=headers)
                out.append((r.status, r.headers.copy(), await r.read()))
            return out
    return asyncio.run(go())


def visits(tmp_path, **kw):
    (status, _, body), = ask(tmp_path, ("/api/visits", {}), **kw)
    assert status == 200
    return json.loads(body)["visits"]


def summary(tmp_path):
    return [(v["who"], v["camera"], len(v["clips"])) for v in visits(tmp_path)]


def test_an_animal_that_stays_is_one_visit_however_many_clips(archive):
    root, clip = archive
    for after in (0, 590, 1190, 1791):
        clip(after)
    assert summary(root) == [("Deer", "back", 1), ("Deer", "back", 3)], "newest first; ten minutes from start to start"


def test_two_animals_at_once_are_two_visits_and_so_are_two_cameras(archive):
    root, clip = archive
    clip(0), clip(60, RACCOON), clip(120), clip(180, camera="front")
    assert summary(root) == [("Deer", "front", 1), ("Raccoon", "back", 1), ("Deer", "back", 2)]


def test_a_species_read_to_two_depths_is_one_animal_under_one_name(archive):
    root, clip = archive
    clip(0), clip(60, WHITETAIL)
    (visit,) = visits(root)
    assert visit["who"] == "Deer" and visit["species"] == ["White-tailed Deer"]


def test_the_dog_goes_by_its_name_and_a_strange_dog_does_not(archive):
    root, clip = archive
    clip(0, DOG, dog="Spotted dog"), clip(60, DOG), clip(120, CANIS)
    found = {v["who"]: v for v in visits(root)}
    assert set(found) == {"Spotted dog", "Dog", "Dog or coyote"}, "nothing that may be a coyote goes under the dog"
    assert found["Spotted dog"]["pet"] is True and "pet" not in found["Dog"] and "pet" not in found["Dog or coyote"]


def test_a_bird_s_own_name_is_kept_to_search_by(archive):
    root, clip = archive
    clip(0, ROBIN)
    (visit,) = visits(root)
    assert visit["who"] == "Bird" and visit["species"] == ["American Robin"]


def test_the_best_picture_stands_for_the_visit(archive):
    root, clip = archive
    clip(0, thumb=False), clip(60), clip(120, picture=50.0), clip(180, picture=80.0)
    (visit,) = visits(root)
    assert visit["best"] == 3
    assert visit["clips"][3]["picture"] == f"/pictures/back/{BASE + 180}.jpg?v=1-5"
    assert [("picture" in c, "thumb" in c) for c in visit["clips"]] == [
        (False, False), (False, True), (True, True), (True, True)]


def test_a_clip_whose_analysis_is_not_done_is_there_and_says_so(archive):
    root, clip = archive
    path = clip(0, "animal", thumb=False, analysed=False)
    registry = ClipAnalysisRegistry()
    registry.begin(path, "event")
    (visit,) = visits(root, registry=registry)
    assert visit["who"] == "Not identified" and visit["clips"][0]["analysis"] == "running"


def test_the_page_is_told_in_a_few_bytes_that_nothing_changed(archive):
    root, clip = archive
    clip(0)
    (_, headers, packed), = ask(root, ("/api/visits", {"Accept-Encoding": "gzip"}))
    (again, _, body), (plain, more, whole) = ask(
        root, ("/api/visits", {"If-None-Match": headers["ETag"]}), ("/api/visits", {"Accept-Encoding": "identity"}))
    assert again == 304 and body == b""
    assert plain == 200 and "Content-Encoding" not in more and json.loads(whole)["visits"]
    clip(3600, RACCOON)
    (status, _, _), = ask(root, ("/api/visits", {"If-None-Match": headers["ETag"]}))
    assert status == 200


def test_the_dogs_to_choose_from_are_each_camera_s_own(archive):
    root, clip = archive
    clip(0), clip(0, camera="front")
    (root / "pets/back").mkdir(parents=True)
    np.savez(root / "pets/back/Spotted dog.npz", looks=np.zeros((1, 2)))
    (_, _, body), = ask(root, ("/api/visits", {}))
    data = json.loads(body)
    assert data["pets"] == {"back": ["Spotted dog"], "front": []}
    assert "Raccoon" in data["names"] and [c["id"] for c in data["cameras"]] == ["back", "front"]


def test_a_large_picture_may_be_kept_and_nothing_else_is_served(archive):
    root, clip = archive
    clip(0, picture=9.0)
    (ok, headers, _), (missing, _, _), (index, _, _) = ask(
        root, (f"/pictures/back/{BASE}.jpg?v=1", {}), (f"/pictures/back/{BASE + 1}.jpg", {}),
        ("/pictures/back/pictures.json", {}))
    assert ok == 200 and "immutable" in headers["Cache-Control"]
    assert (missing, index) == (404, 404)


def test_a_share_that_is_away_is_no_empty_yard(archive):
    """The scan leaves out what it cannot read. The page then said that nobody
    had ever come, and forgot the list it had."""
    root, clip = archive
    clip(0)
    assert len(visits(root)) == 1
    folder = next(p for p in (root / "clips").iterdir() if p.is_dir())
    mode = folder.stat().st_mode
    folder.chmod(0)
    try:
        if os.access(folder, os.R_OK):
            pytest.skip("this user can read everything")
        (status, _, body), = ask(root, ("/api/visits", {}))
    finally:
        folder.chmod(mode)
    assert status == 503 and "does not answer" in json.loads(body)["error"]
