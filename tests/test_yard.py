"""The yard: everybody who came on a day, prepared from their clips.

What is tested here is who is shown, what is kept and thrown away, and what
the page is told. Cutting an animal out of its clip (yard_film.py) needs a
real clip and ffmpeg, and was judged by eye.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
import time
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from animaltracker import yard, yard_film
from animaltracker.web import WebServer
from animaltracker.yard import (
    CameraYard, Notes, Visitor, YardKeeper, YardReader, cameras_that_stay_put, cells_for, chosen,
    clip_names, last_days, plan_loop, visitors_on)

DOG = "mammalia_carnivora_canidae_canis_familiaris"
CANID = "mammalia_carnivora_canidae"
COYOTE = "mammalia_carnivora_canidae_canis_latrans"
DEER = "mammalia_artiodactyla_cervidae_odocoileus_virginianus"
RACCOON = "mammalia_carnivora_procyonidae_procyon_lotor"
SQUIRREL = "mammalia_rodentia_sciuridae_sciurus_carolinensis"
TODAY = date(2026, 12, 20)


def came(epoch, label=DEER, pet="", worth=100.0):
    return Visitor("back", None, str(epoch), "2026-12-20", label, pet, worth)


def epochs(visitors):
    return [v.epoch for v in visitors]


# --- who is shown ----------------------------------------------------------

def test_a_day_shows_every_wild_animal_and_each_dog_once_at_its_best():
    day = [came(1, DEER), came(2, DOG, "Spotted dog", 50), came(3, DOG, "Spotted dog", 90),
           came(4, DOG, "Golden dog", 10), came(5, DEER), came(6, COYOTE)]
    assert epochs(chosen(day, set())) == ["1", "3", "4", "5", "6"]


def test_a_dog_nobody_recognised_is_most_likely_the_one_that_was():
    assert epochs(chosen([came(1, DOG, "Spotted dog", 5), came(2, DOG, "", 90), came(3, DEER)], set())) == ["1", "3"]
    assert epochs(chosen([came(1, DOG, "", 5), came(2, DOG, "", 90)], set())) == ["2"]


def test_a_visit_that_could_not_be_cut_out_makes_room_for_the_next():
    day = [came(1, DOG, "Spotted dog", 90), came(2, DOG, "Spotted dog", 50)]
    assert epochs(chosen(day, {"1"})) == ["2"]


def test_a_crowded_day_gives_every_kind_its_turn():
    day = [came(n, DEER, worth=100 + n) for n in range(10, 40)]
    day += [came(50, RACCOON, worth=1), came(51, DOG, "Spotted dog", 1), came(52, SQUIRREL, worth=2)]
    shown = chosen(day, set(), most=6)
    assert epochs(shown) == ["37", "38", "39", "50", "51", "52"]


def test_what_may_be_somebody_s_dog_counts_as_one():
    assert came(1, CANID).household and came(1, DOG).household
    assert not came(1, COYOTE).household and not came(1, RACCOON).household


# --- the clips of a day ----------------------------------------------------

def clip(storage, epoch, label=DEER, day="2026-12-20", camera="back", pet=None, box=(100, 100, 300, 300), frames=8):
    """An analysed clip in the archive."""
    folder = storage / "clips" / camera / day.replace("-", "/")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{epoch}_{label}.mp4"
    path.write_bytes(b"clip")
    entries = [dict(event="accepted", frame_idx=n * 5, species=label, confidence=.9, bbox=list(box), track_id=1)
               for n in range(frames)]
    if pet:
        entries.append(dict(event="pet_recognized", track_id=1, species=DOG,
                            reason=f"Looks like {pet}: likeness 0.80 over 8 sightings"))
    path.with_suffix(".log.json").write_text(json.dumps(dict(log_entries=entries, tracks=[], video=dict(fps=20))))
    return path


@pytest.fixture
def storage(tmp_path):
    root = tmp_path / "storage"
    (root / "clips").mkdir(parents=True)
    return root


def notes(storage):
    return Notes(storage / "notes.json")


def test_only_an_analysed_clip_of_a_named_animal_is_a_visitor(storage):
    clip(storage, 1797700001, DEER)
    clip(storage, 1797700002, "animal")
    clip(storage, 1797700003, "human")
    clip(storage, 1797700004, RACCOON).with_suffix(".log.json").unlink()        # still being analysed
    (storage / "clips/back/2026/12/20/manual_1797700005.mp4").write_bytes(b"x")
    found = visitors_on(storage / "clips", "back", "2026-12-20", notes(storage))
    assert [(v.epoch, v.name) for v in found] == [("1797700001", "Deer")]


def test_a_share_that_does_not_answer_is_not_an_empty_day(storage, monkeypatch):
    assert clip_names(storage / "clips", "back", "2026-12-20") == []

    def stalled(path):
        raise OSError(116, "Stale file handle")
    monkeypatch.setattr(os, "scandir", stalled)
    with pytest.raises(OSError):
        clip_names(storage / "clips", "back", "2026-12-20")


def test_a_sidecar_is_read_again_only_when_it_has_changed(storage, monkeypatch):
    path = clip(storage, 1797700001)
    first = notes(storage)
    worth = first.of(path)["worth"]
    first.save()
    reads = []
    real = yard.read_json
    monkeypatch.setattr(yard, "read_json", lambda p: reads.append(p) or real(p))
    again = notes(storage)
    assert again.of(path)["worth"] == worth
    assert path.with_suffix(".log.json") not in reads
    clip(storage, 1797700001, box=(100, 100, 900, 900))
    assert again.of(path)["worth"] > worth


def test_a_visit_among_people_is_worth_less():
    seen = [dict(event="accepted", frame_idx=n, species=DOG, confidence=.9, bbox=[0, 0, 200, 200]) for n in range(12)]
    people = [dict(event="detector_filtered", frame_idx=n, species="person") for n in range(12)]
    assert 0 < yard._worth(dict(log_entries=seen + people)) < yard._worth(dict(log_entries=seen)) / 2
    assert yard._worth(dict(log_entries=[])) == 0


def test_the_window_is_counted_back_from_today():
    assert last_days(TODAY, 3) == ["2026-12-20", "2026-12-19", "2026-12-18"]


# --- the loop --------------------------------------------------------------

def way(n, x0, x1, y=700):
    return dict(n=n, x=np.linspace(x0, x1, n).tolist(), y=[y] * n, w=[200] * n, h=[150] * n)


def test_two_who_went_the_same_way_do_not_walk_through_each_other():
    visits = [way(150, 300, 2300), way(140, 300, 2300), way(120, 300, 2300)]
    loop, starts = plan_loop(visits)
    assert loop >= 156 and len(starts) == 3
    for i in range(3):
        for j in range(i):
            for g in range(loop):
                a, b = (g - starts[i]) % loop, (g - starts[j]) % loop
                if a < visits[i]["n"] and b < visits[j]["n"]:
                    assert abs(visits[i]["x"][a] - visits[j]["x"][b]) > 200


def test_one_alone_simply_goes_round():
    assert plan_loop([way(90, 0, 100)]) == (96, [0])


def test_nobody_shares_a_cell_of_the_film_while_both_are_there():
    lengths, starts, loop = [100, 80, 60, 90, 50], [0, 20, 110, 130, 150], 180
    cells, count = cells_for(lengths, starts, loop)
    assert count < 5, "a cell is handed on once its visitor has left"
    for g in range(loop):
        there = [cells[j] for j in range(5) if (g - starts[j]) % loop < lengths[j]]
        assert len(there) == len(set(there))


# --- keeping it current ----------------------------------------------------

class Maker:
    """Stands in for the film maker: writes the files, remembers the calls."""

    def __init__(self):
        self.visits, self.films, self.bad = [], [], {}

    def make_visit(self, path, log, out, name):
        self.visits.append(name)
        if name in self.bad:
            raise self.bad[name]
        for kind in ("strip.mp4", "plate.jpg", "yard.jpg"):
            (out / f"{name}.{kind}").write_bytes(b"x")
        yard_film._write_jpeg(out / f"{name}.yard.jpg", np.full((40, 80, 3), 90, np.uint8), 90)
        return dict(made=yard_film.VISIT_VERSION, n=30, a=2.0, H=1370, top=150, night=1, held=.99,
                    x=[100] * 30, y=[500] * 30, w=[80] * 30, h=[60] * 30)

    def pack_film(self, folder, wanted, visits, out):
        self.films.append(out.name)
        out.write_bytes(b"film")
        return dict(loop=36, cols=1, rows=1, items=[dict(epoch=e, off=0, cell=n) for n, e in enumerate(wanted)])


@pytest.fixture
def maker(monkeypatch):
    m = Maker()
    monkeypatch.setattr(yard_film, "make_visit", m.make_visit)
    monkeypatch.setattr(yard, "pack_film", m.pack_film)
    monkeypatch.setattr(yard_film, "night_ground", lambda yards, infrared: yards[0])
    return m


def bring(storage, today=TODAY, days=2, camera="back"):
    made = CameraYard(storage, camera, days, today, say=lambda text: None)
    made.bring_up_to_date()
    return made


def index(storage, camera="back"):
    return json.loads((storage / "yard" / camera / "yard.json").read_text())


def test_a_yard_is_made_once_and_then_only_what_is_new(storage, maker):
    clip(storage, 1797700001, DEER)
    clip(storage, 1797600001, RACCOON, day="2026-12-19")
    bring(storage)
    assert maker.visits == ["1797700001", "1797600001"]
    assert [v["id"] for v in index(storage)["views"]] == ["2026-12-20", "2026-12-19", "deer", "raccoon"]

    before = len(maker.films)
    bring(storage)
    assert len(maker.visits) == 2 and len(maker.films) == before

    clip(storage, 1797700500, RACCOON)
    bring(storage)
    assert maker.visits[2:] == ["1797700500"]
    # The day it came and its own view; not the day before, nor the deer's.
    assert sorted(f.rsplit("-", 1)[0] for f in maker.films[before:]) == ["2026-12-20", "raccoon"]


def test_a_visit_that_cannot_be_made_is_left_out_and_not_tried_for_ever(storage, maker):
    clip(storage, 1797700001, DEER)
    path = clip(storage, 1797700002, RACCOON)
    clip(storage, 1797700003, SQUIRREL)
    maker.bad = {"1797700002": yard_film.NoVisit("followed for only 1.2 s"), "1797700003": ValueError("a broken file")}
    bring(storage)
    bring(storage)
    assert maker.visits == ["1797700001", "1797700002", "1797700003"]
    assert [i["epoch"] for i in index(storage)["views"][0]["items"]] == ["1797700001"]
    # A new analysis may have found more of it.
    maker.bad = {}
    path.with_suffix(".log.json").write_text(json.dumps(dict(log_entries=[
        dict(event="accepted", frame_idx=1, species=RACCOON, confidence=.9, bbox=[0, 0, 50, 50])])))
    bring(storage)
    assert maker.visits[3:] == ["1797700002"]


def test_a_visit_that_broke_off_gets_another_chance_later(storage, maker, monkeypatch):
    clip(storage, 1797700001, DEER)
    maker.bad = {"1797700001": OSError("Stale file handle")}
    for _ in range(2):
        bring(storage)
    assert maker.visits == ["1797700001"], "not at once"
    monkeypatch.setattr(yard, "TRY_AGAIN_S", 0)
    for _ in range(6):
        bring(storage)
        assert len(maker.visits) <= yard.TRIES
    assert len(maker.visits) == yard.TRIES, "nor for ever"
    maker.visits.clear()
    clip(storage, 1797700002, DEER)
    maker.bad = {"1797700002": OSError("Stale file handle")}
    monkeypatch.setattr(yard, "TRY_AGAIN_S", 3600)
    bring(storage)
    maker.bad = {}
    monkeypatch.setattr(yard, "TRY_AGAIN_S", 0)
    bring(storage)
    assert [i["epoch"] for i in index(storage)["views"][0]["items"]] == ["1797700002"]


def test_a_camera_that_only_sees_the_dog_has_no_yard(storage, maker):
    clip(storage, 1797700001, DOG)
    clip(storage, 1797700002, CANID)
    bring(storage)
    assert maker.visits == [] and not (storage / "yard" / "back").exists()


def test_the_visit_of_a_deleted_clip_goes_and_its_film_a_while_later(storage, maker):
    gone = clip(storage, 1797700001, RACCOON)
    clip(storage, 1797700002, DEER)
    bring(storage)
    root = storage / "yard" / "back"
    old = {v["film"] for v in index(storage)["views"]}
    gone.unlink()
    gone.with_suffix(".log.json").unlink()
    bring(storage)
    assert not list((root / "visits").glob("1797700001*"))
    assert old <= {p.name for p in (root / "films").iterdir()}, "somebody may be watching it"
    ago = time.time() - yard.KEEP_REPLACED_S - 60
    for marker in (root / "films").glob(".*.old"):
        os.utime(marker, (ago, ago))
    bring(storage)
    left = {p.name for p in (root / "films").iterdir()}
    assert left == {v["film"] for v in index(storage)["views"]}


def test_a_share_that_stalls_deletes_nothing(storage, maker, monkeypatch):
    clip(storage, 1797700001, DEER)
    bring(storage)
    before = sorted(p.name for p in (storage / "yard/back/visits").iterdir())
    monkeypatch.setattr(yard, "clip_names", lambda *a: (_ for _ in ()).throw(OSError("stale")))
    with pytest.raises(OSError):
        bring(storage)
    assert sorted(p.name for p in (storage / "yard/back/visits").iterdir()) == before


def test_one_camera_s_trouble_leaves_the_others_their_yard(storage, maker, monkeypatch):
    clip(storage, 1797700001, DEER, camera="back")
    clip(storage, 1797700002, DEER, camera="side")
    real = yard.visitors_on
    monkeypatch.setattr(yard, "visitors_on", lambda d, camera, *a: (
        (_ for _ in ()).throw(OSError("stale")) if camera == "back" else real(d, camera, *a)))
    made, packed, failed = yard.bring_up_to_date(storage, ["back", "side"], 1, TODAY, lambda text: None)
    assert failed == ["back"] and made == 1 and index(storage, "side")["views"]


# --- when it runs ----------------------------------------------------------

@pytest.fixture
def keeper(storage, monkeypatch):
    k = YardKeeper(storage, cameras=lambda: k.names, settings=lambda: k.now, busy=lambda: k.live)
    k.names, k.now, k.live, k.runs, k.ok = ["back"], SimpleNamespace(enabled=True, days=2), False, [], True
    monkeypatch.setattr(k, "_run_once", lambda cameras, days: k.runs.append((list(cameras), days, k.working)) or k.ok)
    clip(storage, 1797700001, DEER, day=date.today().isoformat())
    return k


def test_it_runs_when_a_clip_is_new_and_not_otherwise(storage, keeper):
    assert keeper.check() and not keeper.check()
    assert keeper.runs == [(["back"], 2, True)] and not keeper.working
    clip(storage, 1797700002, RACCOON, day=date.today().isoformat())
    assert keeper.check() and len(keeper.runs) == 2
    keeper.now = SimpleNamespace(enabled=True, days=3)
    assert keeper.check() and keeper.runs[-1][1] == 3


def test_a_run_that_failed_waits_before_it_is_tried_again(keeper, monkeypatch):
    keeper.ok = False
    assert keeper.check() and not keeper.check()
    keeper._failed_at -= keeper.AGAIN_S + 1
    assert keeper.check() and len(keeper.runs) == 2


def test_it_waits_for_an_event_that_is_going_on_but_not_for_ever(keeper):
    keeper.live = True
    tries = 0
    while not keeper.check():
        tries += 1
    assert tries == keeper.WAIT_FOR_LIVE


def test_switched_off_it_removes_what_was_made_and_no_clip(storage, keeper):
    (storage / "yard/back/films").mkdir(parents=True)
    (storage / "yard/back/films/x.mp4").write_bytes(b"x")
    keeper.now = SimpleNamespace(enabled=False, days=2)
    assert not keeper.check() and not (storage / "yard/back").exists() and keeper.runs == []
    assert list((storage / "clips").rglob("*.mp4"))
    keeper.now = SimpleNamespace(enabled=True, days=2)
    assert keeper.check(), "switched on again it starts over"


def test_with_no_camera_that_stays_put_there_is_no_run(keeper):
    keeper.names = []
    assert not keeper.check() and keeper.runs == []


def test_the_service_stopping_stops_the_run(storage, monkeypatch):
    k = YardKeeper(storage, cameras=lambda: ["back"], settings=lambda: SimpleNamespace(enabled=True, days=1))
    real = subprocess.Popen
    monkeypatch.setattr(yard.subprocess, "Popen", lambda command, **kw: real(["sleep", "30"], **kw))
    done = []
    t = threading.Thread(target=lambda: done.append(k._run_once(["back"], 1)))
    t.start()
    until = time.monotonic() + 5
    while k._proc is None and time.monotonic() < until:
        time.sleep(.01)
    k.stop()
    t.join(5)
    assert not t.is_alive() and done


def test_a_camera_that_a_tracker_turns_has_no_yard():
    cam = lambda id, ptz=None: SimpleNamespace(id=id, ptz_tracking=ptz)
    ptz = lambda on, target=None: SimpleNamespace(enabled=on, target_camera_id=target)
    assert cameras_that_stay_put([cam("wide", ptz(True, "zoom")), cam("zoom", ptz(False)), cam("back")]) == ["wide", "back"]
    assert cameras_that_stay_put([cam("own", ptz(True)), cam("back", ptz(False))]) == ["back"]


# --- what the page is told -------------------------------------------------

def web(storage, tmp_path, keeper=None, enabled=True):
    server = WebServer({}, storage, tmp_path / "logs", port=0, yard=keeper)
    server.runtime = SimpleNamespace(general=SimpleNamespace(yard=SimpleNamespace(enabled=enabled, days=2)))
    server._camera_identity = lambda: {"back": dict(name="Back Yard", location="Jess"), "side": dict(name="Side", location="Jess")}
    return server


def get(server, *paths):
    async def ask():
        async with TestClient(TestServer(server.app)) as client:
            answers = []
            for path in paths:
                r = await client.get(path)
                kind = r.headers.get("Content-Type", "")
                answers.append((r.status, await r.json() if "json" in kind else await r.read(), r.headers))
            return answers
    return asyncio.run(ask())


def test_the_page_gets_the_days_and_the_animals(storage, tmp_path, maker):
    clip(storage, 1797700001, DEER)
    clip(storage, 1797700002, DOG, pet="Spotted dog")
    clip(storage, 1797700003, DOG, pet="Spotted dog")
    bring(storage)
    (status, listed, _), (_, day, _), (missing, _, _) = get(
        web(storage, tmp_path, SimpleNamespace(working=True)), "/api/yard", "/api/yard/back/2026-12-20", "/api/yard/back/2026-12-01")
    assert status == 200 and listed["camera"] == "back" and listed["preparing"] and listed["days"] == 2
    assert [c["id"] for c in listed["cameras"]] == ["back"], "a camera without a yard is not offered"
    assert [(v["id"], v["count"], v.get("came")) for v in listed["views"]] == [
        ("2026-12-20", 2, None), ("spotted-dog", 1, 2), ("deer", 1, 1)]
    assert [(v["name"], v["pet"]) for v in day["visits"]] == [("Deer", False), ("Spotted dog", True)]
    assert day["film"].startswith("/yard/back/films/2026-12-20-") and missing == 404


def test_a_deleted_clip_is_off_the_page_at_once(storage, tmp_path, maker):
    gone = clip(storage, 1797700001, DEER)
    clip(storage, 1797700002, RACCOON)
    bring(storage)
    gone.unlink()
    (_, listed, _), (_, day, _), (alone, _, _) = get(
        web(storage, tmp_path), "/api/yard", "/api/yard/back/2026-12-20", "/api/yard/back/deer")
    assert [v["id"] for v in listed["views"]] == ["2026-12-20", "raccoon"]
    assert [v["name"] for v in day["visits"]] == ["Raccoon"] and alone == 404


def test_a_reanalysed_clip_goes_by_its_new_name(storage, tmp_path, maker):
    path = clip(storage, 1797700001, RACCOON)
    clip(storage, 1797700002, RACCOON)
    bring(storage)
    for old in (path, path.with_suffix(".log.json")):
        old.rename(old.with_name(old.name.replace(RACCOON, DEER)))
    (_, day, _), (_, raccoons, _) = get(
        web(storage, tmp_path), "/api/yard/back/2026-12-20", "/api/yard/back/raccoon")
    assert [v["name"] for v in day["visits"]] == ["Deer", "Raccoon"]
    assert day["visits"][0]["clip"].endswith(f"1797700001_{DEER}.mp4")
    assert [v["id"] for v in raccoons["visits"]] == ["1797700002"]


def test_switched_off_there_is_nothing_to_choose(storage, tmp_path, maker):
    clip(storage, 1797700001, DEER)
    bring(storage)
    (_, listed, _), = get(web(storage, tmp_path, enabled=False), "/api/yard")
    assert not listed["enabled"] and listed["views"] == []


def test_only_the_yard_s_own_films_and_pictures_are_served(storage, tmp_path, maker):
    clip(storage, 1797700001, DEER)
    bring(storage)
    film = index(storage)["views"][0]["film"]
    (tmp_path / "storage" / "secret.mp4").write_bytes(b"secret")
    answers = get(web(storage, tmp_path), f"/yard/back/films/{film}", "/yard/back/visits/1797700001.plate.jpg",
                  "/yard/back/visits/1797700001.json", "/yard/back/films/..%2f..%2f..%2fsecret.mp4",
                  "/yard/..%2fyard%2fback/films/" + film, "/yard/back/notes/yard.json")
    assert [a[0] for a in answers] == [200, 200, 404, 404, 404, 404]
    assert answers[0][1] == b"film" and "immutable" in answers[0][2]["Cache-Control"]


def test_a_reader_sees_a_new_index_without_a_restart(storage, maker):
    clip(storage, 1797700001, DEER)
    bring(storage)
    reader = YardReader(storage)
    assert len(reader.views("back")) == 2
    clip(storage, 1797700002, RACCOON)
    bring(storage)
    assert len(reader.views("back")) == 3
    assert reader.views("../back") == [] and reader.views("") == []
