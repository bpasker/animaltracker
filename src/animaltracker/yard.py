"""The yard: everybody who came on a day, in one picture of the yard, at once.

The page (``static/views/yard.js``) shows one night-time picture of a camera's
view with that day's visitors moving about in it together, each in a pool of
its own light with the time it came over its head; and, the same way, every
visit of one animal. This module prepares what it draws.

What is prepared, below ``<storage_root>/yard/<camera>/``:

``visits/<epoch>.*``
    One clip, cut down to its animal (``yard_film.make_visit``). Keyed by the
    event's epoch, not by the clip's name, which a reanalysis changes.
``films/*.mp4``, ``grounds/*.jpg``
    A *view*: one looping film that holds all of its visitors, each in a cell
    of its own, and the empty yard they walk on. One film, because a phone
    plays one video well and eight badly.
``yard.json``
    The views there are, and which visitor is in which cell when.

No names are kept for good: what an animal is called is read from the archive
when the page asks (``YardReader``), so a renamed clip is renamed
here, and a deleted one is gone from the picture at once. The views it was
filed under follow with the next run.

``python -m animaltracker.yard`` brings all of it up to date and exits; what
is there already is left alone. The service starts it as a process of its own,
at the lowest priority, whenever the archive's last days have changed
(``YardKeeper``): the work is a minute of one core for each visit, and none of
it is wanted in the process that watches the cameras. The ``yard`` directory
can be deleted at any time; it is made again.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date as Date, timedelta
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .analysis_recovery import has_analysis_sidecar, sidecar_path
from .pets import PET_SPECIES, pets_in_log
from .species_names import UNIDENTIFIED_KIND, animal_kind, could_be_domestic, species_lineage
from .storage import write_json_atomically

LOGGER = logging.getLogger(__name__)

YARD_DIR = "yard"
INDEX = "yard.json"
# Bump when a view packed today would come out different.
PACK_VERSION = 1

# As many visitors as one view holds. More would make its film long and big
# before anybody saw them all.
MOST_VISITORS = 16
# The page's own measure and rate; ``yard_film`` makes its films to them.
WIDE, FPS = 2688, 15
# A visit that failed, rather than one with nothing to show, gets this many
# tries, so far apart: the share may have stalled.
TRIES, TRY_AGAIN_S = 3, 3600.0
# A film nobody can be looking at any more: replaced this long ago.
KEEP_REPLACED_S = 2 * 3600.0

# Kinds that are nobody to show.
NOBODY = frozenset({UNIDENTIFIED_KIND, "Person", "Human", "Vehicle"})

_CLIP_NAME = re.compile(r"^(\d{9,10})_(.+)\.mp4$")
_CANIDS = ("mammalia", "carnivora", "canidae")


def yard_root(storage_root) -> Path:
    return Path(storage_root) / YARD_DIR


# --- who came --------------------------------------------------------------

@dataclass(frozen=True)
class Visitor:
    """One analysed clip of an animal, as the archive names it now."""
    camera: str
    clip: Path
    epoch: str
    date: str               # YYYY-MM-DD, the directory it is in
    label: str              # the species label in its name
    pet: str = ""           # the household dog's own name, where it is known
    worth: float = 0.0      # how well the analysis saw it, for choosing among many

    @property
    def kind(self) -> str:
        return animal_kind(self.label)

    @property
    def name(self) -> str:
        """What the yard files it under."""
        return self.pet or self.kind

    @property
    def household(self) -> bool:
        """A dog, or what may be one: here every day, so one visit a day will do."""
        return species_lineage(self.label)[:3] == _CANIDS and could_be_domestic(self.label)


def last_days(today: Date, days: int) -> List[str]:
    """The dates of the window, newest first."""
    return [(today - timedelta(days=n)).isoformat() for n in range(max(1, days))]


def clip_names(clips_dir: Path, camera: str, date: str) -> List[str]:
    """The names of a camera's clips on one day; ``[]`` when there is no such
    day. A share that does not answer is an error, not an empty day: the
    visits of clips that are gone are deleted on the strength of this."""
    try:
        with os.scandir(Path(clips_dir) / camera / date.replace("-", "/")) as listing:
            return sorted(entry.name for entry in listing if entry.name.endswith(".mp4"))
    except (FileNotFoundError, NotADirectoryError):
        return []


class Notes:
    """What the clips' sidecars say about them, kept between runs.

    Reading a day's sidecars off the NAS takes seconds and most never change.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.used: Dict[str, dict] = {}
        self.known = read_json(path)

    def of(self, clip: Path) -> Optional[dict]:
        """``{pet, worth}`` of an analysed clip; None when it has no analysis."""
        sidecar = sidecar_path(clip)
        try:
            stat = sidecar.stat()
        except OSError:
            return None
        version = [stat.st_mtime_ns, stat.st_size]
        note = self.known.get(clip.name)
        if not isinstance(note, dict) or note.get("version") != version:
            if not has_analysis_sidecar(clip):
                return None
            log = read_json(sidecar)
            if not log:
                return None
            pets = Counter(pets_in_log(log).values())
            note = {"version": version, "pet": pets.most_common(1)[0][0] if pets else "", "worth": _worth(log)}
        self.used[clip.name] = note
        return note

    def save(self) -> None:
        if self.used != self.known:
            write_json_atomically(self.path, self.used)
            self.known = dict(self.used)


def _worth(log: dict) -> float:
    """How good a visit this is likely to make, from its analysis alone: a big,
    sure animal, seen for a while, with nobody standing around it."""
    from .people import animals_in_log
    entries = [e for e in log.get("log_entries") or [] if isinstance(e, dict)]
    seen = []
    for e in animals_in_log(entries):
        x0, y0, x1, y1 = (float(v) for v in e["bbox"])
        seen.append(float(e.get("confidence") or 0) * math.sqrt(max(1, x1 - x0) * max(1, y1 - y0)))
    if not seen:
        return 0.0
    people = {e.get("frame_idx") for e in entries
              if e.get("event") == "person_recognized" or (e.get("event") == "detector_filtered"
                                                           and e.get("species") in ("person", "human"))}
    beside = sum(1 for e in animals_in_log(entries) if e.get("frame_idx") in people) / len(seen)
    best = sorted(seen)[-min(3, len(seen))]
    return round(best * min(1.0, .4 + len(seen) / 12) * (1 - .8 * beside), 1)


def visitors_on(clips_dir: Path, camera: str, date: str, notes: Notes) -> List[Visitor]:
    """The day's clips that hold an animal with a name, in order."""
    found: Dict[str, Visitor] = {}
    for name in clip_names(clips_dir, camera, date):
        match = _CLIP_NAME.match(name)
        if not match:
            continue
        epoch, label = match.group(1), match.group(2).split("+")[0]
        if animal_kind(label) in NOBODY:
            continue
        clip = Path(clips_dir) / camera / date.replace("-", "/") / name
        note = notes.of(clip)
        if note is None:
            continue
        pet = note["pet"] if label == PET_SPECIES else ""
        found.setdefault(epoch, Visitor(camera, clip, epoch, date, label, pet, float(note["worth"])))
    return sorted(found.values(), key=lambda v: v.epoch)


def chosen(visitors: Sequence[Visitor], no_good: Set[str], most: int = MOST_VISITORS) -> List[Visitor]:
    """Whom a day's view shows, of everybody who came.

    Every wild visitor, and each of the household's dogs once, at its best: it
    is out there ten times a day and would crowd out the rest. A dog without a
    name is left out on a day the household's own was recognised, since it is
    most likely the same one. When too many came, every kind gets its turn.
    """
    good = [v for v in visitors if v.epoch not in no_good]
    best = lambda some: sorted(some, key=lambda v: (-v.worth, v.epoch))
    home = defaultdict(list)
    for v in good:
        if v.household:
            home[v.name].append(v)
    if any(v.pet for some in home.values() for v in some):
        home.pop("Dog", None)
    dogs = [best(some)[0] for _, some in sorted(home.items())][:most]
    wild = [v for v in good if not v.household]
    if len(wild) > most - len(dogs):
        kinds = defaultdict(list)
        for v in best(wild):
            kinds[v.name].append(v)
        turns = sorted((rank, -v.worth, v.epoch, v) for some in kinds.values() for rank, v in enumerate(some))
        wild = [v for *_, v in turns[:max(0, most - len(dogs))]]
    return sorted(dogs + wild, key=lambda v: v.epoch)


# --- keeping them apart ----------------------------------------------------

_STEP = 3       # film frames to a step of the plan: 0.2 s


def _crowding(visits: Sequence[dict], steps: int):
    """For every pair and every offset between them: the seconds one covers the
    other, and how far they come too close for the times over their heads."""
    import numpy as np
    ways = np.full((len(visits), steps, 4), np.nan, np.float32)
    for j, v in enumerate(visits):
        for m, key in enumerate("xywh"):
            row = np.asarray(v[key][::_STEP][:steps], np.float32)
            ways[j, :len(row), m] = row
    n = len(visits)
    covers = np.zeros((n, n, steps), np.float32)
    close = np.zeros((n, n, steps), np.float32)
    turned = np.stack([np.roll(ways, d, 1) for d in range(steps)], 1)       # visit, offset, step, 4
    for i in range(n):
        a = ways[i][None]
        for j in range(n):
            if i == j:
                continue
            b = turned[j]
            dx = np.abs(a[..., 0] - b[..., 0]) - (a[..., 2] + b[..., 2]) / 2
            dy = np.abs(a[..., 1] - b[..., 1]) - (a[..., 3] + b[..., 3]) / 2
            covers[i, j] = np.nansum(np.maximum(dx, dy) < -15, 1) * _STEP / FPS
            close[i, j] = np.nansum(np.clip(np.minimum(-np.maximum(dx - 60, dy - 50), 130), 0, None), 1) / 60
    return covers, close


def _starts(visits: Sequence[dict], steps: int, tries: int, seed: int) -> Tuple[float, List[int]]:
    """When each visitor comes on, in a loop of ``steps``, so that nobody walks
    through anybody and there are about as many at any time: ``(seconds of
    overlap left, starts in film frames)``."""
    import numpy as np
    covers, close = _crowding(visits, steps)
    price = covers * 6 + close / 5
    n = len(visits)
    dice = np.random.default_rng(seed)
    on = np.zeros((n, steps), np.int16)
    for j, v in enumerate(visits):
        on[j, :min(steps, math.ceil(v["n"] / _STEP))] = 1
    turned = np.stack([[np.roll(on[j], d) for d in range(steps)] for j in range(n)])
    uneven = lambda c: 2.2 * float(c.std()) + 3 * max(0, int(c.max()) - 7) - 1.2 * min(3, int(c.min()))
    everyone = np.arange(n)
    best = None
    for _ in range(3):
        at = dice.integers(0, steps, n)
        crowd = turned[everyone, at].sum(0)
        pairs = sum(price[i, j, (at[j] - at[i]) % steps] for i in range(n) for j in range(i))
        now = pairs + uneven(crowd)
        for turn in range(tries):
            j = int(dice.integers(n))
            to = int(dice.integers(steps)) if dice.random() < .6 else int((at[j] + dice.integers(-6, 7)) % steps)
            rest = everyone != j
            change = (price[everyone[rest], j, (to - at[rest]) % steps].sum()
                      - price[everyone[rest], j, (at[j] - at[rest]) % steps].sum())
            then = crowd - turned[j, at[j]] + turned[j, to]
            cost = pairs + change + uneven(then)
            if cost < now or dice.random() < math.exp((now - cost) / (1.2 * (1 - turn / tries) ** 2 + .01)):
                at[j], crowd, now = to, then, cost
                pairs += change
            if best is None or now < best[0] - 1e-6:
                left = float(sum(covers[i, k, (at[k] - at[i]) % steps] for i in range(n) for k in range(i)))
                best = (now, left, [int(x) * _STEP for x in at])
    return best[1], best[2]


def plan_loop(visits: Sequence[dict], tries: int = 9000) -> Tuple[int, List[int]]:
    """``(film frames in the loop, each visitor's first frame)``.

    About five at a time to begin with; where that leaves somebody walking
    through somebody else (nine deer on one path) the loop gets longer.
    """
    lengths = [v["n"] for v in visits]
    if len(visits) == 1:
        return lengths[0] + 6, [0]
    best = None
    for at_once in (5, 4.4, 3.9, 3.5, 3.1):
        steps = math.ceil(max(max(lengths) + 6, sum(lengths) / at_once) / _STEP)
        left, starts = _starts(visits, steps, tries, seed=len(visits))
        if best is None or left < best[0] - .2:
            best = (left, steps * _STEP, starts)
        if left <= .2:
            break
    return best[1], best[2]


def cells_for(lengths: Sequence[int], starts: Sequence[int], loop: int) -> Tuple[List[int], int]:
    """A cell of the film for each visitor, handed on when a visit ends."""
    taken: List[Set[int]] = []
    cells = [0] * len(lengths)
    for j in sorted(range(len(lengths)), key=lambda j: starts[j]):
        frames = {(starts[j] + i) % loop for i in range(lengths[j] + 1)}
        for cell in range(len(lengths)):
            if cell == len(taken):
                taken.append(set())
            if not taken[cell] & frames:
                taken[cell] |= frames
                cells[j] = cell
                break
    return cells, len(taken)


# --- packing a view --------------------------------------------------------

class _Strip:
    """A visit's strip, read frame after frame, and from the top when it comes on."""

    def __init__(self, path: Path, first: int, count: int) -> None:
        self.path, self.first, self.count = path, first, count
        self.cap = None
        self.next = -1

    def frame(self, u: int):
        import cv2
        if self.cap is None or u < self.next:
            self.close()
            self.cap = cv2.VideoCapture(str(self.path))
            for _ in range(self.first):
                self.cap.grab()
            self.next = 0
        while self.next < u:
            self.cap.grab()
            self.next += 1
        ok, image = self.cap.read()
        self.next += 1
        if not ok:
            raise RuntimeError(f"{self.path.name} ends early")
        return image

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def pack_film(folder: Path, epochs: Sequence[str], visits: Sequence[dict], out: Path) -> dict:
    """Write one looping film with all of these visits in it: the colours in
    its upper half, the masks below, one cell for each that is on."""
    import numpy as np
    from .yard_film import CELL_H, CELL_W, Film
    loop, starts = plan_loop(visits)
    cells, count = cells_for([v["n"] for v in visits], starts, loop)
    cols = min(4, count)
    rows = math.ceil(count / cols)
    strips = [_Strip(folder / f"{e}.strip.mp4", v["first"], v["n"]) for e, v in zip(epochs, visits)]
    film = Film(out, cols * CELL_W, rows * 2 * CELL_H, crf=23)
    try:
        for g in range(loop):
            sheet = np.zeros((rows * 2 * CELL_H, cols * CELL_W, 3), np.uint8)
            for j, strip in enumerate(strips):
                u = (g - starts[j]) % loop
                if u >= strip.count:
                    continue
                image = strip.frame(u)
                x, y = cells[j] % cols * CELL_W, cells[j] // cols * CELL_H
                sheet[y:y + CELL_H, x:x + CELL_W] = image[:CELL_H]
                sheet[rows * CELL_H + y:rows * CELL_H + y + CELL_H, x:x + CELL_W] = image[CELL_H:]
            film.add(sheet)
        film.close()
    except BaseException:
        film.abandon()
        raise
    finally:
        for strip in strips:
            strip.close()
    return dict(loop=loop, cols=cols, rows=rows,
                items=[dict(epoch=e, off=o, cell=c) for e, o, c in zip(epochs, starts, cells)])


# --- one run ---------------------------------------------------------------

def read_json(path: Path) -> dict:
    """A JSON object from a file; ``{}`` when there is none to be had."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _short(*parts) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:10]


def slug(name: str) -> str:
    """A view's id for an animal: "spotted-dog"."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "animal"


class CameraYard:
    """One camera's prepared yard on disk, and the work of keeping it current."""

    def __init__(self, storage_root: Path, camera: str, days: int, today: Date,
                 say: Callable[[str], None] = LOGGER.info) -> None:
        self.camera = camera
        self.clips_dir = Path(storage_root) / "clips"
        self.root = yard_root(storage_root) / camera
        self.visits_dir, self.films, self.grounds = (self.root / n for n in ("visits", "films", "grounds"))
        self.dates = last_days(today, days)
        self.say = say
        self.notes: Optional[Notes] = None
        self.records: Dict[str, dict] = {}
        self.index = read_json(self.root / INDEX)
        # Every view there is, by id: the last run's until this one has been over it.
        self.views: Dict[str, dict] = {v["id"]: v for v in self.index.get("views") or []
                                       if isinstance(v, dict) and v.get("id") and v.get("film")}
        self.shown: Dict[str, List[Visitor]] = {}       # by date, whoever is in that day's view
        self.made = self.packed = 0

    # visits

    def _record(self, epoch: str) -> dict:
        if epoch not in self.records:
            self.records[epoch] = read_json(self.visits_dir / f"{epoch}.json")
        return self.records[epoch]

    def _settled(self, visitor: Visitor) -> bool:
        """Whether this visit was tried already, by this version, on this analysis.

        One that gave nothing is tried again only after a new analysis, one
        that broke off a little later too; one that worked is kept, whatever
        the clip is called by now.
        """
        from .yard_film import VISIT_VERSION
        record = self._record(visitor.epoch)
        if record.get("made") != VISIT_VERSION:
            return False
        if record.get("why"):
            if record.get("analysis") != self.notes.of(visitor.clip)["version"]:
                return False
            return not 0 < record.get("failed", 0) < TRIES or time.time() - record.get("at", 0) < TRY_AGAIN_S
        return True

    def _no_good(self, visitors: Iterable[Visitor]) -> Set[str]:
        return {v.epoch for v in visitors if self._settled(v) and self._record(v.epoch).get("why")}

    def _make(self, visitor: Visitor) -> None:
        from .yard_film import VISIT_VERSION, NoVisit, make_visit
        began = time.monotonic()
        note = self.notes.of(visitor.clip) or {}
        failed = self._record(visitor.epoch).get("failed", 0)
        self.visits_dir.mkdir(parents=True, exist_ok=True)
        try:
            log = read_json(sidecar_path(visitor.clip))
            record = make_visit(visitor.clip, log, self.visits_dir, visitor.epoch)
        except NoVisit as why:
            record = dict(made=VISIT_VERSION, why=str(why))
        except Exception as err:  # noqa: BLE001 - one bad clip must not end the day
            LOGGER.warning("Could not make a visit of %s", visitor.clip.name, exc_info=True)
            record = dict(made=VISIT_VERSION, why=f"{type(err).__name__}: {err}", failed=failed + 1, at=time.time())
        record.update(camera=self.camera, epoch=visitor.epoch, date=visitor.date, pet=visitor.pet,
                      analysis=note.get("version"))
        write_json_atomically(self.visits_dir / f"{visitor.epoch}.json", record)
        self.records[visitor.epoch] = record
        self.made += 1
        took = time.monotonic() - began
        if record.get("why"):
            self.say(f"{self.camera} {visitor.date} {visitor.epoch} {visitor.name}: left out, {record['why']} ({took:.0f} s)")
        else:
            self.say(f"{self.camera} {visitor.date} {visitor.epoch} {visitor.name}: {record['n'] / FPS:.1f} s "
                     f"from {record['a']:.1f} s, held {record['held']:.0%} ({took:.0f} s)")

    def _show(self, visitors: Sequence[Visitor]) -> List[Visitor]:
        """The visitors of a day that are shown, made where they were not yet."""
        while True:
            picked = chosen(visitors, self._no_good(visitors))
            missing = [v for v in picked if not self._settled(v)]
            if not missing:
                return picked
            for visitor in missing:
                self._make(visitor)

    # views

    def _ground(self, date: str) -> str:
        """The night picture for a day: from its own night visits, else from
        those of the nearest day that has any, else a day picture turned down."""
        import cv2
        from .yard_film import night_ground
        size = self._size()
        near = sorted(self.shown, key=lambda d: (abs((Date.fromisoformat(d) - Date.fromisoformat(date)).days), d))
        plates: List[str] = []
        infrared = False
        for want in (1, 0):
            for day in near:
                plates = [v.epoch for v in self.shown[day] if self._record(v.epoch).get("night") == want
                          and self._sized(v.epoch) == size][-5:]
                if plates:
                    break
            if plates:
                infrared = bool(want)
                break
        name = f"{date}-{_short(PACK_VERSION, infrared, *plates)}.jpg"
        path = self.grounds / name
        if not path.exists():
            yards = [cv2.imread(str(self.visits_dir / f"{e}.yard.jpg")) for e in plates]
            yards = [y for y in yards if y is not None and y.shape == yards[0].shape]
            if not yards:
                raise RuntimeError("no picture of the empty yard")
            self.grounds.mkdir(parents=True, exist_ok=True)
            from .yard_film import _write_jpeg
            _write_jpeg(path, night_ground(yards, infrared), 88)
        return name

    def _sized(self, epoch: str) -> Tuple[int, int]:
        record = self._record(epoch)
        return record.get("H", 0), record.get("top", 0)

    def _size(self) -> Tuple[int, int]:
        """The picture's shape now; a camera that was set to another one starts
        over with the clips it has made since."""
        for date in self.dates:
            for epoch in sorted((v.epoch for v in self.shown.get(date, ())), reverse=True):
                if self._record(epoch).get("H"):
                    return self._sized(epoch)
        return 0, 0

    def _pack(self, view_id: str, about: dict, visitors: Sequence[Visitor], ground_date: str) -> Optional[dict]:
        size = self._size()
        epochs = [v.epoch for v in visitors if self._sized(v.epoch) == size]
        if not epochs:
            return None
        visits = [self._record(e) for e in epochs]
        key = _short(PACK_VERSION, *(f"{e}:{v['made']}:{v['n']}:{v['a']}" for e, v in zip(epochs, visits)))
        old = self.views.get(view_id)
        if old and old.get("key") == key and (self.films / old["film"]).exists():
            view = {**old, **about}
        else:
            began = time.monotonic()
            self.films.mkdir(parents=True, exist_ok=True)
            film = f"{view_id}-{key}.mp4"
            view = dict(id=view_id, key=key, film=film, **about,
                        **pack_film(self.visits_dir, epochs, visits, self.films / film))
            self.packed += 1
            self.say(f"{self.camera} {view_id}: {len(epochs)} visitors, a loop of {view['loop'] / FPS:.0f} s, "
                     f"{(self.films / film).stat().st_size / 1e6:.1f} MB ({time.monotonic() - began:.0f} s)")
        view.update(H=size[0], top=size[1], ground=self._ground(ground_date))
        self.views[view_id] = view
        return view

    def _save(self, views: List[dict]) -> None:
        index = dict(camera=self.camera, dates=self.dates, views=views)
        if index != {k: v for k, v in self.index.items() if k != "written"}:
            index["written"] = round(time.time(), 1)
            write_json_atomically(self.root / INDEX, index)
            self.index = index

    def bring_up_to_date(self) -> None:
        self.notes = Notes(self.root / "notes.json")
        came = {date: visitors_on(self.clips_dir, self.camera, date, self.notes) for date in self.dates}
        # A camera has a yard once something wild has come by: the front door
        # that only ever sees the dog would be the same picture every day.
        if not any(not v.household for some in came.values() for v in some):
            if self.index.get("views"):
                self._save([])
            self._sweep([])
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self.notes.save()
        days: List[dict] = []
        for n, date in enumerate(self.dates):
            shown = self._show(came[date])
            if shown:
                self.shown[date] = shown
                view = self._pack(date, dict(kind="day", date=date), shown, date)
                if view:
                    days.append(view)
            # On the page as soon as it is ready, newest first; the rest stays
            # as the last run left it until its turn comes.
            later = [self.views[d] for d in self.dates[n + 1:] if d in self.views]
            self._save(days + later + [v for v in self.views.values() if v.get("kind") == "animal"])
        # A day with no night visitor borrows its night from the nearest day
        # that had one, which may only have been made after it.
        for view in days:
            view["ground"] = self._ground(view["date"])
        views = days + self._animals(came)
        self._save(views)
        self._sweep(views)

    def _animals(self, came: Dict[str, List[Visitor]]) -> List[dict]:
        """A view of each animal: its last visits, out of those the days show."""
        by_name = defaultdict(list)
        for some in self.shown.values():
            for v in some:
                by_name[v.name].append(v)
        how_many = Counter(v.name for some in came.values() for v in some)
        views = []
        for name in sorted(by_name, key=lambda n: (-how_many[n], n)):
            last = sorted(by_name[name], key=lambda v: v.epoch)[-MOST_VISITORS:]
            view = self._pack(slug(name), dict(kind="animal", name=name), last, last[-1].date)
            if view:
                views.append(view)
        return views

    def _sweep(self, views: Sequence[dict]) -> None:
        """Delete what is of no more use: replaced films once nobody can be
        watching them any more, visits as soon as their clip has gone."""
        if not self.root.is_dir():
            return
        used = {v["film"] for v in views} | {v["ground"] for v in views}
        now = time.time()
        for folder in (self.films, self.grounds):
            for path in _files(folder):
                if path.name in used:
                    continue
                marker = path.with_name(f".{path.name}.old")
                if path.name.startswith("."):
                    if not path.name.endswith(".old") or not path.with_name(path.name[1:-4]).exists():
                        _drop(path, now, 3600)
                elif not marker.exists():
                    marker.touch()
                elif _drop(path, now, KEEP_REPLACED_S, by=marker):
                    marker.unlink(missing_ok=True)
        # Of a clip that is gone, or older than the window, nothing stays.
        there = {name.split("_")[0] for date in self.dates for name in clip_names(self.clips_dir, self.camera, date)}
        for path in _files(self.visits_dir):
            if path.name.startswith("."):
                _drop(path, now, 3600)
            elif path.name.split(".")[0] not in there:
                path.unlink(missing_ok=True)


def _files(folder: Path) -> List[Path]:
    try:
        return [p for p in folder.iterdir() if p.is_file()]
    except OSError:
        return []


def _drop(path: Path, now: float, after: float, by: Optional[Path] = None) -> bool:
    try:
        if now - (by or path).stat().st_mtime > after:
            path.unlink()
            return True
    except OSError:
        pass
    return False


def clear(storage_root) -> None:
    """Remove everything that was prepared; the clips are not touched."""
    for folder in _folders(yard_root(storage_root)):
        shutil.rmtree(folder, ignore_errors=True)


def _folders(root: Path) -> List[Path]:
    try:
        return [p for p in root.iterdir() if p.is_dir() and not p.is_symlink()]
    except OSError:
        return []


def cameras_with_clips(storage_root: Path) -> List[str]:
    return sorted(p.name for p in _folders(Path(storage_root) / "clips") if not p.name.startswith((".", "@")))


def bring_up_to_date(storage_root: Path, cameras: Sequence[str], days: int,
                     today: Optional[Date] = None, say: Callable[[str], None] = LOGGER.info) -> Tuple[int, int, List[str]]:
    """Every camera's yard; ``(visits made, views packed, cameras that failed)``."""
    made = packed = 0
    failed = []
    for camera in cameras:
        yard = CameraYard(storage_root, camera, days, today or Date.today(), say)
        try:
            yard.bring_up_to_date()
        except Exception:  # noqa: BLE001 - the other cameras' yards are fine
            LOGGER.exception("The yard of %s could not be finished", camera)
            failed.append(camera)
        made, packed = made + yard.made, packed + yard.packed
    return made, packed, failed


# --- what the page is sent -------------------------------------------------

# What a visit's record holds for the maker only.
_OWN = ("made", "analysis", "first", "sightings", "camera", "epoch", "pet", "held", "seconds", "size", "why")
FILE_NAME = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*\.(?:mp4|jpg)$")


def called(clip: dict, pets: Sequence[str] = (), pet: str = "") -> str:
    """What the yard calls an archive entry's animal: the household's own dog
    by its name, any other by its kind."""
    if pets:
        return pet if pet in pets else pets[0]
    return clip.get("kind") or animal_kind(clip.get("raw_species") or "")


class YardReader:
    """The prepared yard, for the web server. Reads the archive disk: call it
    in an executor thread.

    Every name, and whether a clip still exists, comes from the archive
    entries handed in (``clips``: the camera's, by epoch), never from what was
    written down when the yard was made.
    """

    KEPT = 400          # files remembered, each until it changes

    def __init__(self, storage_root) -> None:
        self.root = yard_root(storage_root)
        self._files: Dict[Path, Tuple[Tuple[int, int], dict]] = {}

    def _json(self, path: Path) -> dict:
        try:
            stat = path.stat()
        except OSError:
            return {}
        version = (stat.st_mtime_ns, stat.st_size)
        kept = self._files.get(path)
        if kept is None or kept[0] != version:
            if len(self._files) >= self.KEPT:
                self._files.clear()
            kept = self._files[path] = (version, read_json(path))
        return kept[1]

    def _index(self, camera: str) -> dict:
        if not camera or "/" in camera or camera.startswith("."):
            return {}
        return self._json(self.root / camera / INDEX)

    def views(self, camera: str) -> List[dict]:
        return [v for v in self._index(camera).get("views") or [] if isinstance(v, dict) and v.get("items")]

    def dates(self, camera: str) -> List[str]:
        return list(self._index(camera).get("dates") or [])

    def _record(self, camera: str, epoch: str) -> dict:
        return self._json(self.root / camera / "visits" / f"{epoch}.json")

    def _present(self, camera: str, view: dict, clips: Dict[str, dict], pets: Dict[str, list]) -> List[Tuple[dict, dict, str]]:
        """``(item, archive entry, name)`` of a view's visitors that are still to be shown."""
        there = []
        for item in view["items"]:
            clip = clips.get(item.get("epoch"))
            if clip is None:
                continue
            name = called(clip, pets.get(clip["path"], ()), self._record(camera, item["epoch"]).get("pet") or "")
            if view.get("kind") == "animal" and name != view.get("name"):
                continue            # reanalysed since, and somebody else
            there.append((item, clip, name))
        return there

    def summary(self, camera: str, clips: Dict[str, dict], pets: Dict[str, list]) -> List[dict]:
        """The views to choose from, with how many visitors each shows and, of
        an animal, how often it came in all."""
        dates = set(self.dates(camera))
        came = Counter(called(c, pets.get(c["path"], ())) for c in clips.values() if c.get("date") in dates)
        out = []
        for view in self.views(camera):
            shown = self._present(camera, view, clips, pets)
            if not shown:
                continue
            entry = dict(id=view["id"], kind=view["kind"], count=len(shown), film=view["film"])
            if view["kind"] == "day":
                entry["date"] = view["date"]
            else:
                entry.update(name=view["name"], came=max(len(shown), came[view["name"]]))
            out.append(entry)
        return out

    def view(self, camera: str, view_id: str, clips: Dict[str, dict], pets: Dict[str, list],
             base: str) -> Optional[dict]:
        """Everything the page needs to draw one view; None when there is none."""
        view = next((v for v in self.views(camera) if v.get("id") == view_id), None)
        if view is None:
            return None
        visits = []
        for item, clip, name in self._present(camera, view, clips, pets):
            record = self._record(camera, item["epoch"])
            if not record.get("n"):
                continue
            when = clip["time"]
            visits.append({
                **{k: v for k, v in record.items() if k not in _OWN},
                "id": item["epoch"], "off": item["off"], "cell": item["cell"],
                "name": name, "pet": bool(pets.get(clip["path"])), "species": clip["species"], "clip": clip["path"],
                "date": clip["date"], "time": when.isoformat() if hasattr(when, "isoformat") else when,
                "plate": f"{base}/visits/{item['epoch']}.plate.jpg?v={record.get('made')}-{record.get('a')}",
            })
        return dict(
            id=view["id"], kind=view["kind"], date=view.get("date"), name=view.get("name"), camera=camera,
            W=WIDE, H=view["H"], top=view["top"], fps=FPS, loop=view["loop"], cols=view["cols"], rows=view["rows"],
            film=f"{base}/films/{view['film']}", ground=f"{base}/grounds/{view['ground']}", visits=visits)

    def file(self, camera: str, folder: str, name: str) -> Optional[Path]:
        """A film, a ground or a plate by its name; None for anything else."""
        if folder not in ("films", "grounds", "visits") or not FILE_NAME.match(name) or not self._index(camera):
            return None
        path = self.root / camera / folder / name
        return path if path.is_file() else None


# --- the process -----------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m animaltracker.yard",
        description="Prepare the yard page: make what is missing for the last days, then exit.")
    parser.add_argument("--storage", required=True, type=Path, help="storage_root of the configuration")
    parser.add_argument("--camera", action="append", default=[], help="only this camera (repeatable)")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--today", type=Date.fromisoformat, default=None, help="pretend it is this date")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout, force=True)
    if not shutil.which("ffmpeg"):
        LOGGER.error("ffmpeg is not installed")
        return 3
    try:
        os.nice(19)
    except OSError:
        pass
    import cv2
    cv2.setNumThreads(2)
    root = yard_root(args.storage)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            LOGGER.warning("another run is at it")
            return 4
        except OSError as err:      # a share without locks: the service starts one at a time anyway
            LOGGER.debug("no lock on %s: %s", root, err)
        began = time.monotonic()
        cameras = args.camera or cameras_with_clips(args.storage)
        made, packed, failed = bring_up_to_date(args.storage, cameras, args.days, args.today)
        LOGGER.info("done: %d visits, %d views, %.0f s%s", made, packed, time.monotonic() - began,
                    f"; failed: {', '.join(failed)}" if failed else "")
    return 1 if failed else 0


# --- the service's side ----------------------------------------------------

def cameras_that_stay_put(cameras: Iterable[object]) -> List[str]:
    """The configured cameras a yard can be made of: one that a tracker turns
    has no empty yard to compare a frame with."""
    cameras = list(cameras)
    turned = set()
    for cam in cameras:
        ptz = getattr(cam, "ptz_tracking", None)
        if getattr(ptz, "enabled", False):
            turned.add(getattr(ptz, "target_camera_id", None) or cam.id)
    return [cam.id for cam in cameras if cam.id not in turned]


class YardKeeper(threading.Thread):
    """Starts a run whenever the archive's last days have changed.

    Every couple of minutes it lists the clips of the window. An event that is
    still being analysed waits, because its name is about to change anyway;
    but not for ever, on a camera where something is always going on.
    """

    CHECK_S = 120.0
    FIRST_S = 180.0
    # A run that failed is tried again after this long, or when a clip is new.
    AGAIN_S = 3600.0
    WAIT_FOR_LIVE = 10              # checks
    LONGEST_RUN_S = 6 * 3600.0

    def __init__(self, storage_root, cameras: Callable[[], Sequence[str]], settings: Callable[[], object],
                 busy: Callable[[], bool] = lambda: False) -> None:
        super().__init__(name="yard-keeper", daemon=True)
        self.storage_root = Path(storage_root)
        self.cameras = cameras
        self.settings = settings
        self.busy = busy
        self._halt = threading.Event()
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._seen: Optional[tuple] = None
        self._failed_at: Optional[float] = None
        self._waited = 0
        self._running = False

    def stop(self) -> None:
        self._halt.set()
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()

    @property
    def working(self) -> bool:
        return self._running

    def run(self) -> None:  # pragma: no cover - exercised through check()
        delay = self.FIRST_S
        while not self._halt.wait(delay):
            delay = self.CHECK_S
            try:
                self.check()
            except Exception:  # noqa: BLE001 - the thread must outlive a bad check
                LOGGER.exception("The yard could not be checked")

    def _archive(self, cameras: Sequence[str], days: int) -> tuple:
        """Everything a run depends on: another value, another run."""
        dates = last_days(Date.today(), days)
        clips = self.storage_root / "clips"
        return tuple(cameras), tuple(dates), tuple(
            (camera, date, *clip_names(clips, camera, date)) for camera in cameras for date in dates)

    def check(self) -> bool:
        """Start a run if there is something new; True when one was made."""
        settings = self.settings()
        if not getattr(settings, "enabled", True):
            self._seen = None
            clear(self.storage_root)
            return False
        cameras = list(self.cameras())
        if not cameras:                     # without one named, a run would take them all
            return False
        days = int(getattr(settings, "days", 7))
        archive = self._archive(cameras, days)
        if archive == self._seen:
            if self._failed_at is None or time.monotonic() - self._failed_at < self.AGAIN_S:
                return False
        if self.busy() and self._waited < self.WAIT_FOR_LIVE:
            self._waited += 1
            return False
        self._waited = 0
        self._running = True
        try:
            ok = self._run_once(cameras, days)
        finally:
            self._running = False
        self._seen = archive
        self._failed_at = None if ok else time.monotonic()
        return True

    def _run_once(self, cameras: Sequence[str], days: int) -> bool:
        command = [sys.executable, "-m", "animaltracker.yard", "--storage", str(self.storage_root), "--days", str(days)]
        for camera in cameras:
            command += ["--camera", camera]
        with self._lock:
            if self._halt.is_set():
                return True
            self._proc = proc = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace")
        killer = threading.Timer(self.LONGEST_RUN_S, proc.kill)
        killer.daemon = True
        killer.start()
        last = ""
        try:
            for line in proc.stdout:
                line = line.rstrip()
                if not line:
                    continue
                last = line
                level, _, text = line.partition(" ")
                if level in ("WARNING", "ERROR"):
                    LOGGER.warning("[YARD] %s", text)
                else:
                    LOGGER.debug("[YARD] %s", text if level == "INFO" else line)
            code = proc.wait()
        finally:
            killer.cancel()
            proc.stdout.close()
            with self._lock:
                self._proc = None
        if self._halt.is_set():
            return True
        if code == 0:
            if not last.startswith("INFO done: 0 visits, 0 views"):
                LOGGER.info("[YARD] %s", last.partition(" ")[2])
            return True
        LOGGER.warning("[YARD] the run ended with code %s: %s", code, last)
        return False


if __name__ == "__main__":
    sys.exit(main())
