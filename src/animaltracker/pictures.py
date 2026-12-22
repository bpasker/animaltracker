"""Large pictures of the animals, for the pages that show them large.

A clip's key frame is 200 px wide, made for a small card. Shown across a phone
it is a blur, so every analysed clip gets a picture cut from the footage
itself: the sharpest of its animal's best sightings, with some of the yard
around it. It comes in two sizes, below ``<storage_root>/pictures/<camera>/``:

``<epoch>.jpg``, ``<epoch>-s.jpg``
    At most ``LARGE`` and ``SMALL`` pixels wide. Keyed by the event's epoch,
    not by the clip's name, which a reanalysis or a person changes.
``pictures.json``
    Which there are, made from which analysis.

``python -m animaltracker.pictures`` makes what is missing, newest clips first,
removes the pictures of clips that are gone, and exits. The service starts it
in a process of its own when a clip is new (``PictureKeeper``). The whole
directory can be deleted at any time; it is made again. Clips and sidecars are
only read.
"""
from __future__ import annotations

import argparse
import fcntl
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .analysis_recovery import sidecar_path
from .background import Keeper
from .hand_names import label_in_name
from .key_frames import measure, score, typical_detail
from .sightings import Box, best_sightings
from .storage import write_json_atomically
from .yard import cameras_with_clips, read_json

LOGGER = logging.getLogger(__name__)

PICTURES_DIR = "pictures"
INDEX = "pictures.json"
# Bump when a picture made today would come out different.
VERSION = 1

LARGE, SMALL = 1200, 640
SHAPE = 5 / 4                   # width to height
# The part of the frame a picture shows: the animal takes about this much of
# its width or height, and it is never narrower than LEAST pixels of footage.
FILLS_WIDTH, FILLS_HEIGHT = 0.52, 0.6
LEAST = 440
# How far down the picture the animal's middle is: the words go below it.
MIDDLE = 0.47
# So many of the best sightings are looked at for the sharpest.
CANDIDATES = 4
APART_S = 0.5
DECODERS = 2
# A clip that could not be read is tried this often, a run apart.
TRIES = 3
# The index is written this often during a long run.
SAVE_EVERY_S = 30.0

FILE_NAME = re.compile(r"^\d{9,10}(?:-s)?\.jpg$")


def pictures_root(storage_root) -> Path:
    return Path(storage_root) / PICTURES_DIR


def cut_around(box: Box, width: int, height: int) -> Tuple[int, int, int, int]:
    """The part of a ``width`` x ``height`` frame to show for an animal in
    ``box``, as ``(left, top, right, bottom)``: ``SHAPE``, moved inside the
    frame rather than cut by its edge."""
    x1, y1, x2, y2 = box
    wide = max((x2 - x1) / FILLS_WIDTH, (y2 - y1) / FILLS_HEIGHT * SHAPE, LEAST)
    wide = min(wide, width, height * SHAPE)
    high = wide / SHAPE
    left = min(max(0.0, (x1 + x2) / 2 - wide / 2), width - wide)
    top = min(max(0.0, (y1 + y2) / 2 - high * MIDDLE), height - high)
    return round(left), round(top), round(left + wide), round(top + high)


def _open(clip: Path):
    """The clip, decoded on ``DECODERS`` threads: left to itself FFmpeg takes
    every core there is, and the live detector needs some."""
    import cv2

    return cv2.VideoCapture(str(clip), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, DECODERS])


def picture_of(clip: Path, log: dict):
    """``(picture, worth)`` of a clip's animal, uncompressed; None when the
    clip shows none that its log knows of. What it is worth is for comparing it
    with other clips' (``key_frames.score``). Raises OSError when the clip
    cannot be read."""
    import cv2

    cap = _open(clip)
    try:
        if not cap.isOpened():
            raise OSError(f"could not open {clip.name}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        last = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) - 1
        looks = []
        candidates = best_sightings(log, label_in_name(clip), CANDIDATES, max(1, round(fps * APART_S)))
        if not candidates:
            return None
        for sighting in candidates:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(sighting.frame, last) if last > 0 else sighting.frame)
            ok, frame = cap.read()
            if ok and frame is not None:
                left, top, right, bottom = cut_around(sighting.box, frame.shape[1], frame.shape[0])
                looks.append((sighting, measure(frame, sighting.box), frame[top:bottom, left:right].copy()))
        if not looks:
            raise OSError(f"no frame of {clip.name} could be read")
        typical = typical_detail([picture for _, picture, _ in looks])
        worth = [score(sighting.confidence, picture, typical) for sighting, picture, _ in looks]
        best = worth.index(max(worth))
        return looks[best][2], worth[best]
    finally:
        cap.release()


def as_jpeg(image, most: int, quality: int) -> bytes:
    """``image`` as a JPEG at most ``most`` pixels wide."""
    import cv2

    height, width = image.shape[:2]
    if width > most:
        image = cv2.resize(image, (most, round(height * most / width)), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError("the picture could not be encoded")
    return data.tobytes()


def save_picture(image, folder: Path, epoch: str) -> None:
    """Both sizes, each whole or not at all."""
    for name, most, quality in ((f"{epoch}.jpg", LARGE, 84), (f"{epoch}-s.jpg", SMALL, 80)):
        part = folder / f".{name}.part"
        part.write_bytes(as_jpeg(image, most, quality))
        part.replace(folder / name)


# --- one run ---------------------------------------------------------------

def clips_of(clips_dir: Path, camera: str) -> Iterator[Path]:
    """Every clip of an event on a camera. A directory that cannot be read is
    an error: pictures are deleted on the strength of this list."""
    folders = [Path(clips_dir) / camera]
    while folders:
        with os.scandir(folders.pop()) as listing:
            for entry in listing:
                if entry.is_dir(follow_symlinks=False):
                    folders.append(Path(entry.path))
                elif entry.name.endswith(".mp4") and label_in_name(Path(entry.name)):
                    yield Path(entry.path)


def _read(path: Path) -> dict:
    """``read_json``, but a file that is there and cannot be read is an error:
    taken for an empty one, a clip would be noted as showing nobody."""
    with open(path, "rb"):
        return read_json(path)


def _made_from(clip: Path) -> Optional[list]:
    """What a clip's picture is made from: the version of its analysis."""
    try:
        stat = sidecar_path(clip).stat()
    except OSError:
        return None
    return [VERSION, stat.st_mtime_ns, stat.st_size]


def bring_up_to_date(storage_root: Path, camera: str) -> Tuple[int, int]:
    """Make a camera's missing pictures; ``(made, failed)``."""
    folder = pictures_root(storage_root) / camera
    folder.mkdir(parents=True, exist_ok=True)
    index = folder / INDEX
    known = _read(index) if index.exists() else {}
    clips: Dict[str, Path] = {}
    for clip in clips_of(Path(storage_root) / "clips", camera):
        clips[clip.name.split("_", 1)[0]] = clip
    kept = {epoch: note for epoch, note in known.items() if epoch in clips and isinstance(note, dict)}
    changed = kept != known
    for path in folder.iterdir():
        if path.name.lstrip(".").split(".")[0].split("-")[0] not in clips and path.suffix in (".jpg", ".part"):
            path.unlink(missing_ok=True)

    made = failed = 0
    saved = time.monotonic()
    for epoch in sorted(clips, reverse=True):
        source = _made_from(clips[epoch])
        note = kept.get(epoch) or {}
        if source is None or (note.get("from") == source and note.get("tries", 0) in (0, TRIES)):
            continue
        fresh = {"from": source}
        try:
            picture = picture_of(clips[epoch], _read(sidecar_path(clips[epoch])))
            if picture is None:
                fresh["none"] = True
            else:
                save_picture(picture[0], folder, epoch)
                fresh["worth"] = round(picture[1], 1)
                made += 1
        except Exception as err:  # noqa: BLE001 - the other clips' pictures are fine
            LOGGER.warning("%s: %s", clips[epoch].name, err)
            fresh.update(tries=(note.get("tries", 0) if note.get("from") == source else 0) + 1)
            failed += 1
        kept[epoch] = fresh
        changed = True
        if time.monotonic() - saved > SAVE_EVERY_S:
            write_json_atomically(index, kept)
            saved, changed = time.monotonic(), False
    if changed:
        write_json_atomically(index, kept)
    return made, failed


# --- what the pages are sent -----------------------------------------------

class PictureReader:
    """The pictures there are, for the web server. Reads the archive disk:
    call it in an executor thread."""

    def __init__(self, storage_root) -> None:
        self.root = pictures_root(storage_root)
        self._indexes: Dict[str, Tuple[Tuple[int, int], Dict[str, Tuple[str, float]]]] = {}

    def of(self, camera: str) -> Dict[str, Tuple[str, float]]:
        """``{epoch: (version, worth)}`` of a camera's pictures. The version is
        for the URL, so a picture made again has another address."""
        path = self.root / camera / INDEX
        try:
            stat = path.stat()
        except OSError:
            return {}
        version = (stat.st_mtime_ns, stat.st_size)
        kept = self._indexes.get(camera)
        if kept is None or kept[0] != version:
            there = {epoch: (f"{note['from'][0]}-{note['from'][1] // 1_000_000:x}", float(note.get("worth") or 0))
                     for epoch, note in read_json(path).items()
                     if isinstance(note, dict) and note.get("from") and not note.get("none") and not note.get("tries")}
            kept = self._indexes[camera] = (version, there)
        return kept[1]

    def file(self, camera: str, name: str) -> Optional[Path]:
        """A picture by its name; None for anything else."""
        if not camera or "/" in camera or camera.startswith(".") or not FILE_NAME.match(name):
            return None
        path = self.root / camera / name
        return path if path.is_file() else None


# --- the process and the service's side ------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m animaltracker.pictures",
        description="Make the large pictures that are missing, then exit.")
    parser.add_argument("--storage", required=True, type=Path, help="storage_root of the configuration")
    parser.add_argument("--camera", action="append", default=[], help="only this camera (repeatable)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout, force=True)
    try:
        os.nice(19)
    except OSError:
        pass
    import cv2
    cv2.setNumThreads(DECODERS)
    root = pictures_root(args.storage)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            LOGGER.warning("another run is at it")
            return 4
        except OSError as err:      # a share without locks: the service starts one at a time anyway
            LOGGER.debug("no lock on %s: %s", root, err)
        began, made, failed = time.monotonic(), 0, 0
        for camera in args.camera or cameras_with_clips(args.storage):
            try:
                one = bring_up_to_date(args.storage, camera)
            except Exception:  # noqa: BLE001 - the other cameras' pictures are fine
                LOGGER.exception("The pictures of %s could not be finished", camera)
                one = (0, 1)
            made, failed = made + one[0], failed + one[1]
        LOGGER.info("done: %d pictures, %.0f s%s", made, time.monotonic() - began,
                    f"; {failed} failed" if failed else "")
    return 1 if failed else 0


class PictureKeeper(Keeper):
    """Starts a run whenever a clip is new or has another name."""

    FIRST_S = 60.0
    TAG = "PICTURES"
    NOTHING_DONE = "done: 0 pictures"
    log = LOGGER

    # A clip analysed again under the same name shows in no listing, so there
    # is a run this often whatever is new.
    AT_LEAST_EVERY_S = 3600.0

    def __init__(self, storage_root, busy=lambda: False) -> None:
        super().__init__("picture-keeper", storage_root, busy)

    def wanted(self) -> Optional[tuple]:
        clips = self.storage_root / "clips"
        names: List[str] = []
        for camera in cameras_with_clips(self.storage_root):
            names.extend(clip.name for clip in clips_of(clips, camera))
        return (int(time.time() // self.AT_LEAST_EVERY_S), *sorted(names)) if names else None

    def make(self, wanted: tuple) -> bool:
        return self.run_command([sys.executable, "-m", "animaltracker.pictures", "--storage", str(self.storage_root)])


if __name__ == "__main__":
    sys.exit(main())
