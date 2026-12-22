import asyncio
import hashlib
import logging
import logging.handlers
import cv2
import glob
import json
import re
import numpy as np
from aiohttp import web
from collections import Counter, defaultdict
from typing import Dict, Optional, Tuple, TYPE_CHECKING
from pathlib import Path
from datetime import datetime, timezone, timedelta
from urllib.parse import quote, urlsplit

from .species_names import (
    FAMILY_RANK, UNIDENTIFIED_KIND, animal_kind, archive_name, family_label, get_common_name,
    get_species_icon, species_rank,
)
from .analysis_recovery import has_analysis_sidecar, is_unclassified_clip
from .people import animals_in_log
from .pets import PET_SPECIES, pets_in_log
from .yard import YardReader
from . import configstore

# Server's timezone (configurable or auto-detected)
import os as _os
import threading
import time as _time

# Automated clips are named "<epoch>_<species>.mp4"; the epoch is the event's
# first detection.
_CLIP_EPOCH_RE = re.compile(r'^(\d{9,10})_')

# What StreamWorker.save_manual_clip calls a clip: "manual_<camera>_<epoch>.mp4".
_MANUAL_CLIP_RE = re.compile(r'^manual_(.+)_\d+\.mp4$')

# How several species in one clip are joined for display. It must not contain
# the character the species filter splits on (see _filter_clips).
SPECIES_DISPLAY_SEPARATOR = ' / '


def clip_start_time(clip_file: Path, stat) -> datetime:
    """When a clip's event began, as an aware datetime in the display zone.

    The filename epoch is the first detection. st_mtime is when the transcode
    finished — the END of the event plus encoding time, minutes later for a
    long event — so it is only the fallback for files without an epoch prefix
    (manual clips, imports).
    """
    match = _CLIP_EPOCH_RE.match(clip_file.name)
    if match:
        epoch = int(match.group(1))
        # Reject garbage prefixes: before 2001, or later than the file itself
        # (allowing a day of clock skew between the camera host and storage).
        if 1_000_000_000 <= epoch <= stat.st_mtime + 86400:
            return datetime.fromtimestamp(epoch, tz=CENTRAL_TZ)
    return datetime.fromtimestamp(stat.st_mtime, tz=CENTRAL_TZ)


def manual_clip_camera(filename: str) -> 'str | None':
    """The camera id in a manual clip's file name; None for any other name.

    The id is everything between "manual_" and the timestamp, because an id
    may contain underscores itself ("front_yard").
    """
    match = _MANUAL_CLIP_RE.match(filename)
    return match.group(1) if match else None


def _by_time(clip: dict) -> float:
    """Sort key for archive entries.

    Not the datetime itself: two times in one zone compare by their wall
    clock, so in the hour that repeats when daylight saving ends a clip from
    1:10 the second time round sorted before one from 1:50 the first time.
    """
    return clip['time'].timestamp()


def _query_int(raw, default: int, low: int, high: int) -> int:
    """An integer query parameter, clamped to [low, high]; the default when
    it is absent or not a number."""
    try:
        value = int(str(raw).strip()) if raw is not None and str(raw).strip() != "" else default
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


MANUAL_KIND = 'Manual clip'

# Kinds that say nothing about which animal it was, or are none: never unusual,
# however few there are, and last in the archive's row of animals.
PLAIN_KINDS = frozenset({UNIDENTIFIED_KIND, 'Person', 'Human', 'Vehicle', MANUAL_KIND})

# An animal is unusual on a camera that has recorded it in at most this share
# of its clips. Per camera, because what is everyday in one yard is news at
# another door: on 2026-12-21 the back yard had 147 raccoons and the front door
# one. Below UNUSUAL_MIN_CLIPS there is no telling what is usual yet.
UNUSUAL_SHARE = 0.02
UNUSUAL_MIN_CLIPS = 20


def clip_kind(clip: dict) -> str:
    """The kind of animal a clip is filed under (``animal_kind``)."""
    return clip.get('kind') or animal_kind(clip.get('raw_species') or '')


def mark_sightings(clips: list) -> None:
    """Give every clip its ``kind``, and ``unusual`` to the ones that stand out.

    A clip stands out when its kind is rare on its camera (a raccoon at the
    front door), or when its species is a rare one of an everyday kind (a red
    squirrel among the greys); the mark says which, 'kind' or 'species'. The
    species a kind is most often named for never is: labels only began to carry
    one in 2026-12, so the first few Eastern Cottontails were rare names for
    the usual rabbit.
    """
    def few(count: int, of: int) -> bool:
        return of >= UNUSUAL_MIN_CLIPS and count <= max(1, UNUSUAL_SHARE * of)

    totals, kinds, named = Counter(), Counter(), defaultdict(Counter)
    for clip in clips:
        raw = clip.get('raw_species') or ''
        clip['kind'] = MANUAL_KIND if clip.get('date') == 'Manual' else animal_kind(raw)
        where = (clip['camera'], clip['kind'])
        totals[clip['camera']] += 1
        kinds[where] += 1
        closer = species_rank(raw) > FAMILY_RANK or (
            species_rank(raw) == FAMILY_RANK and not raw.lower().startswith('mammal'))
        if closer and clip['species'] != clip['kind']:
            named[where][clip['species']] += 1

    for clip in clips:
        where = (clip['camera'], clip['kind'])
        if clip['kind'] in PLAIN_KINDS:
            continue
        names = named[where]
        count = names.get(clip['species'], 0)
        if few(kinds[where], totals[clip['camera']]):
            clip['unusual'] = 'kind'
        elif count and count < max(names.values()) and few(count, kinds[where]):
            clip['unusual'] = 'species'


def primary_thumbnail(clip: dict):
    """URL of the thumbnail that shows what the card says.

    Thumbnails are one per track, in track order, and the first track is often
    a generic "Animal" fragment or a different visitor. Prefer the first track
    that was classified as the clip's own species, then (for a clip named for
    a family) one named for a species in it; fall back to the first.
    """
    thumbs = clip.get('thumbnails') or []
    species = clip.get('species')
    for level in ('species', 'species_group'):
        for thumb in thumbs:
            if thumb.get(level) == species and thumb.get('url'):
                return thumb['url']
    return thumbs[0].get('url') if thumbs else None

def _get_timezone(configured_tz: str = None):
    """Get timezone - use configured value if provided, otherwise auto-detect.

    Args:
        configured_tz: Timezone name like "America/Chicago", "US/Central", "UTC"
    """
    try:
        from zoneinfo import ZoneInfo

        # Use configured timezone if provided
        if configured_tz:
            try:
                return ZoneInfo(configured_tz)
            except Exception as e:
                # LOGGER may not be defined yet at module load time
                import logging
                logging.getLogger(__name__).warning(f"Invalid timezone '{configured_tz}': {e}, falling back to auto-detect")

        # Auto-detect from environment/system
        import os
        tz_name = os.environ.get('TZ')
        if tz_name:
            return ZoneInfo(tz_name)

        # Try to read from /etc/timezone (Linux)
        try:
            with open('/etc/timezone', 'r') as f:
                tz_name = f.read().strip()
                if tz_name:
                    return ZoneInfo(tz_name)
        except (FileNotFoundError, IOError):
            pass

        # Try to read from /etc/localtime symlink (Linux/macOS)
        try:
            import os.path
            localtime = os.path.realpath('/etc/localtime')
            # Extract timezone from path like /usr/share/zoneinfo/America/Chicago
            if 'zoneinfo/' in localtime:
                tz_name = localtime.split('zoneinfo/')[-1]
                return ZoneInfo(tz_name)
        except (FileNotFoundError, IOError, OSError):
            pass

    except ImportError:
        pass

    # Fallback: create a fixed offset timezone from system's UTC offset
    # This handles DST at the moment of detection but won't auto-update
    offset_seconds = -_time.timezone if _time.daylight == 0 else -_time.altzone
    offset = timedelta(seconds=offset_seconds)
    tz_name = _time.tzname[1] if _time.daylight and _time.localtime().tm_isdst else _time.tzname[0]
    return timezone(offset, tz_name)

def _get_timezone_display_name(tz):
    """Get a human-readable timezone name for display."""
    try:
        # Try to get the zone name from ZoneInfo
        if hasattr(tz, 'key'):
            return tz.key  # e.g., "America/Chicago"
        # Fallback to tzname
        now = datetime.now(tz)
        return tz.tzname(now) or str(tz)
    except Exception:
        return str(tz)

# Initialize with auto-detect (will be updated when WebServer starts with config)
LOCAL_TZ = _get_timezone()
CENTRAL_TZ = LOCAL_TZ  # Backwards compatibility alias
# Which process is answering: the settings page compares it before and after
# a restart, so a restart that never happened is not reported as done.
PROCESS_ID = f"{_os.getpid()}-{int(_time.time() * 1000)}"

TIMEZONE_DISPLAY = _get_timezone_display_name(LOCAL_TZ)

def configure_timezone(tz_name: str = None):
    """Configure the global timezone. Called when config is loaded."""
    global LOCAL_TZ, CENTRAL_TZ, TIMEZONE_DISPLAY
    LOCAL_TZ = _get_timezone(tz_name)
    CENTRAL_TZ = LOCAL_TZ
    TIMEZONE_DISPLAY = _get_timezone_display_name(LOCAL_TZ)

if TYPE_CHECKING:
    from .pipeline import StreamWorker

LOGGER = logging.getLogger(__name__)

# A PTZ 'move' starts continuous motion that only ends when a 'stop' arrives. If that
# stop is lost — dropped request, closed tab, backgrounded phone, a touchend that never
# fires — the camera slews until it hits a limit. This is the server-side backstop: any
# move is automatically stopped after this long unless another PTZ command supersedes it.
# Generous on purpose, so it only ever catches the failure case and never interrupts a
# deliberate long pan.
PTZ_DEADMAN_SECONDS = 10.0

# A frame older than this means the stream is no longer live: the snapshot and MJPEG
# paths dim the frame and draw the STREAM DOWN banner, and /api/cameras reports 'stale'.
# Defined once -- it was previously a local in two handlers, with a comment elsewhere
# claiming a different value.
STALE_AFTER_SECONDS = 5.0

# /api/monitor's word for each stream state. It predates the live/stale/offline
# vocabulary, and the Live page treats any status but 'connected' as a fault.
_MONITOR_STATUS = {'live': 'connected', 'stale': 'stale', 'offline': 'disconnected'}

# Every archive read walks the whole clips tree and stats each file, and a single page
# load does it twice. The detection pipeline writes new clips outside this process, so
# explicit invalidation alone cannot keep a cache honest -- hence a short TTL. New
# recordings therefore appear within this many seconds, which is well inside what anyone
# notices, while repeat reads within a burst become free.
RECORDINGS_CACHE_TTL = 3.0

# The monitor page polls every 2 s, so its recent-clips panel would outlive the scan
# cache on every other poll and walk the whole NFS archive about every 4 s for as long
# as the page stays open. It keeps its five clips this long instead, and takes a fresher
# list whenever some other request has just paid for a scan.
RECENT_CLIPS_TTL = 30.0

# Clips whose dogs' names are remembered (WebServer._pets_named).
PET_NAMES_KEPT = 5000

# Static assets live next to this module and are served straight from the git
# checkout (production runs an editable install), so a deploy is just `git pull`.
STATIC_DIR = Path(__file__).parent / 'static'


def _compute_asset_version(static_dir: Path) -> str:
    """Content hash of every static asset, used to bust far-future caches.

    Hashing content rather than mtime matters here: `git pull` rewrites mtimes on
    every deploy, which would invalidate the cache even when nothing changed.
    """
    h = hashlib.sha256()
    if static_dir.is_dir():
        for path in sorted(static_dir.rglob('*')):
            if path.is_file():
                h.update(path.relative_to(static_dir).as_posix().encode())
                h.update(path.read_bytes())
    return h.hexdigest()[:12]


@web.middleware
async def _static_cache_middleware(request, handler):
    """Far-future cache for versioned asset URLs, revalidate for unversioned ones.

    Key frames are revalidated too. A reanalysis writes the new ones under the
    old names, and without a header a browser guesses how long to keep an
    image from its age, so a week-old clip showed the previous run's frames
    for most of a day.
    """
    response = await handler(request)
    if request.path.startswith('/clips/') and request.path.lower().endswith('.jpg'):
        response.headers['Cache-Control'] = 'no-cache'
    elif request.path.startswith('/static/'):
        try:
            if request.query.get('v'):
                response.headers['Cache-Control'] = 'public, max-age=31536000, immutable'
            else:
                response.headers['Cache-Control'] = 'no-cache'
        except (AttributeError, TypeError):
            pass
    return response


# --- Pre-compiled regex patterns for /api/logs (compiled once at import) ---
# HTTP access-log noise we always want to exclude.
_HTTP_EXCLUDE_PATTERNS = [
    r'GET /', r'POST /', r'DELETE /', r'PUT /',
    r'HTTP/\d', r'\d{3} \d+ bytes', r'aiohttp',
]

# Level and logger prefix the app puts on every line: the current
# 'LEVEL name: message' form and the older 'LEVEL:name:message' form (journal
# entries written before the app tagged stderr lines with a syslog priority
# carry the old form and are all priority 6). Type filters run on the message
# *body* only: the logger name 'animaltracker.*' would otherwise satisfy the
# 'track' pattern on every single line.
_APP_LINE_RE = re.compile(
    r'^(?P<level>DEBUG|INFO|WARNING|ERROR|CRITICAL)'
    r'(?::(?P<logger_old>[A-Za-z_][\w.]*):|\s(?P<logger>[A-Za-z_][\w.]*):\s?)'
)
# The same prefix as a PCRE fragment for `journalctl --grep`. Possessive (?+):
# once the prefix is consumed the body search cannot backtrack into it, so
# 'track' cannot match inside 'animaltracker'.
_JOURNAL_PREFIX_PCRE = r'^(?:(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)(?::[\w.]+:| [\w.]+: ?))?+'
# Timestamped app-log file line: '[2026-09-09 06:19:31,477] LEVEL name: message'.
_FILE_LINE_RE = re.compile(r'^\[[^\]]*\]\s+(?=(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\s)')
_LEVEL_NAME_TO_KEY = {
    'DEBUG': 'debug', 'INFO': 'info', 'WARNING': 'warning',
    'ERROR': 'error', 'CRITICAL': 'error',
}

_LOG_TYPE_FILTERS_RAW = {
    'all': None,
    'no-http': {'exclude': _HTTP_EXCLUDE_PATTERNS},
    'realtime': {
        'include': [r'\[REALTIME\]', r'raw detections'],
        'exclude': _HTTP_EXCLUDE_PATTERNS,
    },
    'detection': {
        'include': [r'detect', r'species', r'confidence', r'infer', r'YOLO', r'SpeciesNet', r'\[REALTIME\]'],
        'loggers': ['animaltracker.detector'],
        'exclude': _HTTP_EXCLUDE_PATTERNS,
    },
    'tracking': {
        # Word-bounded so 'track' cannot match inside a path such as
        # /opt/speciesnet/animaltracker/storage/... in the body.
        'include': [r'\btrack(?:s|ed|er|ers|ing)?\b', r'ByteTrack', r'lost_buffer',
                    r'\bmerg(?:e|ed|es|ing)\b'],
        'loggers': ['animaltracker.tracker'],
        'exclude': _HTTP_EXCLUDE_PATTERNS,
    },
    'ptz': {
        'include': [r'ptz', r'\[MOVE', r'\[MODE_CHANGE', r'\[TRACKING', r'\[COORD', r'\[OFFSET',
                    r'patrol', r'preset'],
        'loggers': ['ptz.decisions', 'animaltracker.ptz_tracker', 'animaltracker.onvif_client',
                    'animaltracker.ptz_calibration', 'animaltracker.ptz_visual_calibration'],
        'exclude': _HTTP_EXCLUDE_PATTERNS,
    },
    'events': {
        'include': [r'event', r'started tracking', r'closed', r'clip at'],
        'exclude': _HTTP_EXCLUDE_PATTERNS,
    },
    'clips': {
        'include': [r'clip', r'recording', r'write_clip', r'storage', r'\.mp4'],
        'loggers': ['animaltracker.storage', 'animaltracker.clip_buffer'],
        'exclude': _HTTP_EXCLUDE_PATTERNS,
    },
    'errors': {
        # By level first (an ERROR line's body rarely says "error"), then the
        # words, which also catch FFmpeg/OpenCV lines that carry no level.
        'levels': ['error', 'warning'],
        'include': [r'error', r'warning', r'failed', r'exception', r'traceback'],
        'exclude': _HTTP_EXCLUDE_PATTERNS,
    },
}

_LOG_TYPE_FILTERS_COMPILED = {}
for _name, _cfg in _LOG_TYPE_FILTERS_RAW.items():
    if _cfg is None:
        _LOG_TYPE_FILTERS_COMPILED[_name] = None
        continue
    _LOG_TYPE_FILTERS_COMPILED[_name] = {
        'include': [re.compile(p, re.IGNORECASE) for p in _cfg.get('include', [])] or None,
        'exclude': [re.compile(p, re.IGNORECASE) for p in _cfg.get('exclude', [])] or None,
        'loggers': frozenset(_cfg.get('loggers', [])),
        'levels': frozenset(_cfg.get('levels', [])),
    }

# journalctl --grep for the level filter. Not -p: entries from before the
# app tagged stderr lines with a priority are all priority 6, so the level
# has to come from the prefix. systemd's own failure notices carry no prefix.
_SYSTEMD_FAILURE_PCRE = r'Main process exited|Failed with result'
_LEVEL_GREP = {
    'error': r'^(?:ERROR|CRITICAL)[: ]|' + _SYSTEMD_FAILURE_PCRE,
    'warning': r'^(?:WARNING|ERROR|CRITICAL)[: ]|' + _SYSTEMD_FAILURE_PCRE,
}

# The most journal entries a custom time range reads, newest first. Without a
# cap a range of a few days was read whole, and again every 5 s while the
# Monitor stayed open on it.
CUSTOM_RANGE_MAX_ENTRIES = 20000

# Timestamp parsers used by file-log fallback.
_TS_FULL_RE = re.compile(r'(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})')
_TS_TIME_RE = re.compile(r'(\d{2}:\d{2}:\d{2})')


def _classify_log_line(text, priority=None):
    """Split one log line into ``(level, logger, body)``.

    ``level`` is debug/info/warning/error. It comes from the app's own prefix
    when the line has one -- the truth for journal entries whose priority
    predates the prefix -- and otherwise from the journal ``priority``
    (systemd's own notices, FFmpeg/OpenCV lines written straight to stderr).
    For file lines without a prefix the old keyword heuristic applies.
    ``logger`` is '' for lines without a prefix; ``body`` has the prefix (and
    a file line's timestamp) removed.
    """
    if text.startswith('['):
        m = _FILE_LINE_RE.match(text)
        if m:
            text = text[m.end():]
    m = _APP_LINE_RE.match(text)
    if m:
        return (
            _LEVEL_NAME_TO_KEY[m.group('level')],
            m.group('logger') or m.group('logger_old') or '',
            text[m.end():],
        )
    if priority is not None:
        if priority <= 3:
            level = 'error'
        elif priority <= 4:
            level = 'warning'
        elif priority >= 7:
            level = 'debug'
        else:
            level = 'info'
    else:
        lower = text.lower()
        level = 'error' if 'error' in lower else ('warning' if 'warning' in lower else 'info')
    return level, '', text


def _matches_log_filter(message, filter_type, logger='', level='info'):
    """Apply the type filter to one line.

    ``message`` is the body without the app's level/logger prefix, ``logger``
    the prefix's logger name ('' when there was none) and ``level`` the
    debug/info/warning/error key from :func:`_classify_log_line`.
    """
    cfg = _LOG_TYPE_FILTERS_COMPILED.get(filter_type)
    if cfg is None:
        return True
    excludes = cfg.get('exclude')
    if excludes:
        for pat in excludes:
            if pat.search(message):
                return False
    includes = cfg.get('include')
    if includes is None and not cfg['loggers'] and not cfg['levels']:
        # Only excludes defined -> pass everything not excluded.
        return True
    if logger and logger in cfg['loggers']:
        return True
    if level in cfg['levels']:
        return True
    for pat in includes or ():
        if pat.search(message):
            return True
    return False


def _journal_grep_pattern(log_type, level):
    """PCRE for ``journalctl --grep`` admitting every entry the Python filters
    could accept (a superset), so the journal does the bulk of the filtering
    and ``-n`` counts matching entries rather than the noise around them.

    A sparse type (tracking lines from one event a day) used to be crowded
    out: ``-n 8000`` fetched the newest 8000 lines of the window *before*
    filtering, and on a busy day that was a few hours of [PERF] lines. When
    both a type and a level are set only the type is pushed down; the level
    is enforced in Python. Returns None when nothing useful can be pushed.
    """
    cfg = _LOG_TYPE_FILTERS_RAW.get(log_type)
    if cfg and (cfg.get('include') or cfg.get('loggers') or cfg.get('levels')):
        parts = []
        loggers = cfg.get('loggers') or []
        if loggers:
            alt = '|'.join(re.escape(name) for name in loggers)
            parts.append(r'^(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)[: ](?:%s)[: ]' % alt)
        levels = cfg.get('levels') or ()
        if levels:
            names = [n for n, k in _LEVEL_NAME_TO_KEY.items() if k in levels]
            parts.append(r'^(?:%s)[: ]' % '|'.join(names))
            parts.append(_SYSTEMD_FAILURE_PCRE)
        includes = cfg.get('include') or []
        if includes:
            parts.append(_JOURNAL_PREFIX_PCRE + r'.*?(?:%s)' % '|'.join('(?:%s)' % p for p in includes))
        return '|'.join(parts)
    return _LEVEL_GREP.get(level)


def _same_filesystem(a: Path, b: Path) -> bool:
    """Whether two paths live on one filesystem (raises OSError if either is missing)."""
    return _os.stat(a).st_dev == _os.stat(b).st_dev


# None is "could not be read". A zero would be a reading: the page cleared a
# critical disk alarm on one when the archive stopped answering.
_EMPTY_SYSTEM_STATS = {
    'cpu_percent': None, 'memory_percent': None, 'memory_used_gb': None, 'memory_total_gb': None,
    'disk_percent': None, 'disk_used_gb': None, 'disk_total_gb': None,
    'recording_disk': None, 'unsaved_recordings': {'count': 0, 'gb': 0},
}
_EMPTY_GPU_STATS = {
    'available': False, 'name': None, 'utilization': 0, 'memory_percent': 0,
    'memory_used_mb': 0, 'memory_total_mb': 0, 'temperature': 0, 'power_draw': 0, 'power_limit': 0,
}


POSTER_MAX_WIDTH = 1280
# A poster is cut to the video's own shape around the animal, so the player is
# filled and the animal is seen: a deer 6% of a 2688-px frame is a speck on a
# phone, under the play button. The box takes about POSTER_BOX_SHARE of the
# cut's width, and the cut is never under POSTER_MIN_SHARE of the frame's.
POSTER_BOX_SHARE = 0.35
POSTER_MIN_SHARE = 0.4


def poster_sighting(sidecar: Path, total_frames: int) -> Tuple[int, Optional[Tuple[float, float, float, float]]]:
    """The frame of a clip to show before it plays and the animal's box in it:
    the accepted sighting of an animal (not a person, ``animals_in_log``) with
    the best confidence for the size of its box, so a clear, close look beats
    a sure but distant one. Without a log, or a sighting in it, the middle of
    the clip and no box."""
    middle = max(0, total_frames // 2)
    try:
        with open(sidecar, encoding='utf-8') as f:
            entries = json.load(f).get('log_entries') or []
    except (OSError, ValueError, AttributeError):
        return middle, None
    best, best_box, best_score = None, None, 0.0
    for entry in animals_in_log(entries):
        try:
            x1, y1, x2, y2 = (float(v) for v in entry['bbox'][:4])
            score = float(entry.get('confidence') or 0) * max(0.0, (x2 - x1) * (y2 - y1)) ** 0.5
            frame_idx = int(entry['frame_idx'])
        except (KeyError, TypeError, ValueError):
            continue
        if score > best_score:
            best, best_box, best_score = frame_idx, (x1, y1, x2, y2), score
    if best is None:
        return middle, None
    return (min(best, total_frames - 1) if total_frames > 0 else best), best_box


def poster_crop(box: Optional[Tuple[float, float, float, float]], width: int, height: int) -> Tuple[int, int, int, int]:
    """The part of a ``width`` x ``height`` frame to show for an animal in
    ``box``: the frame's own shape, about POSTER_BOX_SHARE of it the animal,
    at least POSTER_MIN_SHARE of the frame, moved inside the frame rather than
    cut by its edge. The whole frame without a box.

    The animal sits a third of the way in from the side of the frame it was
    on, and a little above the middle: centred, it was under the player's
    play button, and lower down under its scrubber."""
    if not box or width <= 0 or height <= 0:
        return 0, 0, width, height
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    aspect = width / height
    crop_w = max(bw / POSTER_BOX_SHARE, bh / POSTER_BOX_SHARE * aspect, width * POSTER_MIN_SHARE)
    crop_w = min(float(width), crop_w)
    crop_h = min(float(height), crop_w / aspect)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    across = 1 / 3 if cx < width / 2 else 2 / 3
    left = min(max(0.0, cx - crop_w * across), width - crop_w)
    top = min(max(0.0, cy - crop_h * 0.4), height - crop_h)
    return int(round(left)), int(round(top)), int(round(left + crop_w)), int(round(top + crop_h))


def clip_poster_jpeg(clip_path: Path) -> Optional[bytes]:
    """The frame ``poster_sighting`` picks, cut by ``poster_crop`` and at most
    POSTER_MAX_WIDTH wide, as a JPEG; None if the clip cannot be read.
    Blocking."""
    cap = cv2.VideoCapture(str(clip_path))
    try:
        if not cap.isOpened():
            return None
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        index, box = poster_sighting(clip_path.with_suffix('.log.json'), total)
        if index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        height, width = frame.shape[:2]
        left, top, right, bottom = poster_crop(box, width, height)
        frame = frame[top:bottom, left:right]
        height, width = frame.shape[:2]
        if width > POSTER_MAX_WIDTH:
            frame = cv2.resize(frame, (POSTER_MAX_WIDTH, round(height * POSTER_MAX_WIDTH / width)),
                               interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return buf.tobytes() if ok else None
    except cv2.error as e:
        LOGGER.debug("Could not read a poster frame from %s: %s", clip_path, e)
        return None
    finally:
        cap.release()


class WebServer:
    def __init__(self, workers: Dict[str, 'StreamWorker'], storage_root: Path, logs_root: Path, port: int = 8080, config_path: Path = None, runtime = None,
                 analysis_registry=None, recovery=None, storage=None, yard=None):
        self.workers = workers
        self.storage_root = storage_root
        self.logs_root = logs_root
        # The pipeline's StorageManager, for the recordings it could not save
        # yet (``kept_recordings``); None without a pipeline.
        self.storage = storage
        self.port = port
        self.config_path = config_path
        self.runtime = runtime
        # The pipeline's record of clip analyses in flight and its recovery
        # sweeper (analysis_recovery.py); both None when the web server runs
        # without a pipeline, and every clip is then simply "unfinished".
        self.analysis_registry = analysis_registry
        self.recovery = recovery
        # The pipeline's YardKeeper, for whether it is at work; what it made is
        # read from the archive disk.
        self.yard = yard
        self.yard_reader = YardReader(storage_root)

        # Configure timezone from config (or auto-detect if not specified)
        configured_tz = None
        if runtime and hasattr(runtime, 'general') and hasattr(runtime.general, 'timezone'):
            configured_tz = runtime.general.timezone
        configure_timezone(configured_tz)
        LOGGER.info(f"Timezone configured: {TIMEZONE_DISPLAY}" + (f" (from config)" if configured_tz else " (auto-detected)"))

        # State file for persisting PTZ settings across restarts
        # Store in config directory alongside cameras.yml
        config_dir = config_path.parent if config_path else None
        self.state_file = config_dir / 'ptz_state.json' if config_dir else None
        # Track active reprocessing jobs: {clip_path: {'started': timestamp, 'clip_name': name}}
        self.reprocessing_jobs: Dict[str, dict] = {}
        # Per-camera PTZ dead-man timers: {camera_id: asyncio.Task}
        self._ptz_deadman: Dict[str, 'asyncio.Task'] = {}
        # Short-lived cache of the archive scan (see RECORDINGS_CACHE_TTL):
        # (generation, monotonic time the scan ended, clips). The generation
        # goes up with every change this process makes to the archive, so a
        # scan that was under way when a clip was deleted is never reused.
        self._scan_cache = None
        self._scan_generation = 0
        self._generation_lock = threading.Lock()
        self._scan_lock = threading.Lock()      # held for the length of a scan
        self._shared_scan = None       # (generation, future) the request handlers await
        self._recent_clips = None      # the monitor's five newest, in the same form
        self._pet_names: Dict[str, tuple] = {}     # clip path -> (sidecar's version, dogs named in it)
        self.asset_version = _compute_asset_version(STATIC_DIR)
        LOGGER.info("Static asset version: %s", self.asset_version)
        self.app = web.Application(middlewares=[self._same_origin_middleware, _static_cache_middleware])
        # Every path the server-rendered pages once answered sends its
        # bookmark, query string intact, into the client-side app below.
        self.app.router.add_get('/', self.handle_root_redirect)
        self.app.router.add_get('/live', self._redirect_to('/app/live'))
        self.app.router.add_get('/recordings', self._redirect_to('/app/recordings'))
        self.app.router.add_get('/recording/{path:.*}', self.handle_recording_redirect)
        self.app.router.add_get('/monitor', self._redirect_to('/app/monitor'))
        self.app.router.add_get('/settings', self._redirect_to('/app/settings'))

        self.app.router.add_get('/snapshot/{camera_id}', self.handle_snapshot)
        self.app.router.add_get('/stream/{camera_id}', self.handle_stream)
        self.app.router.add_post('/save_clip/{camera_id}', self.handle_save_clip)
        self.app.router.add_post('/ptz/{camera_id}', self.handle_ptz)
        self.app.router.add_get('/ptz/{camera_id}/position', self.handle_ptz_position)
        self.app.router.add_get('/ptz/{camera_id}/mode', self.handle_ptz_mode)
        self.app.router.add_post('/ptz/{camera_id}/patrol', self.handle_ptz_patrol)
        self.app.router.add_post('/ptz/{camera_id}/track', self.handle_ptz_track)
        self.app.router.add_post('/ptz/{camera_id}/return_delay', self.handle_ptz_return_delay)
        self.app.router.add_get('/ptz/{camera_id}/presets', self.handle_ptz_presets)
        self.app.router.add_post('/ptz/{camera_id}/presets', self.handle_ptz_set_patrol_presets)
        self.app.router.add_post('/ptz/{camera_id}/goto_preset', self.handle_ptz_goto_preset)
        self.app.router.add_post('/ptz/{camera_id}/save_preset', self.handle_ptz_save_preset)
        self.app.router.add_post('/ptz/calibrate', self.handle_ptz_calibrate)
        self.app.router.add_post('/ptz/zoom-fov-calibrate', self.handle_zoom_fov_calibrate)
        self.app.router.add_get('/ptz/debug', self.handle_get_ptz_debug)
        self.app.router.add_post('/ptz/debug', self.handle_set_ptz_debug)
        self.app.router.add_delete('/recordings', self.handle_delete_recording)
        self.app.router.add_post('/recordings/bulk_delete', self.handle_bulk_delete)
        self.app.router.add_post('/recordings/reprocess', self.handle_reprocess)
        self.app.router.add_get('/recordings/log/{path:.*}', self.handle_get_processing_log)
        self.app.router.add_get('/api/monitor', self.handle_get_monitor_data)
        self.app.router.add_get('/api/logs', self.handle_get_logs)
        # Configuration editor behind /app/settings: the file is the source of
        # truth, saves are validated + backed up, restart-only fields are
        # reported as pending. See configstore.py.
        self.app.router.add_get('/api/config', self.handle_get_config)
        self.app.router.add_post('/api/config', self.handle_save_config)
        self.app.router.add_post('/api/config/probe', self.handle_probe_camera)
        self.app.router.add_post('/api/system/restart', self.handle_restart)
        self.app.router.add_post('/api/secrets', self.handle_set_secret)

        # The client-side app (static/): one shell for every /app path, so a
        # deep link works, and the JSON API below is everything it talks to.
        self.app.router.add_get('/app', self.handle_app_shell)
        self.app.router.add_get('/app/{tail:.*}', self.handle_app_shell)

        # JSON API for the front-end
        self.app.router.add_get('/api/recordings', self.handle_recordings_api)
        self.app.router.add_get('/api/recordings/neighbors', self.handle_neighbors_api)
        self.app.router.add_get('/api/clip/{path:.*}', self.handle_clip_api)
        self.app.router.add_get('/api/poster/{path:.*}', self.handle_clip_poster)
        self.app.router.add_get('/api/cameras', self.handle_cameras_api)

        # The yard page: what yard.py prepared, under the archive's names
        self.app.router.add_get('/api/yard', self.handle_yard_api)
        self.app.router.add_get('/api/yard/{camera}/{view}', self.handle_yard_view_api)
        self.app.router.add_get('/yard/{camera}/{folder}/{name}', self.handle_yard_file)

        # Calendar API endpoints
        self.app.router.add_get('/api/recordings/calendar', self.handle_calendar_api)
        self.app.router.add_get('/api/recordings/day/{date}', self.handle_day_api)
        
        # Front-end assets (stylesheet, modules, icon sprite)
        STATIC_DIR.mkdir(parents=True, exist_ok=True)
        self.app.router.add_static('/static', STATIC_DIR)

        # Serve clips directory statically
        clips_path = self.storage_root / 'clips'
        # Ensure it exists so static route doesn't fail on startup
        clips_path.mkdir(parents=True, exist_ok=True)
        self.app.router.add_static('/clips', clips_path, show_index=True)

    def _own_hosts(self, request) -> list:
        """Every host name this server may be reached by, for one request."""
        hosts = [request.headers.get('Host', '')]
        # A reverse proxy may put its own address in Host. Another site cannot
        # send this header: the browser would ask permission first, and the
        # server never grants it.
        hosts.extend(request.headers.get('X-Forwarded-Host', '').split(','))
        notification = getattr(getattr(self.runtime, 'general', None), 'notification', None)
        base_url = getattr(notification, 'web_base_url', None)
        if base_url:
            try:
                hosts.append(urlsplit(str(base_url)).netloc)
            except ValueError:
                pass
        return [host.strip() for host in hosts if host.strip()]

    def _is_own_origin(self, origin: str, request) -> bool:
        """Whether an ``Origin`` header names this server.

        An origin always says its port (a missing one is the scheme's
        default). A Host header may have lost it to a proxy, so a host
        without a port matches on the name alone.
        """
        try:
            url = urlsplit(origin)
            name, port = url.hostname, url.port or {'http': 80, 'https': 443}.get(url.scheme)
        except ValueError:
            return False
        if not name:
            return False            # "null": a sandboxed frame or a local file
        for host in self._own_hosts(request):
            try:
                own = urlsplit('//' + host)
                if own.hostname == name and own.port in (None, port):
                    return True
            except ValueError:
                continue
        return False

    @web.middleware
    async def _same_origin_middleware(self, request, handler):
        """Refuse a request that changes something when another site sent it.

        There is no login, and a browser lets any page send a plain POST to
        any address: a page open on the same network could delete clips,
        change the settings or restart the service. Browsers say where such a
        request came from. Scripts and curl say nothing and stay allowed.
        """
        if request.method in ('GET', 'HEAD', 'OPTIONS'):
            return await handler(request)
        site = request.headers.get('Sec-Fetch-Site', '').strip().lower()
        origin = request.headers.get('Origin')
        if site in ('same-origin', 'none'):
            allowed = True
        elif site == 'cross-site':
            allowed = False
        else:
            # Browsers leave Sec-Fetch-Site out on a plain-http LAN address.
            allowed = origin is None or self._is_own_origin(origin.strip(), request)
        if allowed:
            return await handler(request)
        LOGGER.warning("Refused %s %s: it came from another site (origin %r)",
                       request.method, request.path, origin)
        return web.json_response(
            {'error': 'This request came from another site, so it was refused.'}, status=403)

    async def handle_root_redirect(self, request):
        """The root lands in the app's archive."""
        raise web.HTTPFound('/app/recordings')

    @staticmethod
    def _redirect_to(target: str):
        """A handler that sends an old page path to `target`, query intact.

        The pages that lived at /live, /recordings, /monitor and /settings are
        gone; their query strings were the only thing anyone bookmarked, and
        the app reads the same parameters, so nothing saved is lost.
        """
        async def handler(request):
            qs = request.query_string
            raise web.HTTPFound(target + ('?' + qs if qs else ''))
        return handler

    async def handle_recording_redirect(self, request):
        """/recording/<path> was the clip page; the app's is /app/clips/<path>.

        match_info arrives decoded, so the path is re-encoded per segment.
        """
        rel_path = request.match_info.get('path', '')
        raise web.HTTPFound('/app/clips/' + quote(rel_path, safe='/'))

    def _cancel_ptz_deadman(self, camera_id: str) -> None:
        """Cancel any pending auto-stop for this camera."""
        task = self._ptz_deadman.pop(camera_id, None)
        if task is not None and not task.done():
            task.cancel()

    def _arm_ptz_deadman(self, camera_id: str, worker) -> None:
        """(Re)arm the auto-stop watchdog for a camera that was just told to move."""
        self._cancel_ptz_deadman(camera_id)

        async def _auto_stop():
            try:
                await asyncio.sleep(PTZ_DEADMAN_SECONDS)
            except asyncio.CancelledError:
                return
            try:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    None, worker.onvif_client.ptz_stop, worker.onvif_profile_token
                )
                LOGGER.warning(
                    "PTZ dead-man stopped %s after %.0fs with no follow-up command "
                    "(a 'stop' was probably lost)",
                    camera_id, PTZ_DEADMAN_SECONDS,
                )
            except Exception as e:
                LOGGER.error("PTZ dead-man stop failed for %s: %s", camera_id, e, exc_info=True)
            finally:
                self._ptz_deadman.pop(camera_id, None)

        self._ptz_deadman[camera_id] = asyncio.create_task(_auto_stop())

    async def handle_ptz(self, request):
        camera_id = request.match_info['camera_id']
        worker = self.workers.get(camera_id)
        
        if not worker or not worker.onvif_client or not worker.onvif_profile_token:
            return web.Response(status=400, text="Camera not found or ONVIF not configured")
            
        try:
            data = await request.json()
            action = data.get('action')
            
            loop = asyncio.get_running_loop()
            
            if action == 'move':
                pan = float(data.get('pan', 0.0))
                tilt = float(data.get('tilt', 0.0))
                zoom = float(data.get('zoom', 0.0))
                await loop.run_in_executor(
                    None, 
                    worker.onvif_client.ptz_move, 
                    worker.onvif_profile_token, 
                    pan, tilt, zoom
                )
                # Motion is now continuous; guarantee it ends even if the stop never arrives.
                self._arm_ptz_deadman(camera_id, worker)
            elif action == 'stop':
                self._cancel_ptz_deadman(camera_id)
                await loop.run_in_executor(
                    None, 
                    worker.onvif_client.ptz_stop, 
                    worker.onvif_profile_token
                )
            else:
                return web.Response(status=400, text="Invalid action")
                
            return web.Response(text="OK")
        except Exception as e:
            LOGGER.error(f"PTZ error: {e}", exc_info=True)
            return web.Response(status=500, text=str(e))

    async def handle_ptz_position(self, request):
        """Get current PTZ position for a camera."""
        camera_id = request.match_info['camera_id']
        worker = self.workers.get(camera_id)
        
        if not worker or not worker.onvif_client or not worker.onvif_profile_token:
            return web.Response(status=400, text="Camera not found or ONVIF not configured")
            
        try:
            loop = asyncio.get_running_loop()
            position = await loop.run_in_executor(
                None,
                worker.onvif_client.ptz_get_position,
                worker.onvif_profile_token
            )
            return web.json_response(position)
        except Exception as e:
            LOGGER.error(f"PTZ position error: {e}", exc_info=True)
            return web.Response(status=500, text=str(e))

    async def handle_ptz_mode(self, request):
        """Get current PTZ tracking mode for a camera."""
        camera_id = request.match_info['camera_id']
        worker = self.workers.get(camera_id)
        
        if not worker:
            return web.Response(status=400, text="Camera not found")
        
        # Find if this camera has a PTZ tracker
        tracker = getattr(worker, 'ptz_tracker', None)
        if not tracker:
            return web.json_response({
                'mode': 'idle',
                'patrol_enabled': False,
                'track_enabled': False,
                'patrol_return_delay': 5.0
            })
        
        import time
        now = time.time()
        last_detection_age = now - tracker._last_detection_time if tracker._last_detection_time > 0 else None
        last_update_age = now - tracker._last_update if tracker._last_update > 0 else None

        return web.json_response({
            'mode': tracker._mode.value if hasattr(tracker._mode, 'value') else str(tracker._mode),
            'patrol_enabled': tracker.is_patrol_enabled(),
            'track_enabled': tracker.is_track_enabled(),
            'patrol_return_delay': tracker.patrol_return_delay,
            # Debug info
            'debug': {
                'last_detection_age_seconds': round(last_detection_age, 1) if last_detection_age else None,
                'last_update_age_seconds': round(last_update_age, 1) if last_update_age else None,
                'patrol_presets': tracker.patrol_presets,
                'preset_tokens': tracker._preset_tokens,
                'current_preset_index': tracker._current_preset_index,
                'patrol_active': tracker._patrol_active,
                'track_active': tracker._track_active,
                'last_tracked_species': tracker._last_tracked_species,
                'last_detection_source': tracker._last_detection_source,
            }
        })

    async def handle_ptz_patrol(self, request):
        """Toggle patrol mode for a camera's PTZ tracker."""
        camera_id = request.match_info['camera_id']
        worker = self.workers.get(camera_id)
        
        if not worker:
            return web.Response(status=400, text="Camera not found")
        
        try:
            data = await request.json()
            enabled = data.get('enabled', True)
            
            tracker = getattr(worker, 'ptz_tracker', None)
            if not tracker:
                return web.json_response({'error': 'No PTZ tracker configured for this camera'}, status=400)
            
            # Off the event loop: this takes the tracker's lock, which an
            # update may hold for the length of an ONVIF request, and sends
            # the camera to a preset or stops it itself.
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, tracker.set_patrol_enabled, enabled)
            
            # Persist the state
            self._update_ptz_state(camera_id, patrol_enabled=enabled)
            
            return web.json_response({
                'success': True,
                'patrol_enabled': tracker.is_patrol_enabled(),
                'track_enabled': tracker.is_track_enabled(),
                'mode': tracker._mode.value
            })
            
        except Exception as e:
            LOGGER.error(f"PTZ patrol toggle error: {e}", exc_info=True)
            return web.Response(status=500, text=str(e))

    async def handle_ptz_track(self, request):
        """Toggle object tracking for a camera's PTZ tracker."""
        camera_id = request.match_info['camera_id']
        worker = self.workers.get(camera_id)
        
        if not worker:
            return web.Response(status=400, text="Camera not found")
        
        try:
            data = await request.json()
            enabled = data.get('enabled', True)
            
            tracker = getattr(worker, 'ptz_tracker', None)
            if not tracker:
                return web.json_response({'error': 'No PTZ tracker configured for this camera'}, status=400)
            
            # Off the event loop, like the patrol toggle: it takes the
            # tracker's lock and may stop the camera.
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, tracker.set_track_enabled, enabled)
            
            # Persist the state
            self._update_ptz_state(camera_id, track_enabled=enabled)
            
            return web.json_response({
                'success': True,
                'patrol_enabled': tracker.is_patrol_enabled(),
                'track_enabled': tracker.is_track_enabled(),
                'mode': tracker._mode.value
            })
            
        except Exception as e:
            LOGGER.error(f"PTZ track toggle error: {e}", exc_info=True)
            return web.Response(status=500, text=str(e))

    async def handle_ptz_return_delay(self, request):
        """Set patrol return delay for a camera's PTZ tracker."""
        camera_id = request.match_info['camera_id']
        worker = self.workers.get(camera_id)
        
        if not worker:
            return web.Response(status=400, text="Camera not found")
        
        try:
            data = await request.json()
            delay = float(data.get('delay', 3.0))
            
            # Clamp to valid range
            delay = max(0.5, min(30.0, delay))
            
            tracker = getattr(worker, 'ptz_tracker', None)
            if not tracker:
                return web.json_response({'error': 'No PTZ tracker configured for this camera'}, status=400)
            
            tracker.patrol_return_delay = delay
            
            # Persist the state
            self._update_ptz_state(camera_id, patrol_return_delay=delay)
            
            LOGGER.info(f"PTZ return delay set to {delay}s for camera {camera_id}")
            
            return web.json_response({
                'success': True,
                'patrol_return_delay': delay
            })
            
        except Exception as e:
            LOGGER.error(f"PTZ return delay error: {e}", exc_info=True)
            return web.Response(status=500, text=str(e))

    async def handle_ptz_presets(self, request):
        """Get available PTZ presets for a camera."""
        camera_id = request.match_info['camera_id']
        worker = self.workers.get(camera_id)
        
        if not worker or not worker.onvif_client or not worker.onvif_profile_token:
            return web.json_response({'presets': [], 'error': 'Camera not found or ONVIF not configured'})
        
        try:
            loop = asyncio.get_running_loop()
            presets = await loop.run_in_executor(
                None,
                worker.onvif_client.ptz_get_presets,
                worker.onvif_profile_token
            )
            
            # Get current patrol presets from tracker
            tracker = getattr(worker, 'ptz_tracker', None)
            active_presets = []
            if tracker:
                active_presets = list(tracker._preset_tokens) if tracker._preset_tokens else []
            
            return web.json_response({
                'presets': presets,
                'active_patrol_presets': active_presets
            })
            
        except Exception as e:
            LOGGER.error(f"PTZ presets error: {e}", exc_info=True)
            return web.json_response({'presets': [], 'error': str(e)})

    async def handle_ptz_set_patrol_presets(self, request):
        """Set which presets to use for patrol mode."""
        camera_id = request.match_info['camera_id']
        worker = self.workers.get(camera_id)
        
        if not worker:
            return web.Response(status=400, text="Camera not found")
        
        try:
            data = await request.json()
            preset_tokens = data.get('presets', [])
            
            tracker = getattr(worker, 'ptz_tracker', None)
            if not tracker:
                return web.json_response({'error': 'No PTZ tracker configured for this camera'}, status=400)
            
            # Update the patrol presets
            tracker.patrol_presets = preset_tokens
            tracker._preset_tokens = preset_tokens
            tracker._current_preset_index = 0
            
            # Persist the state
            self._update_ptz_state(camera_id, patrol_presets=preset_tokens)
            
            if preset_tokens:
                LOGGER.info(f"Updated patrol presets for {camera_id}: {preset_tokens}")
                # Go to first preset if patrol is active
                from .ptz_tracker import PTZMode
                if tracker._mode == PTZMode.PATROL:
                    tracker._goto_current_preset()
            else:
                LOGGER.info(f"Cleared patrol presets for {camera_id}, using continuous sweep")
            
            return web.json_response({
                'success': True,
                'presets': preset_tokens
            })
            
        except Exception as e:
            LOGGER.error(f"PTZ set patrol presets error: {e}", exc_info=True)
            return web.Response(status=500, text=str(e))

    async def handle_ptz_goto_preset(self, request):
        """Move camera to a specific preset."""
        camera_id = request.match_info['camera_id']
        worker = self.workers.get(camera_id)
        
        if not worker or not worker.onvif_client or not worker.onvif_profile_token:
            return web.Response(status=400, text="Camera not found or ONVIF not configured")
        
        try:
            data = await request.json()
            # ``token`` is what the app sent from the day it replaced the
            # server-rendered page (20e3343), which had sent ``preset_token``:
            # every recall answered 400. The app sends ``preset_token`` now;
            # both are read, so a tab still running the old script works too.
            preset_token = data.get('preset_token') or data.get('token')
            
            if not preset_token:
                return web.Response(status=400, text="Missing preset_token")
            
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None,
                worker.onvif_client.ptz_goto_preset,
                worker.onvif_profile_token,
                preset_token,
                0.5  # speed
            )
            
            LOGGER.info(f"Moving {camera_id} to preset {preset_token}")
            return web.json_response({'success': True})
            
        except Exception as e:
            LOGGER.error(f"PTZ goto preset error: {e}", exc_info=True)
            return web.Response(status=500, text=str(e))

    async def handle_ptz_save_preset(self, request):
        """Save current PTZ position as a preset."""
        camera_id = request.match_info['camera_id']
        worker = self.workers.get(camera_id)
        
        if not worker or not worker.onvif_client or not worker.onvif_profile_token:
            return web.Response(status=400, text="Camera not found or ONVIF not configured")
        
        try:
            data = await request.json()
            preset_name = data.get('name', '').strip()
            
            if not preset_name:
                return web.Response(status=400, text="Missing preset name")
            
            loop = asyncio.get_running_loop()
            preset_token = await loop.run_in_executor(
                None,
                worker.onvif_client.ptz_set_preset,
                worker.onvif_profile_token,
                preset_name,
                None  # Create new preset
            )
            
            LOGGER.info(f"Saved preset '{preset_name}' for {camera_id} with token {preset_token}")
            return web.json_response({
                'success': True,
                'token': preset_token,
                'name': preset_name
            })
            
        except Exception as e:
            LOGGER.error(f"PTZ save preset error: {e}", exc_info=True)
            return web.Response(status=500, text=str(e))

    async def handle_ptz_calibrate(self, request):
        """Run PTZ visual auto-calibration between wide and zoom cameras."""
        from .ptz_visual_calibration import run_visual_calibration
        
        try:
            data = await request.json()
            wide_camera_id = data.get('wide_camera_id')
            zoom_camera_id = data.get('zoom_camera_id')
            grid_size = int(data.get('grid_size', 3))
            
            wide_worker = self.workers.get(wide_camera_id)
            zoom_worker = self.workers.get(zoom_camera_id)
            
            if not wide_worker:
                return web.json_response({'error': f'Wide camera {wide_camera_id} not found'}, status=400)
            if not zoom_worker:
                return web.json_response({'error': f'Zoom camera {zoom_camera_id} not found'}, status=400)
            
            # Run visual calibration
            result = await run_visual_calibration(
                wide_worker=wide_worker,
                zoom_worker=zoom_worker,
                grid_size=grid_size
            )
            
            return web.json_response(result)
            
        except Exception as e:
            LOGGER.exception("PTZ calibration error: %s", e)
            return web.json_response({'error': str(e)}, status=500)

    async def handle_zoom_fov_calibrate(self, request):
        """Run zoom FOV calibration to map what area of wide cam is visible at each zoom level."""
        from .ptz_calibration import ZoomFOVCalibrator
        import json
        from pathlib import Path

        try:
            data = await request.json()
            wide_camera_id = data.get('wide_camera_id')
            zoom_camera_id = data.get('zoom_camera_id')
            zoom_levels_str = data.get('zoom_levels', '0.0,0.5,1.0')
            settle_time = float(data.get('settle_time', 2.0))

            zoom_levels = [float(x.strip()) for x in zoom_levels_str.split(',')]

            wide_worker = self.workers.get(wide_camera_id)
            zoom_worker = self.workers.get(zoom_camera_id)

            if not wide_worker:
                return web.json_response({'error': f'Wide camera {wide_camera_id} not found'}, status=400)
            if not zoom_worker:
                return web.json_response({'error': f'Zoom camera {zoom_camera_id} not found'}, status=400)

            if not zoom_worker.onvif_client:
                return web.json_response({'error': 'Zoom camera has no ONVIF client'}, status=400)

            if not zoom_worker.onvif_profile_token:
                return web.json_response({'error': 'Zoom camera has no ONVIF profile token'}, status=400)

            if wide_worker.latest_frame is None:
                return web.json_response({'error': 'Wide camera has no frames - is it streaming?'}, status=400)

            if zoom_worker.latest_frame is None:
                return web.json_response({'error': 'Zoom camera has no frames - is it streaming?'}, status=400)

            # Create calibrator
            calibrator = ZoomFOVCalibrator(
                onvif_client=zoom_worker.onvif_client,
                profile_token=zoom_worker.onvif_profile_token,
            )

            # Track frame timestamps to ensure we get fresh frames after zoom changes
            import time as time_module

            def get_fresh_frame(worker, max_wait=3.0):
                """Wait for a fresh frame that's newer than when this function was called."""
                start_time = time_module.time()
                initial_ts = worker.latest_detection_ts

                # Wait for a frame with a newer timestamp
                while time_module.time() - start_time < max_wait:
                    if worker.latest_detection_ts > initial_ts and worker.latest_frame is not None:
                        LOGGER.debug("Got fresh frame: ts=%.3f (was %.3f)",
                                    worker.latest_detection_ts, initial_ts)
                        return worker.latest_frame.copy()
                    time_module.sleep(0.1)

                # Fallback to current frame if no new frame arrived
                LOGGER.warning("Timeout waiting for fresh frame from %s (waited %.1fs)",
                              worker.camera.id, max_wait)
                return worker.latest_frame.copy() if worker.latest_frame is not None else None

            def get_wide_frame():
                return get_fresh_frame(wide_worker)

            def get_zoom_frame():
                return get_fresh_frame(zoom_worker)

            # Calibration physically drives the PTZ and busy-waits for fresh frames at
            # each zoom level, so it runs for tens of seconds. Off the event loop it goes:
            # on the loop it stalls every MJPEG stream, every PTZ command and every request
            # for the whole run. The frame callbacks read worker.latest_frame, which the
            # capture threads keep updating, so they are safe to call from the executor.
            LOGGER.info(f"Starting zoom FOV calibration: wide={wide_camera_id}, zoom={zoom_camera_id}")
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                None,
                lambda: calibrator.calibrate_zoom_fov(
                    get_wide_frame=get_wide_frame,
                    get_zoom_frame=get_zoom_frame,
                    zoom_levels=zoom_levels,
                    settle_time=settle_time,
                ),
            )

            if result.error:
                return web.json_response({'error': result.error}, status=400)

            # Save to config directory
            output_path = Path(self.storage_root).parent / 'config' / 'zoom_fov_calibration.json'
            output_path.parent.mkdir(parents=True, exist_ok=True)

            with open(output_path, 'w') as f:
                json.dump(result.to_dict(), f, indent=2)

            # Format results for response
            points_info = []
            for p in result.points:
                points_info.append({
                    'zoom_level': p.zoom_level,
                    'zoom_pct': f"{p.zoom_level * 100:.0f}%",
                    'fov_bounds': f"({p.x1:.2f}, {p.y1:.2f}) to ({p.x2:.2f}, {p.y2:.2f})",
                    'fov_size': f"{p.width * 100:.1f}% x {p.height * 100:.1f}%",
                    'confidence': p.confidence,
                })

            return web.json_response({
                'success': True,
                'message': f'Calibration complete. Saved to {output_path}',
                'wide_frame_size': f"{result.wide_frame_width}x{result.wide_frame_height}",
                'points': points_info,
            })

        except Exception as e:
            LOGGER.exception("Zoom FOV calibration error: %s", e)
            return web.json_response({'error': str(e)}, status=500)

    async def handle_get_ptz_debug(self, request):
        """Get current PTZ debug logging state."""
        import logging
        ptz_logger = logging.getLogger('ptz.decisions')
        # A logger's own level is NOTSET (0) until something sets it, and
        # 0 <= DEBUG, so checking .level reported "enabled" by default.
        is_enabled = ptz_logger.getEffectiveLevel() <= logging.DEBUG
        return web.json_response({'enabled': is_enabled})

    async def handle_set_ptz_debug(self, request):
        """Enable or disable PTZ debug logging."""
        import logging
        try:
            data = await request.json()
            enabled = data.get('enabled', False)

            ptz_logger = logging.getLogger('ptz.decisions')
            if enabled:
                ptz_logger.setLevel(logging.DEBUG)
                # Also ensure the root logger can show debug
                logging.getLogger('animaltracker.ptz_tracker').setLevel(logging.DEBUG)
                LOGGER.info("PTZ debug logging ENABLED")
            else:
                ptz_logger.setLevel(logging.INFO)
                # Back to inheriting from 'animaltracker' so a --debug run
                # keeps DEBUG for this module.
                logging.getLogger('animaltracker.ptz_tracker').setLevel(logging.NOTSET)
                LOGGER.info("PTZ debug logging DISABLED")

            return web.json_response({'enabled': enabled, 'success': True})
        except Exception as e:
            LOGGER.error(f"Error setting PTZ debug: {e}", exc_info=True)
            return web.json_response({'error': str(e)}, status=500)

    def _invalidate_scan_cache(self) -> None:
        """Drop the archive cache after a mutation this process performed.

        Never waits for a scan that is running (this is called on the event
        loop): the new generation is what keeps that scan's result out.
        """
        with self._generation_lock:
            self._scan_generation += 1

    def _unexpired(self, cached, ttl: float):
        """The clips of a cache entry that may still be used, else None."""
        if cached is None:
            return None
        generation, ended, clips = cached
        if generation != self._scan_generation or (_time.monotonic() - ended) >= ttl:
            return None
        return clips

    def _scan_recordings_cached(self):
        """TTL-cached archive scan. Blocks for the length of a scan: request
        handlers await ``_archive_clips`` instead.

        _scan_recordings itself stays uncached: it is the characterized primitive and
        callers that need guaranteed-fresh results (and the tests) use it directly.
        """
        clips = self._unexpired(self._scan_cache, RECORDINGS_CACHE_TTL)
        if clips is not None:
            return clips
        with self._scan_lock:
            # Whoever held the lock has usually just done this scan.
            clips = self._unexpired(self._scan_cache, RECORDINGS_CACHE_TTL)
            if clips is not None:
                return clips
            generation = self._scan_generation
            clips = self._scan_recordings()
            # Stamped when the scan ends: stamped when it began, a scan slower
            # than the TTL had expired before anyone could use it.
            self._scan_cache = (generation, _time.monotonic(), clips)
            return clips

    async def _archive_clips(self):
        """The archive for a request handler: every request waiting for a scan
        awaits the same one.

        Awaited on the loop rather than on the lock, so however many requests
        a page sends at once, they take one thread of the pool the camera
        reads run on. A request never gets a scan that began before the
        latest change this process had made when the request arrived.
        """
        wanted = self._scan_generation
        while True:
            clips = self._unexpired(self._scan_cache, RECORDINGS_CACHE_TTL)
            if clips is not None:
                return clips
            if self._shared_scan is None or self._shared_scan[1].done():
                self._shared_scan = (
                    self._scan_generation,
                    asyncio.get_running_loop().run_in_executor(None, self._scan_recordings_cached),
                )
            began, scan = self._shared_scan
            clips = await asyncio.shield(scan)
            if began >= wanted:
                return clips

    def _recent_clips_for_monitor(self):
        """The five newest clips, rescanned at most every RECENT_CLIPS_TTL."""
        kept = self._unexpired(self._recent_clips, RECENT_CLIPS_TTL)
        if kept is None or self._unexpired(self._scan_cache, RECORDINGS_CACHE_TTL) is not None:
            generation = self._scan_generation
            kept = self._scan_recordings_cached()[:5]
            self._recent_clips = (generation, _time.monotonic(), kept)
        return kept

    def _scan_recordings(self):
        clips_dir = self.storage_root / 'clips'
        if not clips_dir.exists():
            return []

        clips = []
        
        # 1. Check for manual clips in root
        with _os.scandir(clips_dir) as listing:
            root_entries = list(listing)
        for entry in root_entries:
            if not entry.name.endswith('.mp4'):
                continue
            clip_file = Path(entry.path)
            stat = self._stat_listed_clip(clip_file)
            if stat is None:
                continue
            rel_path = clip_file.relative_to(clips_dir)
            parts = clip_file.name.split('_')
            camera = manual_clip_camera(clip_file.name) or (parts[1] if len(parts) > 1 else 'unknown')
            
            clips.append({
                'path': str(rel_path),
                'camera': camera,
                'date': 'Manual',
                'filename': clip_file.name,
                'time': datetime.fromtimestamp(stat.st_mtime, tz=CENTRAL_TZ),
                'size': stat.st_size,
                'species': 'Manual clip',
                'raw_species': 'manual',
                'thumbnails': [],
                'unfinished': False,
            })

        # 2. Check for automated clips in subdirectories
        for cam_dir in root_entries:
            if not cam_dir.is_dir(): continue
            
            # Every level below the camera (handles year/month/day structure)
            for clip_file, listed_thumbs in self._listed_clips(cam_dir.path):
                stat = self._stat_listed_clip(clip_file)
                if stat is None:
                    continue
                rel_path = clip_file.relative_to(clips_dir)
                
                # Parse species from filename (format: timestamp_species.mp4)
                species_display, raw_species = self._parse_species_from_filename(clip_file.name)
                
                # Find associated thumbnails
                thumbnails = self._get_thumbnails_for_clip(clip_file, listed=listed_thumbs)

                # Still named by the real-time detector and without the
                # post-processor's sidecar: its analysis never finished.
                # Checked by exact path (see _get_thumbnails_for_clip on
                # stale NFS listings); a sidecar holding only PTZ decisions
                # is what a failed analysis leaves and does not count.
                unfinished = is_unclassified_clip(clip_file) and not has_analysis_sidecar(clip_file)

                when = clip_start_time(clip_file, stat)
                group = self._species_group(species_display, clip_file.name)
                clips.append({
                    'path': str(rel_path),
                    'camera': cam_dir.name,
                    'date': when.strftime('%Y-%m-%d'),
                    'filename': clip_file.name,
                    'time': when,
                    'size': stat.st_size,
                    'species': species_display,
                    'raw_species': raw_species,
                    'thumbnails': thumbnails,
                    'unfinished': unfinished,
                    **({'species_group': group} if group else {}),
                })

        # Sort by time descending
        clips.sort(key=_by_time, reverse=True)
        mark_sightings(clips)
        return clips

    def _listed_clips(self, directory):
        """``(clip, names of its thumbnails)`` for every mp4 below ``directory``.

        Each directory is listed once. The scan used to list a clip's
        directory again to find its thumbnails, so a day with 250 clips was
        listed 250 times: over NFS that was most of what a scan cost.
        """
        clips, subdirs, thumbs = [], [], {}
        try:
            with _os.scandir(directory) as listing:
                for entry in listing:
                    name = entry.name
                    if name.endswith('.mp4'):
                        clips.append(entry.path)
                    elif name.endswith('.jpg'):
                        # "<clip>_thumb_<species>.jpg". A clip's own name may
                        # contain "_thumb_", so the file is filed under every
                        # clip it could belong to.
                        at = name.find('_thumb_')
                        while at >= 0:
                            thumbs.setdefault(name[:at], []).append(name)
                            at = name.find('_thumb_', at + 1)
                    elif entry.is_dir(follow_symlinks=False):
                        subdirs.append(entry.path)
        except OSError as e:
            # One day that cannot be read must not take the archive with it.
            # Removed since its parent was listed, or not ours to read, is
            # ordinary; anything else is worth a line.
            ordinary = isinstance(e, (FileNotFoundError, PermissionError))
            LOGGER.log(logging.DEBUG if ordinary else logging.WARNING,
                       "Archive scan: could not list %s: %s", directory, e)
        for path in clips:
            clip_file = Path(path)
            yield clip_file, thumbs.get(clip_file.stem, [])
        for subdir in subdirs:
            yield from self._listed_clips(subdir)

    @staticmethod
    def _stat_listed_clip(clip_file: Path):
        """``stat()`` of a clip a directory listing named, or None if it is gone.

        A listing and the stat that follows it are two moments. Every finished
        analysis renames a clip and every false-positive cleanup deletes one,
        and on the NFS archive a listing can go on naming a file for a while
        after it has gone. The scan used to let that ``FileNotFoundError``
        out, which failed the whole archive: the list, the calendar and the
        day endpoints all answered 500 for one clip that was merely on its way
        to a new name. The clip is back, under that name, on the next scan.
        """
        try:
            return clip_file.stat()
        except OSError as e:
            LOGGER.debug("Skipping %s in the archive scan: %s", clip_file.name, e)
            return None

    def _get_thumbnails_for_clip(self, clip_path: Path, log_data: dict | None = None,
                                 listed: list | None = None) -> list:
        """Get all thumbnails associated with a clip file.

        Returns list of dicts with 'path' (relative to clips dir), 'species', 'url',
        and optionally 'track_index' for per-track thumbnails.

        Two sources are merged: the directory listing, and the ``thumbnails``
        the post-processor recorded in the clip's ``.log.json``, each checked
        by name. On the NFS archive a listing fetched between the clip rename
        and the sidecar writes can stay cached for good and hide files that
        open fine by path; the sidecar is what keeps those key frames visible.
        It is read here only when the listing shows nothing, so the archive
        scan stays cheap; ``_get_clip_detail`` passes the sidecar it loads anyway.
        ``listed`` is the clip's thumbnail names from a listing the caller has
        already made; without it the directory is listed here.
        """
        clip_dir = clip_path.parent
        found: Dict[str, Path] = {}
        if listed is None:
            listed = [p.name for p in clip_dir.glob(f"{clip_path.stem}_thumb_*.jpg")]
        for name in listed:
            found[name] = clip_dir / name

        if log_data is None and not found:
            log_data = self._read_sidecar(clip_path)
        for name in self._sidecar_thumbnail_names(log_data, clip_path):
            if name in found:
                continue
            candidate = clip_dir / name
            if candidate.is_file():
                found[name] = candidate

        thumbnails = [self._thumbnail_entry(path) for path in found.values()]
        # Sort by track_index if present, to maintain consistent order
        thumbnails.sort(key=lambda x: (x.get('track_index', 999), x['path']))
        return thumbnails

    def _read_sidecar(self, clip_path: Path) -> dict:
        """The clip's ``.log.json`` as a dict; ``{}`` when absent or unreadable."""
        log_path = clip_path.with_suffix('.log.json')
        if not log_path.exists():
            return {}
        try:
            with open(log_path, 'r') as f:
                data = json.load(f)
        except Exception as e:
            LOGGER.warning("Failed to load processing log: %s", e)
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _sidecar_thumbnail_names(log_data, clip_path: Path) -> list:
        """Thumbnail file names the sidecar lists for this clip.

        Entries are ``{"file": name}`` dicts. Only plain names of this clip's
        own thumbnails count: the sidecar is data read from disk, and after a
        rename without regeneration it still names the old stem.
        """
        if not isinstance(log_data, dict):
            return []
        entries = log_data.get('thumbnails')
        if not isinstance(entries, list):
            return []
        prefix = f"{clip_path.stem}_thumb_"
        names = []
        for entry in entries:
            name = entry.get('file') if isinstance(entry, dict) else None
            if not isinstance(name, str) or not name.startswith(prefix) or not name.endswith('.jpg'):
                continue
            if Path(name).name != name:
                continue
            names.append(name)
        return names

    def _thumbnail_entry(self, thumb_file: Path) -> dict:
        """The API's description of one thumbnail file, parsed from its name."""
        clips_dir = self.storage_root / 'clips'
        # Extract species from filename: {timestamp}_{species}_thumb_{specific_species}.jpg
        # or: {timestamp}_{species}_thumb_{specific_species}_t{track_idx}.jpg (new format)
        parts = thumb_file.stem.split("_thumb_")
        track_index = None

        if len(parts) >= 2:
            raw_species = parts[-1]

            # Check for track index suffix (e.g., "corvidae_t0" or "corvidae_t1")
            track_match = re.match(r'^(.+?)_t(\d+)$', raw_species)
            if track_match:
                raw_species = track_match.group(1)
                track_index = int(track_match.group(2))
            else:
                # Remove trailing legacy index numbers (e.g., "bird_1" -> "bird")
                raw_species = re.sub(r'_\d+$', '', raw_species)

            species = archive_name(raw_species)
            group = archive_name(family_label(raw_species))
        else:
            species = group = "Unknown"

        rel_path = thumb_file.relative_to(clips_dir)
        thumb_data = {
            'path': str(rel_path),
            'species': species,
            'url': f"/clips/{rel_path}"
        }
        if group != species:
            thumb_data['species_group'] = group
        if track_index is not None:
            thumb_data['track_index'] = track_index
        return thumb_data

    def _species_group(self, species_display: str, filename: str) -> Optional[str]:
        """The name of the family a clip's species belongs to, when it is another name.

        "Deer" for a White-tailed Deer. Clips were named by family alone until
        2026-12-11, and still are when the analysis cannot tell the species,
        so the species filter takes the family's name for all of them: a
        "Deer" chip or saved view keeps finding every deer.
        """
        stem, dot, extension = filename.rpartition('.')
        event, underscore, label = stem.partition('_')
        if not underscore:
            return None
        group = self._parse_species_from_filename(
            f"{event}_{family_label(label)}{dot}{extension}")[0]
        return group if group != species_display else None

    def _parse_species_from_filename(self, filename: str) -> tuple:
        """Extract clean species name from clip filename.
        
        Filename format: timestamp_species.mp4
        Example: 1766587074_bird_passeriformes_cardinalidae.mp4 -> ("Cardinal", "bird_passeriformes_cardinalidae")
        
        Returns:
            Tuple of (display_name, raw_species) where raw_species can be used for icon lookup
        """
        import re
        
        # Remove extension
        name = filename.rsplit('.', 1)[0]
        
        # Split by underscore, species is after the timestamp
        parts = name.split('_', 1)
        if len(parts) < 2:
            return ('Unknown', 'unknown')
        
        species_part = parts[1]
        
        # Handle complex SpeciesNet format with UUIDs and semicolons
        # Remove UUIDs (8-4-4-4-12 hex pattern)
        species_part = re.sub(r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}[;]*', '', species_part)
        
        # Split by + for multiple species
        species_list = []
        raw_species_list = []
        for part in species_part.split('+'):
            # Split by semicolons and get meaningful parts
            segments = [s.strip() for s in part.split(';') if s.strip()]
            
            # Get the raw species identifier (join all meaningful parts)
            raw_species = '_'.join(seg for seg in segments if seg.lower() not in ('no cv result', 'unknown', 'blank', 'empty', ''))
            
            if raw_species:
                raw_species_list.append(raw_species)
                # Use the common name mapping
                common_name = archive_name(raw_species)
                if common_name and common_name not in species_list:
                    species_list.append(common_name)
        
        if not species_list:
            return ('Unknown', 'unknown')
        
        # Deduplicate and join
        seen = set()
        unique = []
        for s in species_list:
            if s.lower() not in seen:
                seen.add(s.lower())
                unique.append(s)
        
        # Joined with a slash, never a comma: this string is also a filter
        # value, and the species filter separates its values with commas
        # (``species=Deer,Bird``). Joined with ", ", a clip labelled
        # "Bird, Mammal" produced a chip whose value split back into two
        # species, so clicking it selected every Bird and every Mammal clip
        # and excluded the very clips it was made from.
        display_name = SPECIES_DISPLAY_SEPARATOR.join(unique[:3])
        # Use first raw species for icon
        first_raw = raw_species_list[0] if raw_species_list else 'unknown'
        
        return (display_name, first_raw)

    def _build_calendar_data(self, clips: list) -> dict:
        """
        Group clips into hierarchical calendar structure.
        
        Returns dict with years -> months -> days structure plus filter options.
        """
        from collections import defaultdict
        
        # Nested defaultdict for year -> month -> day
        years_data = defaultdict(lambda: {'total': 0, 'months': defaultdict(lambda: {'total': 0, 'days': {}})})
        all_cameras = set()
        all_species = set()
        
        for clip in clips:
            clip_time = clip['time']
            year = clip_time.year
            month = clip_time.month
            day = clip_time.day
            camera = clip['camera']
            species = clip.get('species', 'Unknown')
            
            all_cameras.add(camera)
            # Handle comma-separated species
            for sp in species.split(', '):
                if sp and sp != 'Unknown':
                    all_species.add(sp)
            
            # Increment totals
            years_data[year]['total'] += 1
            years_data[year]['months'][month]['total'] += 1
            
            # Initialize or update day data
            day_key = day
            if day_key not in years_data[year]['months'][month]['days']:
                years_data[year]['months'][month]['days'][day_key] = {
                    'count': 0,
                    'species': set(),
                    'unusual': set(),
                    'cameras': set(),
                    'first_clip_time': clip_time.strftime('%H:%M'),
                    'last_clip_time': clip_time.strftime('%H:%M'),
                    'clips': []  # Store clip refs for quick access
                }
            
            day_data = years_data[year]['months'][month]['days'][day_key]
            day_data['count'] += 1
            day_data['cameras'].add(camera)
            for sp in species.split(', '):
                if sp and sp != 'Unknown':
                    day_data['species'].add(sp)
            
            if clip.get('unusual'):
                day_data['unusual'].add(species)

            # Update time range
            clip_time_str = clip_time.strftime('%H:%M')
            if clip_time_str < day_data['first_clip_time']:
                day_data['first_clip_time'] = clip_time_str
            if clip_time_str > day_data['last_clip_time']:
                day_data['last_clip_time'] = clip_time_str
        
        # Convert sets to lists and defaultdicts to regular dicts for JSON serialization
        result_years = {}
        for year, year_data in sorted(years_data.items(), reverse=True):
            result_years[str(year)] = {
                'total': year_data['total'],
                'months': {}
            }
            for month, month_data in sorted(year_data['months'].items(), reverse=True):
                result_years[str(year)]['months'][str(month)] = {
                    'total': month_data['total'],
                    'days': {}
                }
                for day, day_data in sorted(month_data['days'].items(), reverse=True):
                    result_years[str(year)]['months'][str(month)]['days'][str(day)] = {
                        'count': day_data['count'],
                        'species': sorted(list(day_data['species'])),
                        **({'unusual': sorted(day_data['unusual'])} if day_data['unusual'] else {}),
                        'cameras': sorted(list(day_data['cameras'])),
                        'first_clip_time': day_data['first_clip_time'],
                        'last_clip_time': day_data['last_clip_time']
                    }
        
        return {
            'years': result_years,
            'filters': {
                'cameras': sorted(list(all_cameras)),
                'species': sorted(list(all_species))
            }
        }

    def _get_clips_for_date(self, clips: list, date_str: str, camera: str = None, species: str = None) -> dict:
        """
        Filter clips for a specific date with optional filters.
        
        Args:
            clips: Full list of clips from _scan_recordings
            date_str: "YYYY-MM-DD" format
            camera: Optional camera filter
            species: Optional species filter (part of the species' name or its family's)
        
        Returns:
            Dict with clips list and summary stats
        """
        from collections import defaultdict
        
        filtered = []
        by_species = defaultdict(int)
        by_camera = defaultdict(int)
        by_hour = defaultdict(int)
        
        for clip in clips:
            clip_date = clip['time'].strftime('%Y-%m-%d')
            if clip_date != date_str:
                continue
            
            # Apply camera filter
            if camera and clip['camera'] != camera:
                continue
            
            # Apply species filter
            clip_species = clip.get('species', 'Unknown')
            group = clip.get('species_group')
            if species and species.lower() not in f"{clip_species}\n{group or ''}".lower():
                continue
            
            # Build clip response object
            clip_hour = clip['time'].hour
            day_thumbs = [
                {'url': f"/clips/{t['path']}", 'species': t['species'],
                 **({'species_group': t['species_group']} if t.get('species_group') else {})}
                for t in clip.get('thumbnails', [])
            ]
            clip_data = {
                'path': clip['path'],
                'camera': clip['camera'],
                'time': clip['time'].strftime('%H:%M:%S'),
                'time_display': clip['time'].strftime('%I:%M %p'),
                'hour': clip_hour,
                'species': clip_species,
                'raw_species': clip.get('raw_species', 'unknown'),
                'species_icon': get_species_icon(clip.get('raw_species', 'unknown')),
                'size_mb': round(clip['size'] / (1024 * 1024), 2),
                'filename': clip['filename'],
                'thumbnails': day_thumbs,
                'thumbnail': primary_thumbnail({'species': clip_species, 'thumbnails': day_thumbs}),
            }
            clip_data['kind'] = clip_kind(clip)
            if clip.get('unusual'):
                clip_data['unusual'] = True
            if group:
                clip_data['species_group'] = group
            analysis = self._analysis_state(clip['path'], clip.get('unfinished'))
            if analysis:
                clip_data['analysis'] = analysis
            filtered.append((_by_time(clip), clip_data))
            
            # Update stats
            by_camera[clip['camera']] += 1
            by_hour[clip_hour] += 1
            for sp in clip_species.split(', '):
                if sp:
                    by_species[sp] += 1
        
        # Sort by time (see _by_time), not by the clock string the clip carries
        filtered.sort(key=lambda pair: pair[0])
        filtered = [clip_data for _, clip_data in filtered]
        
        # Find peak hour
        peak_hour = max(by_hour.keys(), key=lambda h: by_hour[h]) if by_hour else None
        
        return {
            'date': date_str,
            'clips': filtered,
            'summary': {
                'total': len(filtered),
                'by_species': dict(by_species),
                'by_camera': dict(by_camera),
                'by_hour': dict(by_hour),
                'peak_hour': peak_hour
            }
        }

    def _camera_identity(self) -> Dict[str, Dict[str, str]]:
        """Camera id -> {'name', 'location'} for every configured camera.

        The running workers come first: the settings page applies a live
        ``name`` or ``location`` edit to their camera objects. The runtime
        config then covers a camera that is configured but not running
        (``run --camera cam1``). Resolved per request rather than at scan
        time, because the archive scan is cached and identity is not part
        of the archive. A retired camera whose clips remain is absent here.
        """
        out: Dict[str, Dict[str, str]] = {}
        sources = [getattr(w, 'camera', None) for w in self.workers.values()]
        sources.extend(getattr(self.runtime, 'cameras', None) or [])
        for cam in sources:
            cam_id = getattr(cam, 'id', None)
            if not cam_id or cam_id in out:
                continue
            name = getattr(cam, 'name', None) or cam_id
            location = getattr(cam, 'location', None) or ''
            out[cam_id] = {'name': str(name), 'location': str(location).strip()}
        return out

    def _analysis_state(self, rel_path: str, unfinished) -> 'str | None':
        """What the archive should say about a clip that has no key frames yet.

        ``running``: a job holds the clip right now (a live event, a
        reanalysis or the recovery sweep). ``queued``: its analysis never
        finished and the sweeper will get to it. ``unfinished``: never
        finished and nothing will pick it up (recovery off, or no pipeline
        behind this server). None for every clip that has been analysed.
        The registry is consulted per request because a job starts and ends
        within the archive cache's lifetime.
        """
        registry = self.analysis_registry
        if registry is not None and registry.is_active(self.storage_root / 'clips' / rel_path):
            return 'running'
        if not unfinished:
            return None
        recovery = self.recovery
        if recovery is not None:
            try:
                status = recovery.status()
            except Exception:  # noqa: BLE001 - a status hiccup must not break the archive
                status = {}
            if status.get('enabled') and status.get('running'):
                return 'queued'
        return 'unfinished'

    def _pets_named(self, clips) -> Dict[str, list]:
        """Which of the household's dogs each clip is of: ``{path: names}``.

        Only for clips named a domestic dog, and only where the analysis
        recognised one (``pets.py``). The name is in the sidecar, which the
        archive scan leaves alone because it would have to open one for every
        clip; so a handler asks for the clips it is about to send, and each
        sidecar is read once for as long as it stays the same. Reads the
        archive disk: call it in an executor thread.
        """
        named: Dict[str, list] = {}
        for clip in clips:
            if clip.get('raw_species') != PET_SPECIES:
                continue
            clip_path = self.storage_root / 'clips' / clip['path']
            try:
                stat = clip_path.with_suffix('.log.json').stat()
            except OSError:
                continue
            version = (stat.st_mtime_ns, stat.st_size)
            known = self._pet_names.get(clip['path'])
            if known is None or known[0] != version:
                if len(self._pet_names) >= PET_NAMES_KEPT:
                    self._pet_names.clear()     # clips come and go; start over
                known = (version, sorted(set(pets_in_log(self._read_sidecar(clip_path)).values())))
                self._pet_names[clip['path']] = known
            if known[1]:
                named[clip['path']] = known[1]
        return named

    async def _pets_on(self, clips) -> Dict[str, list]:
        """``_pets_named`` for a request handler."""
        return await asyncio.get_running_loop().run_in_executor(None, self._pets_named, list(clips))

    def _clip_to_json(self, clip: dict, identity: dict = None, pets: dict = None) -> dict:
        """Serialise a _scan_recordings entry for the API.

        `time` is emitted as ISO-8601 with offset so the client never has to guess
        a timezone, alongside the epoch for cheap sorting and relative formatting.
        `camera_name` and `location` come from `identity` (`_camera_identity`);
        a retired camera keeps its id as its name and has no location.
        `pets` comes from `_pets_on`: the dogs' own names, where they are known.
        `analysis` is present only while there is something to say about a
        clip's missing key frames (`_analysis_state`).
        """
        when = clip['time']
        meta = (identity or {}).get(clip['camera']) or {}
        payload = {
            'path': clip['path'],
            'filename': clip['filename'],
            'camera': clip['camera'],
            'camera_name': meta.get('name') or clip['camera'],
            'location': meta.get('location') or '',
            'species': clip['species'],
            'raw_species': clip.get('raw_species', 'unknown'),
            'date': clip['date'],
            'time': when.isoformat(),
            'epoch': when.timestamp(),
            'size': clip['size'],
            'size_mb': round(clip['size'] / (1024 * 1024), 2),
            'thumbnails': clip.get('thumbnails', []),
            'thumbnail': primary_thumbnail(clip),
        }
        payload['kind'] = clip_kind(clip)
        if clip.get('unusual'):
            payload['unusual'] = True
        if clip.get('species_group'):
            payload['species_group'] = clip['species_group']
        if (pets or {}).get(clip['path']):
            payload['pets'] = pets[clip['path']]
        analysis = self._analysis_state(clip['path'], clip.get('unfinished'))
        if analysis:
            payload['analysis'] = analysis
        return payload

    def _filter_clips(self, clips: list, query: dict) -> list:
        """Apply camera / location / species / date-range / free-text filters.

        ``camera`` and ``location`` are one scope: a location stands for every
        camera configured there, and the two select their union, so
        ``camera=cam1&location=Otteson`` is cam1 plus the Otteson cameras. A
        location no camera carries matches nothing. Free text also matches a
        camera's configured name and location. A species stands for itself
        and, when it is a family's name, for every species in it ("Deer" finds
        the White-tailed Deer too, see ``_species_group``); free text likewise.

        ``kind`` keeps the kinds of animal it lists (``animal_kind``) and
        ``unusual=1`` the clips ``mark_sightings`` marked. ``hide`` leaves out
        the kinds it lists, except what ``kind`` or ``species`` asks for by
        name: a link to the dogs shows them on a device that hides them. A
        family's name ("Dog/Canid") is not that; it finds the rest of it.
        ``dogs=hide``, from links made on 2026-12-21, is ``hide=Dog``.
        """
        cameras = {c for c in (query.get('camera') or '').split(',') if c}
        kinds = {k for k in (query.get('kind') or '').split(',') if k}
        hidden = {k for k in (query.get('hide') or '').split(',') if k}
        if query.get('dogs') == 'hide':
            hidden.add('Dog')
        unusual = query.get('unusual') in ('1', 'true')
        locations = {loc.strip() for loc in (query.get('location') or '').split(',') if loc.strip()}
        species = {sp for sp in (query.get('species') or '').split(',') if sp}
        hidden -= kinds
        date_from = query.get('from') or None
        date_to = query.get('to') or None
        text = (query.get('q') or '').strip().lower()

        identity = self._camera_identity() if (locations or text) else {}
        scope = set(cameras)
        if locations:
            scope.update(cid for cid, meta in identity.items() if meta['location'] in locations)
        scoped = bool(cameras or locations)

        out = []
        for clip in clips:
            if scoped and clip['camera'] not in scope:
                continue
            if kinds and clip_kind(clip) not in kinds:
                continue
            if hidden and clip_kind(clip) in hidden and not (
                    clip['species'] in species
                    and species_rank(clip.get('raw_species') or '') > FAMILY_RANK):
                continue
            if unusual and not clip.get('unusual'):
                continue
            if species and clip['species'] not in species and clip.get('species_group') not in species:
                continue
            # 'Manual' clips have no calendar date; a date range excludes them.
            if date_from and (clip['date'] == 'Manual' or clip['date'] < date_from):
                continue
            if date_to and (clip['date'] == 'Manual' or clip['date'] > date_to):
                continue
            if text:
                meta = identity.get(clip['camera']) or {}
                haystack = (
                    f"{clip['species']} {clip['camera']} {clip['filename']} "
                    f"{meta.get('name', '')} {meta.get('location', '')} {clip.get('species_group', '')} "
                    f"{clip_kind(clip)}"
                ).lower()
                if text not in haystack:
                    continue
            out.append(clip)
        return out

    async def handle_app_shell(self, request):
        """The single HTML document behind every client-side route.

        Deep links work because every app path returns this same shell and the
        router reads location.pathname on boot.
        """
        v = self.asset_version
        html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="light dark">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="Tracker">
<title>Animal Tracker</title>
<link rel="apple-touch-icon" href="/static/icons/apple-touch-icon.png?v={v}">
<link rel="icon" type="image/png" sizes="192x192" href="/static/icons/icon-192.png?v={v}">
<link rel="manifest" href="/static/manifest.json?v={v}">
<link rel="stylesheet" href="/static/tokens.css?v={v}">
<link rel="stylesheet" href="/static/app.css?v={v}">
<link rel="stylesheet" href="/static/yard.css?v={v}">
<script>
  /* Resolve the theme before first paint so a manual choice never flashes the
     other palette. Storage can throw in a private window; the OS preference is
     the fallback and the stylesheet already handles it. */
  try {{
    var t = localStorage.getItem('at:theme');
    if (t === 'light' || t === 'dark') document.documentElement.dataset.theme = t;
  }} catch (e) {{}}
</script>
</head>
<body>
<a class="skiplink" href="#main">Skip to content</a>
<div id="app" class="shell" aria-busy="true"></div>
<script type="module" src="/static/app.js?v={v}"></script>
<noscript>
  <p style="padding:24px">Animal Tracker needs JavaScript enabled.</p>
</noscript>
</body>
</html>"""
        return web.Response(
            text=html,
            content_type='text/html',
            headers={'Cache-Control': 'no-cache'},
        )

    def _matching_clips(self, clips: list, query: dict) -> list:
        """The clips a query selects, in the order it asks for."""
        matched = self._filter_clips(clips, query)
        sort = query.get('sort', 'newest')
        if sort == 'oldest':
            matched = sorted(matched, key=_by_time)
        elif sort == 'species':
            matched = sorted(matched, key=lambda c: (c['species'].lower(), -_by_time(c)))
        elif sort == 'camera':
            matched = sorted(matched, key=lambda c: (c['camera'], -_by_time(c)))
        elif sort == 'largest':
            matched = sorted(matched, key=lambda c: -c['size'])
        # 'newest' is the order _scan_recordings already returns.
        return matched

    async def handle_recordings_api(self, request):
        """GET /api/recordings — filtered, sorted, paginated clip list plus facets."""
        q = dict(request.query)
        try:
            limit = max(1, min(500, int(q.get('limit', 60))))
            offset = max(0, int(q.get('offset', 0)))
        except ValueError:
            return web.json_response({'error': 'limit and offset must be integers'}, status=400)

        clips = await self._archive_clips()
        matched = self._matching_clips(clips, q)

        # Facets describe the whole match, not the current page, so counts stay
        # stable while paging. Each camera carries its configured name and
        # location so the client can group the chips by place; the location
        # facet counts only clips from a camera that has one. A clip counts
        # for its species and for the family the species filter finds it under.
        identity = self._camera_identity()
        cameras: Dict[str, int] = {}
        locations: Dict[str, int] = {}
        species: Dict[str, int] = {}
        families = set()
        kind_of: Dict[str, str] = {}
        members: Dict[str, set] = defaultdict(set)      # family -> closer names under it
        for clip in matched:
            cam = clip['camera']
            cameras[cam] = cameras.get(cam, 0) + 1
            for name in (clip['species'], clip.get('species_group')):
                if name:
                    species[name] = species.get(name, 0) + 1
            if clip.get('species_group'):
                families.add(clip['species_group'])
            kind_of[clip['species']] = clip_kind(clip)
            if clip.get('species_group'):
                kind_of.setdefault(clip['species_group'], animal_kind(family_label(clip.get('raw_species') or '')))
                members[clip['species_group']].add(clip['species'])
            location = (identity.get(cam) or {}).get('location') or ''
            if location:
                locations[location] = locations.get(location, 0) + 1

        page = matched[offset:offset + limit]
        pets = await self._pets_on(page)
        return web.json_response({
            'clips': [self._clip_to_json(c, identity, pets) for c in page],
            'total': len(matched),
            'archive_total': len(clips),
            **self._animals_seen(clips, q),
            'offset': offset,
            'limit': limit,
            'has_more': offset + limit < len(matched),
            'facets': {
                'cameras': sorted(
                    ({'value': k, 'count': v,
                      'name': (identity.get(k) or {}).get('name') or k,
                      'location': (identity.get(k) or {}).get('location') or ''}
                     for k, v in cameras.items()),
                    key=lambda x: x['value'],
                ),
                'locations': sorted(
                    ({'value': k, 'count': v} for k, v in locations.items()),
                    key=lambda x: x['value'],
                ),
                'species': sorted(
                    # ``group``: a family whose clips also count under a
                    # closer name, so a count of species can leave it out.
                    # ``same_as``: every clip of the family carries the one
                    # closer name, so its chip would only say it twice.
                    ({'value': k, 'count': v, 'kind': kind_of.get(k, UNIDENTIFIED_KIND),
                      **({'group': True} if k in families else {}),
                      **({'same_as': next(iter(members[k]))}
                         if len(members[k]) == 1 and v == species[next(iter(members[k]))] else {})}
                     for k, v in species.items()),
                    key=lambda x: (-x['count'], x['value']),
                ),
            },
        })

    def _animals_seen(self, clips: list, query: dict) -> dict:
        """The archive's row of animals: every kind among the clips the place,
        date and text filters pick, rarest first, with its newest picture.

        Counted without the filters the row itself sets, or picking the cat
        would leave nothing but the cat. The hidden kinds are in it, so the
        list they are chosen from can show them; the unusual clips' total
        leaves them out, as the grid does.
        """
        asked = {k: v for k, v in query.items()
                 if k not in ('kind', 'unusual', 'species', 'hide', 'dogs')}
        kinds: Dict[str, dict] = {}
        for clip in self._filter_clips(clips, asked):     # newest first
            seen = kinds.setdefault(clip_kind(clip), {'count': 0, 'thumbnail': None})
            seen['count'] += 1
            if seen['thumbnail'] is None:
                seen['thumbnail'] = primary_thumbnail(clip)

        shown = {k: v for k, v in query.items() if k in ('hide', 'dogs')}
        unusual = self._filter_clips(clips, {**asked, **shown, 'unusual': '1'})
        pictures: Dict[str, str] = {}
        for clip in unusual:
            url = primary_thumbnail(clip)
            if url:
                pictures.setdefault(clip_kind(clip), url)
        return {
            'animals': sorted(
                ({'value': k, **seen, **({'plain': True} if k in PLAIN_KINDS else {})}
                 for k, seen in kinds.items()),
                key=lambda a: (a['value'] in PLAIN_KINDS, a['count'], a['value'])),
            'unusual': {'count': len(unusual), 'thumbnails': list(pictures.values())[:4]},
        }

    async def handle_neighbors_api(self, request):
        """GET /api/recordings/neighbors?path=<clip> — the clips either side of one.

        Takes the filter and sort parameters of /api/recordings and answers
        for that list, so a clip page can offer previous and next without
        downloading it. ``index`` is null when the clip is not in the list.
        """
        q = dict(request.query)
        path = q.get('path')
        if not path:
            return web.json_response({'error': 'Missing path parameter'}, status=400)
        clips = await self._archive_clips()
        matched = self._matching_clips(clips, q)
        index = next((i for i, clip in enumerate(matched) if clip['path'] == path), None)
        before = after = None
        if index is not None:
            identity = self._camera_identity()
            pets = await self._pets_on(matched[max(0, index - 1):index + 2])
            if index > 0:
                before = self._clip_to_json(matched[index - 1], identity, pets)
            if index + 1 < len(matched):
                after = self._clip_to_json(matched[index + 1], identity, pets)
        answer = {'prev': before, 'next': after, 'index': index, 'total': len(matched)}
        clip = next((c for c in clips if c['path'] == path), None)
        if clip is not None:
            # What the clip page says about how rare this is on its camera.
            by = 'species' if clip.get('unusual') == 'species' else 'kind'
            name = clip['species'] if by == 'species' else clip_kind(clip)
            answer['sighting'] = {
                'by': by,
                'name': name,
                'count': sum(1 for c in clips if c['camera'] == clip['camera']
                             and (c['species'] if by == 'species' else clip_kind(c)) == name),
                'unusual': bool(clip.get('unusual')),
                'plain': clip_kind(clip) in PLAIN_KINDS,
            }
        return web.json_response(answer)

    async def handle_clip_api(self, request):
        """GET /api/clip/{path} — detail for one clip, including track timing."""
        rel_path = request.match_info.get('path', '')
        loop = asyncio.get_running_loop()
        info = await loop.run_in_executor(None, self._get_clip_detail, rel_path)
        if info is None:
            renamed_to = await loop.run_in_executor(None, self._renamed_clip, rel_path)
            body = {'error': 'Clip not found'}
            if renamed_to:
                body['renamed_to'] = renamed_to
            return web.json_response(body, status=404)

        payload = dict(info)
        meta = self._camera_identity().get(info.get('camera')) or {}
        payload['camera_name'] = meta.get('name') or info.get('camera')
        payload['location'] = meta.get('location') or ''
        payload['time'] = info['time'].isoformat()
        payload['epoch'] = info['time'].timestamp()
        payload['url'] = f"/clips/{rel_path}"
        analysis = self._analysis_state(rel_path, info.get('unfinished'))
        payload['reprocessing'] = rel_path in self.reprocessing_jobs or analysis == 'running'
        if analysis:
            payload['analysis'] = analysis
        payload.pop('unfinished', None)
        return web.json_response(payload)

    async def handle_clip_poster(self, request):
        """GET /api/poster/{path} — the frame where the clip's animal was seen
        best, cut to the video's shape around it, as a JPEG: the clip page's
        poster.

        The key frames are square crops, which sat in the wide player with
        bars either side. Read in an executor thread; nothing is written, so
        nothing has to be cleaned up when the clip goes.
        """
        clip_path = self._confined_clip_path(request.match_info.get('path', ''))
        if clip_path is None or clip_path.suffix.lower() != '.mp4' or not clip_path.is_file():
            return web.Response(status=404, text='Clip not found')
        loop = asyncio.get_running_loop()
        body = await loop.run_in_executor(None, clip_poster_jpeg, clip_path)
        if body is None:
            return web.Response(status=422, text='No frame of this clip could be read')
        # The video under a name never changes, but a reanalysis that keeps
        # the name may choose another frame: an hour's cache, not a day's.
        return web.Response(body=body, content_type='image/jpeg',
                            headers={'Cache-Control': 'private, max-age=3600'})

    async def handle_cameras_api(self, request):
        """GET /api/cameras — identity plus live health for the shell chrome."""
        cameras = []
        for cam_id, worker in self.workers.items():
            stream = self._stream_state(worker)
            ptz = getattr(worker.camera, 'ptz_tracking', None)
            cameras.append({
                'id': cam_id,
                'name': getattr(worker.camera, 'name', cam_id),
                'location': getattr(worker.camera, 'location', ''),
                'state': stream['state'],
                'frame_age': stream['frame_age'],
                'stream_url': f'/stream/{cam_id}',
                'snapshot_url': f'/snapshot/{cam_id}',
                'has_ptz': bool(
                    getattr(worker, 'onvif_client', None)
                    and getattr(worker, 'onvif_profile_token', None)
                ),
                'has_tracker': getattr(worker, 'ptz_tracker', None) is not None,
                'ptz_target': getattr(ptz, 'target_camera_id', None) if ptz else None,
            })
        return web.json_response({'cameras': cameras, 'timezone': TIMEZONE_DISPLAY, 'process': PROCESS_ID})

    async def handle_calendar_api(self, request):
        """GET /api/recordings/calendar - Returns full calendar structure as JSON"""
        clips = await self._archive_clips()
        calendar_data = self._build_calendar_data(clips)
        return web.json_response(calendar_data)

    def _yard_clips(self, camera: str, clips: list) -> Tuple[Dict[str, dict], Dict[str, list]]:
        """A camera's clips of the yard's days by event epoch, and the dogs
        named in them. Reads the archive disk."""
        dates = set(self.yard_reader.dates(camera))
        by_epoch = {}
        for clip in clips:
            match = _CLIP_EPOCH_RE.match(clip['filename'])
            if match and clip['camera'] == camera and clip['date'] in dates:
                by_epoch[match.group(1)] = clip
        return by_epoch, self._pets_named(by_epoch.values())

    async def handle_yard_api(self, request):
        """GET /api/yard?camera= — the days and animals the yard page can show.

        ``camera`` answers for one camera; without it, or with one that has no
        yard, the first that has. ``preparing`` says that more is being made.
        """
        settings = getattr(getattr(self.runtime, 'general', None), 'yard', None)
        payload = {
            'enabled': bool(getattr(settings, 'enabled', True)),
            'preparing': bool(getattr(self.yard, 'working', False)),
            'days': int(getattr(settings, 'days', 7)),
            'cameras': [], 'camera': None, 'views': [],
        }
        if not payload['enabled']:
            return web.json_response(payload)
        clips = await self._archive_clips()
        identity = self._camera_identity()

        def read():
            ready = [cam_id for cam_id in identity if self.yard_reader.views(cam_id)]
            if not ready:
                return
            wanted = request.query.get('camera')
            camera = wanted if wanted in ready else ready[0]
            payload['cameras'] = [{'id': cam_id, **identity[cam_id]} for cam_id in ready]
            payload['camera'] = camera
            payload['views'] = self.yard_reader.summary(camera, *self._yard_clips(camera, clips))

        await asyncio.get_running_loop().run_in_executor(None, read)
        return web.json_response(payload)

    async def handle_yard_view_api(self, request):
        """GET /api/yard/{camera}/{view} — one day or one animal: its film, the
        picture it is painted on, and every visitor's way through it."""
        camera, view_id = request.match_info['camera'], request.match_info['view']
        clips = await self._archive_clips()
        base = f"/yard/{quote(camera)}"

        def read():
            return self.yard_reader.view(camera, view_id, *self._yard_clips(camera, clips), base)

        view = await asyncio.get_running_loop().run_in_executor(None, read)
        if view is None or not view['visits']:
            return web.json_response({'error': 'Nobody is there any more'}, status=404)
        response = web.json_response(view)
        response.enable_compression()       # a hundred KB of positions, a quarter of that packed
        return response

    async def handle_yard_file(self, request):
        """GET /yard/{camera}/films|grounds|visits/{name} — a file yard.py made.

        Every name says which version it is, so a browser may keep it for good.
        """
        path = await asyncio.get_running_loop().run_in_executor(
            None, self.yard_reader.file, request.match_info['camera'], request.match_info['folder'],
            request.match_info['name'])
        if path is None:
            return web.Response(status=404, text='Not found')
        return web.FileResponse(path, headers={'Cache-Control': 'private, max-age=604800, immutable'})

    async def handle_day_api(self, request):
        """GET /api/recordings/day/{date} - Returns clips for specific date"""
        date_str = request.match_info.get('date')
        
        # Validate date format
        try:
            datetime.strptime(date_str, '%Y-%m-%d')
        except ValueError:
            return web.json_response({'error': 'Invalid date format. Use YYYY-MM-DD'}, status=400)
        
        # Get optional filters from query params
        camera = request.query.get('camera')
        species = request.query.get('species')

        clips = await self._archive_clips()
        clips = self._filter_clips(clips, {
            k: v for k, v in request.query.items() if k in ('kind', 'unusual', 'hide', 'dogs')})
        day_data = self._get_clips_for_date(clips, date_str, camera, species)
        pets = await self._pets_on(day_data['clips'])
        for clip in day_data['clips']:
            if clip['path'] in pets:
                clip['pets'] = pets[clip['path']]

        return web.json_response(day_data)

    async def handle_snapshot(self, request):
        camera_id = request.match_info['camera_id']
        worker = self.workers.get(camera_id)
        
        if not worker:
            return web.Response(status=404, text="Camera not found")

        # Determine stream health: stale if no fresh frame in the last 10s,
        # or if the capture has been disconnected and we have no frame at all.
        now = _time.time()
        last_ts = float(getattr(worker, 'latest_frame_ts', 0.0) or 0.0)
        stream_connected = bool(getattr(worker, 'stream_connected', False))
        age = now - last_ts if last_ts > 0 else float('inf')
        is_stale = (not stream_connected) or age > STALE_AFTER_SECONDS

        # If we have no frame at all, return a generated "STREAM DOWN" placeholder
        if worker.latest_frame is None:
            placeholder = self._render_stream_down_placeholder(camera_id, age=age)
            return web.Response(
                body=placeholder,
                content_type='image/jpeg',
                headers={
                    'X-Stream-Status': 'down',
                    'X-Frame-Age-Seconds': 'inf',
                    'Cache-Control': 'no-store',
                },
            )

        # Offload image processing to thread to avoid blocking event loop
        loop = asyncio.get_running_loop()
        
        # Get current detections for overlay
        detections = getattr(worker, 'latest_detections', []) or []
        
        success, buffer = await loop.run_in_executor(
            None, self._render_frame_jpeg, worker.latest_frame.copy(), detections, is_stale, age,
        )

        if not success:
            return web.Response(status=500, text="Failed to encode frame")

        headers = {
            'X-Stream-Status': 'down' if is_stale else 'ok',
            'X-Frame-Age-Seconds': f"{age:.1f}" if age != float('inf') else 'inf',
            'Cache-Control': 'no-store',
        }
        return web.Response(body=buffer.tobytes(), content_type='image/jpeg', headers=headers)

    def _render_frame_jpeg(self, img, detections, stale, age_seconds, quality=70):
        """Downscale to 640px wide, draw overlays, encode JPEG.

        Shared by the single-shot /snapshot handler and the /stream MJPEG
        handler so both render identically. Pure function of its arguments;
        safe to call in a worker thread.

        Detection boxes are drawn after the downscale, in the pixels the
        browser receives. Drawn on the camera's frame and then shrunk, a box
        on a 2688px camera came out half a pixel wide with a label about 3px
        tall, and the Live page looked as if it had no box at all.
        """
        height, width = img.shape[:2]

        # When the stream is stale, dim the frame and overlay a clear banner
        # so the operator immediately sees there is no live video.
        if stale:
            # Dim the underlying (stale) image
            img = cv2.addWeighted(img, 0.45, np.zeros_like(img), 0.0, 0)

            banner_color = (0, 0, 220)  # red (BGR)
            if age_seconds == float('inf') or age_seconds > 86400:
                age_text = "no frames received"
            elif age_seconds < 60:
                age_text = f"last frame {int(age_seconds)}s ago"
            elif age_seconds < 3600:
                age_text = f"last frame {int(age_seconds // 60)}m ago"
            else:
                age_text = f"last frame {int(age_seconds // 3600)}h ago"

            title = "STREAM DOWN"
            font = cv2.FONT_HERSHEY_SIMPLEX

            # Title sized roughly proportional to image width
            title_scale = max(0.9, width / 700.0)
            title_thickness = max(2, int(title_scale * 2))
            (tw, th), _ = cv2.getTextSize(title, font, title_scale, title_thickness)

            sub_scale = max(0.5, title_scale * 0.55)
            sub_thickness = max(1, int(sub_scale * 2))
            (sw, sh), _ = cv2.getTextSize(age_text, font, sub_scale, sub_thickness)

            pad = int(20 * title_scale)
            box_w = max(tw, sw) + pad * 2
            box_h = th + sh + pad * 3
            x0 = (width - box_w) // 2
            y0 = (height - box_h) // 2

            # Solid banner background
            cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), banner_color, -1)
            cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), (255, 255, 255), 2)

            cv2.putText(
                img, title,
                (x0 + (box_w - tw) // 2, y0 + pad + th),
                font, title_scale, (255, 255, 255), title_thickness, cv2.LINE_AA,
            )
            cv2.putText(
                img, age_text,
                (x0 + (box_w - sw) // 2, y0 + pad * 2 + th + sh),
                font, sub_scale, (255, 255, 255), sub_thickness, cv2.LINE_AA,
            )

        # Resize for web display
        scale = 1.0
        if width > 640:
            scale = 640 / width
            new_height = int(height * scale)
            img = cv2.resize(img, (640, new_height), interpolation=cv2.INTER_AREA)

        # Draw bounding boxes only if the stream is live (otherwise the boxes
        # would be drawn on a stale frame and look misleading). Detections
        # are in the camera frame's pixels; scale them to this image.
        if not stale:
            out_width = img.shape[1]
            for det in detections:
                if det.bbox:
                    x1, y1, x2, y2 = [int(round(v * scale)) for v in det.bbox]

                    # Draw bounding box (green)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Prepare label with species name and confidence
                    common_name = get_common_name(det.species)
                    label = f"{common_name} {det.confidence*100:.0f}%"

                    # Calculate text size for background rectangle
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.5
                    thickness = 1
                    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)

                    # Background rectangle for the label, sitting on the box
                    # and kept inside the image at the top and right edges.
                    label_x = max(0, min(x1, out_width - text_width - 7))
                    label_y = max(y1 - 6, text_height + 6)
                    cv2.rectangle(img,
                                  (label_x - 1, label_y - text_height - 4),
                                  (label_x + text_width + 6, label_y + 3),
                                  (0, 255, 0), -1)

                    # Draw label text (black on green background)
                    cv2.putText(img, label, (label_x + 3, label_y),
                                font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

        # Encode frame to JPEG
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        return cv2.imencode('.jpg', img, encode_param)

    async def _write_mjpeg_part(self, response, boundary: str, payload: bytes) -> None:
        """Write one multipart/x-mixed-replace part."""
        header = (
            f"--{boundary}\r\n"
            f"Content-Type: image/jpeg\r\n"
            f"Content-Length: {len(payload)}\r\n\r\n"
        ).encode('ascii')
        await response.write(header + payload + b"\r\n")

    async def handle_stream(self, request):
        """MJPEG stream for a camera: multipart/x-mixed-replace.

        Replaces the old 2-second snapshot polling on /live. The browser holds
        one connection open and frames are pushed as the capture loop produces
        them, so the view runs at the camera's real rate instead of 0.5 fps.

        ``latest_frame`` is updated on every decoded frame (pipeline.py, before
        the frame_skip gate), so this is independent of the detector's rate.
        """
        camera_id = request.match_info['camera_id']
        worker = self.workers.get(camera_id)

        if not worker:
            return web.Response(status=404, text="Camera not found")

        boundary = 'frame'
        response = web.StreamResponse(
            status=200,
            headers={
                'Content-Type': f'multipart/x-mixed-replace; boundary={boundary}',
                'Cache-Control': 'no-store, no-cache, must-revalidate',
                'Pragma': 'no-cache',
            },
        )
        await response.prepare(request)

        loop = asyncio.get_running_loop()
        last_sent_ts = 0.0
        # Bound the encode load: every part costs a resize + JPEG encode in a
        # worker thread, and the capture loop can run well above this.
        MAX_FPS = 15.0
        min_interval = 1.0 / MAX_FPS
        idle_poll = 0.05

        try:
            while True:
                now = _time.time()
                last_ts = float(getattr(worker, 'latest_frame_ts', 0.0) or 0.0)
                stream_connected = bool(getattr(worker, 'stream_connected', False))
                age = now - last_ts if last_ts > 0 else float('inf')
                is_stale = (not stream_connected) or age > STALE_AFTER_SECONDS

                frame = worker.latest_frame

                if frame is None:
                    # No frame at all: send the placeholder slowly rather than
                    # hot-looping on a camera that may never come up.
                    payload = self._render_stream_down_placeholder(camera_id, age=age)
                    await self._write_mjpeg_part(response, boundary, payload)
                    await asyncio.sleep(1.0)
                    continue

                # Nothing new to send. Stale frames still get resent so the
                # STREAM DOWN banner's age counter keeps ticking.
                if last_ts <= last_sent_ts and not is_stale:
                    await asyncio.sleep(idle_poll)
                    continue

                detections = getattr(worker, 'latest_detections', []) or []
                success, buffer = await loop.run_in_executor(
                    None, self._render_frame_jpeg,
                    frame.copy(), detections, is_stale, age,
                )
                if not success:
                    await asyncio.sleep(idle_poll)
                    continue

                await self._write_mjpeg_part(response, boundary, buffer.tobytes())
                last_sent_ts = last_ts
                await asyncio.sleep(min_interval if not is_stale else 1.0)

        except (ConnectionResetError, ConnectionAbortedError, asyncio.CancelledError):
            pass  # viewer closed the tab / navigated away
        except Exception as e:  # noqa: BLE001
            LOGGER.debug("MJPEG stream for %s ended: %s", camera_id, e)
        finally:
            try:
                await response.write_eof()
            except Exception:
                pass

        return response

    def _render_stream_down_placeholder(self, camera_id: str, age: float = float('inf')) -> bytes:
        """Generate a black JPEG with a STREAM DOWN banner for a camera with no frame."""
        width, height = 640, 360
        img = np.zeros((height, width, 3), dtype=np.uint8)

        title = "STREAM DOWN"
        sub = f"camera: {camera_id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        title_scale = 1.2
        title_thickness = 3
        (tw, th), _ = cv2.getTextSize(title, font, title_scale, title_thickness)
        sub_scale = 0.6
        sub_thickness = 2
        (sw, sh), _ = cv2.getTextSize(sub, font, sub_scale, sub_thickness)

        pad = 24
        box_w = max(tw, sw) + pad * 2
        box_h = th + sh + pad * 3
        x0 = (width - box_w) // 2
        y0 = (height - box_h) // 2
        cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 220), -1)
        cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), (255, 255, 255), 2)
        cv2.putText(img, title, (x0 + (box_w - tw) // 2, y0 + pad + th),
                    font, title_scale, (255, 255, 255), title_thickness, cv2.LINE_AA)
        cv2.putText(img, sub, (x0 + (box_w - sw) // 2, y0 + pad * 2 + th + sh),
                    font, sub_scale, (255, 255, 255), sub_thickness, cv2.LINE_AA)

        ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf.tobytes() if ok else b''

    async def handle_save_clip(self, request):
        """POST /save_clip/{camera_id}: what the buffer holds as a manual clip.

        Answers ``{"filename", "path", "seconds"}`` once the file exists,
        which is what the command palette's toast and the live page's "View"
        link read; ``seconds`` is how much was really saved, which is less
        than the configured time when frames arrive faster than it assumed;
        the old plain-text "Clip saved: <name>" gave the palette nothing
        and was sent before the write had happened. The write encodes and
        transcodes, seconds of work, so it runs on the executor.
        """
        camera_id = request.match_info['camera_id']
        worker = self.workers.get(camera_id)
        
        if not worker:
            return web.json_response({'error': 'Camera not found'}, status=404)
            
        loop = asyncio.get_running_loop()
        saved = await loop.run_in_executor(None, worker.save_manual_clip)
        if not saved:
            return web.json_response(
                {'error': 'No clip was written: the buffer is empty or the write failed (see the log)'},
                status=500,
            )
        # The archive scan is cached for a few seconds; the "View" link the
        # toast offers must find the clip that was just written.
        self._invalidate_scan_cache()
        return web.json_response({'filename': saved.filename, 'path': saved.filename,
                                  'seconds': round(saved.seconds, 1),
                                  'message': f'Clip saved: {saved.filename}'})

    def _confined_clip_path(self, rel_path) -> 'Path | None':
        """The file ``rel_path`` names inside the clips directory, or None.

        Every endpoint that takes a clip path from a request goes through
        this. The path is resolved and must stay inside the resolved clips
        directory, so an absolute path, a ``..`` that climbs out and a symlink
        that points out are all refused. A substring test for ``'..'``, which
        three endpoints used, does neither job: it lets ``/etc/x.mp4``
        through (joining an absolute path onto a directory yields the absolute
        path) and refuses a legitimate name that merely contains two dots.

        What comes back is the clips directory as the server names it plus
        the normalised tail, not the resolved path: the analysis registry
        keys on that spelling, and with a symlinked storage root the resolved
        one would let a second analysis of the same clip start.
        """
        if not isinstance(rel_path, str) or not rel_path:
            return None
        clips_dir = self.storage_root / 'clips'
        try:
            clips_root = clips_dir.resolve()
            relative = (clips_root / rel_path).resolve().relative_to(clips_root)
        except (ValueError, OSError):
            return None
        return clips_dir / relative

    DELETE_REFUSED_ANALYSING = "This clip is being analysed; delete it when the analysis has finished"

    def _delete_file(self, rel_path: str) -> tuple[bool, str]:
        self._invalidate_scan_cache()
        file_path = self._confined_clip_path(rel_path)
        if file_path is None:
            return False, "Invalid path"
        # A clip under analysis is not deleted from under its job. The
        # post-processor would go on to write key frames and a log for a file
        # that is gone (orphans nothing lists or prunes), fail its rename, and
        # on the live path send an alert whose link is dead.
        registry = self.analysis_registry
        if (registry is not None and registry.is_active(file_path)) or rel_path in self.reprocessing_jobs:
            return False, self.DELETE_REFUSED_ANALYSING
        try:
            if file_path.exists() and file_path.is_file():
                companions = self._clip_companion_files(file_path)
                file_path.unlink()
                self._remove_companion_files(companions)
                # Again, now that the file is gone: a scan that was already
                # walking the archive may have cached it in the meantime.
                self._invalidate_scan_cache()
                return True, f"Deleted {rel_path}"
            else:
                return False, "File not found"
        except Exception as e:
            return False, f"Error deleting file: {e}"

    def _clip_companion_files(self, clip_path: Path) -> list:
        """The key frames and processing log that belong to ``clip_path``.

        Deleting a clip from the archive used to remove the video alone. The
        archive lists videos only, so its key frames and its log stayed on
        the NAS for good, where nothing shows them and nothing prunes them.
        Thumbnails are taken from the log's own list as well as from a
        listing: on the NFS archive a listing can be stale and hide files
        that open fine by name (see ``_get_thumbnails_for_clip``). Collected
        before the video goes, while the log can still be matched to it.
        """
        if clip_path.suffix.lower() != '.mp4':
            return []
        log_path = clip_path.with_suffix('.log.json')
        names = set(self._sidecar_thumbnail_names(self._read_sidecar(clip_path), clip_path))
        try:
            pattern = f"{glob.escape(clip_path.stem)}_thumb*.jpg"
            names.update(p.name for p in clip_path.parent.glob(pattern))
        except OSError:
            pass
        return [clip_path.parent / name for name in sorted(names)] + [log_path]

    @staticmethod
    def _remove_companion_files(paths: list) -> None:
        for path in paths:
            try:
                path.unlink(missing_ok=True)
            except OSError as e:
                LOGGER.warning("Deleted the clip but could not remove %s: %s", path.name, e)

    async def handle_delete_recording(self, request):
        rel_path = request.query.get('path')
        if not rel_path:
            return web.Response(status=400, text="Missing path parameter")
        
        loop = asyncio.get_running_loop()
        success, message = await loop.run_in_executor(None, self._delete_file, rel_path)
        
        if success:
            return web.Response(text=message)
        elif message == "File not found":
            return web.Response(status=404, text=message)
        elif message == "Invalid path":
            return web.Response(status=403, text=message)
        elif message == self.DELETE_REFUSED_ANALYSING:
            return web.Response(status=409, text=message)
        else:
            return web.Response(status=500, text=message)

    async def handle_bulk_delete(self, request):
        try:
            data = await request.json()
            paths = data.get('paths', [])
        except Exception:
            return web.Response(status=400, text="Invalid JSON body")

        if not isinstance(paths, list):
            return web.Response(status=400, text="'paths' must be a list")
        if not paths:
            return web.Response(status=400, text="No paths provided")

        loop = asyncio.get_running_loop()
        results = []
        
        for rel_path in paths:
            success, message = await loop.run_in_executor(None, self._delete_file, rel_path)
            results.append({'path': rel_path, 'success': success, 'message': message})

        # Count successes
        deleted_count = sum(1 for r in results if r['success'])
        return web.json_response({
            'deleted_count': deleted_count,
            'total_requested': len(paths),
            'results': results
        })

    def _postprocess_detector_for(self, clip_path: Path):
        """The detector a reanalysis of ``clip_path`` runs on. Executor threads only.

        The pipeline's own cached post-processing detector: the clip's camera
        worker's, or any worker's for a retired camera, as the recovery sweep
        does. A reanalysis used to build a SpeciesNet of its own, on the
        event loop, for every request. The load froze every camera, stream
        and request in the process for as long as it took, and each one put
        another model next to the pipeline's on a GPU that has no room to
        spare, which is how a run of reanalyses ends in the CUDA
        out-of-memory errors that fail live clips.

        Only a server with no pipeline behind it (the dev harness, tests)
        builds one from the configuration; the last resort is a worker's
        real-time detector, as before.
        """
        camera_id = None
        try:
            camera_id = clip_path.relative_to(self.storage_root / 'clips').parts[0]
        except (ValueError, IndexError):
            pass
        worker = self.workers.get(camera_id) if camera_id else None
        if worker is None:
            worker = next(iter(self.workers.values()), None)

        cached = getattr(worker, '_get_postprocess_detector', None)
        if callable(cached):
            return cached()

        detector_cfg = self.runtime.general.detector if self.runtime else None
        if detector_cfg is not None:
            from .detector import create_postprocess_detector
            return create_postprocess_detector(detector_cfg)
        if worker is not None and getattr(worker, 'detector', None) is not None:
            LOGGER.warning("No detector config, falling back to worker detector: %s", worker.detector.backend_name)
            return worker.detector
        raise RuntimeError("No detector available for reanalysis")

    async def handle_reprocess(self, request):
        """Reprocess a clip to improve species classification.
        
        Accepts optional settings overrides in the request body:
        {
            "path": "camera/clip.mp4",
            "settings": {
                "sample_rate": 3,
                "confidence_threshold": 0.3,
                "generic_confidence": 0.5,
                "tracking_enabled": true,
                "merge_enabled": true,
                "same_species_merge_gap": 120,
                "hierarchical_merge_enabled": true,
                "hierarchical_merge_gap": 120,
                "min_specific_detections": 2
            }
        }
        """
        try:
            data = await request.json()
            clip_path = data.get('path')
            settings_override = data.get('settings', {})
        except Exception:
            return web.Response(status=400, text="Invalid JSON body")
        
        if not clip_path:
            return web.Response(status=400, text="Missing 'path' parameter")
        
        # The post-processor renames the file it is given and writes key
        # frames and a log beside it, so the path must stay in the archive.
        loop = asyncio.get_running_loop()
        full_path = await loop.run_in_executor(None, self._confined_clip_path, clip_path)
        if full_path is None:
            return web.Response(status=403, text="Invalid path")
        if not await loop.run_in_executor(None, full_path.is_file):
            return web.Response(status=404, text="Clip not found")
        
        # Settings from config plus the request's overrides, by the same
        # mapping the live path and the recovery sweep use. Built before the
        # clip is claimed: nothing below this point may fail without
        # releasing the claim.
        if settings_override is None:
            settings_override = {}
        if not isinstance(settings_override, dict):
            return web.Response(status=400, text="'settings' must be an object")
        from .postprocess import build_processing_settings, excluded_species_for
        clip_cfg = self.runtime.general.clip if self.runtime else None
        # The clip's camera's exclusions, which decide its name as they did
        # when the live event analysed it.
        try:
            camera_id = full_path.relative_to(self.storage_root / 'clips').parts[0]
        except (ValueError, IndexError):
            camera_id = None
        try:
            settings = build_processing_settings(
                clip_cfg, settings_override,
                exclude_species=excluded_species_for(self.runtime, camera_id),
            )
        except Exception as e:  # noqa: BLE001 - whatever a bad value raises is a bad request
            return web.Response(status=400, text=f"Invalid settings: {e}")

        # Prevent duplicate processing - check if already in progress, here
        # or in the pipeline (a live event or the recovery sweep).
        job_key = clip_path
        registry = self.analysis_registry
        if job_key in self.reprocessing_jobs:
            existing = self.reprocessing_jobs[job_key]
            LOGGER.warning("Duplicate reprocess request for %s, already started at %s", 
                          clip_path, existing.get('started'))
            return web.json_response({
                'success': False,
                'error': f"Processing already in progress (started {existing.get('started')})"
            }, status=409)  # Conflict
        if registry is not None and not registry.begin(full_path, source='reanalyze'):
            LOGGER.warning("Reprocess request for %s while the pipeline is analysing it (%s)",
                           clip_path, registry.source_of(full_path))
            return web.json_response({
                'success': False,
                'error': "The pipeline is already analysing this clip; its result will appear shortly"
            }, status=409)  # Conflict

        # From here to the ``finally`` the clip is claimed. The claim used to
        # be taken before the detector was built and the settings parsed,
        # outside the try: a detector that would not load (CUDA out of
        # memory, missing Kaggle credentials) or a ``settings`` that was not
        # an object left the clip "Analyzing..." until the next restart, every
        # further reanalysis answered 409 and the recovery sweep skipped it.
        self.reprocessing_jobs[job_key] = {
            'started': datetime.now(tz=CENTRAL_TZ).isoformat(),
            'clip_name': full_path.stem,
            'camera': full_path.parent.name,
        }

        LOGGER.info("Reprocess settings: spatial_merge_iou=%.2f, spatial_merge_enabled=%s, tracking=%s",
                   settings.spatial_merge_iou, settings.spatial_merge_enabled, settings.tracking_enabled)

        def do_reprocess():
            from .postprocess import ClipPostProcessor
            # On this executor thread, never on the event loop: the first
            # use after a restart loads SpeciesNet, which takes long enough
            # to stall every camera, stream and PTZ dead-man behind it.
            detector = self._postprocess_detector_for(full_path)
            LOGGER.info("Reprocess using %s detector", detector.backend_name)
            processor = ClipPostProcessor(
                detector=detector,
                storage_root=self.storage_root,
                settings=settings,
            )
            return processor.process_clip(
                full_path,
                update_filename=True,
                regenerate_thumbnails=True,
            )

        try:
            result = await loop.run_in_executor(None, do_reprocess)
        except Exception as e:  # noqa: BLE001 - reported to the page, not left as a bare 500
            LOGGER.error("Reprocess of %s failed: %s", clip_path, e, exc_info=True)
            return web.json_response({'success': False, 'error': str(e)}, status=500)
        finally:
            # Remove from active jobs
            self.reprocessing_jobs.pop(job_key, None)
            if registry is not None:
                registry.end(full_path)
            # The clip may have a new name and has new key frames: the
            # archive must not go on listing the old ones.
            self._invalidate_scan_cache()
        
        if result.success:
            # Log thumbnail paths for debugging
            LOGGER.info("Reprocess complete. Thumbnails saved: %s", 
                       [str(p) for p in result.thumbnails_saved])
            
            return web.json_response({
                'success': True,
                'original_species': result.original_species,
                'new_species': result.new_species,
                'confidence': result.confidence,
                'frames_analyzed': result.frames_analyzed,
                'total_frames': result.total_frames,
                'raw_detections': result.raw_detections,
                'filtered_detections': result.filtered_detections,
                'species_found': list(result.species_results.keys()),
                'tracks_detected': result.tracks_detected,
                'thumbnails_saved': len(result.thumbnails_saved),
                'thumbnail_paths': [str(p) for p in result.thumbnails_saved],
                'renamed': result.new_path is not None,
                'new_path': str(result.new_path.relative_to(self.storage_root / 'clips')) if result.new_path else None,
                'settings_used': result.settings_used.to_dict() if result.settings_used else None,
            })
        else:
            return web.json_response({
                'success': False,
                'error': result.error,
            }, status=500)

    async def handle_get_processing_log(self, request):
        """Get processing log JSON for a recording."""
        rel_path = request.match_info['path']
        loop = asyncio.get_running_loop()
        # Off the event loop: the log can run to megabytes and sits on NFS.
        status, payload = await loop.run_in_executor(None, self._read_processing_log, rel_path)
        if isinstance(payload, str):
            return web.Response(status=status, text=payload)
        return web.json_response(payload, status=status)

    def _read_processing_log(self, rel_path: str) -> tuple:
        """``(status, body)`` for the processing-log endpoint; a str body is plain text."""
        clip_path = self._confined_clip_path(rel_path)
        if clip_path is None:
            return 403, "Invalid path"
        if not clip_path.exists():
            return 404, "Clip not found"

        log_path = clip_path.with_suffix('.log.json')
        if not log_path.exists():
            return 200, {
                'exists': False,
                'message': 'No processing log available. Reanalyze the recording to generate one.'
            }

        try:
            with open(log_path, 'r') as f:
                log_data = json.load(f)
            if isinstance(log_data, dict) and not log_data.keys() - {'clip', 'seen_live'}:
                # Parked for an analysis that has not finished: no log yet.
                return 200, {'exists': False, 'message': 'This recording has not been analyzed yet.'}
            return 200, {'exists': True, 'data': log_data}
        except Exception as e:
            LOGGER.warning("Failed to read processing log: %s", e)
            return 500, {'exists': False, 'message': f'Error reading log: {str(e)}'}

    def _get_clip_detail(self, rel_path: str) -> dict | None:
        """Get detailed information about a specific clip."""
        import json
        
        clips_dir = self.storage_root / 'clips'
        clip_path = self._confined_clip_path(rel_path)
        
        if clip_path is None or not clip_path.exists() or not clip_path.is_file():
            return None
        
        stat = clip_path.stat()
        species_display, raw_species = self._parse_species_from_filename(clip_path.name)
        # The sidecar names the thumbnails and carries the track timing, so
        # it is read once and shared with the thumbnail lookup.
        log_data = self._read_sidecar(clip_path)
        thumbnails = self._get_thumbnails_for_clip(clip_path, log_data=log_data)
        pets = pets_in_log(log_data)

        track_info = {}
        video_fps = 15.0  # Default
        tracks_by_index = {}  # Index -> track data
        tracks_by_species = {}  # Fallback for old-format thumbnails

        if log_data:
            try:
                # Get video FPS for time calculation
                if log_data.get('video', {}).get('fps'):
                    video_fps = log_data['video']['fps']
                
                # Build track info - now keyed by track INDEX (order) not species
                # This preserves individual track timing even for same-species tracks
                tracking_summary = log_data.get('tracking_summary', {})
                
                if tracking_summary and tracking_summary.get('tracks'):
                    # Sort tracks by first_frame to match thumbnail generation order
                    sorted_tracks = sorted(
                        tracking_summary['tracks'],
                        key=lambda t: t.get('first_frame', 0)
                    )
                    
                    for track_idx, track in enumerate(sorted_tracks):
                        species_name = track.get('best_species', '')
                        if species_name:
                            # Convert frames to timestamps
                            first_frame = track.get('first_frame', 0)
                            last_frame = track.get('last_frame', 0)
                            start_sec = first_frame / video_fps
                            end_sec = last_frame / video_fps
                            
                            common_name = archive_name(species_name)
                            
                            # Store by track index for new-format thumbnails
                            tracks_by_index[track_idx] = {
                                'track_id': track.get('track_id'),
                                'start_time': start_sec,
                                'end_time': end_sec,
                                'duration': end_sec - start_sec,
                                'confidence': track.get('best_confidence', 0),
                                'species': common_name,
                            }
                            
                            # Also store by species for old-format thumbnail fallback
                            # But DON'T merge - keep the first one (highest confidence usually)
                            if common_name not in tracks_by_species:
                                tracks_by_species[common_name] = tracks_by_index[track_idx]
                                
            except Exception as e:
                LOGGER.warning("Failed to load processing log: %s", e)
        
        # Enrich thumbnails with track timing
        for thumb in thumbnails:
            # First try to match by track_index (new format thumbnails)
            track_idx = thumb.get('track_index')
            if track_idx is not None and track_idx in tracks_by_index:
                ti = tracks_by_index[track_idx]
                thumb['start_time'] = ti['start_time']
                thumb['end_time'] = ti['end_time']
                thumb['duration'] = ti['duration']
                thumb['track_id'] = ti['track_id']
                thumb['confidence'] = ti['confidence']
            else:
                # Fallback: match by species name (old format thumbnails)
                thumb_species = thumb.get('species', '')
                if thumb_species in tracks_by_species:
                    ti = tracks_by_species[thumb_species]
                    thumb['start_time'] = ti['start_time']
                    thumb['end_time'] = ti['end_time']
                    thumb['duration'] = ti['duration']
                    thumb['track_id'] = ti['track_id']
                    thumb['confidence'] = ti['confidence']

            if thumb.get('track_id') in pets:
                thumb['pet'] = pets[thumb['track_id']]

            # A reanalysis writes its key frames under the old names. The
            # version makes the URL change with the picture, or the open page
            # keeps the one it has.
            try:
                thumb['url'] += f"?v={(clips_dir / thumb['path']).stat().st_mtime_ns}"
            except OSError:
                pass        # gone since it was listed
        
        # Determine camera from path; a manual clip sits in no camera's
        # directory and carries it in its name.
        parts = rel_path.split('/')
        manual_camera = manual_clip_camera(clip_path.name) if len(parts) == 1 else None
        if manual_camera:
            # Its name holds no species either; say what the archive says.
            species_display, raw_species = 'Manual clip', 'manual'
        camera = parts[0] if len(parts) > 1 else (manual_camera or 'unknown')
        
        # Get global processing settings from runtime config
        clip_cfg = self.runtime.general.clip if self.runtime else None
        global_settings = {
            'sample_rate': getattr(clip_cfg, 'sample_rate', 3) if clip_cfg else 3,
            'confidence_threshold': getattr(clip_cfg, 'post_analysis_confidence', 0.3) if clip_cfg else 0.3,
            'generic_confidence': getattr(clip_cfg, 'post_analysis_generic_confidence', 0.5) if clip_cfg else 0.5,
            'tracking_enabled': getattr(clip_cfg, 'tracking_enabled', True) if clip_cfg else True,
            # Under the name a reanalysis takes it by.
            'same_species_merge_gap': getattr(clip_cfg, 'track_merge_gap', 120) if clip_cfg else 120,
            'spatial_merge_enabled': getattr(clip_cfg, 'spatial_merge_enabled', True) if clip_cfg else True,
            'spatial_merge_iou': getattr(clip_cfg, 'spatial_merge_iou', 0.3) if clip_cfg else 0.3,
            'hierarchical_merge_enabled': getattr(clip_cfg, 'hierarchical_merge_enabled', True) if clip_cfg else True,
            'single_animal_mode': getattr(clip_cfg, 'single_animal_mode', False) if clip_cfg else False,
            'thumbnail_cropped': getattr(clip_cfg, 'thumbnail_cropped', True) if clip_cfg else True,
        }
        
        return {
            'path': rel_path,
            'filename': clip_path.name,
            'camera': camera,
            'species': species_display,
            'raw_species': raw_species,
            **({'pets': sorted(set(pets.values()))} if pets and raw_species == PET_SPECIES else {}),
            'time': clip_start_time(clip_path, stat),
            'size': stat.st_size,
            'size_mb': stat.st_size / (1024 * 1024),
            'thumbnails': thumbnails,
            # The same choice the archive card makes, so the player has a
            # poster. The page read ``clip.thumbnail`` and this payload
            # never carried one, so there was none until play.
            'thumbnail': primary_thumbnail({'species': species_display, 'thumbnails': thumbnails}),
            'fps': video_fps,
            'global_settings': global_settings,
            'unfinished': is_unclassified_clip(clip_path) and not has_analysis_sidecar(clip_path),
        }

    def _renamed_clip(self, rel_path: str) -> 'str | None':
        """Where a clip that is no longer at ``rel_path`` went, if it was renamed.

        Post-processing renames ``<epoch>_animal.mp4`` to the species it
        found, in place. A page that was watching the old name can follow it
        when exactly one clip with that epoch remains in the directory.
        """
        clip_path = self._confined_clip_path(rel_path)
        if clip_path is None or clip_path.suffix.lower() != '.mp4' or not is_unclassified_clip(clip_path):
            return None
        epoch = clip_path.stem.split('_', 1)[0]
        try:
            matches = [p for p in clip_path.parent.glob(f"{epoch}_*.mp4") if p.name != clip_path.name]
        except OSError:
            return None
        if len(matches) != 1:
            return None
        return str(matches[0].relative_to(self.storage_root / 'clips'))

    def _recording_disk_stats(self):
        """The disk events record to first, when it is not the archive's; else None.

        Every event streams into ``logs_root/event_temp`` and reaches the
        archive only once it closes. When that disk filled in October 2026,
        every clip stopped where its recording ran out of room, and this page
        said nothing: its Disk gauge reads the archive.
        """
        import psutil
        try:
            if _same_filesystem(self.logs_root, self.storage_root):
                return None
        except OSError as err:
            if not self.logs_root.exists():
                return None
            # It is the archive that cannot be read, so it is not this disk,
            # and this is when this one fills with what could not be saved.
            LOGGER.debug("Cannot tell whether the archive has a disk of its own: %s", err)
        try:
            disk = psutil.disk_usage(str(self.logs_root))
        except Exception as err:  # noqa: BLE001 - telemetry is best effort
            LOGGER.debug("Recording disk figures unavailable: %s", err)
            return None
        return {
            'percent': disk.percent,
            'used_gb': round(disk.used / (1024**3), 1),
            'total_gb': round(disk.total / (1024**3), 1),
            'free_gb': round(disk.free / (1024**3), 1),
        }

    def _unsaved_recordings_stats(self):
        """Event recordings whose clip could not be saved yet, and their size."""
        count, size = 0, 0
        if self.storage is not None:
            try:
                for recording in self.storage.kept_recordings():
                    try:
                        size += recording.stat().st_size
                    except OSError:
                        continue
                    count += 1
            except Exception as err:  # noqa: BLE001 - telemetry is best effort
                LOGGER.debug("Unsaved recordings unavailable: %s", err)
        return {'count': count, 'gb': round(size / (1024**3), 1)}

    def _monitor_host_stats(self):
        """System, GPU, detector and recent-clip figures for /api/monitor.

        Runs on an executor thread, never on the event loop: the disk
        figure is a statvfs on the storage root and the recent-clip scan
        lists it, and on the production host that root is an NFS mount.
        Done on the loop, a slow NFS server froze every camera worker and
        every request in this process for as long as it took to answer.
        Returns ``(system, gpu, detector_info, recent_clips)``.
        """
        import psutil

        # System stats. The disk is the archive's, the one that can be away;
        # read on its own so the host's figures survive it.
        system = dict(_EMPTY_SYSTEM_STATS)
        try:
            # interval=None compares with the previous call instead of
            # sleeping 100 ms; the first call after startup reads 0.
            cpu_percent = psutil.cpu_percent(interval=None)
            memory = psutil.virtual_memory()
            system.update({
                'cpu_percent': cpu_percent,
                'memory_percent': memory.percent,
                'memory_used_gb': round(memory.used / (1024**3), 1),
                'memory_total_gb': round(memory.total / (1024**3), 1),
            })
        except Exception as err:  # noqa: BLE001 - telemetry is best effort
            LOGGER.debug("CPU and memory figures unavailable: %s", err)
        try:
            disk = psutil.disk_usage(str(self.storage_root))
            system.update({
                'disk_percent': disk.percent,
                'disk_used_gb': round(disk.used / (1024**3), 1),
                'disk_total_gb': round(disk.total / (1024**3), 1),
            })
        except Exception as err:  # noqa: BLE001 - telemetry is best effort
            LOGGER.debug("Archive disk figures unavailable: %s", err)
        system['recording_disk'] = self._recording_disk_stats()
        system['unsaved_recordings'] = self._unsaved_recordings_stats()

        # GPU stats (NVIDIA)
        gpu = {
            'available': False,
            'name': None,
            'utilization': 0,
            'memory_percent': 0,
            'memory_used_mb': 0,
            'memory_total_mb': 0,
            'temperature': 0,
            'power_draw': 0,
            'power_limit': 0,
        }
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            
            gpu['available'] = True
            gpu['name'] = pynvml.nvmlDeviceGetName(handle)
            if isinstance(gpu['name'], bytes):
                gpu['name'] = gpu['name'].decode('utf-8')
            
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu['utilization'] = util.gpu
            
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpu['memory_used_mb'] = round(mem_info.used / (1024**2))
            gpu['memory_total_mb'] = round(mem_info.total / (1024**2))
            gpu['memory_percent'] = round((mem_info.used / mem_info.total) * 100, 1)
            
            try:
                gpu['temperature'] = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            except:
                pass
            
            try:
                gpu['power_draw'] = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000, 1)  # mW to W
                gpu['power_limit'] = round(pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000, 1)
            except:
                pass
            
            pynvml.nvmlShutdown()
        except ImportError:
            pass  # pynvml not installed
        except Exception as e:
            LOGGER.debug("GPU monitoring unavailable: %s", e)
        
        # Each figure is its own attempt. One failure used to be caught by
        # the handler and answered with every figure blank, so a detector
        # stand-in without a backend name (the dev harness) or a stalled
        # archive listing showed as a dead host: CPU 0, disk 0, no clips.
        # Detector info
        detector_info = {
            'backend': 'unknown',
            'country': None,
        }
        try:
            if self.workers:
                worker = next(iter(self.workers.values()))
                detector_info['backend'] = worker.detector.backend_name
                # Get location from config, not detector object
                detector_cfg = worker.runtime.general.detector
                country = getattr(detector_cfg, 'country', None) or ''
                region = getattr(detector_cfg, 'admin1_region', None) or ''
                if country and region:
                    detector_info['country'] = f"{country} {region}"
                elif country:
                    detector_info['country'] = country
        except Exception as err:  # noqa: BLE001 - telemetry is best effort
            LOGGER.debug("Detector figures unavailable: %s", err)
        
        # Recent clips (last 5)
        recent_clips = []
        try:
            clips_dir = self.storage_root / 'clips'
            if clips_dir.exists():
                # The archive's own scan, newest first. This used to glob
                # ``<camera>/*.mp4``, one level above the day directories the
                # pipeline writes to, so the panel was permanently empty; and it
                # put the (display, raw) tuple in 'species', which the page would
                # have rendered as "Deer,deer".
                recent = self._recent_clips_for_monitor()
                pets = self._pets_named(recent)
                for clip in recent:
                    recent_clips.append({
                        'path': clip['path'],
                        'species': clip['species'],
                        'time': clip['time'].isoformat(),
                        'camera': clip['camera'],
                        'thumbnail': primary_thumbnail(clip),
                        'unusual': bool(clip.get('unusual')),
                        **({'pets': pets[clip['path']]} if clip['path'] in pets else {}),
                    })
        except Exception as err:  # noqa: BLE001 - telemetry is best effort
            LOGGER.debug("Recent clips unavailable: %s", err)

        return system, gpu, detector_info, recent_clips

    # A camera's perf window is ten seconds and only closes while frames
    # arrive; older than this, the camera has stopped delivering them.
    PERF_STALE_AFTER_S = 30.0

    def _camera_detection_figures(self, worker) -> dict:
        """How much of what a camera records gets checked, and why not the rest.

        From the worker's last ten-second perf window. ``checked_fps`` of
        ``capture_fps`` were run through the live detector; the rest were
        either never taken (the detector was still busy with an earlier
        frame, ``busy_fps``) or taken and turned away before it ran: too
        blurry for ``thresholds.blur_threshold`` (``blurry_fps``), or the PTZ
        still settling (``settling_fps``).
        """
        try:
            camera = worker.camera
            thresholds = getattr(camera, 'thresholds', None)
            summary = worker.motion_gate_summary() if hasattr(worker, 'motion_gate_summary') else {}
            figures = {
                'detect_enabled': bool(getattr(camera, 'detect_enabled', True)),
                'blur_threshold': getattr(thresholds, 'blur_threshold', None),
                'detection': None,
                # The last one-minute roll-up of motion.MotionGate: how much
                # it skipped (or, observing, would have) and how many of
                # those frames held a detection.
                'motion_gate': {
                    'mode': getattr(thresholds, 'motion_gate', 'off'),
                    'summary': summary if summary and (_time.time() - summary.get('at', 0)) < 180 else None,
                },
            }
            perf = worker.get_perf_stats() if hasattr(worker, 'get_perf_stats') else {}
            at = perf.get('at')
            if not perf or at is None or (_time.time() - at) > self.PERF_STALE_AFTER_S:
                return figures
            window = perf.get('window_sec') or 0
            busy = perf.get('frames_dropped_busy', 0)
            figures['detection'] = {
                'window_s': window,
                'capture_fps': perf.get('capture_fps', 0.0),
                'checked_fps': perf.get('inferred_fps', 0.0),
                'busy_fps': round(busy / window, 2) if window else 0.0,
                'blurry_fps': perf.get('skipped_blur_fps', 0.0),
                'settling_fps': perf.get('skipped_settle_fps', 0.0),
                'no_motion_fps': perf.get('skipped_motion_fps', 0.0),
                'frame_age_ms': perf.get('frame_age_avg_ms'),
            }
            return figures
        except Exception as err:  # noqa: BLE001 - telemetry is best effort
            LOGGER.debug("Detection figures unavailable for %s: %s", getattr(worker, 'camera', None), err)
            return {'detect_enabled': None, 'blur_threshold': None, 'detection': None, 'motion_gate': None}

    def _detector_capacity(self) -> dict:
        """Share of the last minute each model ran, and the clips waiting for analysis.

        See ``detector.ModelBusyMeter``: what the monitor's capacity card
        shows in place of the raw GPU utilisation.
        """
        try:
            from .detector import MODEL_BUSY
            capacity = MODEL_BUSY.summary()
        except Exception as err:  # noqa: BLE001 - telemetry is best effort
            LOGGER.debug("Model busy figures unavailable: %s", err)
            return {'available': False}
        capacity['available'] = True
        waiting = None
        for worker in self.workers.values():
            queue_ = getattr(type(worker), '_analysis_workers', None)
            if queue_ is not None:
                try:
                    waiting = int(queue_.waiting)
                except Exception:  # noqa: BLE001
                    waiting = None
                break
        capacity['analysis_waiting'] = waiting
        return capacity

    async def handle_get_monitor_data(self, request):
        """Get real-time pipeline monitoring data as JSON."""
        cameras = []
        for camera_id, worker in self.workers.items():
            # The verdict /api/cameras gives. "Has a frame" alone kept a
            # camera "connected" for good after its first frame: in November
            # 2026 cam1's stream was gone for 37 hours and this card stayed
            # green, its buffer still full of the last frames before the drop.
            stream = self._stream_state(worker)
            camera_data = {
                'id': camera_id,
                'name': worker.camera.name,
                'location': worker.camera.location,
                'status': _MONITOR_STATUS[stream['state']],
                'frame_age': stream['frame_age'],
                'buffer_frames': worker.clip_buffer.frame_count,
                'buffer_max_frames': worker.clip_buffer.max_frames,
                'buffer_seconds': round(worker.clip_buffer.duration, 1),
                # What it holds when full at the rate frames arrive, which
                # can be less than the configured time.
                'buffer_max_seconds': round(
                    getattr(worker.clip_buffer, 'capacity_seconds', worker.clip_buffer.max_seconds), 1),
                'event_active': worker.event_state is not None,
                # Closest name first: the live page shows only that one.
                'event_species': list(dict.fromkeys(
                    get_common_name(s) for s in sorted(
                        worker.event_state.species, key=lambda s: (-species_rank(s), s))
                )) if worker.event_state else [],
                'event_duration': round(worker.event_state.duration, 1) if worker.event_state else 0,
                'event_confidence': round(worker.event_state.max_confidence, 3) if worker.event_state else 0,
                'tracking_enabled': worker.tracking_enabled,
                'tracks_active': len(worker.event_state.tracker.tracks) if worker.event_state and worker.event_state.tracker else 0,
            }
            camera_data.update(self._camera_detection_figures(worker))
            cameras.append(camera_data)
        
        # Host figures are gathered off the loop (see _monitor_host_stats) on
        # a thread of their own: a stalled NFS call must not take one of the
        # default pool's threads, which the camera capture loops run on, and
        # psutil keeps its "since the last call" CPU sample per thread, so
        # the figure is only meaningful when every poll lands on the same one.
        executor = getattr(self, '_stats_executor', None)
        if executor is None:
            import concurrent.futures
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='monitor-stats')
            self._stats_executor = executor
        loop = asyncio.get_running_loop()
        try:
            system, gpu, detector_info, recent_clips = await loop.run_in_executor(
                executor, self._monitor_host_stats
            )
        except Exception as err:  # noqa: BLE001 - telemetry is best effort
            LOGGER.debug("Host stats unavailable: %s", err)
            system, gpu, detector_info, recent_clips = (
                dict(_EMPTY_SYSTEM_STATS), dict(_EMPTY_GPU_STATS), {'backend': 'unknown', 'country': None}, []
            )

        # Active reprocessing jobs
        reprocessing = list(self.reprocessing_jobs.values())
        analysis_active = self.analysis_registry.active() if self.analysis_registry is not None else []
        recovery = None
        if self.recovery is not None:
            try:
                recovery = self.recovery.status()
            except Exception:  # noqa: BLE001 - telemetry is best effort
                recovery = None
        
        return web.json_response({
            'timestamp': datetime.now(tz=CENTRAL_TZ).isoformat(),
            'cameras': cameras,
            'system': system,
            'gpu': gpu,
            'capacity': self._detector_capacity(),
            'detector': detector_info,
            'recent_clips': recent_clips,
            'reprocessing_jobs': reprocessing,
            'analysis_active': analysis_active,
            'recovery': recovery,
        })

    async def handle_get_logs(self, request):
        """Get recent logs from journalctl or log files."""
        from collections import deque

        # Get query params
        camera_id = request.query.get('camera', None)
        # Bounded and forgiving: a non-integer used to be a 500, and limit=0
        # returned everything the fetch cap allowed (logs[-0:] is the whole
        # list).
        minutes = _query_int(request.query.get('minutes'), default=30, low=1, high=7 * 24 * 60)
        level = request.query.get('level', 'all')  # all, error, warning
        log_type = request.query.get('type', 'all')  # all, no-http, detection, tracking, events, clips, errors
        limit = _query_int(request.query.get('limit'), default=200, low=1, high=2000)

        # Custom time range support (overrides minutes if provided)
        start_time = request.query.get('start', None)  # ISO format: 2026-01-17T10:00
        end_time = request.query.get('end', None)  # ISO format: 2026-01-17T12:00

        logs = []
        source = 'none'
        error_msg = None
        skipped_count = 0

        # Known camera IDs for message-body camera attribution and filtering
        # (the whole pipeline now runs in a single systemd unit, so we can't
        # rely on the unit name).
        camera_patterns = [(cid, re.compile(rf'\b{re.escape(cid)}\b')) for cid in self.workers]
        loop = asyncio.get_running_loop()

        # Parse custom time range if provided
        time_range_start = None
        time_range_end = None
        if start_time and end_time:
            try:
                # Parse ISO format datetime-local (2026-01-17T10:00)
                time_range_start = datetime.fromisoformat(start_time).replace(tzinfo=CENTRAL_TZ)
                time_range_end = datetime.fromisoformat(end_time).replace(tzinfo=CENTRAL_TZ)
            except ValueError as e:
                LOGGER.warning("Invalid time range format: %s", e)

        def _camera_in(body):
            """The first known camera id that appears as a whole word."""
            for cid, pattern in camera_patterns:
                if pattern.search(body):
                    return cid
            return ''

        # Reading thousands of lines takes long enough to hold up every
        # camera, so both readers run in an executor thread.
        def _parse_journal(stdout):
            """``(entries, how many were filtered out)`` from journalctl's JSON."""
            entries, skipped = [], 0
            for line in stdout.decode('utf-8', errors='replace').strip().split('\n'):
                if line:
                    try:
                        entry = json.loads(line)
                        # Parse journalctl JSON format
                        timestamp = entry.get('__REALTIME_TIMESTAMP', '')
                        if timestamp:
                            # Convert microseconds to seconds (Unix epoch)
                            ts = int(timestamp) / 1_000_000
                            time_str = datetime.fromtimestamp(ts, tz=CENTRAL_TZ).strftime('%H:%M:%S')
                        else:
                            ts = None
                            time_str = '--:--:--'

                        message = entry.get('MESSAGE', '')
                        if isinstance(message, list):
                            # journalctl emits non-UTF-8 payloads as byte arrays.
                            message = bytes(message).decode('utf-8', errors='replace')
                        try:
                            priority = int(entry.get('PRIORITY', 6))
                        except (TypeError, ValueError):
                            priority = 6

                        log_level, logger_name, body = _classify_log_line(message, priority)

                        # Level filter, from the prefix rather than -p:
                        # pre-prefix entries are all priority 6.
                        if level == 'error' and log_level != 'error':
                            skipped += 1
                            continue
                        if level == 'warning' and log_level not in ('error', 'warning'):
                            skipped += 1
                            continue

                        # Extract camera ID from the message body. The
                        # whole pipeline now runs in one systemd unit, so
                        # we look for any known camera id appearing as a
                        # whole-word token in the message.
                        cam = _camera_in(body)

                        # Per-camera filter: skip messages that don't
                        # mention the requested camera.
                        if camera_id and cam != camera_id:
                            skipped += 1
                            continue

                        # Apply server-side type filter (uses pre-compiled patterns)
                        if _matches_log_filter(body, log_type, logger_name, log_level):
                            entries.append({
                                'time': time_str,
                                'timestamp': ts,  # Unix epoch for client-side timezone conversion
                                'level': log_level,
                                'logger': logger_name,
                                'camera': cam,
                                'message': body,
                            })
                        else:
                            skipped += 1
                    except json.JSONDecodeError:
                        continue
            entries.reverse()       # read newest first; see --reverse below
            return entries, skipped

        def _read_log_files():
            """``(entries, how many were filtered out, how many files there are)``."""
            entries, skipped, found = [], 0, 0
            if not self.logs_root or not self.logs_root.exists():
                return entries, skipped, found
            # Use custom time range or fall back to minutes
            if time_range_start:
                cutoff = time_range_start
                cutoff_end = time_range_end
            else:
                cutoff = datetime.now(tz=CENTRAL_TZ) - timedelta(minutes=minutes)
                cutoff_end = None

            # Helper to parse log timestamps (uses pre-compiled regexes)
            def parse_log_timestamp(line):
                """Try to extract datetime from log line. Returns (datetime, time_str, unix_ts) or (None, time_str, None)."""
                full_match = _TS_FULL_RE.search(line)
                if full_match:
                    try:
                        dt = datetime.strptime(f"{full_match.group(1)} {full_match.group(2)}", '%Y-%m-%d %H:%M:%S')
                        dt = dt.replace(tzinfo=CENTRAL_TZ)
                        return dt, full_match.group(2), dt.timestamp()
                    except ValueError:
                        pass

                # Time-only fallback. Naively combining with "today" misorders
                # entries written shortly before midnight (they look like
                # they're in the future). If the resulting datetime is more
                # than ~1 minute ahead of "now", assume the line was written
                # yesterday.
                time_match = _TS_TIME_RE.search(line)
                if time_match:
                    time_str = time_match.group(1)
                    try:
                        now = datetime.now(tz=CENTRAL_TZ)
                        t = datetime.strptime(time_str, '%H:%M:%S').time()
                        dt = datetime.combine(now.date(), t, tzinfo=CENTRAL_TZ)
                        if dt - now > timedelta(minutes=1):
                            dt -= timedelta(days=1)
                        return dt, time_str, dt.timestamp()
                    except ValueError:
                        return None, time_str, None

                return None, '--:--:--', None

            # App log file only: animaltracker.log is what cli.attach_file_log()
            # writes when stderr is not the systemd journal. The bare '*.log'
            # glob would also match 'web_access.log' (HTTP access log), which
            # can be huge and is pure noise.
            log_patterns = ['animaltracker*.log']
            # For custom time range, read more lines to ensure we capture the full range
            max_lines_per_file = 10000 if time_range_start else 500
            for pattern in log_patterns:
                for log_file in self.logs_root.glob(pattern):
                    found += 1
                    try:
                        # deque(..., maxlen=N) keeps only the last N lines in
                        # constant memory (vs f.readlines()[-N:] which loads
                        # the whole file).
                        with open(log_file, 'r', errors='replace') as f:
                            lines = deque(f, maxlen=max_lines_per_file)
                        for line in lines:
                            line = line.rstrip('\n').rstrip('\r')
                            if not line:
                                continue

                            log_level, logger_name, body = _classify_log_line(line)

                            # Filter by level
                            if level == 'error' and log_level != 'error':
                                continue
                            if level == 'warning' and log_level not in ('error', 'warning'):
                                continue

                            # Extract and filter by timestamp
                            log_dt, time_str, unix_ts = parse_log_timestamp(line)

                            # Apply time range filter if we could parse the timestamp
                            if log_dt:
                                if log_dt < cutoff:
                                    continue  # Before start time
                                if cutoff_end and log_dt > cutoff_end:
                                    continue  # After end time

                            # Camera attribution from message body
                            cam = _camera_in(body)

                            if camera_id and cam != camera_id:
                                skipped += 1
                                continue

                            # Apply server-side type filter
                            if _matches_log_filter(body, log_type, logger_name, log_level):
                                entries.append({
                                    'time': time_str,
                                    'timestamp': unix_ts,  # Unix epoch for client-side timezone conversion
                                    'level': log_level,
                                    'logger': logger_name,
                                    'camera': cam,
                                    'message': body[:500],  # Truncate long lines
                                })
                            else:
                                skipped += 1
                    except (OSError, UnicodeDecodeError) as e:
                        LOGGER.warning("Failed to read log file %s: %s", log_file, e)
                        continue
            return entries, skipped, found

        # Try journalctl first (for systemd systems)
        try:
            # Build journalctl command
            cmd = [
                'journalctl',
                '--no-pager',
                '-o', 'json',
                # Newest first, so that -n keeps the newest of the window
                # whatever the journalctl version; the list is sorted below.
                '--reverse',
            ]

            # Add time range - either custom or relative
            relative_window = False
            if time_range_start and time_range_end:
                # The limit the page asked for is applied after filtering
                cmd.extend(['--since', time_range_start.strftime('%Y-%m-%d %H:%M:%S')])
                cmd.extend(['--until', time_range_end.strftime('%Y-%m-%d %H:%M:%S')])
            else:
                relative_window = True
                cmd.extend(['--since', f'{minutes} minutes ago'])

            # Single unified service runs the whole pipeline. Per-camera
            # filtering is done via message substring match below since all
            # cameras log to the same systemd unit.
            cmd.extend(['-u', 'animaltracker.service'])

            # Push the type/level filter down into journalctl (a superset of
            # what the Python filters accept), so that with a relative window
            # -n counts matching entries and a sparse type is not crowded out
            # by the periodic lines around it.
            grep = _journal_grep_pattern(log_type, level)
            plain_cmd = list(cmd)
            if grep:
                cmd.extend(['--grep', grep, '--case-sensitive=false'])
            if relative_window:
                if grep:
                    fetch_limit = max(limit * 2, 1000)
                elif log_type == 'all':
                    fetch_limit = max(limit * 2, 500)
                else:
                    fetch_limit = max(limit * 4, 2000)
                cmd.extend(['-n', str(fetch_limit)])
                plain_cmd.extend(['-n', str(max(limit * 4, 2000))])
            else:
                for argv in (cmd, plain_cmd):
                    argv.extend(['-n', str(CUSTOM_RANGE_MAX_ENTRIES)])

            async def _run_journalctl(argv):
                LOGGER.debug("Running journalctl: %s", ' '.join(argv))
                # Run journalctl asynchronously so we don't block the event loop
                # while it executes (can take seconds on busy systems).
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=10)
                except asyncio.TimeoutError:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    raise
                code = proc.returncode if proc.returncode is not None else -1
                return code, out_b, err_b.decode('utf-8', errors='replace')

            returncode, stdout, stderr = await _run_journalctl(cmd)
            if returncode != 0 and grep:
                # A journalctl built without pattern-matching support rejects
                # --grep: fetch more and let the Python filters do the work.
                LOGGER.debug("journalctl --grep failed (%s); retrying without it",
                             stderr.strip()[:200])
                returncode, stdout, stderr = await _run_journalctl(plain_cmd)

            LOGGER.debug("journalctl returned: code=%d, stdout_len=%d, stderr=%s",
                        returncode, len(stdout), stderr[:200] if stderr else '')

            if returncode == 0 and stdout.strip():
                source = 'journalctl'
                entries, skipped = await loop.run_in_executor(None, _parse_journal, stdout)
                logs.extend(entries)
                skipped_count += skipped
            elif returncode != 0:
                error_msg = stderr[:200] if stderr else f'Exit code {returncode}'
                LOGGER.warning("journalctl failed: %s", error_msg)
        except FileNotFoundError:
            error_msg = 'journalctl not found'
        except asyncio.TimeoutError:
            error_msg = 'journalctl timed out'
        except Exception as e:
            error_msg = str(e)
            LOGGER.debug("journalctl failed: %s", e)

        # Also read from log files and merge (not just fallback)
        entries, skipped, log_files_found = await loop.run_in_executor(None, _read_log_files)
        logs.extend(entries)
        skipped_count += skipped
        # Update source based on what we found
        if log_files_found > 0:
            if source == 'journalctl':
                source = 'journalctl+logfile'
            else:
                source = 'logfile'

        # Sort by timestamp (oldest first), then take last N and reverse for most recent first
        # This ensures we get the most recent logs within the time range
        logs.sort(key=lambda x: x.get('timestamp') or 0)  # Sort by timestamp ascending
        logs = logs[-limit:]  # Keep last N (most recent)
        logs.reverse()  # Most recent first
        
        # Determine final source description
        if source == 'none' and len(logs) > 0:
            source = 'unknown'  # We have logs but don't know where from
        
        response_data = {
            'source': source,
            'camera': camera_id,
            'minutes': minutes,
            'level': level,
            'type': log_type,
            'limit': limit,
            'count': len(logs),
            'skipped': skipped_count,
            'timezone': TIMEZONE_DISPLAY,
            'logs': logs,
        }
        # Include time range info if custom range was used
        if time_range_start and time_range_end:
            response_data['time_range'] = {
                'start': time_range_start.isoformat(),
                'end': time_range_end.isoformat(),
            }
        if error_msg and source in ('none', 'unknown'):
            response_data['error'] = error_msg

        return web.json_response(response_data)

    def _get_recent_detections(self):
        """Scan clips directory to get species detection counts per camera."""
        import re
        from collections import defaultdict
        
        clips_dir = self.storage_root / 'clips'
        if not clips_dir.exists():
            return {}
        
        # Count detections per camera per species
        detections = defaultdict(lambda: defaultdict(int))
        
        for cam_dir in clips_dir.iterdir():
            if not cam_dir.is_dir():
                continue
            
            cam_id = cam_dir.name
            
            # Scan all clips in this camera's directory
            for clip_file in cam_dir.rglob('*.mp4'):
                species = self._extract_species_from_filename(clip_file.name)
                for sp in species:
                    if sp and sp.lower() not in ('unknown', 'manual clip', 'no cv result', 'blank', 'empty'):
                        detections[cam_id][sp.lower()] += 1
        
        # Convert to regular dict and sort by count
        result = {}
        for cam_id, species_counts in detections.items():
            sorted_species = sorted(species_counts.items(), key=lambda x: x[1], reverse=True)
            result[cam_id] = {sp: count for sp, count in sorted_species[:40]}  # Top 40
        
        return result

    def _extract_species_from_filename(self, filename: str) -> list:
        """Extract species names from clip filename."""
        import re
        
        # Remove extension
        name = filename.rsplit('.', 1)[0]
        
        # Split by underscore, species is after the timestamp
        parts = name.split('_', 1)
        if len(parts) < 2:
            return []
        
        species_part = parts[1]
        
        # Remove UUIDs
        species_part = re.sub(r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}[;]*', '', species_part)
        
        species_list = []
        for part in species_part.split('+'):
            segments = [s.strip() for s in part.split(';') if s.strip()]
            for segment in reversed(segments):
                seg_lower = segment.lower()
                if seg_lower in ('no cv result', 'unknown', 'blank', 'empty', ''):
                    continue
                clean_name = segment.replace('_', ' ').lower()
                if clean_name and clean_name not in species_list:
                    species_list.append(clean_name)
                break
        
        return species_list

    # ------------------------------------------------------------------
    # /api/config — the settings editor's contract (see configstore.py)
    # ------------------------------------------------------------------

    def _stream_state(self, worker) -> dict:
        """Live, stale or offline, with the last frame's age: the one verdict
        /api/cameras, /api/monitor and the settings page all give."""
        now = _time.time()
        last_ts = float(getattr(worker, 'latest_frame_ts', 0.0) or 0.0)
        age = (now - last_ts) if last_ts > 0 else None
        connected = bool(getattr(worker, 'stream_connected', False))
        has_frame = getattr(worker, 'latest_frame', None) is not None
        if not has_frame:
            state = 'offline'
        elif not connected or (age is not None and age > STALE_AFTER_SECONDS):
            state = 'stale'
        else:
            state = 'live'
        return {'state': state, 'frame_age': round(age, 1) if age is not None else None}

    def _config_runtime_annotation(self, camera_id: str):
        """What the running process knows about one configured camera."""
        worker = self.workers.get(camera_id)
        if worker is None:
            return {'running': False}
        info = {'running': True}
        info.update(self._stream_state(worker))
        info['onvif_connected'] = bool(
            getattr(worker, 'onvif_client', None) and getattr(worker, 'onvif_profile_token', None)
        )
        info['profile_token'] = getattr(worker, 'onvif_profile_token', None)
        info['has_tracker'] = getattr(worker, 'ptz_tracker', None) is not None
        return info

    def _config_error_response(self, err: 'configstore.ConfigError', status: int):
        return web.json_response({
            'error': str(err),
            'problems': list(err.problems),
            'config_path': str(self.config_path) if self.config_path else None,
        }, status=status)

    async def handle_get_config(self, request):
        """GET /api/config — the validated file plus runtime annotations."""
        if not self.config_path:
            return web.json_response({'error': 'The server was started without a config path.'}, status=500)
        loop = asyncio.get_running_loop()
        recent = await loop.run_in_executor(None, self._get_recent_detections)
        try:
            payload = await loop.run_in_executor(
                None,
                lambda: configstore.describe(
                    self.config_path, self.runtime, self.workers,
                    self._config_runtime_annotation, recent,
                ),
            )
        except configstore.ConfigError as err:
            return self._config_error_response(err, 500)
        except OSError as err:
            return web.json_response({'error': f'Could not read {self.config_path}: {err}'}, status=500)
        return web.json_response(payload)

    async def handle_save_config(self, request):
        """POST /api/config — merge, validate, back up, write, apply live."""
        if not self.config_path:
            return web.json_response({'error': 'The server was started without a config path.'}, status=500)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({'error': 'Invalid JSON body'}, status=400)
        loop = asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(
                None, lambda: configstore.save(self.config_path, body, self.runtime, self.workers)
            )
        except configstore.ConfigError as err:
            return self._config_error_response(err, 400)
        except OSError as err:
            LOGGER.error("Failed to write %s: %s", self.config_path, err, exc_info=True)
            return web.json_response({
                'error': f'{self.config_path.name} was not written: {err}',
                'problems': [],
            }, status=500)

        for cam_id, patch in result.get('ptz_state', {}).items():
            try:
                self._update_ptz_state(cam_id, **patch)
            except Exception as err:  # noqa: BLE001 - the config is already saved
                LOGGER.warning("Could not sync ptz_state.json for %s: %s", cam_id, err)

        changes = result['changes']
        if result['written']:
            LOGGER.info(
                "Settings saved to %s (general: %s; cameras: %s; added: %s; removed: %s; live: %d) backup=%s",
                self.config_path, changes['general'], list(changes['cameras'].keys()),
                changes['added'], changes['removed'], len(result['applied_live']), result['backup'],
            )
        reasons = configstore.pending_restart(result['config'], self.runtime, self.workers)
        support = configstore.restart_support()
        return web.json_response({
            'status': 'ok',
            'written': result['written'],
            'backup': result['backup'],
            'applied_live': result['applied_live'],
            'changes': changes,
            'restart': {
                'required': bool(reasons),
                'reasons': reasons,
                'supported': support['supported'],
                'unit': support['unit'],
            },
        })

    async def handle_probe_camera(self, request):
        """POST /api/config/probe — test a stream URI, an ONVIF endpoint, or env names.

        Body: {"rtsp": {"uri", "transport"}, "onvif": {"host", "port",
        "username_env", "password_env"}, "env": ["NAME", ...]} — any subset.
        Secrets never travel: ONVIF credentials are looked up by env name.
        """
        try:
            body = await request.json()
        except Exception:
            return web.json_response({'error': 'Invalid JSON body'}, status=400)
        if not isinstance(body, dict):
            return web.json_response({'error': 'Body must be an object'}, status=400)
        loop = asyncio.get_running_loop()
        out = {}
        tasks = {}
        rtsp = body.get('rtsp')
        if isinstance(rtsp, dict):
            tasks['rtsp'] = loop.run_in_executor(
                None, lambda: configstore.probe_rtsp(str(rtsp.get('uri') or ''), str(rtsp.get('transport') or 'tcp'))
            )
        onvif = body.get('onvif')
        if isinstance(onvif, dict):
            tasks['onvif'] = loop.run_in_executor(
                None, lambda: configstore.probe_onvif(
                    str(onvif.get('host') or ''), onvif.get('port') or 80,
                    str(onvif.get('username_env') or ''), str(onvif.get('password_env') or ''),
                )
            )
        names = body.get('env')
        if isinstance(names, list):
            out['env'] = configstore.env_presence([str(n) for n in names][:50])
        for key, task in tasks.items():
            out[key] = await task
        return web.json_response(out)

    async def handle_restart(self, request):
        """POST /api/system/restart — restart the service through systemd."""
        support = configstore.restart_support()
        if not support['supported']:
            return web.json_response({
                'error': 'Not running under systemd, so the process cannot restart itself. '
                         'Restart it by hand (for example: sudo systemctl restart animaltracker).',
                'supported': False,
            }, status=501)
        unit = support['unit']
        LOGGER.warning("Restart requested from the settings page; restarting %s", unit)

        def _go():
            configstore.restart_now(unit)

        loop = asyncio.get_running_loop()
        # Answer first so the client sees the acknowledgement, then let go.
        loop.call_later(0.5, lambda: threading.Thread(target=_go, name='service-restart', daemon=True).start())
        return web.json_response({'status': 'restarting', 'unit': unit, 'process': PROCESS_ID})

    async def handle_set_secret(self, request):
        """POST /api/secrets — write one variable into config/secrets.env and this process.

        Body: ``{"name": "PUSHOVER_USER_KEY_X", "value": "..."}``; an empty
        or missing value removes the variable. Only names the saved
        configuration references are accepted (configstore.set_secret), and
        the value is never logged or echoed: the response carries the name,
        whether it is now set, and where the backup went.
        """
        if not self.config_path:
            return web.json_response({'error': 'The server was started without a config path.'}, status=500)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({'error': 'Invalid JSON body'}, status=400)
        if not isinstance(body, dict):
            return web.json_response({'error': 'Body must be an object', 'problems': []}, status=400)
        name = str(body.get('name') or '').strip()
        value = body.get('value')
        if value is not None and not isinstance(value, str):
            return web.json_response({'error': 'The value must be a string.', 'problems': []}, status=400)
        loop = asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(
                None, lambda: configstore.set_secret(self.config_path, name, value)
            )
        except configstore.ConfigError as err:
            return self._config_error_response(err, 400)
        except OSError as err:
            LOGGER.error("The secrets file was not written for %s: %s", name or '?', err)
            return web.json_response({
                'error': f'The secrets file was not written: {err}',
                'problems': [],
            }, status=500)
        result['status'] = 'ok'
        result['env'] = configstore.env_presence([name])
        return web.json_response(result)

    def _load_ptz_state(self) -> dict:
        """Load persisted PTZ state from file."""
        if not self.state_file or not self.state_file.exists():
            return {}
        try:
            with open(self.state_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            LOGGER.warning(f"Failed to load PTZ state: {e}")
            return {}
    
    def _save_ptz_state(self, state: dict) -> None:
        """Save PTZ state to file."""
        if not self.state_file:
            return
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.state_file, 'w') as f:
                json.dump(state, f, indent=2)
            LOGGER.debug(f"Saved PTZ state to {self.state_file}")
        except Exception as e:
            LOGGER.error(f"Failed to save PTZ state: {e}", exc_info=True)
    
    def _apply_ptz_state(self) -> None:
        """Apply persisted PTZ state to trackers after startup."""
        state = self._load_ptz_state()
        if not state:
            return
        
        for cam_id, cam_state in state.items():
            worker = self.workers.get(cam_id)
            if not worker:
                continue
            
            tracker = getattr(worker, 'ptz_tracker', None)
            if not tracker:
                continue
            
            # Restore patrol presets
            if 'patrol_presets' in cam_state:
                preset_tokens = cam_state['patrol_presets']
                tracker.patrol_presets = preset_tokens
                tracker._preset_tokens = preset_tokens
                tracker._current_preset_index = 0
                if preset_tokens:
                    LOGGER.info(f"Restored patrol presets for {cam_id}: {preset_tokens}")
                    # Initialize patrol if it's already active - move to first preset
                    from .ptz_tracker import PTZMode
                    if tracker._mode == PTZMode.PATROL or tracker._patrol_active:
                        tracker._goto_current_preset()
                        LOGGER.info(f"Started patrol for {cam_id} - moving to first preset")
            
            # Restore patrol return delay
            if 'patrol_return_delay' in cam_state:
                tracker.patrol_return_delay = cam_state['patrol_return_delay']
                LOGGER.info(f"Restored patrol return delay for {cam_id}: {cam_state['patrol_return_delay']}s")
            
            # Restore patrol/track enabled states
            if 'patrol_enabled' in cam_state:
                tracker.set_patrol_enabled(cam_state['patrol_enabled'])
            if 'track_enabled' in cam_state:
                tracker.set_track_enabled(cam_state['track_enabled'])
    
    def _update_ptz_state(self, cam_id: str, **kwargs) -> None:
        """Update and save PTZ state for a camera."""
        state = self._load_ptz_state()
        if cam_id not in state:
            state[cam_id] = {}
        state[cam_id].update(kwargs)
        self._save_ptz_state(state)

    async def start(self):
        # Apply persisted PTZ state to trackers. On a thread: it sends the
        # camera to its first preset and re-arms patrol, all ONVIF requests,
        # while the camera workers are starting on this same loop.
        await asyncio.get_running_loop().run_in_executor(None, self._apply_ptz_state)
        
        # Setup access logger
        access_logger = logging.getLogger('web_access')
        access_logger.setLevel(logging.INFO)
        access_logger.propagate = False
        
        # Ensure logs directory exists
        self.logs_root.mkdir(parents=True, exist_ok=True)
        log_file = self.logs_root / 'web_access.log'
        
        # aiohttp's access line already carries the request time, so no
        # second timestamp. Rotate in-process so installs without logrotate
        # (macOS, Windows) don't grow this file forever; same 50 MB x 4
        # policy as systemd/animaltracker-logrotate.
        handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=50 * 1024 * 1024, backupCount=4, encoding='utf-8'
        )
        handler.setFormatter(logging.Formatter('%(message)s'))
        access_logger.addHandler(handler)

        runner = web.AppRunner(self.app, access_log=access_logger)
        await runner.setup()
        site = web.TCPSite(runner, '0.0.0.0', self.port)
        await site.start()
        LOGGER.info(f"Web server started on http://0.0.0.0:{self.port}")
        LOGGER.info(f"Server timezone: {TIMEZONE_DISPLAY}")
        
        # Keep the server running until cancelled
        try:
            while True:
                await asyncio.sleep(3600)  # Sleep for an hour, repeat forever
        except asyncio.CancelledError:
            LOGGER.info("Web server shutting down...")
            await runner.cleanup()
