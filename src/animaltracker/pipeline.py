"""Streaming pipeline orchestration."""
from __future__ import annotations

import asyncio
import logging
import os
import queue
import shutil
import socket
import threading
import time
import functools
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, List, NamedTuple, Optional, Dict, Tuple
from urllib.parse import urlsplit

import cv2
import numpy as np

from .camera_registry import CameraRegistry
from .clip_buffer import ClipBuffer
from .config import CameraConfig, RuntimeConfig
from .detector import Detection, BaseDetector, create_detector, create_realtime_detector, create_postprocess_detector, cleanup_gpu_memory
from .notification import ALERT_TIMES_FILE, NotificationContext, PushoverNotifier
from .storage import RecordStrides, StorageManager, StreamingClipWriter, measured_frame_rate, write_json_atomically
from .motion import MotionGate
from .onvif_client import OnvifClient
from .tracker import ObjectTracker, create_tracker  # noqa: F401
from .ptz_tracker import PTZTracker, create_ptz_tracker
from .web import WebServer
from .analysis_recovery import RECOVERED_CLIP_LABEL, ClipAnalysisRegistry, RecoverySweeper
from .people import PERSON
from .review import review_and_record, review_enabled
from .species_names import species_could_include, species_rank
from .pictures import PictureKeeper
from .yard import YardKeeper, cameras_that_stay_put

LOGGER = logging.getLogger(__name__)


def _every_nth_frame(stride: int) -> str:
    """'every frame', 'every 2nd frame', ... for the clip writer's stride."""
    if stride <= 1:
        return "every frame"
    suffix = {2: "nd", 3: "rd"}.get(stride, "th")
    return f"every {stride}{suffix} frame"


def _format_duration(seconds: float) -> str:
    """Compact duration for log lines: '45s', '3m 05s', '2h 14m'."""
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


# Serializes setting OPENCV_FFMPEG_CAPTURE_OPTIONS (process-wide env var) and
# the immediately-following cv2.VideoCapture() call so concurrent worker
# starts with different transport/hwaccel options can't race each other.
_CAPTURE_OPEN_LOCK = threading.Lock()


def build_ffmpeg_uri(rtsp_uri: str, transport: str = "tcp", hwaccel: bool = False) -> str:
    """Build RTSP URI with FFmpeg env options for OpenCV CAP_FFMPEG backend.
    
    Args:
        rtsp_uri: RTSP stream URL
        transport: tcp or udp
        hwaccel: If True, ask for CUDA hardware decoding. OpenCV's capture
            does not read ``hwaccel`` from these options, and the pip build
            has no hardware decoders anyway (CAP_PROP_HW_ACCELERATION reads
            0 on production, NVDEC stays at 0%): every stream is decoded on
            the CPU either way.
    """
    import os
    
    if hwaccel:
        # Enable CUDA hardware decoding via FFmpeg
        # Format: "key1;value1|key2;value2"
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            f"rtsp_transport;{transport}|"
            f"stimeout;5000000|"            # 5s socket timeout (was 30s default)
            f"timeout;5000000|"             # 5s read timeout
            f"reconnect;1|"                 # auto-reconnect on EOF/error
            f"reconnect_streamed;1|"        # reconnect for streamed media
            f"reconnect_delay_max;2|"       # max 2s between reconnect attempts
            f"buffer_size;1048576|"         # 1MB UDP socket buffer
            f"hwaccel;cuda|"
            f"hwaccel_output_format;cuda"
        )
    else:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            f"rtsp_transport;{transport}|"
            f"stimeout;5000000|"
            f"timeout;5000000|"
            f"reconnect;1|"
            f"reconnect_streamed;1|"
            f"reconnect_delay_max;2|"
            f"buffer_size;1048576"
        )

    return rtsp_uri


# How long to wait for a camera's port to accept a connection, and for FFmpeg
# to open the stream behind it (OpenCV's own limit is 30 s).
STREAM_CONNECT_TIMEOUT_S = 5.0
STREAM_OPEN_TIMEOUT_MS = 15000


def stream_host_answers(uri: str, timeout: float = STREAM_CONNECT_TIMEOUT_S) -> bool:
    """Whether the camera's RTSP port accepts a connection.

    True as well when there is nothing to ask: a file, another scheme, or an
    address this cannot parse is FFmpeg's to judge.
    """
    try:
        parts = urlsplit(uri)
        host, port = parts.hostname, parts.port
    except ValueError:
        return True
    default_port = {"rtsp": 554, "rtspt": 554, "rtspu": 554, "rtsps": 322}.get(parts.scheme)
    if not host or default_port is None:
        return True
    try:
        with socket.create_connection((host, port or default_port), timeout=timeout):
            return True
    except (OSError, UnicodeError):
        return False


def open_stream(uri: str, transport: str = "tcp", hwaccel: bool = False) -> Optional['cv2.VideoCapture']:
    """Open a camera's stream; None when its host does not accept a connection.

    Only one stream can be opened at a time: the options travel in a
    process-wide environment variable, and OpenCV holds a lock of its own
    for the whole of an open (a healthy file waited 30 s behind a camera
    that never answered). So a camera that is off kept every other camera's
    reconnect, the settings page's "Test stream" and the opening of any clip
    waiting, attempt after attempt. Its port is tried first, outside both
    locks, and a camera that connects but then says nothing is given up on
    after ``STREAM_OPEN_TIMEOUT_MS``. Blocking; run it in an executor.
    """
    if not stream_host_answers(uri):
        return None
    with _CAPTURE_OPEN_LOCK:
        resolved = build_ffmpeg_uri(uri, transport, hwaccel=hwaccel)
        return cv2.VideoCapture(
            resolved, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, STREAM_OPEN_TIMEOUT_MS])


# GStreamer pipelines for systems with NVIDIA GPU hardware decoding
def build_gstreamer_pipeline(rtsp_uri: str, transport: str = "tcp", latency_ms: int = 0) -> str:
    """Build GStreamer pipeline string for NVDEC hardware decoding.
    
    Uses NVIDIA's nvv4l2decoder for hardware H264/H265 decoding on GTX/RTX GPUs.
    Falls back to nvdec if nvv4l2decoder not available.
    """
    protocols = "tcp" if transport == "tcp" else "udp"
    latency = max(latency_ms, 100)  # Minimum 100ms for stable streaming
    
    # GStreamer pipeline for NVDEC hardware decoding
    # Works with GTX 1080, RTX series, and other NVIDIA GPUs
    pipeline = (
        f"rtspsrc location={rtsp_uri} protocols={protocols} latency={latency} ! "
        f"rtph264depay ! h264parse ! "
        f"nvv4l2decoder ! "
        f"nvvidconv ! "
        f"video/x-raw,format=BGRx ! "
        f"videoconvert ! "
        f"video/x-raw,format=BGR ! "
        f"appsink drop=1 sync=0"
    )
    return pipeline


def build_gstreamer_pipeline_nvdec(rtsp_uri: str, transport: str = "tcp", latency_ms: int = 0) -> str:
    """Alternative GStreamer pipeline using nvdec (for desktop GPUs without nvv4l2decoder)."""
    protocols = "tcp" if transport == "tcp" else "udp"
    latency = max(latency_ms, 100)
    
    pipeline = (
        f"rtspsrc location={rtsp_uri} protocols={protocols} latency={latency} ! "
        f"rtph264depay ! h264parse ! "
        f"nvdec ! "
        f"videoconvert ! "
        f"video/x-raw,format=BGR ! "
        f"appsink drop=1 sync=0"
    )
    return pipeline


# Maximum number of key frames to keep per species
MAX_KEY_FRAMES_PER_SPECIES = 3

# How long a full-strength box stays a place where a weaker box can sustain
# the open event (``thresholds.sustain_confidence``). Weak boxes never renew
# it, so an event that sees nothing at full strength for this long plus
# ``post_seconds`` closes whatever the weak boxes say.
SUSTAIN_ANCHOR_S = 60.0
# How far from a full-strength box a weaker one may sit and still sustain the
# event: one body length, but never more than this fraction of the frame,
# and only a box of about the same size (``SUSTAIN_AREA_RATIO`` either way).
# Uncapped, a deer near the lens covering the middle third of the frame
# reached every corner, and any noise anywhere held the event open.
SUSTAIN_REACH_FRAC = 0.1
SUSTAIN_AREA_RATIO = 4.0


def pick_notification_thumbnail(saved: List[Path], clip_path: Path, species: str) -> Optional[Path]:
    """Choose the photo attached to the event alert.

    ``saved`` is what the post-processor just wrote, one per track in track
    order, and each is checked by name: on the NFS archive a directory
    listing taken right after the clip rename can be stale and hide those
    files. The listing is only the fallback for clips that were not
    post-processed. Like the web UI's card thumbnail, the track classified
    as the notified species wins over an earlier generic fragment.
    """
    present = [Path(p) for p in saved if Path(p).is_file()]
    if not present:
        present = sorted(clip_path.parent.glob(clip_path.stem + "_thumb_*.jpg"))
    if not present:
        return None
    wanted = "_thumb_" + species.replace(' ', '_').replace('/', '_').lower() + "_t"
    for candidate in present:
        if wanted in candidate.name:
            return candidate
    return present[0]


# Share of the memory limit at which the watchdog warns, then raises the alarm.
MEMORY_WARN_FRACTION = 0.85
MEMORY_DANGER_FRACTION = 0.95


@dataclass
class MemoryReading:
    """One look at the service's memory, in bytes; None is "could not be read".

    ``held`` is what the kernel cannot simply take back: the service's memory
    less its file cache. ``limit`` is the lowest ceiling that applies.
    """
    rss: int
    held: int
    cache: Optional[int] = None
    high: Optional[int] = None
    max: Optional[int] = None
    limit: Optional[int] = None

    @property
    def state(self) -> str:
        if not self.limit:
            return "ok"
        if self.held >= MEMORY_DANGER_FRACTION * self.limit:
            return "danger"
        if self.held >= MEMORY_WARN_FRACTION * self.limit:
            return "warn"
        return "ok"

    def __str__(self) -> str:
        parts = [("held", self.held), ("rss", self.rss), ("cache", self.cache),
                 ("high", self.high), ("max", self.max), ("limit", self.limit)]
        return " ".join(f"{name}={value / 1024 ** 3:.1f}G"
                        for name, value in parts if value is not None)


def _own_cgroup_dir() -> Optional[Path]:
    """This process's cgroup v2 directory; None without one (macOS, a container)."""
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            # cgroup v2 reads "0::/system.slice/animaltracker.service"
            if line.startswith("0::"):
                found = Path("/sys/fs/cgroup") / line[3:].strip().lstrip("/")
                return found if found.is_dir() else None
    except OSError:
        pass
    return None


def _host_memory_bytes() -> Optional[int]:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        return None


def _read_memory(cgroup_dir: Optional[Path],
                 status_path: Path = Path("/proc/self/status")) -> MemoryReading:
    """Read our own memory and the ceilings it is judged against."""

    def _read_int(name: str) -> Optional[int]:
        if cgroup_dir is None:
            return None
        try:
            return int((cgroup_dir / name).read_text())
        except (OSError, ValueError):   # absent, or "max" for no limit
            return None

    rss = 0
    try:
        for line in status_path.read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass

    cache = None
    if cgroup_dir is not None:
        try:
            stat = dict(line.split() for line in
                        (cgroup_dir / "memory.stat").read_text().splitlines())
            # Not "file": that counts shared memory too, which is not cache.
            cache = int(stat["active_file"]) + int(stat["inactive_file"])
        except (OSError, ValueError, KeyError):
            pass

    current = _read_int("memory.current")
    # Read moments apart, so the difference can dip below our own RSS.
    held = max(rss, current - cache) if current is not None and cache is not None else rss
    high, ceiling = _read_int("memory.high"), _read_int("memory.max")
    # The host's own size is a ceiling too: limits sized for a bigger machine
    # than the one we run on would never be reached.
    limits = [value for value in (high, ceiling, _host_memory_bytes()) if value]
    return MemoryReading(rss=rss, held=held, cache=cache, high=high, max=ceiling,
                         limit=min(limits) if limits else None)


async def _memory_watchdog(
    stop_event: asyncio.Event,
    interval_seconds: float = 30.0,
) -> None:
    """Log memory pressure before the kernel has to act on it.

    The 2026-05-02 incident silently grew to 56 GB RSS over 18 hours with no
    log line until the OOM kill -- this is what closes that visibility gap.

    Only held memory counts. The kernel lets the service's file cache (the
    clips it writes and reads back) grow up to MemoryHigh and drops it when
    memory is wanted, so ``memory.current`` reaches the limit on any long run:
    in November 2026 that logged 42 MEMORY DANGER lines while the process
    held 17.7 GB of a 58 GB limit.
    """
    cgroup_dir = _own_cgroup_dir()
    last_state = "ok"  # ok / warn / danger
    while not stop_event.is_set():
        try:
            reading = _read_memory(cgroup_dir)
            state = reading.state
            if state == "danger":
                LOGGER.error(
                    "MEMORY DANGER: %s -- approaching the memory limit; "
                    "expect an OOM kill if this keeps climbing", reading,
                )
            elif state == "warn":
                LOGGER.warning("Memory pressure: %s -- above %.0f%% of the limit",
                               reading, 100 * MEMORY_WARN_FRACTION)
            elif last_state != "ok":
                LOGGER.info("Memory recovered: %s", reading)
            last_state = state
        except Exception as e:  # never let the watchdog kill the orchestrator
            LOGGER.debug("memory watchdog tick failed: %s", e)

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
        except asyncio.TimeoutError:
            pass


@dataclass
class EventState:
    camera: CameraConfig
    start_ts: float
    species: set[str]
    max_confidence: float
    last_detection_ts: float
    # Frames are streamed straight to disk via ``clip_writer`` rather than
    # being accumulated in memory; this list is kept only because a few
    # legacy/diagnostic call sites still reference ``.frames`` and expect a
    # list. It must remain empty during normal operation.
    frames: List[tuple[float, np.ndarray]] = field(default_factory=list)
    # Streaming MJPG writer; opened in the stream loop on first event frame
    # and closed in ``_maybe_close_event`` before transcoding to MP4.
    clip_writer: Optional["StreamingClipWriter"] = field(default=None)
    # Track top N detection frames for each species (for thumbnails)
    # species -> list of (frame, confidence, bbox) tuples, sorted by confidence desc
    species_key_frames: dict = field(default_factory=dict)
    # Off when the saved file will be analysed: its key frames come from the
    # analysis, and these were copied on every better detection and held
    # through the wait for a slot without anything ever reading them.
    collect_key_frames: bool = True
    # Object tracker for this event
    tracker: Optional[ObjectTracker] = None
    # Pixel boxes of the detections accepted on the most recent detection
    # frame. ``StreamWorker._filter_false_positives`` relaxes its minimum-area
    # gate for a box that overlaps one of these, so the animal that started
    # the event keeps extending it after it sits down or walks away and its
    # box shrinks below ``min_detection_area``.
    last_accepted_bboxes: List[List[float]] = field(default_factory=list)
    # (ts, pixel box) of every detection accepted in the last
    # ``SUSTAIN_ANCHOR_S``: where a box under ``thresholds.confidence`` may
    # sustain the event (``StreamWorker._sustaining_detections``). Every
    # recent box, not just the last frame's, because two rabbits a yard
    # apart take turns at reaching the threshold.
    subject_boxes: List[tuple] = field(default_factory=list)
    # Detection frames on which only a weaker box kept the event open.
    sustained_frames: int = 0
    # Capture times of the frames with an accepted detection, the ones that
    # opened the event included. The analysis samples the clip evenly and can
    # step over a short visit: these tell it where to look again.
    sightings: List[float] = field(default_factory=list)

    def update(self, detections: List[Detection], frame_ts: float, frame: np.ndarray, frame_idx: Optional[int] = None) -> None:
        self.last_detection_ts = frame_ts
        if detections:
            self.sightings.append(frame_ts)
            self.last_accepted_bboxes = [list(det.bbox) for det in detections]
            self.subject_boxes.extend((frame_ts, list(det.bbox)) for det in detections)
        self.subject_boxes = [
            (t, b) for t, b in self.subject_boxes if frame_ts - t <= SUSTAIN_ANCHOR_S
        ]

        # NOTE: The ObjectTracker is now driven by StreamWorker._process_frame
        # BEFORE the PTZ tracker call, so detections already carry track_ids
        # by the time we get here. We only consume tracker state for species
        # accumulation; we never call tracker.update() here.
        if self.tracker is not None:
            for det in detections:
                tid = getattr(det, 'track_id', None)
                if tid is None:
                    continue
                best_species, best_conf, _ = self.tracker.get_track_species(tid)
                if best_species:
                    self.species.add(best_species)
                    if best_conf > self.max_confidence:
                        self.max_confidence = best_conf
        else:
            # Fallback: use detections directly (no tracking)
            for det in detections:
                self.species.add(det.species)
                if det.confidence > self.max_confidence:
                    self.max_confidence = det.confidence
        
        # Track top N frames for each species (highest confidence)
        for det in detections if self.collect_key_frames else ():
            if det.species not in self.species_key_frames:
                self.species_key_frames[det.species] = []
            
            frames_list = self.species_key_frames[det.species]
            
            # Check if this detection is better than what we have
            # or if we have room for more
            min_confidence = min((f[1] for f in frames_list), default=0.0)
            
            if len(frames_list) < MAX_KEY_FRAMES_PER_SPECIES or det.confidence > min_confidence:
                # Add this detection
                frames_list.append((
                    frame.copy(),
                    det.confidence,
                    det.bbox
                ))
                
                # Sort by confidence descending and keep only top N
                frames_list.sort(key=lambda x: x[1], reverse=True)
                self.species_key_frames[det.species] = frames_list[:MAX_KEY_FRAMES_PER_SPECIES]
        
        # Frames are now appended in the main loop to ensure full framerate
        # self.frames.append((frame_ts, frame))

    def get_tracked_species_label(self) -> str:
        """Get species label using tracked object classifications."""
        if self.tracker:
            unique_species = self.tracker.get_unique_species()
            if unique_species:
                # Sort by confidence descending
                unique_species.sort(key=lambda x: x[1], reverse=True)
                return "+".join(s[0] for s in unique_species)
        return self.species_label
    
    def get_tracked_key_frames(self) -> dict:
        """Get key frames using tracked object data."""
        if self.tracker:
            tracked_data = self.tracker.get_all_species()
            key_frames = {}
            for track_id, data in tracked_data.items():
                species = data['species']
                if species and data.get('best_frame') is not None:
                    if species not in key_frames:
                        key_frames[species] = []
                    key_frames[species].append((
                        data['best_frame'],
                        data['confidence'],
                        data.get('best_bbox'),
                    ))
            # Sort each species by confidence
            for species in key_frames:
                key_frames[species].sort(key=lambda x: x[1], reverse=True)
                key_frames[species] = key_frames[species][:MAX_KEY_FRAMES_PER_SPECIES]
            return key_frames
        return self.species_key_frames

    def recent_subject_bboxes(self, now: float, since: float = 0.0) -> List[List[float]]:
        """The anchors for a weak box at ``now``; none from before ``since``
        (the camera's own head moved then, so their pixels show another spot)."""
        return [b for t, b in self.subject_boxes if now - t <= SUSTAIN_ANCHOR_S and t >= since]

    def sustain(self, frame_ts: float) -> None:
        """The animal is still there, seen only by a box under the threshold.

        Holds the event open and nothing else: no species, key frame,
        confidence or subject box comes from a weak box.
        """
        self.last_detection_ts = frame_ts
        self.sustained_frames += 1

    @property
    def species_label(self) -> str:
        return "+".join(sorted(self.species))

    @property
    def duration(self) -> float:
        return self.last_detection_ts - self.start_ts


class ManualClip(NamedTuple):
    """A clip saved from the rolling buffer, and how many seconds it holds."""
    filename: str
    seconds: float


class TranscodeTurns:
    """One transcode at a time, live events before the backlog.

    libx264 already spreads over every core, so two at once only slow each
    other and the capture threads. The recordings an earlier run left behind
    are saved through here too, and a plain lock let that backlog go ahead of
    an event that had just closed, whose alert waits for its clip. Now a
    backlog file waits while any live clip does; the one already being
    encoded is finished first.
    """

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._busy = False
        self._live_waiting = 0

    @contextmanager
    def _turn(self, live: bool) -> Iterator[None]:
        with self._cv:
            self._live_waiting += live
            try:
                self._cv.wait_for(lambda: not self._busy and (live or not self._live_waiting))
                self._busy = True
            finally:
                self._live_waiting -= live
        try:
            yield
        finally:
            with self._cv:
                self._busy = False
                self._cv.notify_all()

    def live(self):
        return self._turn(True)

    def backlog(self):
        return self._turn(False)


class AnalysisWorkers:
    """Daemon threads that work through the clip analyses events have queued.

    Analysis jobs used to run on the event loop's default executor and wait
    there, inside their thread, for a post-processing slot. That pool is only
    ``cpu_count + 4`` threads and every camera read, inference call, tracker
    and PTZ update, MJPEG frame and web request needs one. A SpeciesNet job on
    a long clip holds a slot for most of an hour, and every event that closed
    meanwhile parked one more thread: enough of them and no camera could read
    a frame until a job ended, on exactly the busiest days.

    Here a waiting job is an entry in a queue, not a thread. The threads are
    daemons: a restart abandons a running analysis instead of waiting for it.
    The clip is already saved by then, so the recovery sweep redoes the
    analysis after the restart, as it does for any analysis a restart
    interrupts.
    """

    def __init__(self, name: str = "clip-analysis") -> None:
        self._name = name
        self._jobs: "queue.SimpleQueue[Callable[[], None]]" = queue.SimpleQueue()
        self._threads: List[threading.Thread] = []
        self._lock = threading.Lock()

    def ensure(self, count: int) -> None:
        """Have at least ``count`` workers running."""
        with self._lock:
            self._threads = [t for t in self._threads if t.is_alive()]
            while len(self._threads) < count:
                thread = threading.Thread(
                    target=self._run, name=f"{self._name}-{len(self._threads) + 1}", daemon=True,
                )
                thread.start()
                self._threads.append(thread)

    def submit(self, job: Callable[[], None]) -> int:
        """Queue ``job``; returns how many jobs were already waiting for a worker."""
        waiting = self._jobs.qsize()
        self._jobs.put(job)
        return waiting

    @property
    def waiting(self) -> int:
        return self._jobs.qsize()

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            try:
                job()
            except Exception:  # noqa: BLE001 - a bad job must not take its worker with it
                LOGGER.exception("Clip analysis job failed")


class StreamWorker:
    # Class-level semaphore to limit concurrent post-processing across ALL cameras
    # This prevents RAM explosion when multiple clips finish simultaneously
    # Initialized by PipelineOrchestrator based on config (default: 2 concurrent jobs
    # so two cameras finishing simultaneously don't serialize on the GPU).
    _postprocess_semaphore: threading.Semaphore = None
    _postprocess_limit: int = 2
    # One transcode at a time across all cameras (see TranscodeTurns). The job
    # is seconds to a couple of minutes, so the queue stays short.
    _transcodes: TranscodeTurns = TranscodeTurns()
    # Capture times of the detections that have not opened an event yet.
    pending_sightings: Tuple[float, ...] = ()
    # Pixels a second the camera sent when ``_record_stride`` was learned.
    _stride_load: Optional[float] = None
    # Skip counters for the perf window, also set in __init__; class defaults
    # so a worker built without it (tests use object.__new__) can count.
    perf_frames_skipped_blur: int = 0
    perf_frames_skipped_settle: int = 0
    perf_frames_skipped_motion: int = 0
    # Where a closed event's analysis and alert run (see AnalysisWorkers).
    # One worker per post-processing slot; the semaphore stays the limit the
    # recovery sweep shares.
    _analysis_workers: AnalysisWorkers = AnalysisWorkers()
    # The vision-model reviews (review.py) run one at a time anyway.
    _review_workers: AnalysisWorkers = AnalysisWorkers(name="clip-review")
    # The one post-processing detector of this process (see
    # ``_get_postprocess_detector``), shared by every camera.
    _shared_postprocess_detector: Optional[BaseDetector] = None
    _shared_postprocess_detector_lock: threading.Lock = threading.Lock()
    # Every clip analysis in flight in this process (live events, reanalyses,
    # recoveries) claims its path here; the recovery sweeper and the web UI
    # read it. See analysis_recovery.py.
    analysis_registry: ClipAnalysisRegistry = ClipAnalysisRegistry()

    @classmethod
    def set_postprocess_limit(cls, limit: int) -> None:
        """Set the maximum concurrent post-processing jobs (called by PipelineOrchestrator)."""
        cls._postprocess_limit = max(1, min(8, limit))
        cls._postprocess_semaphore = threading.Semaphore(cls._postprocess_limit)
        cls._analysis_workers.ensure(cls._postprocess_limit)
        LOGGER.info("Post-processing concurrency limit set to %d", cls._postprocess_limit)

    @classmethod
    def _submit_analysis(cls, job: Callable[[], None]) -> int:
        """Queue a clip's analysis job; returns how many were already waiting."""
        cls._analysis_workers.ensure(cls._postprocess_limit)
        return cls._analysis_workers.submit(job)

    @classmethod
    def _submit_review(cls, clip_path: Path, clip_cfg, camera_id: str, species: str,
                       claimed: bool = False) -> bool:
        """Queue the second opinion on an alerted clip; False when the clip is taken.

        ``claimed``: the caller holds the claim on this very path and passes
        it on. True then means the review ends it, not the caller.
        """
        registry = cls.analysis_registry
        if claimed:
            registry.hand_over(clip_path, 'review')
        elif not registry.begin(clip_path, source='review'):
            LOGGER.info("[REVIEW] %s: %s is busy (%s); not reviewed",
                        camera_id, Path(clip_path).name, registry.source_of(clip_path))
            return False

        def review() -> None:
            try:
                review_and_record(clip_path, clip_cfg, camera_id, species)
            finally:
                registry.end(clip_path)

        cls._review_workers.ensure(1)
        cls._review_workers.submit(review)
        return True

    @classmethod
    def _ensure_postprocess_semaphore(cls) -> threading.Semaphore:
        """Ensure semaphore is initialized (fallback if not set by orchestrator)."""
        if cls._postprocess_semaphore is None:
            cls._postprocess_semaphore = threading.Semaphore(cls._postprocess_limit)
        return cls._postprocess_semaphore

    def __init__(
        self,
        camera: CameraConfig,
        runtime: RuntimeConfig,
        detector: BaseDetector,
        notifier: PushoverNotifier,
        storage: StorageManager,
        tracking_enabled: bool = True,
    ) -> None:
        self.camera = camera
        self.runtime = runtime
        self.detector = detector
        self.notifier = notifier
        self.storage = storage
        self.tracking_enabled = tracking_enabled
        # Ensure buffer is at least 30s for manual clips
        clip_seconds = max(30.0, runtime.general.clip.pre_seconds + runtime.general.clip.post_seconds)
        # The 15 only sizes the ring (450 frames): at 20-30 fps that still
        # holds the pre-roll, and sizing it to the real rate would double the
        # buffer's memory on a 30 fps camera. A clip's rate is measured from
        # the frames' own timestamps when it is written (_open_event_writer).
        self.clip_buffer = ClipBuffer(max_seconds=clip_seconds, fps=15)
        # 1 = every frame into the clip. Raised when an event's encoder falls
        # behind (_learn_record_stride) and remembered across restarts.
        self._record_stride, self._stride_load = storage.record_strides.get(camera.id)
        if self._record_stride > 1:
            LOGGER.info("%s: recording %s, as learned before the restart",
                        camera.id, _every_nth_frame(self._record_stride))
        self.event_state: Optional[EventState] = None
        self.pending_detection_start_ts: Optional[float] = None
        self.pending_detection_count: int = 0  # Consecutive frames with detections
        self.pending_detection_gap: int = 0  # Frames without detection during pending period
        self._snapshot_taken = False
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_frame_ts: float = 0.0  # Wall-clock time the latest frame was received
        self.stream_connected: bool = False  # True when an RTSP capture is currently open
        self.latest_detections: List[Detection] = []  # Current detections for live view overlay
        self.latest_detection_ts: float = 0.0  # Timestamp of latest detections
        self.latest_frame_size: tuple = (0, 0)  # (width, height) of latest frame

        # --- Realtime latency / backpressure telemetry ---
        # Updated by _process_frame and the busy-skip branch of run(); sampled
        # by _maybe_log_perf_stats() every ``_perf_log_interval`` seconds and
        # exposed on the /api/cameras endpoint via get_perf_stats().
        self.perf_infer_count: int = 0           # successful inferences in window
        self.perf_infer_time_total: float = 0.0  # cumulative seconds
        self.perf_infer_time_max: float = 0.0    # worst-case seconds in window
        self.perf_frame_age_total: float = 0.0   # cumulative now-frame_ts at inference end
        self.perf_frame_age_max: float = 0.0
        self.perf_frames_read: int = 0           # frames pulled off cap.read() in window
        self.perf_frames_dropped_busy: int = 0   # frames skipped because previous inference still running
        self.perf_frames_skipped_blur: int = 0   # taken for inference, rejected by the blur filter
        self.perf_frames_skipped_settle: int = 0 # taken for inference, skipped while the PTZ settles
        self.perf_frames_skipped_motion: int = 0 # taken for inference, skipped by the motion gate ("on")
        self._perf_window_start: float = time.time()
        self._perf_log_interval: float = 10.0    # seconds
        # Last published per-window snapshot (for /api/cameras).
        self.perf_last_snapshot: Dict[str, float] = {}
        self._init_log_state()

        # Initialize ONVIF client if configured (with timeout to prevent blocking)
        self.onvif_client: Optional[OnvifClient] = None
        self.onvif_profile_token: Optional[str] = None
        self.ptz_tracker: Optional[PTZTracker] = None

        # Multi-camera PTZ tracking: shared detection cache for cameras that contribute
        # to the same PTZ tracker. Maps camera_id -> worker (for accessing detections)
        self._ptz_detection_sources: Optional[Dict[str, 'StreamWorker']] = None
        self._ptz_source_camera_id: Optional[str] = None  # Source camera (wide-angle)
        self._ptz_target_camera_id: Optional[str] = None  # Target camera (PTZ/zoom)

        # Whether this worker should drive the PTZ tracker (call .update on it).
        # When a tracker is shared across workers for *logging only*, the
        # non-driving worker must not push its own (different-camera-frame)
        # detections into the tracker -- doing so corrupts the tracker's lock
        # state, smoothing, and pixel->PTZ math.
        self.ptz_drives_tracking: bool = False

        # Persistent per-worker ObjectTracker. We run this BEFORE the PTZ
        # tracker each frame so detections carry stable track_ids by the time
        # PTZ lock-persistence logic looks at them. (Previously the tracker
        # was only created inside an event and ran AFTER the PTZ tracker, so
        # PTZ never saw track_ids on the same frame and lock persistence was
        # structurally broken.)
        self.tracker: Optional[ObjectTracker] = create_tracker(
            enabled=tracking_enabled, frame_rate=15
        )
        # Held around every update and around the event close's reads and
        # reset. An update is only ByteTrack bookkeeping (no model), so the
        # event loop never waits on it for long.
        self._tracker_lock = threading.Lock()

        # Cached post-process detector (lazy initialization to avoid loading if not needed)
        # This prevents creating a new SpeciesNet model for every clip (VRAM leak fix)
        
        if camera.onvif and camera.onvif.host:
            user, password = camera.onvif.credentials()
            if user and password:
                try:
                    import concurrent.futures
                    import socket

                    # Fast TCP preflight: if the camera ONVIF port is not
                    # reachable in ~2s, skip ONVIF init entirely. Without this,
                    # an unreachable host causes the underlying SOAP client to
                    # block on connect for minutes, which would also block
                    # process startup (since ThreadPoolExecutor.__exit__ waits
                    # for the in-flight task even after our future timeout).
                    preflight_ok = True
                    try:
                        with socket.create_connection(
                            (camera.onvif.host, camera.onvif.port), timeout=2.0
                        ):
                            pass
                    except OSError as preflight_err:
                        preflight_ok = False
                        LOGGER.warning(
                            "ONVIF preflight failed for %s (%s:%s): %s -- skipping ONVIF init",
                            camera.id, camera.onvif.host, camera.onvif.port, preflight_err,
                        )

                    def init_onvif():
                        client = OnvifClient(
                            host=camera.onvif.host,
                            port=camera.onvif.port,
                            username=user,
                            password=password
                        )
                        profiles = client.get_profiles()
                        return client, profiles

                    profiles = []
                    if preflight_ok:
                        # Submit on a daemon executor and DO NOT use a `with`
                        # block: the context manager's shutdown(wait=True)
                        # would block startup waiting for a stuck SOAP call
                        # even after our future timeout fires.
                        executor = concurrent.futures.ThreadPoolExecutor(
                            max_workers=1,
                            thread_name_prefix=f"onvif-init-{camera.id}",
                        )
                        future = executor.submit(init_onvif)
                        try:
                            self.onvif_client, profiles = future.result(timeout=10)
                        except concurrent.futures.TimeoutError:
                            LOGGER.warning(
                                "ONVIF initialization timed out for %s (10s); "
                                "leaving ONVIF disabled for this camera",
                                camera.id,
                            )
                            profiles = []
                        finally:
                            # Don't wait for the (possibly stuck) worker thread.
                            executor.shutdown(wait=False)
                    
                    if profiles:
                        available_tokens = [p.metadata.get('token') for p in profiles]
                        LOGGER.info(f"ONVIF {camera.id}: Available profiles: {available_tokens}")
                        
                        # Try to find the profile specified in config
                        target_profile = camera.onvif.profile
                        if target_profile:
                            for p in profiles:
                                token = p.metadata.get("token", "")
                                # Match by token or by checking if profile name contains target
                                if token == target_profile or target_profile.lower() in token.lower():
                                    self.onvif_profile_token = token
                                    LOGGER.info(f"ONVIF {camera.id}: Using profile '{token}' (matched '{target_profile}')")
                                    break
                        
                        # Fallback to first profile if no match
                        if not self.onvif_profile_token:
                            self.onvif_profile_token = profiles[0].metadata.get("token")
                            LOGGER.info(f"ONVIF {camera.id}: Using first profile '{self.onvif_profile_token}'")
                except Exception as e:
                    LOGGER.warning(f"Failed to initialize ONVIF for {camera.id}: {e}")

    def _tick_live_tracker(self, detections: List[Detection], frame, frame_idx: int):
        """One update of the live ObjectTracker, then drop what has gone stale.

        The live tracker runs for the life of the process and was only ever
        cleared when an event closed. An event needs ``min_frames`` detections
        over ``min_duration`` seconds, but ByteTrack reports a track from its
        second match: a bird crossing the frame or a leaf that flickers for a
        second leaves a track without ever starting an event, and each track
        keeps up to two copies of a full frame (24 MB on the 2688x1512
        cameras). They piled up until that camera's next event, hours later
        on a quiet one, and then supplied that event's label and key frames.

        Between events, tracks ByteTrack can no longer continue are
        forgotten. During an event nothing is, so an animal that left earlier
        in the event still counts towards its label. Runs on the executor
        thread that does the update, so the two never touch the track table
        at once, and under ``_tracker_lock``, which an event close takes too:
        a close forced from the read loop can run while this is mid-update.
        """
        with self._tracker_lock:
            # The track keeps copies of its best frames: only worth it when
            # they end up as the clip's key frames.
            keep = None if self._analyses_saved_clip() else frame
            result = self.tracker.update(detections, keep, frame_idx)
            if self.event_state is None:
                pruned = self.tracker.prune_stale_tracks()
                if pruned:
                    LOGGER.debug("Forgot %d stale live track(s) for %s", pruned, self.camera.id)
        return result

    def _analyses_saved_clip(self) -> bool:
        """Whether a closed event's saved file goes through the post-processor.

        "Post-analysis" is the master switch; "analyse the saved file" is the
        only way it is done since the in-memory path was removed.
        """
        clip_cfg = getattr(getattr(getattr(self, 'runtime', None), 'general', None), 'clip', None)
        return bool(getattr(clip_cfg, 'post_analysis', False)
                    and getattr(clip_cfg, 'unified_post_processing', False))

    def _save_event_clip(self, temp_avi: Optional[Path], clip_path: Path) -> bool:
        """Transcode an event's streamed recording into its clip, right away.

        Called before the job waits for a post-processing slot. Until this
        has run, the temp AVI under ``logs_root/event_temp`` is the only copy
        of the event, and the wait can be most of an hour while SpeciesNet
        works through a long clip: a deploy in that window used to lose every
        queued event, clip and alert, with nothing for the recovery sweep to
        find. Once the MP4 exists, a restart costs only the analysis, which
        the sweep finishes. ffmpeg runs on the CPU, so nothing here needs
        the GPU slot.

        Returns True when the clip was written.
        """
        if temp_avi is None:
            return False
        with StreamWorker._transcodes.live():
            return self.storage.transcode_avi_to_mp4(temp_avi, clip_path)

    def _get_postprocess_detector(self) -> BaseDetector:
        """Get or create the process's post-processing detector (thread-safe).

        One SpeciesNet for the whole process, loaded on first use and shared
        by every camera's events, the recovery sweep and web reanalyses. It
        used to be cached per worker, so with three cameras three copies of
        the model sat on the 8 GB GPU and in host memory although at most
        ``max_concurrent_postprocess`` jobs ever run. Each camera's first clip
        after a restart also paid a load of its own, which delayed its alert
        and reopened the window in which a model load breaks a real-time
        forward pass on another thread (BUGS.md item 5), three times per
        restart instead of once.

        The detector settings are general, not per camera, and only read at
        startup, so whichever worker asks first builds the instance all of
        them would have built. Concurrent jobs share it safely: each backend
        serialises its own forward pass (``BaseDetector.model_lock``).
        """
        cls = StreamWorker
        if cls._shared_postprocess_detector is None:
            with cls._shared_postprocess_detector_lock:
                # Double-check after acquiring lock
                if cls._shared_postprocess_detector is None:
                    detector_cfg = self.runtime.general.detector
                    LOGGER.info("Initializing the post-process detector (first used for %s)", self.camera.id)
                    detector = create_postprocess_detector(detector_cfg)
                    LOGGER.info("Post-process detector ready: %s", detector.backend_name)
                    cls._shared_postprocess_detector = detector
        return cls._shared_postprocess_detector

    def save_manual_clip(self) -> Optional[ManualClip]:
        """Write the last 30 s of the rolling buffer as a clip; None if there is none.

        It is as much of those 30 s as the buffer holds: the ring is sized at
        15 fps, so a 30 fps camera's is full after 15 s (see
        ``ClipBuffer.capacity_seconds``). The length really saved is returned
        for the page to show.

        Blocking: it encodes and transcodes the clip before returning, so run
        it in an executor. It used to hand the write to a bare thread and
        answer at once, so the web page said "Clip saved" while the file was
        still being written, and a write that failed (a full disk, no
        encoder) was reported only in the log. The clip is stamped at the
        rate the frames were captured at, like an event clip; a fixed 15
        played cam1's 30 s as 40.
        """
        frames = self.clip_buffer.dump()
        if not frames:
            return None
            
        # Filter for last 30 seconds
        now = time.time()
        cutoff = now - 30.0
        recent_frames = [f for f in frames if f[0] >= cutoff]
        
        if not recent_frames:
            return None
            
        filename = f"manual_{self.camera.id}_{int(now)}.mp4"
        path = self.storage.storage_root / "clips" / filename
        fps = (measured_frame_rate([ts for ts, _frame in recent_frames])
               or (self.perf_last_snapshot or {}).get('capture_fps')
               or 15.0)
        if not self.storage.write_clip(recent_frames, path, fps=fps):
            return None
        return ManualClip(filename, len(recent_frames) / fps)

    async def run(self, stop_event: asyncio.Event) -> None:
        LOGGER.info("Starting worker for %s", self.camera.id)
        
        # Hardware decoding via FFmpeg CUDA (works with standard OpenCV + FFmpeg with CUDA)
        use_hwaccel = self.camera.rtsp.hwaccel
        
        if use_hwaccel:
            LOGGER.info("Using FFmpeg CUDA hardware decoding for %s", self.camera.id)
        else:
            LOGGER.info("Using FFmpeg software decoding for %s", self.camera.id)
        
        # Frame skipping counter
        frame_count = 0
        skip_factor = max(1, self.camera.rtsp.frame_skip)  # Treat 0 as 1 (no skipping)
        
        # Track if inference is in progress (for non-blocking detection)
        inference_task: Optional[asyncio.Task] = None
        pending_frame: Optional[tuple[np.ndarray, float]] = None

        while not stop_event.is_set():
            loop = asyncio.get_running_loop()

            def _open_capture(hw: bool) -> Optional['cv2.VideoCapture']:
                return open_stream(self.camera.rtsp.uri, self.camera.rtsp.transport, hwaccel=hw)

            cap = await loop.run_in_executor(None, _open_capture, use_hwaccel)

            if cap is not None and not cap.isOpened() and use_hwaccel:
                # Fall back to software decoding if CUDA failed
                LOGGER.warning("CUDA hardware decoding failed for %s, falling back to software", self.camera.id)
                use_hwaccel = False
                cap = await loop.run_in_executor(None, _open_capture, False)

            if cap is None or not cap.isOpened():
                self._log_rtsp_open_failure()
                self.stream_connected = False
                await self._close_event_left_open_offline()
                await asyncio.sleep(5)
                continue

            self._log_rtsp_connected()
            self.stream_connected = True
            # Sightings from before the gap say nothing about now: kept, the
            # first detection after it found min_duration already met and
            # could open an event on its own.
            self._reset_pending_detection()
            try:
                while not stop_event.is_set():
                    # Offload blocking OpenCV read to thread to keep web server responsive
                    ret, frame = await loop.run_in_executor(None, cap.read)
                    
                    if not ret:
                        LOGGER.warning("Stream lost for %s; reconnecting...", self.camera.id)
                        self.stream_connected = False
                        break
                    
                    self.latest_frame = frame
                    self.latest_frame_ts = time.time()
                    self.perf_frames_read += 1
                    self._maybe_log_perf_stats()
                    
                    if not self._snapshot_taken:
                        # Offload snapshot saving to thread
                        loop.run_in_executor(None, self.storage.save_snapshot, self.camera.id, frame.copy())
                        self._snapshot_taken = True

                    frame_ts = time.time()
                    self.clip_buffer.push(frame_ts, frame)
                    
                    # Stream every captured frame straight to the active
                    # event's MJPG temp AVI on disk. Previously we appended
                    # ``frame.copy()`` to ``EventState.frames``; with
                    # ``max_event_seconds=300`` at 15 fps and 1080p that
                    # could grow to ~28 GB of resident RAM per camera and
                    # was the proximate cause of the OOM-kill that wiped
                    # mid-postprocess sidecars.
                    if self.event_state is not None:
                        if self.event_state.clip_writer is None:
                            # The seed is the buffer, and this frame was just
                            # pushed into it: it is already queued. Writing
                            # it again put a duplicate at the seam of every
                            # clip, one frame of stutter per event.
                            self.event_state.clip_writer = self._open_event_writer(
                                self.event_state.start_ts
                            )
                        else:
                            # cap.read() returns a fresh ndarray each call, so
                            # writing by reference is safe -- no copy needed.
                            self.event_state.clip_writer.write(frame, frame_ts)

                        # Force-close events that exceed max duration (prevents memory leak)
                        max_duration = self.runtime.general.clip.max_event_seconds
                        event_elapsed = frame_ts - self.event_state.start_ts
                        if event_elapsed > max_duration:
                            LOGGER.warning(
                                "Event for %s exceeded max duration (%.1fs > %.1fs, %d frames) - force closing to prevent memory leak",
                                self.camera.id, event_elapsed, max_duration,
                                self.event_state.clip_writer.frame_count,
                            )
                            await self._maybe_close_event(frame_ts, force=True)

                    # Skip inference on some frames to save CPU
                    frame_count += 1
                    if frame_count % skip_factor != 0:
                        continue

                    if self.camera.detect_enabled:
                        # Non-blocking inference: if previous inference is done, process result
                        # and start new one. If still running, drop this frame for inference.
                        if inference_task is not None:
                            if inference_task.done():
                                # Process completed inference result
                                try:
                                    await inference_task
                                    self._note_inference_ok()
                                except asyncio.CancelledError:
                                    LOGGER.debug(
                                        "Inference task for %s was cancelled during stream reconnect",
                                        self.camera.id,
                                    )
                                except Exception as e:
                                    self._note_inference_failure(e)
                                inference_task = None
                            else:
                                # Still running - drop this frame for inference (but it's still buffered)
                                self.perf_frames_dropped_busy += 1
                                continue
                        
                        # Start new inference task
                        inference_task = asyncio.create_task(
                            self._process_frame(frame.copy(), frame_ts, frame_count)
                        )
                    else:
                        # Detection can be switched off while an event is
                        # open, and only the detection path closes an idle
                        # event: it used to record on to its maximum length.
                        self._reset_pending_detection()
                        self.latest_detections = []
                        await self._maybe_close_event(frame_ts)
            finally:
                # Cancel any pending inference
                if inference_task and not inference_task.done():
                    inference_task.cancel()
                inference_task = None
                # Offload release to thread
                await loop.run_in_executor(None, cap.release)
                self.stream_connected = False
            
            if not stop_event.is_set():
                await self._close_event_left_open_offline()
                await asyncio.sleep(1)  # Brief pause before reconnect

    async def _recover_after_error(self) -> None:
        """Leave nothing half-open behind a ``run()`` that died.

        An event that was open is closed, so what it recorded so far is
        saved and alerts. If even that fails, the event is dropped: the
        camera must be able to start a new one after the restart, and the
        recording, if there is one, is saved later by the retry of unsaved
        recordings (``PipelineOrchestrator._save_unsaved_recordings``).
        """
        self.stream_connected = False
        self._reset_pending_detection()
        if self.event_state is None:
            return
        try:
            await self._maybe_close_event(time.time(), force=True)
        except Exception:  # noqa: BLE001
            LOGGER.exception("Could not close the open event for %s after the error; dropping it", self.camera.id)
            event, self.event_state = self.event_state, None
            writer = getattr(event, 'clip_writer', None) if event is not None else None
            if writer is not None:
                # Its thread and file handle would otherwise live as long as
                # the process. Closed, the recording waits in event_temp for
                # the retry. Not awaited: a drain can take a while and the
                # camera should restart now.
                event.clip_writer = None
                asyncio.get_running_loop().run_in_executor(None, self._close_and_keep, writer)

    def _close_and_keep(self, writer: StreamingClipWriter) -> None:
        """Drain the writer of an event that is not being saved now; note its recording for a retry."""
        recording = self._drain_writer(writer)
        if recording is not None:
            self.storage.keep_recording(recording)

    def _drain_writer(self, writer: StreamingClipWriter) -> Optional[Path]:
        """The finished recording; None if there is none, or not yet.

        A writer that takes over two minutes to drain (a disk that has all
        but stopped) was given up on and its recording forgotten until the
        next restart. Its thread is still writing, so the file is noted for
        a retry only when that ends: noted now, the retry could turn half a
        recording into the clip and delete the rest.
        """
        recording = writer.close()
        if recording is None and getattr(writer, 'draining', False):
            def keep_when_finished() -> None:
                finished = writer.close(timeout=None)
                if finished is not None:
                    self.storage.keep_recording(finished)

            threading.Thread(target=keep_when_finished, daemon=True,
                             name=f"keep-{self.camera.id}").start()
        return recording

    @staticmethod
    def _stretches_seen_live(writer: Optional[StreamingClipWriter],
                             sightings: List[float]) -> List[Tuple[int, int]]:
        """The event's live sightings as stretches (first, last frame) of its clip."""
        from .postprocess import stretches_of

        if writer is None or not sightings:
            return []
        return stretches_of(writer.frames_at(sightings), gap=writer.fps)

    def _park_sightings(self, clip_path: Path, seen_live: List[Tuple[int, int]]) -> None:
        """Write the sightings beside the clip before its analysis waits its turn.

        They exist nowhere else. The analysis that finishes puts them in its
        log, but a restart or a failure leaves the clip to the recovery sweep,
        which must know where to look too.
        """
        if not seen_live or not self._analyses_saved_clip():
            return
        try:
            write_json_atomically(clip_path.with_suffix('.log.json'),
                                  {'clip': clip_path.name, 'seen_live': seen_live})
        except Exception as e:  # noqa: BLE001 - the clip and its analysis matter more
            LOGGER.warning("Could not note where %s was seen in %s: %s", self.camera.id, clip_path.name, e)

    def _reset_pending_detection(self) -> None:
        """Forget a run of detections that has not opened an event yet."""
        self.pending_detection_start_ts = None
        self.pending_detection_count = 0
        self.pending_detection_gap = 0
        self.pending_sightings = ()

    async def _close_event_left_open_offline(self) -> None:
        """Close an event the stream dropped out from under, once it has gone idle.

        An event is closed from the frame path: by ``_process_frame`` when it
        has been idle for ``post_seconds``, by the read loop when it exceeds
        its maximum length. Neither runs without frames, so an event open
        when the RTSP stream dropped stayed open for the whole outage: no
        clip and no alert until the camera came back, however many hours
        later, and then a clip that cut straight from the animal to whatever
        was in front of the camera at reconnection. Called wherever the
        worker finds itself without a stream. The usual idle rule applies, so
        a stream that is back within ``post_seconds`` carries on with the
        same event.
        """
        if self.event_state is not None:
            await self._maybe_close_event(time.time())

    def _open_event_writer(self, start_ts: float) -> StreamingClipWriter:
        """The event's clip writer, stamped at the rate its frames arrive, seeded.

        The rate is measured from the rolling buffer's capture times rather
        than assumed: a hard-coded 15 made cam1's 20 fps clips play 1.33x
        slow and Otteson1's 24 fps 1.6x. Falls back to the perf window's
        capture rate, then to 15, when the buffer is too short to tell (an
        event in the first second after connecting).

        Seeded with the pre-event rolling buffer so the clip still includes
        ``pre_seconds`` of context. ``dump()`` copies references only; the
        MJPG encode of each frame happens on the writer's own thread. Doing
        it inline here blocked this loop -- and every other camera gathered
        on it -- for ~5 s per event start.
        """
        pre_seconds = self.runtime.general.clip.pre_seconds
        buffered = self.clip_buffer.dump()
        measured = measured_frame_rate([ts for ts, _frame in buffered])
        fps = measured or (self.perf_last_snapshot or {}).get('capture_fps') or 15.0
        load = None                 # a guessed rate says nothing about the stream
        if measured:
            height, width = buffered[-1][1].shape[:2]
            load = width * height * measured
        writer = StreamingClipWriter(
            temp_path=self.storage.build_event_temp_avi(self.camera.id, start_ts),
            fps=fps,
            stride=self._stride_for(load),
            # Room for the whole pre-roll plus live frames while it drains;
            # only binds when the encoder is slower than capture.
            max_pending=max(300, int(pre_seconds * 30)),
        )
        cutoff = start_ts - pre_seconds
        pre_roll = [(ts, frame) for ts, frame in buffered if ts >= cutoff]
        seeded = writer.seed([frame for _ts, frame in pre_roll], [ts for ts, _frame in pre_roll])
        LOGGER.debug(
            "Seeded clip writer for %s with %d pre-roll frames at %.1f fps (%s)",
            self.camera.id, seeded, writer.fps, _every_nth_frame(writer.stride),
        )
        return writer

    def _stride_for(self, load: Optional[float]) -> int:
        """The stride for an event of ``load`` pixels a second (None: not known).

        The one learned, unless the camera now sends clearly less than it did
        then. It is remembered across restarts, so a camera set from 30 to 15
        fps would otherwise go on at half its rate; and one that only slows
        down at night has every frame then without losing the lesson of the day.
        """
        lighter = load is not None and self._stride_load is not None and load < 0.75 * self._stride_load
        return 1 if lighter else self._record_stride

    def _learn_record_stride(self, writer: StreamingClipWriter) -> None:
        """Record every 2nd (3rd, 4th) frame after an event the encoder lost.

        A writer sheds live frames when its encoder falls behind capture, and
        with the clip stamped at the true rate those gaps would play fast: on
        Otteson2 (2688x1512, 30 fps) the MJPG encode managed about 15 fps in
        daylight and dropped half of every event. More than 5% shed, over an
        event long enough to judge, raises this camera's stride for the next
        event, to at most 4. It is not lowered again: a night event the
        encoder keeps up with does not prove the next daylight one will. The
        next process starts with it (``RecordStrides``).
        """
        live = getattr(writer, 'live_frames', 0)
        stride, load = getattr(writer, 'stride', 1), getattr(writer, 'load', None)
        if live < 30 or stride != self._stride_for(load):
            return
        shed = getattr(writer, 'dropped_frames', 0) / live
        if shed <= 0.05 or stride >= RecordStrides.MOST:
            return
        self._record_stride, self._stride_load = stride + 1, load
        LOGGER.warning(
            "%s: the clip encoder kept only %.0f%% of live frames at %.1f fps; recording %s "
            "(%.1f fps) from the next event",
            self.camera.id, 100 * (1 - shed), writer.fps,
            _every_nth_frame(self._record_stride), writer.capture_fps / self._record_stride,
        )
        self.storage.record_strides.keep(self.camera.id, self._record_stride, self._stride_load)

    def _maybe_log_perf_stats(self) -> None:
        """Periodically log realtime processing latency / backpressure stats.

        Called from the read loop. Computes a rolling window summary of:
            - capture_fps: frames pulled off cap.read() per second
            - inferred_fps: frames that completed detection per second
            - drop_pct: fraction of capture frames skipped because the
              previous inference was still running (key backpressure signal;
              a sustained high value means the detector is slower than the
              stream and the PTZ tracker is reacting to stale frames)
            - frame_age_avg/max: seconds between capture and detection
              completion. Tracking quality degrades sharply once this gets
              above the inverse of detection cadence.

        Also stores the snapshot on ``self.perf_last_snapshot`` so the web
        UI / API can surface it without parsing logs.
        """
        now = time.time()
        elapsed = now - self._perf_window_start
        if elapsed < self._perf_log_interval:
            return
        infer_count = self.perf_infer_count
        capture_count = self.perf_frames_read
        dropped = self.perf_frames_dropped_busy
        capture_fps = capture_count / elapsed if elapsed > 0 else 0.0
        infer_fps = infer_count / elapsed if elapsed > 0 else 0.0
        # drop_pct measured against capture frames that were *eligible* for
        # inference (i.e. not skipped by the user-configured frame_skip).
        eligible = infer_count + dropped
        drop_pct = (dropped / eligible * 100.0) if eligible > 0 else 0.0
        frame_age_avg = (
            self.perf_frame_age_total / infer_count if infer_count > 0 else 0.0
        )
        snapshot = {
            'window_sec': round(elapsed, 1),
            'capture_fps': round(capture_fps, 2),
            'inferred_fps': round(infer_fps, 2),
            'frames_dropped_busy': dropped,
            'drop_pct': round(drop_pct, 1),
            'frame_age_avg_ms': round(frame_age_avg * 1000.0, 1),
            'frame_age_max_ms': round(self.perf_frame_age_max * 1000.0, 1),
            # Frames that reached the detector's queue and were turned away
            # before it ran: the monitor shows why a camera checks nothing.
            'skipped_blur_fps': round(self.perf_frames_skipped_blur / elapsed, 2) if elapsed > 0 else 0.0,
            'skipped_settle_fps': round(self.perf_frames_skipped_settle / elapsed, 2) if elapsed > 0 else 0.0,
            'skipped_motion_fps': round(self.perf_frames_skipped_motion / elapsed, 2) if elapsed > 0 else 0.0,
            'at': now,
        }
        self.perf_last_snapshot = snapshot
        # Pull per-stage timing from the realtime detector if it exposes
        # the optional pop_perf_stats() hook (added on MegaDetectorBackend
        # so we can see whether wall-clock per call is dominated by CPU
        # preprocess, GPU forward, or our own bbox post-processing).
        try:
            stage_stats = self.detector.pop_perf_stats()  # type: ignore[attr-defined]
        except AttributeError:
            stage_stats = None
        if stage_stats:
            snapshot.update({
                'stage_prep_avg_ms': round(stage_stats['prep_avg_ms'], 1),
                'stage_prep_max_ms': round(stage_stats['prep_max_ms'], 1),
                'stage_infer_avg_ms': round(stage_stats['infer_avg_ms'], 1),
                'stage_infer_max_ms': round(stage_stats['infer_max_ms'], 1),
                'stage_post_avg_ms': round(stage_stats['post_avg_ms'], 1),
                'stage_post_max_ms': round(stage_stats['post_max_ms'], 1),
            })
        # The 10 s window is DEBUG; the same numbers rolled up over 60 s go
        # out at INFO (see _log_perf_summary). The 10 s INFO line alone was
        # 80% of the production journal and buried everything else.
        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug("%s", self._format_perf_line(
                capture_fps, infer_fps, dropped, drop_pct,
                frame_age_avg, self.perf_frame_age_max, stage_stats, elapsed,
            ))
        self._accumulate_perf_summary(infer_count, capture_count, dropped, stage_stats)
        summary_elapsed = now - self._perf_summary_start
        if summary_elapsed >= self._perf_summary_interval:
            self._log_perf_summary(now, summary_elapsed)
        # Reset window
        self._perf_window_start = now
        self.perf_infer_count = 0
        self.perf_infer_time_total = 0.0
        self.perf_infer_time_max = 0.0
        self.perf_frame_age_total = 0.0
        self.perf_frame_age_max = 0.0
        self.perf_frames_read = 0
        self.perf_frames_dropped_busy = 0
        self.perf_frames_skipped_blur = 0
        self.perf_frames_skipped_settle = 0
        self.perf_frames_skipped_motion = 0

    def get_perf_stats(self) -> Dict[str, float]:
        """Return the most recent perf snapshot (empty dict before first window)."""
        return dict(self.perf_last_snapshot)

    # ------------------------------------------------------------------
    # Log-volume controls.  The journal used to be ~90% periodic [PERF] and
    # per-frame [REALTIME] lines, and an RTSP outage logged an ERROR every
    # 5 s; these keep the signal at INFO and the firehose at DEBUG.
    # ------------------------------------------------------------------

    def _init_log_state(self) -> None:
        """Reset the counters behind the log throttles (also used by tests)."""
        now = time.time()
        # 60 s roll-up of the 10 s perf windows.
        self._perf_summary_interval: float = 60.0
        self._perf_summary_start: float = now
        self._perf_summary_infer_count: int = 0
        self._perf_summary_frames_read: int = 0
        self._perf_summary_dropped: int = 0
        self._perf_summary_frame_age_total: float = 0.0
        self._perf_summary_frame_age_max: float = 0.0
        self._perf_summary_stage_count: int = 0
        self._perf_summary_stage_totals: Dict[str, float] = {}  # sum(avg_ms * count)
        self._perf_summary_stage_max: Dict[str, float] = {}
        # Raw-detection burst: INFO for the first detection frame after a
        # quiet gap, DEBUG for the rest of the burst.
        self._raw_detection_last_ts: float = 0.0
        self._raw_detection_burst_gap: float = 10.0
        # RTSP open failures: ERROR once, WARNING roll-up per minute.
        self._rtsp_fail_count: int = 0
        self._rtsp_fail_start: float = 0.0
        self._rtsp_fail_last_log: float = 0.0
        self._rtsp_fail_log_interval: float = 60.0
        # Per-frame failures that would flood at WARNING/with tracebacks.
        self._tracker_update_failures: int = 0
        # Live inference: ERROR with a traceback once, a roll-up per minute,
        # and a fresh start once a minute has gone by without a failure.
        self._inference_failures: int = 0
        self._inference_fail_start: float = 0.0
        self._inference_fail_last: float = 0.0
        self._inference_fail_last_log: float = 0.0
        self._inference_fail_log_interval: float = 60.0

    def _format_perf_line(self, capture_fps: float, infer_fps: float, dropped: int,
                          drop_pct: float, frame_age_avg: float, frame_age_max: float,
                          stage_stats: Optional[Dict[str, float]], window_s: float) -> str:
        stage_str = ""
        if stage_stats:
            stage_str = (
                " | stages avg(max) ms: prep=%.0f(%.0f) infer=%.0f(%.0f) post=%.0f(%.0f)"
                % (
                    stage_stats['prep_avg_ms'], stage_stats['prep_max_ms'],
                    stage_stats['infer_avg_ms'], stage_stats['infer_max_ms'],
                    stage_stats['post_avg_ms'], stage_stats['post_max_ms'],
                )
            )
        return (
            "[PERF] %s: capture=%.1ffps infer=%.1ffps drop=%d (%.1f%%) "
            "frame_age avg=%.0fms max=%.0fms%s | window=%.0fs"
            % (
                self.camera.id, capture_fps, infer_fps, dropped, drop_pct,
                frame_age_avg * 1000.0, frame_age_max * 1000.0, stage_str, window_s,
            )
        )

    def _accumulate_perf_summary(self, infer_count: int, capture_count: int, dropped: int,
                                 stage_stats: Optional[Dict[str, float]]) -> None:
        """Fold one 10 s window into the 60 s roll-up (call before the window reset)."""
        self._perf_summary_infer_count += infer_count
        self._perf_summary_frames_read += capture_count
        self._perf_summary_dropped += dropped
        self._perf_summary_frame_age_total += self.perf_frame_age_total
        self._perf_summary_frame_age_max = max(
            self._perf_summary_frame_age_max, self.perf_frame_age_max
        )
        if stage_stats:
            n = int(stage_stats.get('count', infer_count) or 0)
            self._perf_summary_stage_count += n
            for stage in ('prep', 'infer', 'post'):
                self._perf_summary_stage_totals[stage] = (
                    self._perf_summary_stage_totals.get(stage, 0.0)
                    + stage_stats[f'{stage}_avg_ms'] * n
                )
                self._perf_summary_stage_max[stage] = max(
                    self._perf_summary_stage_max.get(stage, 0.0), stage_stats[f'{stage}_max_ms']
                )

    def _log_perf_summary(self, now: float, elapsed: float) -> None:
        infer_count = self._perf_summary_infer_count
        dropped = self._perf_summary_dropped
        eligible = infer_count + dropped
        stage_stats: Optional[Dict[str, float]] = None
        if self._perf_summary_stage_count:
            n = self._perf_summary_stage_count
            stage_stats = {}
            for stage in ('prep', 'infer', 'post'):
                stage_stats[f'{stage}_avg_ms'] = self._perf_summary_stage_totals.get(stage, 0.0) / n
                stage_stats[f'{stage}_max_ms'] = self._perf_summary_stage_max.get(stage, 0.0)
        LOGGER.info("%s", self._format_perf_line(
            self._perf_summary_frames_read / elapsed if elapsed > 0 else 0.0,
            infer_count / elapsed if elapsed > 0 else 0.0,
            dropped,
            (dropped / eligible * 100.0) if eligible > 0 else 0.0,
            self._perf_summary_frame_age_total / infer_count if infer_count > 0 else 0.0,
            self._perf_summary_frame_age_max,
            stage_stats, elapsed,
        ))
        self._perf_summary_start = now
        self._perf_summary_infer_count = 0
        self._perf_summary_frames_read = 0
        self._perf_summary_dropped = 0
        self._perf_summary_frame_age_total = 0.0
        self._perf_summary_frame_age_max = 0.0
        self._perf_summary_stage_count = 0
        self._perf_summary_stage_totals = {}
        self._perf_summary_stage_max = {}

    def _raw_detection_log_level(self, now: Optional[float] = None) -> int:
        """INFO for the first detection frame after a quiet gap, else DEBUG."""
        now = time.time() if now is None else now
        new_burst = (now - self._raw_detection_last_ts) > self._raw_detection_burst_gap
        self._raw_detection_last_ts = now
        return logging.INFO if new_burst else logging.DEBUG

    def _log_rtsp_open_failure(self) -> None:
        """Log an RTSP open failure without flooding the journal.

        The fixed 5 s retry used to emit an ERROR line per attempt, so a
        day-long outage was ~17k lines.  Now: ERROR on the first failure, a
        WARNING roll-up once a minute while it persists, DEBUG per attempt.
        """
        now = time.time()
        self._rtsp_fail_count += 1
        if self._rtsp_fail_count == 1:
            self._rtsp_fail_start = now
            self._rtsp_fail_last_log = now
            LOGGER.error(
                "Unable to open RTSP stream for %s; retrying every 5s "
                "(further attempts logged at DEBUG, a roll-up at WARNING each minute)",
                self.camera.id,
            )
        elif now - self._rtsp_fail_last_log >= self._rtsp_fail_log_interval:
            self._rtsp_fail_last_log = now
            LOGGER.warning(
                "Still unable to open RTSP stream for %s: %d attempts over %s",
                self.camera.id, self._rtsp_fail_count,
                _format_duration(now - self._rtsp_fail_start),
            )
        else:
            LOGGER.debug(
                "Unable to open RTSP stream for %s (attempt %d)",
                self.camera.id, self._rtsp_fail_count,
            )

    def _log_rtsp_connected(self) -> None:
        if self._rtsp_fail_count:
            LOGGER.info(
                "Connected to stream for %s after %d failed attempts over %s",
                self.camera.id, self._rtsp_fail_count,
                _format_duration(time.time() - self._rtsp_fail_start),
            )
            self._rtsp_fail_count = 0
        else:
            LOGGER.info("Connected to stream for %s", self.camera.id)

    def _note_inference_failure(self, exc: BaseException) -> None:
        """Log a failed live detection without a line per frame.

        A detector that cannot run (a driver update without a reboot) fails
        on every frame of every camera, and an ERROR for each buried
        whatever else the journal had to say.
        """
        now = time.time()
        self._inference_failures += 1
        self._inference_fail_last = now
        if self._inference_failures == 1:
            self._inference_fail_start = self._inference_fail_last_log = now
            LOGGER.error("Inference error for %s (repeats are summed up once a minute): %s",
                         self.camera.id, exc, exc_info=exc)
        elif now - self._inference_fail_last_log >= self._inference_fail_log_interval:
            self._inference_fail_last_log = now
            LOGGER.error("Inference keeps failing for %s: %d frames over %s, last with: %s",
                         self.camera.id, self._inference_failures,
                         _format_duration(now - self._inference_fail_start), exc)
        else:
            LOGGER.debug("Inference error for %s (#%d): %s",
                         self.camera.id, self._inference_failures, exc)

    def _note_inference_ok(self) -> None:
        if (self._inference_failures
                and time.time() - self._inference_fail_last >= self._inference_fail_log_interval):
            LOGGER.info("Inference works again for %s after %d failed frames",
                        self.camera.id, self._inference_failures)
            self._inference_failures = 0

    def _note_tracker_update_failure(self, exc: BaseException) -> None:
        """Log a failed tracker.update() once at WARNING (with traceback), then DEBUG.

        The call runs once per frame, so a persistent fault would flood the
        journal at WARNING; but swallowing it silently, as before, hid a
        broken tracker entirely.
        """
        self._tracker_update_failures += 1
        if self._tracker_update_failures == 1:
            LOGGER.warning(
                "tracker.update failed for %s (further failures logged at DEBUG): %s",
                self.camera.id, exc, exc_info=exc,
            )
        else:
            LOGGER.debug(
                "tracker.update failed for %s (#%d): %s",
                self.camera.id, self._tracker_update_failures, exc,
            )

    @staticmethod
    def _compute_blur_score(frame: np.ndarray) -> float:
        """Compute Laplacian variance as a blur metric.
        
        Higher value = sharper image. Blurry/motion-blurred frames score low.
        Typical values:
        - Sharp outdoor scene: 200-1000+
        - Slightly blurry: 50-200
        - Heavy motion blur (PTZ moving): 5-50
        - Completely out of focus: <5
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    def _motion_gate_for_camera(self) -> MotionGate:
        gate = self.__dict__.get('_motion_gate')
        if gate is None:
            gate = MotionGate(self.camera.id)
            self.__dict__['_motion_gate'] = gate
        return gate

    def motion_gate_summary(self) -> dict:
        """The motion gate's last one-minute roll-up (empty until it has one)."""
        gate = self.__dict__.get('_motion_gate')
        return dict(gate.last_summary) if gate is not None else {}

    # How long after a PTZ move a frame can still be smeared by it; the blur
    # filter runs only within this window (see _process_frame).
    BLUR_AFTER_MOVE_S = 3.0

    def _drives_own_ptz(self) -> bool:
        """Whether the PTZ tracker moves this camera's own head."""
        tracker = getattr(self, 'ptz_tracker', None)
        client = getattr(self, 'onvif_client', None)
        return tracker is not None and client is not None and tracker.onvif_client is client

    def _own_head_moved_at(self) -> float:
        """When the PTZ tracker last moved this camera's own head (0 if never,
        or if it moves another camera's)."""
        if not self._drives_own_ptz():
            return 0.0
        try:
            return float(self.ptz_tracker.get_last_move_time() or 0.0)
        except Exception:  # noqa: BLE001
            return 0.0

    def _ptz_moved_recently(self, ts: float) -> bool:
        if not self._drives_own_ptz():
            return False
        try:
            last_move = float(self.ptz_tracker.get_last_move_time() or 0.0)
        except Exception:  # noqa: BLE001 - no move time: treat as moving, as before
            return True
        if (ts - last_move) < max(self.BLUR_AFTER_MOVE_S, self.camera.thresholds.ptz_settle_time):
            return True
        # A patrol sweep turns the head for up to 90 s between reversals
        # without counting as a move.
        sweeping = getattr(self.ptz_tracker, 'is_sweeping', None)
        try:
            return bool(sweeping()) if callable(sweeping) else False
        except Exception:  # noqa: BLE001
            return False

    async def _process_frame(self, frame: np.ndarray, ts: float, frame_idx: int = 0) -> None:
        loop = asyncio.get_running_loop()

        # --- Blur detection: skip frames smeared by a PTZ move ---
        # Only on a camera the PTZ tracker drives, and only for
        # BLUR_AFTER_MOVE_S after its last move. It used to run on every
        # camera all the time, and a fixed camera's night infrared picture
        # is soft and low in contrast: Otteson1 scored about 24 against the
        # default 50, so every frame was dropped from dusk to dawn and it
        # never once recorded at night. A dim frame is the detector's to
        # judge, at a low confidence, not this filter's to throw away.
        # On the executor, never here: a Laplacian over a full frame is 2.5 ms
        # at 1080p and 4.9 ms at 2688x1512, and this runs on every inferred
        # frame of every camera with blur_threshold > 0 (the default is 50).
        # On the loop that is time no camera's read, no stream and no request
        # can use. The metric itself is unchanged -- it is computed on the
        # full frame, as the configured thresholds were tuned against, not on
        # the downscaled copy inference may use.
        blur_threshold = self.camera.thresholds.blur_threshold
        if blur_threshold > 0 and self._ptz_moved_recently(ts):
            blur_score = await loop.run_in_executor(None, self._compute_blur_score, frame)
            if blur_score < blur_threshold:
                self.perf_frames_skipped_blur += 1
                LOGGER.debug(
                    "[BLUR_SKIP] %s: frame too blurry (score=%.1f < threshold=%.1f), skipping detection",
                    self.camera.id, blur_score, blur_threshold
                )
                # Tick the tracker with no detections so its Kalman / lost-track
                # buffers stay aligned with wall-clock; otherwise a long blur
                # window desynchronizes ByteTrack from frame time and reacquired
                # tracks get fresh IDs (breaking the PTZ lock).
                if self.tracker is not None:
                    try:
                        await loop.run_in_executor(
                            None, self._tick_live_tracker, [], frame, frame_idx,
                        )
                    except Exception as e:
                        self._note_tracker_update_failure(e)
                await self._maybe_close_event(ts)
                return

        # --- PTZ settle delay: skip detections while camera is stabilizing ---
        # Only applies to the camera physically being moved by the PTZ tracker.
        # Without this guard, a wide-angle source camera that triggers PTZ
        # commands on a separate zoom camera would suppress its own detections
        # every time it issued a move, causing tracking to never engage.
        ptz_settle_time = self.camera.thresholds.ptz_settle_time
        if ptz_settle_time > 0 and self._drives_own_ptz():
            if self.ptz_tracker.is_settling(ptz_settle_time):
                LOGGER.debug(
                    "[PTZ_SETTLE] %s: PTZ still settling (moved %.2fs ago, need %.2fs), skipping detection",
                    self.camera.id,
                    ts - self.ptz_tracker.get_last_move_time(),
                    ptz_settle_time
                )
                # Invalidate this worker's published detections while we're
                # in the settle window. Otherwise other workers reading
                # `self.latest_detections` (multi-cam path) would treat the
                # pre-move detections as still-current after the camera has
                # physically moved, jerking the PTZ on stale data.
                self.latest_detections = []
                self.latest_detection_ts = ts
                self.perf_frames_skipped_settle += 1
                # Tick the tracker on settle skips too -- same reasoning as
                # the blur-skip branch above.
                if self.tracker is not None:
                    try:
                        await loop.run_in_executor(
                            None, self._tick_live_tracker, [], frame, frame_idx,
                        )
                    except Exception as e:
                        self._note_tracker_update_failure(e)
                await self._maybe_close_event(ts)
                return

        # --- Motion gate: is there anything new in this frame? ---
        # See motion.MotionGate. "observe" (the default) checks every frame
        # as before and only counts what the gate would have skipped, and
        # which of those held a detection that passed the filters; "on"
        # skips them. Never skips while an event is open, while the PTZ
        # tracker this camera feeds is following something (its lock-miss
        # count and patrol advance once per update, which a skipped frame
        # never reaches), or for a minute after a checked frame held a
        # detection (so the min_frames an event needs can add up), and lets
        # one frame through every few seconds whatever it measures.
        gate_mode = getattr(self.camera.thresholds, 'motion_gate', 'off')
        gate = None
        gate_reading = None
        gate_reason = ''
        if gate_mode in ('observe', 'on'):
            gate = self._motion_gate_for_camera()
            try:
                gate_reading = await loop.run_in_executor(None, gate.measure, frame)
            except Exception as e:  # noqa: BLE001 - a broken gate must not stop detection
                LOGGER.debug("Motion gate failed for %s: %s", self.camera.id, e)
                gate_reading = None
            if gate_reading is not None:
                gate_reason = gate.wants_check(
                    gate_reading, self.event_state is not None or self._ptz_is_tracking())
                if gate_reason:
                    gate.note_check()
                elif gate_mode == 'on':
                    # Nothing moved: whatever the detector would see here it
                    # saw on the last frame that did. The tracker is not
                    # ticked with an empty list, which would age a still
                    # animal's track towards lost.
                    gate.record(gate_reading, gate_reason, skipped=True, found=0)
                    self.perf_frames_skipped_motion += 1
                    return

        # --- Inference (with optional pre-inference downscale) ---
        # If the camera config sets inference_max_width and the captured
        # frame is wider, run inference on a CPU-resized copy and scale the
        # returned pixel bboxes back to the original frame's coordinate
        # space. The original `frame` is left untouched so trackers, the
        # clip buffer, the PTZ tracker, and the live snapshot all continue
        # to operate at the camera's native resolution.
        entry_conf = self.camera.thresholds.confidence
        infer_conf = self._live_inference_confidence()
        max_w = int(getattr(self.camera, "inference_max_width", 0) or 0)
        h_orig, w_orig = frame.shape[:2]
        if max_w > 0 and w_orig > max_w:
            scale = max_w / float(w_orig)
            new_w = max_w
            new_h = max(1, int(round(h_orig * scale)))
            small = await loop.run_in_executor(
                None,
                lambda: cv2.resize(
                    frame, (new_w, new_h), interpolation=cv2.INTER_AREA
                ),
            )
            small_dets = await loop.run_in_executor(
                None,
                lambda: self.detector.infer(
                    small,
                    conf_threshold=infer_conf,
                    generic_confidence=self.camera.thresholds.generic_confidence,
                ),
            )
            inv = 1.0 / scale
            detections = []
            for d in small_dets:
                x1, y1, x2, y2 = d.bbox
                d.bbox = [x1 * inv, y1 * inv, x2 * inv, y2 * inv]
                detections.append(d)
        else:
            detections = await loop.run_in_executor(
                None,
                lambda: self.detector.infer(
                    frame,
                    conf_threshold=infer_conf,
                    generic_confidence=self.camera.thresholds.generic_confidence,
                ),
            )

        # --- Latency / backpressure telemetry ---
        # frame_age = wall-clock seconds between when the frame was captured
        # off the RTSP socket and when inference for it finished. Anything
        # consistently > ~0.3s here means the PTZ tracker is acting on a
        # stale view of the world (camera has already moved past where the
        # detection says the animal was), which manifests as overshoot.
        frame_age = max(0.0, time.time() - ts)
        self.perf_infer_count += 1
        self.perf_infer_time_total += frame_age
        if frame_age > self.perf_infer_time_max:
            self.perf_infer_time_max = frame_age
        self.perf_frame_age_total += frame_age
        if frame_age > self.perf_frame_age_max:
            self.perf_frame_age_max = frame_age

        # Boxes under the camera's threshold only came back because an event
        # is open (``_live_inference_confidence``). They may keep it open and
        # do nothing else; everything below sees the full-strength list.
        weak = (
            [d for d in detections if d.confidence < entry_conf]
            if infer_conf < entry_conf else []
        )
        if weak:
            detections = [d for d in detections if d.confidence >= entry_conf]

        # Log raw detections from MegaDetector (before species filtering).
        # The first frame with detections after a quiet gap is INFO so the
        # journal shows that the detector fired; the per-frame stream that
        # follows is DEBUG (it was 10% of all journal lines).
        if detections:
            det_summary = ', '.join(f"{d.species}:{d.confidence:.0%}" for d in detections[:3])
            if len(detections) > 3:
                det_summary += f" (+{len(detections)-3} more)"
            LOGGER.log(
                self._raw_detection_log_level(),
                "[REALTIME] %s: %d raw detections: %s",
                self.camera.id, len(detections), det_summary
            )

        filtered = self._filter_detections(detections)
        
        # Filter small detections and leaf-like shapes BEFORE event triggering
        # This prevents false positives from triggering clip recording
        frame_h, frame_w = frame.shape[:2]
        filtered = self._filter_false_positives(filtered, frame_w, frame_h)

        if gate is not None and gate_reading is not None:
            # What decides whether "on" is safe: a frame the gate would have
            # skipped in which the detector found something that could
            # start an event, and the gate's next check did not. Also what
            # starts the gate's minute of checking every frame (LINGER_S).
            gate.record(gate_reading, gate_reason, skipped=False, found=len(filtered),
                        detections=filtered)

        # Log if detections were filtered out
        if detections and not filtered:
            LOGGER.debug(
                "[REALTIME] %s: %d detections filtered out by species rules",
                self.camera.id, len(detections)
            )
        elif detections and len(filtered) < len(detections):
            LOGGER.debug(
                "[REALTIME] %s: %d of %d detections passed species filter",
                self.camera.id, len(filtered), len(detections)
            )

        # Store for live view overlay
        frame_h, frame_w = frame.shape[:2]
        self.latest_frame_size = (frame_w, frame_h)

        # Run object tracker BEFORE publishing latest_detections so that any
        # other worker reading our list (multi-cam PTZ path) sees detections
        # whose track_id has already been stamped. Otherwise that worker can
        # observe a detection with track_id=None microseconds before our
        # executor stamps it -- breaking lock persistence on the receiver.
        # The tracker also needs to be ticked on empty frames so its internal
        # Kalman filter / lost-track buffer advance consistently with
        # wall-clock; ObjectTracker.update handles [].
        if self.tracker is not None:
            try:
                await loop.run_in_executor(
                    None,
                    self._tick_live_tracker,
                    filtered,
                    frame,
                    frame_idx,
                )
            except Exception as e:
                self._note_tracker_update_failure(e)

        self.latest_detections = filtered
        self.latest_detection_ts = ts

        # PTZ auto-tracking: always call update (handles patrol when no detections).
        # Only the worker designated as the tracker driver may push detections;
        # otherwise a second camera with a *different* coordinate space would
        # corrupt the tracker's lock state and pixel->PTZ math.
        if self.ptz_tracker and self.ptz_drives_tracking:
            # Debug: log what we're sending to PTZ tracker
            if filtered:
                LOGGER.info(
                    "PTZ update: %s sending %d detections (track=%s, patrol=%s, mode=%s)",
                    self.camera.id, len(filtered),
                    self.ptz_tracker.is_track_enabled(),
                    self.ptz_tracker.is_patrol_enabled(),
                    self.ptz_tracker.get_mode()
                )

            # Check if we should use multi-camera tracking
            if (self._ptz_detection_sources
                and self._ptz_source_camera_id
                and self._ptz_target_camera_id):
                # Build detection dict from all contributing cameras
                camera_detections = {}

                # Use a staleness window strictly less than the worker's
                # ptz_settle_time so a recently-moved camera's stale
                # detections cannot drive PTZ. (Settle gate already clears
                # latest_detections for the moved camera, but the window
                # protects the source camera too if its inference happens
                # to lag.) When settle is disabled (<=0), there is nothing
                # to protect against -- use a generous window so single
                # ~66ms inter-frame gaps don't spuriously discard fresh
                # detections.
                # Multi-camera contributions are read by both drivers (cam1
                # and cam2 when promoted as co-driver). Cam1 sub-stream often
                # ticks at ~3 fps (frame_skip=10) so a 0.25s window dropped
                # most of cam2's contributions. Use a wider window: at least
                # one source frame interval, capped at 1.0s. The settle gate
                # on the moved camera (above) already invalidates that
                # camera's published detections during settle, so a wider
                # window cannot resurrect post-move stale data.
                settle = self.camera.thresholds.ptz_settle_time
                if settle <= 0:
                    staleness_window = 1.0
                else:
                    staleness_window = max(0.5, min(1.0, settle * 2.0))

                for cam_id, worker in self._ptz_detection_sources.items():
                    detection_age = ts - worker.latest_detection_ts
                    if detection_age < staleness_window:
                        w, h = worker.latest_frame_size
                        if w > 0 and h > 0:
                            camera_detections[cam_id] = (
                                worker.latest_detections,
                                w,
                                h
                            )
                            LOGGER.debug(
                                "Multi-cam PTZ: %s contributing %d detections (age=%.3fs)",
                                cam_id, len(worker.latest_detections), detection_age
                            )
                    else:
                        LOGGER.debug(
                            "Multi-cam PTZ: %s detections too old (age=%.3fs > %.3fs)",
                            cam_id, detection_age, staleness_window
                        )

                # Log which cameras are contributing
                if camera_detections:
                    contrib = ', '.join(f"{k}:{len(v[0])}" for k, v in camera_detections.items())
                    # Pick the freshest contributing capture timestamp so the
                    # tracker can compute frame_age_ms relative to *that*
                    # frame. Falls back to current ts (this worker's frame)
                    # if no contributor has a more recent detection.
                    _src_capture_ts = ts
                    for _w in self._ptz_detection_sources.values():
                        if _w.latest_detection_ts and _w.latest_detection_ts > _src_capture_ts:
                            _src_capture_ts = _w.latest_detection_ts
                    LOGGER.debug("Multi-cam PTZ update from %s: %s", self.camera.id, contrib)
                    try:
                        await asyncio.wait_for(
                            loop.run_in_executor(
                                None,
                                functools.partial(
                                    self.ptz_tracker.update_multi_camera,
                                    camera_detections,
                                    self._ptz_source_camera_id,
                                    self._ptz_target_camera_id,
                                    frame_capture_ts=_src_capture_ts,
                                ),
                            ),
                            timeout=3.0,
                        )
                    except asyncio.TimeoutError:
                        LOGGER.warning(
                            "[PTZ_TIMEOUT] update_multi_camera exceeded 3s on %s; skipping frame",
                            self.camera.id,
                        )
                else:
                    # No recent detections from any camera
                    try:
                        await asyncio.wait_for(
                            loop.run_in_executor(
                                None,
                                functools.partial(
                                    self.ptz_tracker.update,
                                    [], frame_w, frame_h,
                                    frame_capture_ts=ts,
                                ),
                            ),
                            timeout=3.0,
                        )
                    except asyncio.TimeoutError:
                        LOGGER.warning(
                            "[PTZ_TIMEOUT] update([]) exceeded 3s on %s; skipping frame",
                            self.camera.id,
                        )
            else:
                # Single-camera tracking mode
                try:
                    await asyncio.wait_for(
                        loop.run_in_executor(
                            None,
                            functools.partial(
                                self.ptz_tracker.update,
                                filtered, frame_w, frame_h,
                                frame_capture_ts=ts,
                            ),
                        ),
                        timeout=3.0,
                    )
                except asyncio.TimeoutError:
                    LOGGER.warning(
                        "[PTZ_TIMEOUT] update exceeded 3s on %s; skipping frame",
                        self.camera.id,
                    )
            # Periodically trim old decisions to prevent unbounded memory growth
            # Keep last 5 minutes of decisions (enough for any reasonable clip)
            cutoff = ts - 300  # 5 minutes
            self.ptz_tracker.trim_old_decisions(cutoff)

        if not filtered:
            if weak and self.event_state is not None:
                sustaining = self._sustaining_detections(weak, frame_w, frame_h, ts)
                if sustaining:
                    LOGGER.debug(
                        "[SUSTAIN] %s: %s under %.2f keeps the event open",
                        self.camera.id,
                        ', '.join(f"{d.species}:{d.confidence:.0%}" for d in sustaining[:3]),
                        entry_conf,
                    )
                    self.event_state.sustain(ts)
            # Allow small gaps without resetting the pending counter.
            # Real animals may be briefly undetected (occlusion, motion blur)
            # but leaves tend to flicker on/off every other frame.
            if self.pending_detection_start_ts is not None:
                self.pending_detection_gap += 1
                # Only reset if gap exceeds tolerance (3 consecutive empty frames)
                if self.pending_detection_gap > 3:
                    self._reset_pending_detection()
            await self._maybe_close_event(ts)
            return
        
        # Reset gap counter on detection
        self.pending_detection_gap = 0
        
        # Use all filtered detections to update state
        primary = filtered[0]
        if self.event_state is None:
            # Check for minimum duration AND minimum frame count
            if self.pending_detection_start_ts is None:
                self.pending_detection_start_ts = ts
                self.pending_detection_count = 1
                self.pending_sightings = (ts,)
                return # Wait for more frames
            
            self.pending_detection_count += 1
            
            duration_met = (ts - self.pending_detection_start_ts) >= self.camera.thresholds.min_duration
            frames_met = self.pending_detection_count >= self.camera.thresholds.min_frames
            
            if not (duration_met and frames_met):
                self.pending_sightings += (ts,)
                return # Still waiting for both conditions
            
            # Duration AND frame count met, start event
            opened_by = list(self.pending_sightings)
            self._reset_pending_detection()
            LOGGER.info("Started tracking %s on %s (%.2f)", primary.species, self.camera.id, primary.confidence)
            
            # Create tracker for this event if enabled.
            # We share the persistent worker tracker so PTZ lock-persistence
            # and event-scoped species accumulation see the same track_ids.
            event_tracker = self.tracker if self.tracking_enabled else None
            if event_tracker:
                LOGGER.debug("Object tracking enabled for event on %s", self.camera.id)
            
            self.event_state = EventState(
                camera=self.camera,
                start_ts=ts,
                species={d.species for d in filtered},
                max_confidence=max(d.confidence for d in filtered),
                last_detection_ts=ts,
                tracker=event_tracker,
                collect_key_frames=not self._analyses_saved_clip(),
                sightings=opened_by,
            )
            # Pre-event frames are flushed into the streaming clip writer
            # the next time the stream loop sees a frame for this event
            # (see the ``clip_writer is None`` branch above). The stream
            # loop owns the writer because pre-event seeding has to happen
            # in the same thread that subsequently writes live frames --
            # otherwise OpenCV's writer can race.
            
        self.event_state.update(filtered, ts, frame, frame_idx=frame_idx)

    def _normalize_species(self, species: str) -> str:
        """Normalize species name for comparison (lowercase, underscores)."""
        from .postprocess import normalize_species_label
        return normalize_species_label(species)

    def _species_matches_exclude(self, detection_species: str, excludes: set) -> bool:
        """Check if a detection species matches any exclude pattern.

        The one test in ``postprocess.species_matches_exclude``, which the
        post-processor's species vote uses too: the clip is named for an
        excluded species only when this check would delete it.
        """
        from .postprocess import species_matches_exclude
        return species_matches_exclude(detection_species, excludes)

    def _excluded_species(self) -> List[str]:
        """What this camera excludes, as configured: its own list and the global one."""
        return list(self.camera.exclude_species or []) + list(self.runtime.general.exclusion_list or [])

    def _live_inference_confidence(self) -> float:
        """The threshold the live detector runs at for this frame.

        The camera's ``confidence``, lowered to ``sustain_confidence`` while
        an event is open and the detector applies one threshold to every box
        (``BaseDetector.single_threshold``), so the boxes in between can be
        told apart afterwards by score alone.
        """
        thresholds = self.camera.thresholds
        entry = thresholds.confidence
        if self.event_state is None or not getattr(self.detector, "single_threshold", False):
            return entry
        sustain = getattr(thresholds, "sustain_confidence", entry)
        return min(entry, sustain)

    def _sustaining_detections(
        self, weak: List[Detection], frame_width: int, frame_height: int, ts: float
    ) -> List[Detection]:
        """The boxes under ``confidence`` that show the event's animal is still there.

        A box qualifies when it passes the species lists and the size and
        shape filters, as any detection must, and it is about the size of a
        box the event accepted at full strength in the last
        ``SUSTAIN_ANCHOR_S`` with its centre within one body length of it, at
        most ``SUSTAIN_REACH_FRAC`` of the frame (``_sustains_anchor``). A sitting rabbit
        under IR scores 0.2-0.45 on most frames and 0.5 on a few: with the
        0.5 bar alone a gap over ``post_seconds`` closed the event every
        minute or so and the animal came out as a dozen clips (jessDahuaBack,
        2026-10-01 22:30-22:50). A weak box elsewhere in the frame is
        ignored, so noise cannot hold an event open, and since weak boxes
        never become anchors they cannot walk the event across the yard.
        """
        if self.event_state is None or not weak:
            return []
        anchors = self.event_state.recent_subject_bboxes(ts, since=self._own_head_moved_at())
        if not anchors:
            return []
        kept = self._filter_false_positives(
            self._filter_detections(weak), frame_width, frame_height
        )
        return [d for d in kept
                if self._sustains_anchor(d.bbox, anchors, frame_width, frame_height)]

    @staticmethod
    def _sustains_anchor(
        bbox: List[float], anchors: List[List[float]], frame_width: int, frame_height: int
    ) -> bool:
        """Whether a weak ``bbox`` could be the animal one of ``anchors`` was."""
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
        for x1, y1, x2, y2 in anchors:
            w, h = x2 - x1, y2 - y1
            anchor_area = w * h
            if area <= 0 or anchor_area <= 0:
                continue
            if not (1 / SUSTAIN_AREA_RATIO <= area / anchor_area <= SUSTAIN_AREA_RATIO):
                continue
            dx = min(w, SUSTAIN_REACH_FRAC * frame_width)
            dy = min(h, SUSTAIN_REACH_FRAC * frame_height)
            if (x1 - dx) <= cx <= (x2 + dx) and (y1 - dy) <= cy <= (y2 + dy):
                return True
        return False

    def _wants_species(self, species: str) -> bool:
        """Whether the camera's include list leaves room for this label.

        True without a list, for a listed animal, and for a label broad
        enough to be one ("animal" for "deer", the dog family for "coyote").
        """
        includes = list(getattr(self.camera, 'include_species', None) or [])
        return not includes or any(
            self._species_matches_exclude(species, {name}) or species_could_include(species, name)
            for name in includes)

    def _alerts_for(self, clip_species: str, other_species: List[str]) -> bool:
        """Whether a finished clip shows an animal the include list asks for.

        The clip's own name counts however broad it is, another animal in the
        clip only when the analysis got as far as its family: a stray
        "animal" beside a cardinal is no reason to alert someone who asked
        for deer. Never for a clip of people the detector took for animals.
        """
        if clip_species == PERSON:
            return False
        return (any(self._wants_species(name) for name in (clip_species or "").split("+"))
                or any(self._wants_species(name) for name in other_species if species_rank(name) >= 3))

    def _filter_detections(self, detections: List[Detection]) -> List[Detection]:
        """Apply the species lists to what the live detector can tell.

        MegaDetector calls everything "animal", so neither list says anything
        about such a box: it passes, and the lists are applied to the species
        the analysis finds (``_finalize_event_body``). Testing "animal"
        against an include list of "deer" dropped every box, so asking for
        one animal switched the camera's detection off.
        """
        excludes = set(self._normalize_species(s) for s in self.camera.exclude_species)
        global_excludes = set(self._normalize_species(s) for s in self.runtime.general.exclusion_list)
        all_excludes = excludes | global_excludes

        filtered: List[Detection] = []
        for det in detections:
            if self._normalize_species(det.species) == RECOVERED_CLIP_LABEL:
                filtered.append(det)
                continue

            # Check includes (if specified, only allow listed species)
            if not self._wants_species(det.species):
                continue

            # Check excludes (skip if matches any exclude pattern)
            if all_excludes and self._species_matches_exclude(det.species, all_excludes):
                LOGGER.debug("Excluding detection: %s (matches exclude list)", det.species)
                continue

            filtered.append(det)
        return filtered

    def _ptz_is_tracking(self) -> bool:
        """True when the PTZ tracker this worker feeds is following a subject.

        Mirrors ``skip_source_size_filter`` in ``PTZTracker`` so the pipeline
        and the tracker agree about when the patrol-oriented size gate should
        step aside. INVESTIGATE counts too: that mode exists precisely to
        chase small wide-angle candidates, so filtering them out here would
        defeat it.
        """
        tracker = self.ptz_tracker
        if tracker is None or not self.ptz_drives_tracking:
            return False
        try:
            return (
                tracker.is_track_enabled()
                and tracker.get_mode() in ("tracking", "investigate")
            )
        except Exception:  # pragma: no cover - defensive; never block detection
            return False

    @staticmethod
    def _continues_event_subject(
        bbox: List[float], last_bboxes: List[List[float]]
    ) -> bool:
        """True when ``bbox``'s centre lies within one body length of a box
        the open event accepted on its most recent detection frame.

        A subject that sits down or walks away shrinks below
        ``min_detection_area`` while staying where it was; a leaf blowing
        across another part of the frame does not. Each last box is grown by
        its own width and height on every side, which tolerates the movement
        between two realtime inferences at a few fps and a missed frame in
        between.
        """
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        for x1, y1, x2, y2 in last_bboxes:
            w = x2 - x1
            h = y2 - y1
            if (x1 - w) <= cx <= (x2 + w) and (y1 - h) <= cy <= (y2 + h):
                return True
        return False

    def _filter_false_positives(
        self, detections: List[Detection], frame_width: int, frame_height: int
    ) -> List[Detection]:
        """Filter out detections that are likely false positives (leaves, branches, noise).
        
        Applies geometric filters that are model-agnostic:
        1. Minimum area: tiny detections are usually noise/leaves
        2. Extreme aspect ratio: very long/thin shapes are branches/leaves, not animals
        
        These filters run BEFORE event triggering to prevent false clips.

        IMPORTANT: while the PTZ tracker is already TRACKING, the minimum-area
        gate is relaxed to ``tracking_min_detection_area``. The purpose of the
        area gate is to ignore wind-blown leaves during patrol, but the same
        animal being followed routinely shrinks below ``min_detection_area``
        in a wide sub-stream (cam1 at 896x512 puts the 0.005 default at a
        48x48 px box -- larger than a coyote at range). Applying the patrol
        threshold here deleted those detections *before* they were published
        to ``latest_detections``, so the PTZ tracker's own size-filter
        exemption for locked/tracked subjects (see
        ``skip_source_size_filter`` in ptz_tracker.py) operated on a list
        that no longer contained them. Measured effect: 59% of cam1's
        detections of a tracked coyote never reached the tracker, which then
        logged "cam1 has none" and returned to patrol on a visible target.

        The same relaxation applies per box while this camera has an event
        open: a box under ``min_detection_area`` is kept when it clears
        ``tracking_min_detection_area`` and overlaps a box the event accepted
        on its last detection frame (``EventState.last_accepted_bboxes``, see
        ``_continues_event_subject``). Without it the animal that started the
        event stops counting the moment it sits down and its box shrinks
        below the gate, and the event closes after ``post_seconds`` with the
        animal still in frame: the Otteson2 squirrel of 2026-09-12 sat at
        0.45-0.49% of the frame against a 0.5% gate. The entry gate for
        starting an event is unchanged.
        """
        if not detections:
            return detections

        # Use threshold-level min_detection_area (applies to all cameras),
        # relaxed while the PTZ tracker is actively following a subject.
        min_area_frac = self.camera.thresholds.min_detection_area
        relaxed_area_frac = min(
            min_area_frac, self.camera.thresholds.tracking_min_detection_area
        )
        if self._ptz_is_tracking():
            min_area_frac = relaxed_area_frac
        frame_area = frame_width * frame_height
        min_area_pixels = min_area_frac * frame_area
        relaxed_area_pixels = relaxed_area_frac * frame_area
        event_bboxes = (
            self.event_state.last_accepted_bboxes
            if self.event_state is not None else []
        )

        # Animals have aspect ratios roughly between 1:4 and 4:1
        # Leaves/branches tend to be much thinner (1:8 or more)
        max_aspect_ratio = 5.0
        
        filtered = []
        for det in detections:
            bbox_w = det.bbox[2] - det.bbox[0]
            bbox_h = det.bbox[3] - det.bbox[1]
            det_area = bbox_w * bbox_h
            
            # Filter tiny detections, unless the box continues the subject of
            # the open event (an animal that sat down or walked away).
            if det_area < min_area_pixels:
                if (
                    det_area >= relaxed_area_pixels
                    and event_bboxes
                    and self._continues_event_subject(det.bbox, event_bboxes)
                ):
                    LOGGER.debug(
                        "[FP_FILTER] %s: kept %.2f%% box under min=%.2f%%: it overlaps the event subject's last box",
                        self.camera.id, (det_area / frame_area) * 100,
                        min_area_frac * 100,
                    )
                else:
                    LOGGER.debug(
                        "[FP_FILTER] %s: too small (%.1fpx², %.2f%% of frame, min=%.2f%%)",
                        self.camera.id, det_area, (det_area / frame_area) * 100,
                        min_area_frac * 100
                    )
                    continue
            
            # Filter extreme aspect ratios (likely branches/leaves)
            if bbox_w > 0 and bbox_h > 0:
                aspect = max(bbox_w / bbox_h, bbox_h / bbox_w)
                if aspect > max_aspect_ratio:
                    LOGGER.debug(
                        "[FP_FILTER] %s: extreme aspect ratio %.1f (likely leaf/branch), "
                        "bbox=%.0fx%.0f, species=%s",
                        self.camera.id, aspect, bbox_w, bbox_h, det.species
                    )
                    continue
            
            filtered.append(det)
        
        if len(filtered) < len(detections):
            LOGGER.debug(
                "[FP_FILTER] %s: filtered %d/%d detections (size/shape)",
                self.camera.id, len(detections) - len(filtered), len(detections)
            )
        
        return filtered

    async def _maybe_close_event(self, ts: float, force: bool = False) -> None:
        if self.event_state is None:
            return
        idle = ts - self.event_state.last_detection_ts
        if not force and idle < self.runtime.general.clip.post_seconds:
            return
        if self.event_state.sustained_frames:
            LOGGER.info(
                "[SUSTAIN] %s: %d frame(s) under confidence %.2f kept this %.0f s event open",
                self.camera.id, self.event_state.sustained_frames,
                self.camera.thresholds.confidence, ts - self.event_state.start_ts,
            )

        # Offload clip writing, post-analysis, and notification to thread
        loop = asyncio.get_running_loop()
        use_unified_processor = self._analyses_saved_clip()
        
        # Capture detector reference for unified processor
        # For split-model architecture, post-processor will create its own SpeciesNet detector
        detector = self.detector
        detector_cfg = self.runtime.general.detector  # Pass config so post-processor can create SpeciesNet
        storage_root = self.storage.storage_root
        
        # Capture web_base_url for notification links
        web_base_url = getattr(self.runtime.general.notification, 'web_base_url', None)
        
        # Capture PTZ decisions if tracker is active
        # Use time-windowed approach to avoid clearing decisions that other
        # cameras sharing this tracker may need
        ptz_log = None
        if self.ptz_tracker:
            event_start = self.event_state.start_ts
            event_end = ts  # Current time (event closing)
            window_start = event_start - self.runtime.general.clip.pre_seconds
            # Add buffer for pre-event decisions that may be relevant
            ptz_log = self.ptz_tracker.get_decisions_in_window(
                window_start,
                event_end
            )
            if ptz_log:
                LOGGER.info("Captured %d PTZ decisions for event (window: %.1fs to %.1fs)",
                            len(ptz_log), window_start, event_end)
            else:
                # Log why no decisions were captured - helps debug PTZ issues
                total_decisions, oldest, newest = self.ptz_tracker.decision_log_span()
                # Show timestamps of available decisions if any
                if total_decisions > 0:
                    LOGGER.info(
                        "No PTZ decisions in event window [%.1f - %.1f] for %s "
                        "(tracker has %d decisions from %.1f to %.1f - outside window)",
                        window_start, event_end, self.camera.id,
                        total_decisions, oldest, newest
                    )
                else:
                    LOGGER.info(
                        "No PTZ decisions in event window [%.1f - %.1f] for %s "
                        "(tracker has 0 total decisions, track_enabled=%s, mode=%s)",
                        window_start, event_end, self.camera.id,
                        self.ptz_tracker.is_track_enabled(),
                        self.ptz_tracker.get_mode()
                    )
        else:
            LOGGER.debug(
                "Event closing for %s but no PTZ tracker assigned",
                self.camera.id
            )
        
        # Capture exclusion lists for post-processing check
        # (species may be reclassified by post-processor to an excluded species)
        excluded_species = self._excluded_species()
        all_excludes = set(self._normalize_species(s) for s in excluded_species)
        
        # Capture reference to exclusion check method
        species_matches_exclude = self._species_matches_exclude
        
        def _finalize_event_body(frame_count, camera_id, start_ts, clip_format, ctx_base, priority, sound, destinations, species_key_frames, ptz_decisions, detector_config, clip_path, seen_live):
            """Analyse the saved clip, then alert. Runs on an analysis worker.

            Split-model architecture:
            - Real-time: YOLO was used for fast detection/PTZ tracking
            - Post-processing: SpeciesNet is used for accurate species identification

            Uses class-level semaphore to limit concurrent post-processing and prevent
            RAM explosion when multiple clips finish simultaneously.

            ``clip_path`` is already on disk: ``finalize_event`` transcoded the
            streamed recording before it queued this job, so nothing here
            depends on the temp AVI and no full-resolution frame buffer is
            ever held in RAM. ``seen_live`` are the stretches of the clip in
            which the live detector saw the animal.
            """
            # Acquire semaphore to limit concurrent post-processing (prevents RAM explosion)
            # This will block if too many clips are already being processed
            with StreamWorker._ensure_postprocess_semaphore():
                LOGGER.debug("Post-processing started for %s (%d frames streamed)",
                            camera_id, frame_count)

                final_species = ctx_base['species']
                final_confidence = ctx_base['confidence']
                tracks_count = 1  # Default assumption
                analysed = False  # whether final_species is the analysis' word
                species_in_clip: List[str] = []
                saved_thumbnails: List[Path] = []  # written by the post-processor

                # NOTE: legacy in-memory ``_analyze_clip_frames`` path was
                # removed -- it required holding every event frame in RAM,
                # which caused the OOM-kill that wiped sidecars. The
                # default config has ``unified_post_processing=True`` so
                # SpeciesNet runs on the saved MP4 below instead.

                # Steps 2-3: the clip was transcoded above, before the wait
                # for this slot.

                # Step 4: Save detection thumbnails for each species (skip if unified processor will regenerate)
                if species_key_frames and not use_unified_processor:
                    self.storage.save_detection_thumbnails(clip_path, species_key_frames)

                # Drop the (small) key-frame buffer too; subsequent steps
                # operate on the saved MP4.
                species_key_frames = None
                import gc as _gc
                _gc.collect()

                # Step 5: Run UNIFIED post-processor if enabled (NEW approach - analyze saved file)
                # Uses SpeciesNet for accurate species identification (split-model architecture)
                if use_unified_processor:
                    try:
                        from .postprocess import ClipPostProcessor, build_processing_settings, no_animal_in

                        # Use cached detector to avoid VRAM leak (was creating new model per clip)
                        postprocess_detector = self._get_postprocess_detector()
                        LOGGER.debug("Post-processing with %s detector (cached)", postprocess_detector.backend_name)

                        # Settings from config, by the same mapping a reanalysis
                        # and the recovery sweep use. The exclusions are the
                        # ones the check below deletes by: an excluded animal
                        # has no vote in the clip's species, so the clip is
                        # named for one only when every animal in it is.
                        clip_cfg = self.runtime.general.clip
                        settings = build_processing_settings(clip_cfg, exclude_species=excluded_species)
                        processor = ClipPostProcessor(
                            detector=postprocess_detector,
                            storage_root=storage_root,
                            settings=settings,
                        )
                        result = processor.process_clip(
                            clip_path,
                            update_filename=True,
                            regenerate_thumbnails=True,
                            seen_live=seen_live,
                        )
                        if result.success:
                            analysed = True
                            species_in_clip = list(result.species_results or ())
                            final_species = result.new_species
                            final_confidence = result.confidence
                            tracks_count = result.tracks_detected
                            saved_thumbnails = list(result.thumbnails_saved or [])
                            # Update clip_path if file was renamed
                            if result.new_path:
                                clip_path = result.new_path
                            LOGGER.info("Post-processing complete (%s): %s (%.1f%%, %d tracks, %d raw detections)",
                                       postprocess_detector.backend_name,
                                       final_species, final_confidence * 100, tracks_count, result.raw_detections)

                            # Check if post-processing found NO animal (false positive from real-time detector)
                            # If delete_if_no_animal is enabled, clean up and skip notification
                            # Note: raw_detections counts blank frames too, so check species_results instead
                            delete_if_no_animal = getattr(clip_cfg, 'delete_if_no_animal', True)
                            min_detection_frames = max(1, int(getattr(clip_cfg, 'min_detection_frames', 2) or 1))
                            # Sampled frames that stand behind the result: frames of
                            # the tracks that survived, not every frame that had a
                            # detection. Counting the log also counted the frames of
                            # tracks dropped as a person's shadow, so someone walking
                            # past plus a single stray "squirrel" frame cleared
                            # min_detection_frames and alerted as a squirrel.
                            detection_frame_count = result.detection_frames
                            if detection_frame_count is None:
                                # A post-processor that does not report it:
                                # fall back to every frame in its log.
                                detection_frame_count = len({
                                    e.frame_idx for e in (result.processing_log or [])
                                    if e.event in ("tracked", "accepted") and e.frame_idx >= 0
                                })
                            selected_species_norm = self._normalize_species(final_species or result.new_species or "")
                            min_reptile_detection_frames = max(
                                min_detection_frames,
                                int(getattr(clip_cfg, 'min_reptile_detection_frames', 8) or 8),
                            )
                            no_animal_found = no_animal_in(
                                selected_species_norm, result.species_results, result.tracks_detected,
                                detection_frame_count, result.frames_analyzed,
                                min_detection_frames, min_reptile_detection_frames)
                            if delete_if_no_animal and no_animal_found and (result.inference_errors or result.unread_frames):
                                # The detector raised on some sampled frames,
                                # or the clip's end could not be read, so
                                # "nothing found" is not "nothing there".
                                LOGGER.warning(
                                    "Keeping clip %s for %s: post-processing found no animal, but the detector "
                                    "failed on %d of %d sampled frames and %d frames could not be read",
                                    clip_path.name, camera_id, result.inference_errors, result.frames_analyzed,
                                    result.unread_frames,
                                )
                            elif delete_if_no_animal and no_animal_found:
                                LOGGER.info(
                                    "FALSE POSITIVE CLEANUP: Post-processing found no real animal in clip for %s "
                                    "(species_results=%d, tracks=%d, person_shadow_tracks=%d, species=%s, detection_frames=%d/%d, min_required=%d, reptile_min_required=%d, raw_detections=%d) - deleting clip and skipping notification",
                                    camera_id, len(result.species_results) if result.species_results else 0,
                                    result.tracks_detected,
                                    (result.tracking_summary or {}).get("person_shadow_tracks", 0),
                                    selected_species_norm or "unknown",
                                    detection_frame_count, result.frames_analyzed,
                                    min_detection_frames, min_reptile_detection_frames, result.raw_detections
                                )
                                # Delete the clip file and any associated files.
                                # Use unlink(missing_ok=True) and log success/failure
                                # at INFO level -- previously we used `if exists():`
                                # which is racy on NFS (stale attribute cache can
                                # return False) and silently skipped the delete,
                                # leaving orphan .mp4 files on disk.
                                cleaned = []
                                failures = []
                                try:
                                    clip_path.unlink(missing_ok=True)
                                    cleaned.append(clip_path.name)
                                except Exception as e:
                                    failures.append((clip_path.name, str(e)))
                                # Delete associated thumbnails
                                thumb_pattern = clip_path.stem + "_thumb*.jpg"
                                for thumb_file in clip_path.parent.glob(thumb_pattern):
                                    try:
                                        thumb_file.unlink(missing_ok=True)
                                        cleaned.append(thumb_file.name)
                                    except Exception as e:
                                        failures.append((thumb_file.name, str(e)))
                                # Delete processing log
                                log_file = clip_path.with_suffix('.log.json')
                                try:
                                    log_file.unlink(missing_ok=True)
                                    cleaned.append(log_file.name)
                                except Exception as e:
                                    failures.append((log_file.name, str(e)))
                                # Verify the clip really is gone (NFS attribute
                                # cache can lie about delete success). Retry once
                                # if it still resolves.
                                try:
                                    import os as _os
                                    if _os.path.lexists(str(clip_path)):
                                        time.sleep(0.2)
                                        try:
                                            clip_path.unlink(missing_ok=True)
                                        except Exception as e:
                                            failures.append((clip_path.name, f"retry: {e}"))
                                        if _os.path.lexists(str(clip_path)):
                                            failures.append((clip_path.name, "still present after retry"))
                                except Exception:
                                    pass
                                if failures:
                                    LOGGER.warning(
                                        "False-positive cleanup left %d file(s) for %s: %s",
                                        len(failures), camera_id, failures,
                                    )
                                else:
                                    LOGGER.info(
                                        "False-positive cleanup removed %d file(s) for %s",
                                        len(cleaned), camera_id,
                                    )
                                return  # Skip notification - no animal detected
                        else:
                            # The clip is kept under its real-time label and
                            # alerts as that; with no sidecar written, the
                            # recovery sweep gives the analysis another go.
                            LOGGER.error("Post-processing of %s failed: %s", clip_path.name, result.error)
                    except Exception as e:
                        LOGGER.error("Unified post-processing failed: %s", e, exc_info=True)
                    finally:
                        # Periodically clear GPU memory to prevent VRAM accumulation
                        cleanup_gpu_memory()

                # Step 5.5: Append PTZ decisions to the processing log if available
                if ptz_decisions:
                    try:
                        import json
                        log_path = clip_path.with_suffix('.log.json')
                        # Added to the analysis' log, or a file of their own.
                        log_data = {'clip': clip_path.name}
                        if log_path.exists():
                            log_data = json.loads(log_path.read_text())
                        log_data['ptz_decisions'] = ptz_decisions
                        write_json_atomically(log_path, log_data)
                        LOGGER.debug("Added %d PTZ decisions to processing log", len(ptz_decisions))
                    except Exception as e:
                        LOGGER.warning("Failed to save PTZ decisions: %s", e)

                # Step 6: Check if final species is excluded (post-processing may have reclassified)
                # If excluded, delete the clip and skip notification. Excluded
                # animals have no vote in the post-processor's species, so it
                # names the clip for one only when nothing else in it adds up
                # to min_detection_frames: a squirrel beside a cardinal no
                # longer takes the cardinal's clip down with it.
                # "animal" may be excluded too, and means the clips nobody
                # could name: the live detector's "animal" on a clip whose
                # analysis failed or is switched off is not that.
                unnamed = not analysed and self._normalize_species(final_species or "") == RECOVERED_CLIP_LABEL
                if all_excludes and not unnamed and species_matches_exclude(final_species, all_excludes):
                    LOGGER.info(
                        "Post-processing identified excluded species '%s' for %s - deleting clip and skipping notification",
                        final_species, camera_id
                    )
                    # Delete the clip file and any associated thumbnails
                    try:
                        if clip_path.exists():
                            clip_path.unlink()
                            LOGGER.debug("Deleted excluded clip: %s", clip_path)
                        # Delete associated thumbnails (same base name with _thumb*.jpg pattern)
                        thumb_pattern = clip_path.stem + "_thumb*.jpg"
                        for thumb_file in clip_path.parent.glob(thumb_pattern):
                            thumb_file.unlink()
                            LOGGER.debug("Deleted thumbnail: %s", thumb_file)
                        # Delete processing log if it exists
                        log_file = clip_path.with_suffix('.log.json')
                        if log_file.exists():
                            log_file.unlink()
                            LOGGER.debug("Deleted log file: %s", log_file)
                    except Exception as e:
                        LOGGER.warning("Failed to clean up excluded clip files: %s", e)
                    return  # Skip notification for excluded species

                # The include list holds back the alert and nothing else: the
                # clip and what the analysis made of it stay in the archive.
                if not self._alerts_for(final_species, species_in_clip):
                    LOGGER.info("No alert for %s: %s", clip_path.name,
                                "it shows people and no animal" if final_species == PERSON else
                                f"{final_species} is not on the camera's include list "
                                f"({', '.join(self.camera.include_species)})")
                    return

                # Step 7: Find thumbnail for notification. The files the
                # post-processor just wrote are checked by name first; a
                # directory listing taken right after the rename can be stale
                # on NFS and hide them (see storage.drop_directory_cache).
                thumbnail_path = None
                try:
                    chosen = pick_notification_thumbnail(saved_thumbnails, clip_path, final_species or "")
                    if chosen is not None:
                        thumbnail_path = str(chosen)
                        LOGGER.debug("Found thumbnail for notification: %s", thumbnail_path)
                except Exception as e:
                    LOGGER.warning("Failed to find thumbnail: %s", e)

                # Step 8: Send notification with refined info
                ctx = NotificationContext(
                    species=final_species,
                    confidence=final_confidence,
                    camera_id=ctx_base['camera_id'],
                    camera_name=ctx_base['camera_name'],
                    clip_path=str(clip_path),
                    event_started_at=ctx_base['event_started_at'],
                    event_duration=ctx_base['event_duration'],
                    thumbnail_path=thumbnail_path,
                    storage_root=str(storage_root),
                    web_base_url=web_base_url,
                )
                delivered = self.notifier.send(ctx, priority=priority, sound=sound, destinations=destinations)
                LOGGER.info("Event for %s closed; clip at %s (species: %s, %d tracks)",
                           ctx.camera_id, clip_path, final_species, tracks_count)
                if not delivered:
                    return None   # held back, or no recipient: no alert, no review
                # The clip as it now stands, for the second opinion that
                # ``analyse`` asks for once this slot is free.
                return clip_path, final_species

        def finalize_event(writer, camera_id, start_ts, clip_format, ctx_base, priority, sound, destinations, species_key_frames, ptz_decisions, detector_config, sightings):
            """Save the event's clip now, then queue its analysis and alert.

            This half runs on the default executor and is short: claim the
            clip path, drain the writer, transcode. The path is registered
            before anything waits, so the recovery sweeper never picks up a
            clip a live event is about to analyse and the archive can show it
            as analysing; the live count makes the sweeper hold back while an
            event needs the post-processor.

            The analysis itself can wait most of an hour for a slot, so it is
            queued on ``StreamWorker._analysis_workers`` rather than left
            waiting on a thread of this pool (see ``AnalysisWorkers``). The
            claim and the live count travel with the job and are released
            when it ends, or here if it never gets that far.
            """
            registry = StreamWorker.analysis_registry
            try:
                # Creates the day directory on the archive, which can fail
                # (NFS away, disk full). Nothing here closed the writer then:
                # its thread waited for ever with the file open.
                clip_path = self.storage.build_clip_path(camera_id, ctx_base['species'], start_ts, clip_format)
            except Exception:  # noqa: BLE001
                LOGGER.exception(
                    "No clip path for %s event @ %s; its recording stays in event_temp "
                    "to be tried again", camera_id, start_ts,
                )
                if writer is not None:
                    self._close_and_keep(writer)
                return
            registry.live_begin()
            claimed = registry.begin(clip_path, source='event')

            def release(keep_claim: bool = False) -> None:
                if claimed and not keep_claim:
                    registry.end(clip_path)
                registry.live_end()

            handed_over = False
            try:
                # ``close()`` joins the writer thread, which first encodes
                # whatever is still queued. The thread owns the cv2 handle
                # and releases it on exit, so the temp AVI is fully flushed
                # by the time this returns.
                temp_avi = self._drain_writer(writer) if writer is not None else None
                frame_count = writer.frame_count if writer is not None else 0

                # Save the clip before waiting for anything (see
                # ``_save_event_clip``): until then the temp AVI is the only
                # copy of the event.
                if not self._save_event_clip(temp_avi, clip_path):
                    LOGGER.error(
                        "No clip file produced for %s event @ %s; skipping post-processing",
                        camera_id, start_ts,
                    )
                    return
                # Only with the clip safe: how this event's encoder coped
                # decides how the next one records.
                if writer is not None:
                    self._learn_record_stride(writer)
                seen_live = self._stretches_seen_live(writer, sightings)
                self._park_sightings(clip_path, seen_live)

                def analyse() -> None:
                    passed_on = False
                    try:
                        alerted = _finalize_event_body(
                            frame_count, camera_id, start_ts, clip_format, ctx_base,
                            priority, sound, destinations, species_key_frames, ptz_decisions,
                            detector_config, clip_path, seen_live,
                        )
                        # A second opinion on the alerted clip (review.py),
                        # on a worker of its own so that the next clip's
                        # analysis does not wait for the model. The review
                        # rewrites the sidecar, which a reanalysis or a
                        # delete must not touch meanwhile, so it claims the
                        # clip under the name it now has, before this
                        # job's claim on the old name is let go. A clip that
                        # kept its name is still held by this job: the claim
                        # goes to the review then, or every clip that stayed
                        # "animal" would be too busy to be reviewed.
                        clip_cfg = self.runtime.general.clip
                        if alerted and review_enabled(clip_cfg):
                            same_name = claimed and alerted[0] == clip_path
                            queued = StreamWorker._submit_review(
                                alerted[0], clip_cfg, camera_id, alerted[1] or "", claimed=same_name)
                            passed_on = same_name and queued
                    finally:
                        release(keep_claim=passed_on)

                waiting = StreamWorker._submit_analysis(analyse)
                handed_over = True
                if waiting:
                    LOGGER.info(
                        "Post-processing of %s queued behind %d other clip(s)", clip_path.name, waiting,
                    )
            finally:
                if not handed_over:
                    release()

        # Use tracked species if available (more accurate than raw detections).
        # The tracker is read under ``_tracker_lock``: a close forced from
        # the read loop (max event length, a crash, the stream gone) runs
        # while the inference task may be inside ``tracker.update()`` on an
        # executor thread, and ObjectTracker is not thread-safe.
        with self._tracker_lock:
            tracked_species = self.event_state.get_tracked_species_label()
            if tracked_species and self.event_state.tracker:
                LOGGER.info("Tracked species for event: %s (from %d tracked objects)",
                           tracked_species, self.event_state.tracker.active_track_count)
            # Use tracked key frames if available
            species_key_frames = {} if use_unified_processor else self.event_state.get_tracked_key_frames()
        
        ctx_base = {
            'species': tracked_species or self.event_state.species_label,
            'confidence': self.event_state.max_confidence,
            'camera_id': self.camera.id,
            'camera_name': self.camera.name,
            'event_started_at': self.event_state.start_ts,
            'event_duration': self.event_state.duration,
        }


        # Detach the event from the stream loop *before* the writer drains.
        # ``close()`` joins the writer thread, so it runs in an executor and
        # this coroutine yields; ``run()`` keeps consuming frames meanwhile,
        # and an attached event whose ``clip_writer`` is None would make it
        # open and seed a brand-new writer for an event that is closing.
        # Everything ``finalize_event`` needs is captured into locals first.
        event = self.event_state
        writer = event.clip_writer
        event.clip_writer = None
        start_ts = event.start_ts
        sightings = list(event.sightings)
        self.event_state = None

        # Event boundary cleanup: reset the persistent ObjectTracker so the
        # next event starts with fresh IDs (otherwise stale TrackInfo from a
        # previous event leaks into the new clip's species accumulation).
        # Also clear the PTZ lock so a recycled ByteTrack id of 1/2/... cannot
        # be silently treated as a continuation of the previous event's lock.
        # Done before yielding so an event that opens while the writer
        # drains is not reset out from under itself.
        if self.tracker is not None:
            try:
                with self._tracker_lock:
                    self.tracker.reset()
            except Exception as e:
                LOGGER.debug("tracker.reset failed for %s: %s", self.camera.id, e)
        if self.ptz_tracker is not None and self.ptz_drives_tracking:
            try:
                self.ptz_tracker.clear_lock()
            except Exception:
                pass

        # Hand the writer to the finalize job and return: nothing here may
        # wait for it to drain. This coroutine runs inside the camera's
        # inference task, and while that task is unfinished the read loop
        # drops every frame as "busy". Draining meant encoding whatever the
        # writer still had queued, up to ``max_pending`` frames; on a camera
        # whose encoder runs at half the capture rate that was some twenty
        # seconds after every event with no detection, no PTZ update and no
        # new event. A stream drop during the wait also cancelled this task
        # between detaching the event and scheduling its finalize job, so
        # the event never alerted. With no ``await`` between the two, that
        # cannot happen. A new event may now open while the old recording is
        # still being encoded; the two writers share the CPU until it ends.
        loop.run_in_executor(
            None,
            finalize_event,
            writer,
            self.camera.id,
            start_ts,
            self.runtime.general.clip.format,
            ctx_base,
            self.camera.notification.priority,
            self.camera.notification.sound,
            # Copied now, like priority and sound: the settings page may
            # change the camera's list while post-processing is still running.
            None if self.camera.notification.destinations is None else list(self.camera.notification.destinations),
            species_key_frames,
            ptz_log,
            detector_cfg,  # Pass detector config for split-model post-processing
            sightings,
        )

    def _analyze_clip_frames(self, frames: List[tuple], num_samples: int = None) -> tuple[str, float]:
        """Analyze frames from a clip to get the most specific species identification.
        
        Uses object tracking to follow the same animal across frames and
        accumulate classifications for more accurate identification.
        
        Args:
            frames: List of (timestamp, frame) tuples
            num_samples: Number of frames to analyze (uses config default if None)
            
        Returns:
            (species_label, confidence) - best identification found
        """
        if not frames:
            return "", 0.0
        
        # Get post-analysis settings from config
        clip_cfg = self.runtime.general.clip
        conf_threshold = getattr(clip_cfg, 'post_analysis_confidence', 0.3)
        generic_conf = getattr(clip_cfg, 'post_analysis_generic_confidence', 0.5)
        
        # Auto-calculate frames to analyze: ~1 frame per second of clip
        # Estimate clip duration from frame count (assume ~15 fps from buffer)
        if num_samples is None:
            total_frames = len(frames)
            estimated_fps = 15  # Default buffer fps
            clip_duration_secs = total_frames / estimated_fps
            # 1 frame per second, min 5, max 60
            num_samples = max(5, min(60, int(clip_duration_secs)))
            LOGGER.debug("Auto-calculated post-analysis: %d frames for ~%.1fs clip",
                        num_samples, clip_duration_secs)

        # Sample frames for analysis
        # When tracking is enabled, we need more frequent samples to maintain track continuity
        total_frames = len(frames)
        
        if self.tracking_enabled:
            # For tracking, sample every 3rd frame to maintain visual continuity
            # This gives ByteTrack enough overlap to track moving objects
            tracking_sample_rate = 3  # Analyze every 3rd frame (~5fps at 15fps source)
            sample_indices = list(range(0, total_frames, tracking_sample_rate))
            LOGGER.debug("Tracking mode: analyzing %d frames (every %dth frame)", 
                        len(sample_indices), tracking_sample_rate)
        elif total_frames <= num_samples:
            sample_indices = list(range(total_frames))
        else:
            step = total_frames / num_samples
            sample_indices = [int(i * step) for i in range(num_samples)]
        
        # Create a tracker for post-analysis to track objects across sampled frames
        effective_fps = 15 / (3 if self.tracking_enabled else max(1, total_frames / len(sample_indices)))
        analysis_tracker = create_tracker(enabled=self.tracking_enabled, frame_rate=int(effective_fps))
        
        # Collect all detections across sampled frames, using tracker if available
        all_detections = []
        for idx in sample_indices:
            _, frame = frames[idx]
            try:
                # Use configured thresholds for post-analysis
                detections = self.detector.infer(
                    frame, 
                    conf_threshold=conf_threshold,
                    generic_confidence=generic_conf,
                )
                
                # Update tracker if available
                if analysis_tracker and detections:
                    analysis_tracker.update(detections, frame, frame_idx=idx)
                
                all_detections.extend(detections)
            except Exception as e:
                LOGGER.warning("Post-clip analysis failed on frame %d: %s", idx, e)
                continue
        
        # If tracking was used, get the best species from tracked objects
        if analysis_tracker and analysis_tracker.active_track_count > 0:
            # Merge fragmented tracks that are likely the same animal
            merged = analysis_tracker.merge_similar_tracks(max_frame_gap=30)
            if merged > 0:
                LOGGER.debug("Merged %d fragmented tracks", merged)
            
            tracked_species = analysis_tracker.get_unique_species()
            if tracked_species:
                # Pick the species with highest confidence
                best_species, best_conf = max(tracked_species, key=lambda x: x[1])
                if best_species:
                    LOGGER.info("Post-clip analysis (tracked): %d objects -> %s (%.2f)",
                               analysis_tracker.active_track_count, best_species, best_conf)
                    return best_species, best_conf
        
        # Fallback to non-tracked analysis if tracking didn't produce results
        if not all_detections:
            return "", 0.0
        
        # Filter out invalid/generic detections before scoring
        invalid_terms = {'unknown', 'blank', 'empty', 'no cv result', 'no_cv_result', 'vehicle'}
        generic_terms = {'animal', 'bird', 'mammal', 'aves'}
        
        valid_detections = []
        for det in all_detections:
            species_lower = det.species.lower()
            # Skip invalid species
            if species_lower in invalid_terms or 'no cv result' in species_lower:
                continue
            # Skip if looks like UUID (wasn't cleaned properly)
            if len(det.species) > 30 and det.species.count('-') >= 3:
                continue
            valid_detections.append(det)
        
        if not valid_detections:
            return "", 0.0
        
        # Score each unique species by specificity and confidence
        # More specific = longer taxonomy (full species name vs just class)
        species_scores: dict[str, dict] = {}
        for det in valid_detections:
            species = det.species
            if species not in species_scores:
                # Calculate specificity: count words, penalize generic terms
                words = species.lower().replace('-', '_').split('_')
                specificity = len([w for w in words if w and w not in generic_terms])
                # Bonus for having a full binomial name (genus_species)
                if '_' in species and len(species.split('_')) >= 2:
                    specificity += 2

                species_scores[species] = {
                    'max_confidence': det.confidence,
                    'count': 1,
                    'specificity': specificity,
                    'taxonomy': det.taxonomy or species,
                }
            else:
                species_scores[species]['count'] += 1
                species_scores[species]['max_confidence'] = max(
                    species_scores[species]['max_confidence'], 
                    det.confidence
                )
        
        # Filter out generic categories if we have more specific ones
        specific_species = [s for s in species_scores.keys() 
                          if s.lower() not in generic_terms]
        
        if specific_species:
            # Use only specific species
            candidates = {s: species_scores[s] for s in specific_species}
        else:
            candidates = species_scores
        
        if not candidates:
            return "", 0.0

        # Pick the best: prioritize specificity, then count, then confidence
        best_species = max(
            candidates.keys(),
            key=lambda s: (
                candidates[s]['specificity'],
                candidates[s]['count'],
                candidates[s]['max_confidence']
            )
        )

        best_confidence = candidates[best_species]['max_confidence']
        LOGGER.info("Post-clip analysis: %d valid detections across %d frames -> %s (%.2f)",
                   len(valid_detections), len(sample_indices), best_species, best_confidence)

        return best_species, best_confidence


class PipelineAlreadyRunning(RuntimeError):
    """Another pipeline holds this configuration's ``event_temp``."""


class PipelineOrchestrator:
    def __init__(
        self,
        runtime: RuntimeConfig,
        model_path: Optional[str] = None,
        camera_filter: Optional[List[str]] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        self.runtime = runtime
        self.config_path = config_path
        
        # Split-model architecture:
        # - realtime_detector: YOLO for fast streaming/PTZ tracking (~50-150ms)
        # - postprocess_detector: SpeciesNet for accurate clip analysis (~200-500ms)
        detector_cfg = runtime.general.detector
        
        # Override model path if provided
        if model_path:
            detector_cfg.model_path = model_path
        
        # Create realtime detector (YOLO by default for speed)
        self.detector = create_realtime_detector(detector_cfg)
        LOGGER.info(f"Realtime detector: {self.detector.backend_name} (for streaming/PTZ)")
        
        # Store detector config for post-processor to create its own SpeciesNet instance
        # This avoids loading SpeciesNet at startup if not needed immediately
        self.detector_cfg = detector_cfg
        
        # Log the split-model configuration
        realtime_backend = getattr(detector_cfg, 'realtime_backend', detector_cfg.backend)
        postprocess_backend = getattr(detector_cfg, 'postprocess_backend', detector_cfg.backend)
        if realtime_backend != postprocess_backend:
            LOGGER.info(
                "Split-model architecture: %s (realtime) + %s (post-processing)",
                realtime_backend, postprocess_backend
            )

        # The notifier keeps the settings object itself (not copies of the
        # variable names) so destination and cooldown edits from the settings
        # page apply without a restart. When each camera last alerted for each
        # animal survives a restart in logs_root.
        self.notifier = PushoverNotifier(
            runtime.general.notification,
            alert_times_path=Path(runtime.general.logs_root) / ALERT_TIMES_FILE,
        )
        self.storage = StorageManager(
            storage_root=Path(self.runtime.general.storage_root),
            logs_root=Path(self.runtime.general.logs_root),
            max_utilization_pct=self.runtime.general.retention.max_utilization_pct,
        )
        # Recordings the previous run never turned into clips are listed by
        # ``run`` once it holds ``event_temp``, before any camera records.
        self._event_temp_claim = None
        self._orphan_stop = threading.Event()
        cameras = runtime.cameras
        if camera_filter:
            camera_set = {cid for cid in camera_filter}
            cameras = [cam for cam in cameras if cam.id in camera_set]
        self.registry = CameraRegistry.from_configs(cameras)
        self.cameras = cameras

    async def run(self) -> None:
        # Before anything else: a second pipeline on the same logs_root would
        # take this one's open recordings for orphans (and its web server
        # would fail to bind only after it had).
        self._event_temp_claim = self.storage.claim_event_temp()
        if self._event_temp_claim is None:
            raise PipelineAlreadyRunning(
                f"another pipeline is already running on {self.storage.logs_root}; "
                "stop it first (systemctl stop animaltracker)"
            )
        orphan_event_temps = self.storage.list_orphan_event_temps()
        stop_event = asyncio.Event()

        # Initialize post-processing concurrency limit from config
        postprocess_limit = getattr(self.runtime.general.clip, 'max_concurrent_postprocess', 1)
        StreamWorker.set_postprocess_limit(postprocess_limit)

        # Spawn periodic memory watchdog; it just logs WARNING/ERROR so
        # operators see the memory we hold climbing toward the cgroup
        # MemoryHigh/Max ceilings *before* the kernel has to kill us.
        asyncio.create_task(_memory_watchdog(stop_event))

        # Check if tracking is enabled in config
        tracking_enabled = getattr(self.runtime.general.clip, 'tracking_enabled', True)
        if tracking_enabled:
            LOGGER.info("Object tracking enabled for species identification")
        
        workers = [
            StreamWorker(
                camera=cam,
                runtime=self.runtime,
                detector=self.detector,
                notifier=self.notifier,
                storage=self.storage,
                tracking_enabled=tracking_enabled,
            )
            for cam in self.cameras
        ]
        
        worker_map = {w.camera.id: w for w in workers}
        
        # Track shared PTZ trackers so multiple cameras can feed into one
        shared_ptz_trackers = {}  # target_cam_id -> tracker
        
        # Initialize PTZ auto-tracking for cameras with it enabled
        for worker in workers:
            ptz_cfg = worker.camera.ptz_tracking
            
            # Handle self-tracking mode (camera tracks its own detections)
            if ptz_cfg.self_track:
                if worker.onvif_client and worker.onvif_profile_token:
                    # Check if there's already a tracker for this camera's PTZ
                    existing_tracker = shared_ptz_trackers.get(worker.camera.id)
                    if existing_tracker:
                        # Reuse existing tracker (another camera created it)
                        worker.ptz_tracker = existing_tracker
                        worker.ptz_drives_tracking = True
                        LOGGER.info(
                            "PTZ self-tracking enabled: %s shares tracker with primary",
                            worker.camera.id
                        )
                    else:
                        worker.ptz_tracker = create_ptz_tracker(
                            onvif_client=worker.onvif_client,
                            profile_token=worker.onvif_profile_token,
                            config={
                                'pan_scale': ptz_cfg.pan_scale,
                                'tilt_scale': ptz_cfg.tilt_scale,
                                'target_fill_pct': ptz_cfg.target_fill_pct,
                                'min_detection_area': getattr(ptz_cfg, 'min_detection_area', 0.005),
                                'smoothing': ptz_cfg.smoothing,
                                'update_interval': ptz_cfg.update_interval,
                                'pan_center_x': 0.5,  # Self-tracking always centers
                                'tilt_center_y': 0.5,
                                # Respect patrol config in self-track mode
                                'patrol_enabled': ptz_cfg.patrol_enabled,
                                'patrol_speed': ptz_cfg.patrol_speed,
                                'patrol_return_delay': ptz_cfg.patrol_return_delay,
                                'patrol_presets': ptz_cfg.patrol_presets,
                                'patrol_dwell_time': ptz_cfg.patrol_dwell_time,
                                'move_min_duration': getattr(ptz_cfg, 'move_min_duration', 0.6),
                                'tracking_step_duration': getattr(ptz_cfg, 'tracking_step_duration', 0.35),
                                'low_fill_threshold': getattr(ptz_cfg, 'low_fill_threshold', 0.30),
                                'low_fill_velocity_cap': getattr(ptz_cfg, 'low_fill_velocity_cap', 0.30),
                                'low_fill_cap_full_offset': getattr(ptz_cfg, 'low_fill_cap_full_offset', 0.40),
                                'cam1_fallback_delay': getattr(ptz_cfg, 'cam1_fallback_delay', 3.0),
                                'zoom_fov_calibration_path': getattr(ptz_cfg, 'zoom_fov_calibration_path', None),
                                'visibility_recovery_enabled': getattr(ptz_cfg, 'visibility_recovery_enabled', True),
                                'visibility_recovery_min_overlap': getattr(ptz_cfg, 'visibility_recovery_min_overlap', 0.50),
                                'visibility_recovery_edge_margin': getattr(ptz_cfg, 'visibility_recovery_edge_margin', 0.12),
                                'visibility_recovery_zoom_out_velocity': getattr(ptz_cfg, 'visibility_recovery_zoom_out_velocity', -0.25),
                                'visibility_recovery_zoom_in_velocity': getattr(ptz_cfg, 'visibility_recovery_zoom_in_velocity', 0.15),
                                'visibility_recovery_zoom_in_max_zoom': getattr(ptz_cfg, 'visibility_recovery_zoom_in_max_zoom', 0.35),
                                'visibility_recovery_zoom_in_fill_threshold': getattr(ptz_cfg, 'visibility_recovery_zoom_in_fill_threshold', 0.03),
                                'visibility_recovery_velocity_cap': getattr(ptz_cfg, 'visibility_recovery_velocity_cap', 0.20),
                                'investigate_enabled': getattr(ptz_cfg, 'investigate_enabled', False),
                                'investigate_min_area': getattr(ptz_cfg, 'investigate_min_area', 0.0005),
                                'investigate_timeout': getattr(ptz_cfg, 'investigate_timeout', 4.0),
                                'investigate_cooldown': getattr(ptz_cfg, 'investigate_cooldown', 30.0),
                                'investigate_cooldown_radius': getattr(ptz_cfg, 'investigate_cooldown_radius', 0.10),
                            }
                        )
                        # Enable patrol and tracking based on config
                        worker.ptz_tracker.set_patrol_enabled(ptz_cfg.patrol_enabled)
                        worker.ptz_tracker.set_track_enabled(ptz_cfg.track_enabled)
                        worker.ptz_drives_tracking = True
                        shared_ptz_trackers[worker.camera.id] = worker.ptz_tracker
                        
                        mode_parts = []
                        if ptz_cfg.patrol_enabled:
                            if ptz_cfg.patrol_presets:
                                mode_parts.append(f"preset-patrol({len(ptz_cfg.patrol_presets)})")
                            else:
                                mode_parts.append("sweep-patrol")
                        if ptz_cfg.track_enabled:
                            mode_parts.append("self-track")
                        mode = "+".join(mode_parts) if mode_parts else "idle"
                        
                        LOGGER.info(
                            "PTZ self-tracking enabled (%s): %s controls its own PTZ",
                            mode, worker.camera.id
                        )
                else:
                    LOGGER.warning(
                        "Self-tracking enabled for %s but no ONVIF configured",
                        worker.camera.id
                    )
            
            # Handle cross-camera tracking (cam1 detects -> cam2 PTZ)
            elif ptz_cfg.enabled:
                # Find target camera for PTZ control. Refuse to silently default
                # to self -- that would attach this worker's tracker to its own
                # (potentially missing) ONVIF profile and either drive the
                # wrong camera or fail silently.
                target_id = ptz_cfg.target_camera_id
                if not target_id:
                    LOGGER.warning(
                        "PTZ tracking enabled for %s but no target_camera_id "
                        "configured; skipping (set target_camera_id or use "
                        "self_track: true)",
                        worker.camera.id
                    )
                    continue
                if target_id == worker.camera.id:
                    LOGGER.warning(
                        "PTZ target_camera_id for %s points at itself; use "
                        "self_track: true instead. Skipping.",
                        worker.camera.id
                    )
                    continue
                target_worker = worker_map.get(target_id)

                if target_worker and target_worker.onvif_client and target_worker.onvif_profile_token:
                    # If a tracker already exists for this PTZ target (e.g.,
                    # the target camera was processed first with self_track),
                    # reuse it instead of creating a competing instance with
                    # its own lock and state.
                    existing_tracker = shared_ptz_trackers.get(target_id)
                    if existing_tracker is not None:
                        worker.ptz_tracker = existing_tracker
                        worker.ptz_drives_tracking = True
                        LOGGER.info(
                            "PTZ auto-tracking: %s reusing shared tracker for %s PTZ",
                            worker.camera.id, target_id
                        )
                    else:
                        worker.ptz_tracker = create_ptz_tracker(
                            onvif_client=target_worker.onvif_client,
                            profile_token=target_worker.onvif_profile_token,
                            config={
                                'pan_scale': ptz_cfg.pan_scale,
                                'tilt_scale': ptz_cfg.tilt_scale,
                                'target_fill_pct': ptz_cfg.target_fill_pct,
                                'min_detection_area': getattr(ptz_cfg, 'min_detection_area', 0.005),
                                'smoothing': ptz_cfg.smoothing,
                                'update_interval': ptz_cfg.update_interval,
                                'pan_center_x': ptz_cfg.pan_center_x,
                                'tilt_center_y': ptz_cfg.tilt_center_y,
                                'patrol_enabled': ptz_cfg.patrol_enabled,
                                'patrol_speed': ptz_cfg.patrol_speed,
                                'patrol_return_delay': ptz_cfg.patrol_return_delay,
                                'patrol_presets': ptz_cfg.patrol_presets,
                                'patrol_dwell_time': ptz_cfg.patrol_dwell_time,
                                'move_min_duration': getattr(ptz_cfg, 'move_min_duration', 0.6),
                                'tracking_step_duration': getattr(ptz_cfg, 'tracking_step_duration', 0.35),
                                'low_fill_threshold': getattr(ptz_cfg, 'low_fill_threshold', 0.30),
                                'low_fill_velocity_cap': getattr(ptz_cfg, 'low_fill_velocity_cap', 0.30),
                                'low_fill_cap_full_offset': getattr(ptz_cfg, 'low_fill_cap_full_offset', 0.40),
                                'cam1_fallback_delay': getattr(ptz_cfg, 'cam1_fallback_delay', 3.0),
                                'zoom_fov_calibration_path': getattr(ptz_cfg, 'zoom_fov_calibration_path', None),
                                'visibility_recovery_enabled': getattr(ptz_cfg, 'visibility_recovery_enabled', True),
                                'visibility_recovery_min_overlap': getattr(ptz_cfg, 'visibility_recovery_min_overlap', 0.50),
                                'visibility_recovery_edge_margin': getattr(ptz_cfg, 'visibility_recovery_edge_margin', 0.12),
                                'visibility_recovery_zoom_out_velocity': getattr(ptz_cfg, 'visibility_recovery_zoom_out_velocity', -0.25),
                                'visibility_recovery_zoom_in_velocity': getattr(ptz_cfg, 'visibility_recovery_zoom_in_velocity', 0.15),
                                'visibility_recovery_zoom_in_max_zoom': getattr(ptz_cfg, 'visibility_recovery_zoom_in_max_zoom', 0.35),
                                'visibility_recovery_zoom_in_fill_threshold': getattr(ptz_cfg, 'visibility_recovery_zoom_in_fill_threshold', 0.03),
                                'visibility_recovery_velocity_cap': getattr(ptz_cfg, 'visibility_recovery_velocity_cap', 0.20),
                                'investigate_enabled': getattr(ptz_cfg, 'investigate_enabled', False),
                                'investigate_min_area': getattr(ptz_cfg, 'investigate_min_area', 0.0005),
                                'investigate_timeout': getattr(ptz_cfg, 'investigate_timeout', 4.0),
                                'investigate_cooldown': getattr(ptz_cfg, 'investigate_cooldown', 30.0),
                                'investigate_cooldown_radius': getattr(ptz_cfg, 'investigate_cooldown_radius', 0.10),
                            }
                        )
                        # Enable patrol and tracking separately based on config
                        worker.ptz_tracker.set_patrol_enabled(ptz_cfg.patrol_enabled)
                        worker.ptz_tracker.set_track_enabled(ptz_cfg.track_enabled)
                        worker.ptz_drives_tracking = True

                        # Share this tracker so target camera can also use it for self-tracking
                        shared_ptz_trackers[target_id] = worker.ptz_tracker

                    if ptz_cfg.patrol_presets:
                        mode = f"preset-patrol({len(ptz_cfg.patrol_presets)})+track"
                    elif ptz_cfg.patrol_enabled:
                        mode = "sweep-patrol+track"
                    else:
                        mode = "track-only"
                    LOGGER.info(
                        "PTZ auto-tracking enabled (%s): %s detections -> %s PTZ",
                        mode, worker.camera.id, target_id
                    )
                else:
                    LOGGER.warning(
                        "PTZ tracking enabled for %s but target %s has no ONVIF",
                        worker.camera.id, target_id
                    )
        
        # Second pass: give target cameras access to the shared tracker
        # This enables:
        # 1. PTZ decision logs to be captured in target camera recordings
        # 2. Self-tracking (if self_track: true) where target camera detections can trigger PTZ
        LOGGER.info("Shared PTZ trackers available: %s", list(shared_ptz_trackers.keys()))
        for worker in workers:
            ptz_cfg = worker.camera.ptz_tracking
            LOGGER.debug(
                "PTZ setup check for %s: has_tracker=%s, self_track=%s, available_shared=%s",
                worker.camera.id, worker.ptz_tracker is not None, ptz_cfg.self_track,
                worker.camera.id in shared_ptz_trackers
            )
            if not worker.ptz_tracker:
                # Check if another camera created a tracker for this PTZ
                existing_tracker = shared_ptz_trackers.get(worker.camera.id)
                if existing_tracker:
                    worker.ptz_tracker = existing_tracker
                    # Find the source camera (if any) that targets this worker
                    # with multi_camera_tracking enabled. If so, promote this
                    # worker (the target/zoom camera) to a co-driver of the
                    # shared tracker so cam2 can keep ticking when cam1's
                    # wide stream goes silent on tiny/distant subjects.
                    multi_cam_takeover = any(
                        (other.camera.ptz_tracking.enabled
                         and other.camera.ptz_tracking.target_camera_id == worker.camera.id
                         and other.camera.ptz_tracking.multi_camera_tracking)
                        for other in workers if other is not worker
                    )
                    if ptz_cfg.self_track:
                        # Target camera is configured for self-track; it may
                        # drive the shared tracker with its own detections.
                        worker.ptz_drives_tracking = True
                        LOGGER.info(
                            "PTZ self-tracking enabled: %s shares tracker (cam2 detections will also trigger tracking)",
                            worker.camera.id
                        )
                    elif multi_cam_takeover:
                        # Multi-camera takeover: target ticks the shared
                        # tracker too. update_multi_camera() is internally
                        # locked & rate-limited, so concurrent calls from
                        # cam1 and cam2 are safe and naturally throttled.
                        worker.ptz_drives_tracking = True
                        LOGGER.info(
                            "PTZ multi-cam co-driver: %s will also tick the shared tracker "
                            "(keeps tracking alive when source camera goes silent)",
                            worker.camera.id
                        )
                    else:
                        # Logging-only sharing: do NOT push this worker's
                        # detections (different coordinate space) into the
                        # tracker. Only the source camera's _process_frame
                        # will call ptz_tracker.update.
                        worker.ptz_drives_tracking = False
                        LOGGER.info(
                            "PTZ tracker shared with %s for logging (PTZ decisions will appear in recordings)",
                            worker.camera.id
                        )
                else:
                    LOGGER.debug(
                        "%s has no PTZ tracker and none shared for it",
                        worker.camera.id
                    )

        # Third pass: set up multi-camera detection sources for PTZ tracking
        # This allows cam2 (target) detections to take over tracking from cam1 (source)
        for worker in workers:
            ptz_cfg = worker.camera.ptz_tracking
            # Only set up multi-camera for cross-camera tracking (not self-track)
            # and only if multi_camera_tracking is enabled in config
            if (ptz_cfg.enabled
                and ptz_cfg.target_camera_id
                and ptz_cfg.multi_camera_tracking
                and worker.ptz_tracker):
                source_id = worker.camera.id  # e.g., cam1
                target_id = ptz_cfg.target_camera_id  # e.g., cam2
                target_worker = worker_map.get(target_id)

                if target_worker:
                    # Set up detection sources - both source and target cameras contribute
                    detection_sources = {
                        source_id: worker,
                        target_id: target_worker,
                    }

                    # Configure source worker for multi-camera tracking
                    worker._ptz_detection_sources = detection_sources
                    worker._ptz_source_camera_id = source_id
                    worker._ptz_target_camera_id = target_id

                    # Also configure target worker if it has the shared tracker
                    if target_worker.ptz_tracker is worker.ptz_tracker:
                        target_worker._ptz_detection_sources = detection_sources
                        target_worker._ptz_source_camera_id = source_id
                        target_worker._ptz_target_camera_id = target_id

                    LOGGER.info(
                        "Multi-camera PTZ tracking enabled: %s (source) + %s (target) -> PTZ "
                        "(target camera can take over for fine tracking)",
                        source_id, target_id
                    )

        # Finish the analyses a restart interrupted (see analysis_recovery.py).
        clip_cfg = self.runtime.general.clip
        recovery = RecoverySweeper(
            self.storage.storage_root / "clips",
            StreamWorker.analysis_registry,
            functools.partial(self._recover_clip, worker_map),
            enabled=lambda: bool(
                getattr(clip_cfg, 'recover_unfinished_clips', True)
                and getattr(clip_cfg, 'post_analysis', True)
                and getattr(clip_cfg, 'unified_post_processing', False)
            ),
        )
        self.recovery = recovery

        # Prepare the yard page, in a process of its own (see yard.py).
        yard = YardKeeper(
            self.storage.storage_root,
            lambda: cameras_that_stay_put(worker.camera for worker in workers),
            lambda: self.runtime.general.yard,
            busy=StreamWorker.analysis_registry.live_busy,
        )
        # And the large pictures of the animals, likewise (see pictures.py).
        pictures = PictureKeeper(self.storage.storage_root, busy=StreamWorker.analysis_registry.live_busy)

        # Start web server
        web_server = WebServer(
            worker_map, 
            storage_root=Path(self.runtime.general.storage_root),
            logs_root=Path(self.runtime.general.logs_root),
            port=8080,
            config_path=self.config_path,
            runtime=self.runtime,
            analysis_registry=StreamWorker.analysis_registry,
            recovery=recovery,
            storage=self.storage,
            yard=yard,
        )
        
        recovery.start()
        yard.start()
        pictures.start()
        threading.Thread(
            target=self._save_unsaved_recordings,
            args=(orphan_event_temps, recovery),
            name="unsaved-recordings", daemon=True,
        ).start()
        try:
            await asyncio.gather(
                web_server.start(),
                *(self._run_worker_supervised(worker, stop_event) for worker in workers)
            )
        finally:
            self._orphan_stop.set()
            recovery.stop()
            yard.stop()
            pictures.stop()

    # Seconds before a worker that died is started again; doubles with each
    # failure in a row up to the maximum, and starts over once a worker has
    # run for a minute.
    _WORKER_RESTART_DELAY = 5.0
    _WORKER_RESTART_DELAY_MAX = 60.0

    async def _run_worker_supervised(self, worker: StreamWorker, stop_event: asyncio.Event) -> None:
        """Keep one camera running whatever its worker raises.

        ``StreamWorker.run`` guards its inference task but not its read loop,
        and the workers were gathered bare: an unexpected exception in one
        camera's loop (a temp directory that cannot be written when an event
        starts, the tracker race at a forced event close) ended ``run()``,
        the gather raised, and the whole process went down, every other
        camera and the web UI with it. systemd starts it again, but a cause
        that persists makes that a crash loop with nothing recording.

        Here the error is logged with its traceback, the camera's open event
        is closed so what it recorded is saved, and that one worker starts
        again after a pause. The web server is not supervised: a second
        instance that cannot bind its port must still fail.
        """
        delay = self._WORKER_RESTART_DELAY
        while not stop_event.is_set():
            started = time.monotonic()
            try:
                await worker.run(stop_event)
                if stop_event.is_set():
                    return
                LOGGER.error("Worker for %s returned without being asked to stop", worker.camera.id)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - whatever it was, the other cameras carry on
                LOGGER.exception(
                    "Worker for %s stopped on an unexpected error; the other cameras are unaffected",
                    worker.camera.id,
                )
            if time.monotonic() - started > 60.0:
                delay = self._WORKER_RESTART_DELAY
            await worker._recover_after_error()
            LOGGER.warning("Restarting the worker for %s in %.0fs", worker.camera.id, delay)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
            delay = min(delay * 2, self._WORKER_RESTART_DELAY_MAX)

    # How often a recording whose clip could not be saved is tried again, and
    # how many failed tries (with room on the archive) before it is left for
    # the next startup: a file ffmpeg cannot read would otherwise be decoded
    # every ten minutes for ever, holding up the live transcodes each time.
    UNSAVED_RETRY_S = 10 * 60.0
    UNSAVED_MAX_TRIES = 3

    def _save_unsaved_recordings(self, orphans: List[Path], recovery: RecoverySweeper) -> None:
        """Thread body: save what the last run left behind, then whatever this run could not.

        At startup every recording in ``event_temp`` belongs to a run that
        is gone. After that, a recording whose clip could not be saved (the
        archive full or away when its event closed, noted by
        ``StorageManager.keep_recording``) is tried again every
        ``UNSAVED_RETRY_S`` once the archive has room for it. Only startup
        used to try: on 2026-10-09 the archive filled, four recordings (16 GB)
        waited three days for a restart, and the local disk filled behind
        them, so every clip after that stopped where its file ran out of room.
        """
        if orphans:
            LOGGER.info("Found %d event recording(s) the last run never saved", len(orphans))
            self._recover_orphan_recordings(orphans, recovery)
        failures: Dict[str, int] = {}
        waiting: set = set()
        while not self._orphan_stop.wait(self.UNSAVED_RETRY_S):
            due = []
            for recording in self.storage.kept_recordings():
                key = str(recording)
                if failures.get(key, 0) >= self.UNSAVED_MAX_TRIES:
                    continue
                free = self._archive_free_bytes()
                try:
                    size = recording.stat().st_size
                except OSError:
                    continue
                # The MP4 is about a tenth of the MJPG recording; half leaves
                # a margin without waiting on a nearly full archive.
                if free is None or free < size // 2:
                    if key not in waiting:
                        waiting.add(key)
                        LOGGER.warning(
                            "Recording %s (%.1f GB) waits for room on the archive (%s free) "
                            "before its clip is saved",
                            recording.name, size / 1024**3,
                            "unknown" if free is None else f"{free / 1024**3:.1f} GB",
                        )
                    continue
                waiting.discard(key)
                due.append(recording)
            if not due:
                continue
            LOGGER.info("Trying again to save %d event recording(s) whose clip could not be saved", len(due))
            self._recover_orphan_recordings(due, recovery)
            for recording in due:
                if not recording.exists():
                    continue
                key = str(recording)
                failures[key] = failures.get(key, 0) + 1
                if failures[key] >= self.UNSAVED_MAX_TRIES:
                    LOGGER.warning(
                        "Giving up on recording %s after %d failed tries; the next startup "
                        "tries it again", recording.name, failures[key],
                    )

    def _archive_free_bytes(self) -> Optional[int]:
        """Free space on the clip archive; None when it cannot be read."""
        try:
            return shutil.disk_usage(self.storage.storage_root).free
        except OSError:
            return None

    def _recover_orphan_recordings(self, orphans: List[Path], recovery: RecoverySweeper) -> None:
        """Save recordings that never became clips, then have them analysed.

        Each becomes ``<epoch>_animal.mp4`` in its camera's archive
        (``StorageManager.recover_orphan_event_temp``), which is exactly what
        the recovery sweep looks for, so the species, key frames and sidecar
        follow without an alert, like any analysis a restart interrupted.
        Off the event loop and one file at a time, taking turns with the live
        transcodes and behind them, so a backlog never delays camera startup.
        """
        recovered = 0
        for temp_avi in orphans:
            if self._orphan_stop.is_set():
                return
            try:
                with StreamWorker._transcodes.backlog():
                    clip = self.storage.recover_orphan_event_temp(temp_avi, RECOVERED_CLIP_LABEL)
            except Exception:  # noqa: BLE001 - one bad file must not stop the rest
                LOGGER.exception("Recovery of orphan event recording %s failed", temp_avi)
                # A full archive fails here, before the transcode that would
                # have noted the file: try it again while this run lasts.
                if temp_avi.exists():
                    self.storage.keep_recording(temp_avi)
                continue
            if clip is not None:
                recovered += 1
        if not recovered:
            return
        LOGGER.info("Recovered %d event recording(s); the recovery sweep will analyse them", recovered)
        # The sweep leaves clips younger than its minimum age to the live
        # path, so ask for it once these have aged past that.
        if not self._orphan_stop.wait(recovery.min_age_s + 5.0):
            recovery.request_sweep()

    def _recover_clip(self, worker_map: Dict[str, StreamWorker], clip_path: Path) -> bool:
        """Run one interrupted clip through post-processing, like a live event would.

        Same detector, same settings and the same concurrency limit as the
        live path, but no alert and no false-positive deletion: the moment
        for the alert has passed, and removing a file hours later is not a
        background job's call. Returns True when the analysis completed.
        """
        from .postprocess import ClipPostProcessor, build_processing_settings, excluded_species_for

        registry = StreamWorker.analysis_registry
        clips_dir = self.storage.storage_root / "clips"
        try:
            camera_id = clip_path.relative_to(clips_dir).parts[0]
        except (ValueError, IndexError):
            camera_id = None
        worker = worker_map.get(camera_id) if camera_id else None
        if worker is None:
            # A retired camera's clip: any worker's cached detector will do.
            worker = next(iter(worker_map.values()), None)
        if worker is None:
            LOGGER.warning("Cannot recover %s: no camera worker to run the post-processor", clip_path)
            return False

        if not registry.begin(clip_path, source='recovery'):
            return False
        try:
            with StreamWorker._ensure_postprocess_semaphore():
                if not clip_path.exists():
                    LOGGER.info("Recovery skipped %s: gone before it was analysed", clip_path)
                    return False
                LOGGER.info("Recovering interrupted analysis: %s", clip_path)
                detector = worker._get_postprocess_detector()
                # The clip's own camera's exclusions (not the stand-in
                # worker's), so it is named as the live event would have.
                processor = ClipPostProcessor(
                    detector=detector,
                    storage_root=self.storage.storage_root,
                    settings=build_processing_settings(
                        self.runtime.general.clip,
                        exclude_species=excluded_species_for(self.runtime, camera_id),
                    ),
                )
                try:
                    result = processor.process_clip(
                        clip_path, update_filename=True, regenerate_thumbnails=True,
                    )
                finally:
                    cleanup_gpu_memory()
                if not result.success:
                    LOGGER.warning("Recovery of %s failed: %s", clip_path, result.error)
                    return False
                LOGGER.info(
                    "Recovered analysis for %s: %s (%.1f%%, %d tracks, %d key frames)%s",
                    clip_path.name, result.new_species, result.confidence * 100,
                    result.tracks_detected, len(result.thumbnails_saved or []),
                    f" -> {result.new_path.name}" if result.new_path else "",
                )
                return True
        except Exception:  # noqa: BLE001 - one bad clip must not end the sweep
            LOGGER.error("Recovery of %s raised", clip_path, exc_info=True)
            return False
        finally:
            registry.end(clip_path)
