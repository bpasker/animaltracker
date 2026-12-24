"""Detection backends: YOLO and SpeciesNet."""
from __future__ import annotations

import gc
import logging
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple
from contextlib import contextmanager

import cv2
import numpy as np

from .species_names import NON_ANIMAL_LABELS, species_label

LOGGER = logging.getLogger(__name__)


def cleanup_gpu_memory() -> None:
    """Release unused GPU memory back to the system.

    Call this periodically to prevent VRAM accumulation, especially after
    batch processing or when models are no longer needed.
    """
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            LOGGER.debug("GPU memory cache cleared")
    except ImportError:
        pass  # torch not installed, skip GPU cleanup


class DetectorBackend(str, Enum):
    YOLO = "yolo"
    SPECIESNET = "speciesnet"
    MEGADETECTOR = "megadetector"  # SpeciesNet detect-only mode (fast)


@dataclass
class Detection:
    """Unified detection result across all backends."""
    species: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2] pixel coordinates
    taxonomy: Optional[str] = None  # For SpeciesNet: full taxonomy path
    track_id: Optional[int] = None  # Persistent ID assigned by ObjectTracker (None until tracked)
    # What the classifier saw in the box, before it picked a label: alike for
    # two pictures of one animal (see pets.py). Only SpeciesNet has one.
    look: Optional[np.ndarray] = field(default=None, repr=False, compare=False)


# Reason prefix the SpeciesNet backend uses when it reports a person or a
# vehicle in its ``return_filtered`` list: "non_animal:person", "non_animal:vehicle".
# They are not detections (nothing tracks them) but the post-processor reads
# their boxes to recognise an animal label that is really that person.
NON_ANIMAL_REASON_PREFIX = "non_animal:"


def _is_edge_anchored_elongated_bbox(bbox: List[float], frame_shape) -> bool:
    """Detect pipe/hose-like boxes: long, large, and clipped by the frame edge."""
    if len(bbox) != 4 or not frame_shape:
        return False

    frame_height, frame_width = frame_shape[:2]
    if frame_width <= 0 or frame_height <= 0:
        return False

    x1, y1, x2, y2 = [float(v) for v in bbox]
    box_width = max(0.0, x2 - x1)
    box_height = max(0.0, y2 - y1)
    if box_width <= 0 or box_height <= 0:
        return False

    aspect_ratio = max(box_width / box_height, box_height / box_width)
    long_side_fraction = max(box_width / frame_width, box_height / frame_height)
    edge_margin_x = frame_width * 0.02
    edge_margin_y = frame_height * 0.02
    touches_edge = (
        x1 <= edge_margin_x or x2 >= frame_width - edge_margin_x
        or y1 <= edge_margin_y or y2 >= frame_height - edge_margin_y
    )

    return touches_edge and aspect_ratio >= 4.0 and long_side_fraction >= 0.40


def _to_rgb(frame: np.ndarray) -> np.ndarray:
    """OpenCV's BGR frame in the RGB order PIL and SpeciesNet expect.

    Not ``frame[:, :, ::-1]``: PIL copies that view one pixel at a time and
    holds the GIL all the while, 25 ms for a 2688x1512 frame, so no camera
    read, web request or stream could run during any live check. cvtColor
    gives the same pixels in 1.5 ms and releases the GIL.
    """
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame


class ModelLoadGate:
    """No forward pass runs while a model is being loaded, in this process.

    ``torch.load`` of SpeciesNet's classifier unpickles a ``torch.fx``
    GraphModule, and torch rebuilds one by tracing it, which patches
    ``torch.nn.Module.__call__`` process-wide for as long as the trace runs.
    A MegaDetector forward on another thread during that window fails inside
    the tracer with "module is not installed as a submodule" (BUGS.md item
    5): one frame lost and a traceback on the first clip after every
    restart, since the recovery sweep loads the post-process detector about
    90 s in. The per-instance ``model_lock`` cannot help; the load belongs
    to a different instance.

    Forward passes hold the gate shared, a load holds it alone. A load
    waits for the passes in flight and blocks new ones until it is done,
    so it cannot be starved by three cameras taking turns; they pause for
    the load, a few seconds once per process.
    """

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._forwards = 0
        self._loading = False
        self._loads_waiting = 0

    def begin_forward(self) -> None:
        with self._cv:
            while self._loading or self._loads_waiting:
                self._cv.wait()
            self._forwards += 1

    def end_forward(self) -> None:
        with self._cv:
            self._forwards -= 1
            if self._forwards == 0:
                self._cv.notify_all()

    @contextmanager
    def loading(self):
        with self._cv:
            self._loads_waiting += 1
            try:
                while self._loading or self._forwards:
                    self._cv.wait()
            finally:
                self._loads_waiting -= 1
            self._loading = True
        try:
            yield
        finally:
            with self._cv:
                self._loading = False
                self._cv.notify_all()

    @property
    def forwards_in_flight(self) -> int:
        return self._forwards

    @property
    def loading_now(self) -> bool:
        return self._loading


MODEL_LOAD_GATE = ModelLoadGate()


class ModelBusyMeter:
    """How much of the last minute each model spent running, by job.

    The GPU's own utilisation (NVML) is the share of a short sample in which
    a kernel ran. Read every two seconds it swings from 0 to 70% between
    polls, and it says nothing about what the operator needs to know: the
    live detector is one model that every camera takes turns on, one frame
    at a time, so it can be fully booked (cameras skipping frames) while
    the chip reads 25%. This records the time each forward pass holds its
    model (``_ForwardGuard``), tagged with the detector's ``usage`` ("live"
    for real-time detection, "analysis" for post-processing), and reports
    the share of wall time each used, and the union of the two.
    """

    WINDOW_S = 60.0

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._spans: List[Tuple[float, float, str]] = []
        self._started = clock()

    def record(self, usage: str, start: float, end: float) -> None:
        with self._lock:
            self._spans.append((start, end, usage))
            cutoff = end - self.WINDOW_S
            if self._spans[0][1] < cutoff:
                self._spans = [s for s in self._spans if s[1] >= cutoff]

    def now(self) -> float:
        return self._clock()

    def summary(self) -> dict:
        """Shares of the last ``WINDOW_S`` (or of the uptime, if shorter), 0-100."""
        now = self._clock()
        window = min(self.WINDOW_S, max(now - self._started, 1e-6))
        lo = now - window
        with self._lock:
            spans = [(max(a, lo), min(b, now), u) for a, b, u in self._spans if b > lo]
        per_usage: dict = {}
        counts: dict = {}
        for a, b, u in spans:
            per_usage[u] = per_usage.get(u, 0.0) + (b - a)
            counts[u] = counts.get(u, 0) + 1
        busy = 0.0
        run_start = run_end = None
        for a, b, _ in sorted(spans):
            if run_end is None or a > run_end:
                if run_end is not None:
                    busy += run_end - run_start
                run_start, run_end = a, b
            else:
                run_end = max(run_end, b)
        if run_end is not None:
            busy += run_end - run_start

        def pct(seconds: float) -> float:
            return round(min(100.0, seconds / window * 100.0), 1)

        return {
            "window_s": round(window, 1),
            "busy_pct": pct(busy),
            "live_pct": pct(per_usage.get("live", 0.0)),
            "analysis_pct": pct(per_usage.get("analysis", 0.0)),
            "live_ms_avg": round(per_usage["live"] / counts["live"] * 1000.0, 1) if counts.get("live") else None,
            "live_runs": counts.get("live", 0),
            "analysis_runs": counts.get("analysis", 0),
        }


MODEL_BUSY = ModelBusyMeter()


def _resolve_model_files(model_name: str) -> None:
    """Download (or find in the cache) a SpeciesNet model before loading it.

    The library's ``ModelInfo`` fetches the weights on first use, and the
    constructors call it on their own; calling it here first moves a
    first-run download, minutes on a fresh host, out from under the load
    gate, where it would have paused every camera's detection.
    """
    try:
        from speciesnet.utils import ModelInfo  # type: ignore
    except ImportError:
        return
    try:
        ModelInfo(model_name)
    except Exception as err:  # noqa: BLE001 - the constructor reports the real failure
        LOGGER.debug("Could not resolve %s ahead of loading: %s", model_name, err)


class _ForwardGuard:
    """What ``BaseDetector.model_lock`` hands out: the process-wide load gate
    (shared) and then the instance's own lock, released in reverse.

    One guard per detector, entered by several threads at once, so it keeps
    nothing per entry: the gate is a counter and the instance lock is looked
    up each time (a test may swap it out).
    """

    def __init__(self, detector: "BaseDetector") -> None:
        self._detector = detector

    def __enter__(self):
        MODEL_LOAD_GATE.begin_forward()
        try:
            self._detector._instance_lock().__enter__()
        except BaseException:
            MODEL_LOAD_GATE.end_forward()
            raise
        # On the detector, not the guard's own state: only the thread that
        # holds the instance lock reads or writes it, and it is taken back
        # before the lock is released.
        self._detector.__dict__["_forward_started"] = MODEL_BUSY.now()
        return self

    def __exit__(self, exc_type, exc, tb):
        started = self._detector.__dict__.pop("_forward_started", None)
        try:
            self._detector._instance_lock().__exit__(exc_type, exc, tb)
        finally:
            MODEL_LOAD_GATE.end_forward()
            if started is not None:
                MODEL_BUSY.record(self._detector.__dict__.get("usage", "live"), started, MODEL_BUSY.now())
        return False


class BaseDetector(ABC):
    """Abstract base class for detection backends."""

    # Guards the lazy creation of each instance's model lock.
    _lock_guard = threading.Lock()

    # True when ``infer`` keeps a box on ``conf_threshold`` alone, so the
    # boxes a lower threshold returns are exactly those scoring between the
    # two. The live path relies on it to sustain an open event on weaker
    # boxes (``thresholds.sustain_confidence``); SpeciesNet holds generic
    # labels to a second bar, so it leaves this False.
    single_threshold = False

    @property
    def model_lock(self) -> "_ForwardGuard":
        """What every forward pass of this instance runs under.

        Two things, entered together: the process-wide ``MODEL_LOAD_GATE``
        (shared, so no model is being loaded meanwhile) and this instance's
        own lock. One detector instance is shared by every camera worker,
        and the workers call ``infer`` from executor threads at the same
        time. The YOLOv5 head inside MegaDetector caches its anchor grid
        per input shape and rebuilds it when the shape changes, so two
        concurrent calls with differently shaped frames (a 4:3 camera next
        to a 16:9 one letterbox to different heights) corrupt each other's
        forward pass with "The size of tensor a (96) must match the size of
        tensor b (120)". Ultralytics YOLO objects are not thread-safe
        either. The GPU runs one kernel stream at a time anyway, so
        serialising the forward pass costs little.

        Created lazily so it exists for instances built without their
        constructor (tests, ``object.__new__``) and for subclasses that do
        not call ``super().__init__``. The bare instance lock is
        ``_instance_lock()``, under ``_model_lock`` in ``__dict__``.
        """
        guard = self.__dict__.get("_forward_guard")
        if guard is None:
            with BaseDetector._lock_guard:
                guard = self.__dict__.get("_forward_guard")
                if guard is None:
                    guard = _ForwardGuard(self)
                    self.__dict__["_forward_guard"] = guard
        return guard

    def _instance_lock(self) -> threading.Lock:
        lock = self.__dict__.get("_model_lock")
        if lock is None:
            with BaseDetector._lock_guard:
                lock = self.__dict__.get("_model_lock")
                if lock is None:
                    lock = threading.Lock()
                    self.__dict__["_model_lock"] = lock
        return lock

    @abstractmethod
    def infer(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.5,
        generic_confidence: Optional[float] = None,
        return_filtered: bool = False,
    ):
        """Run inference on a single frame.

        Every backend takes all four arguments, because the post-processor
        passes them to whichever backend the configuration names. With
        ``return_filtered`` the result is ``(detections, filtered)``, where
        ``filtered`` lists what the backend itself rejected, for the clip's
        log; a backend that rejects nothing returns an empty list.
        """
        pass

    def infer_batch(
        self,
        frames: List[np.ndarray],
        conf_threshold: float = 0.5,
        generic_confidence: Optional[float] = None,
        return_filtered: bool = False,
    ) -> list:
        """``infer`` on several frames: one entry per frame, in order.

        An entry is what ``infer`` returns for that frame, or the exception
        it raised there, so that one frame the model cannot take costs that
        frame and not its neighbours. This one goes frame by frame; a backend
        that can share work between frames overrides it, with the same
        results.
        """
        answers = []
        for frame in frames:
            try:
                answers.append(self.infer(
                    frame,
                    conf_threshold=conf_threshold,
                    generic_confidence=generic_confidence,
                    return_filtered=return_filtered,
                ))
            except Exception as e:  # noqa: BLE001 - handed back, the caller counts it
                answers.append(e)
        return answers
    
    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Return the backend identifier."""
        pass


# ============================================================================
# YOLO Backend
# ============================================================================

class YoloDetector(BaseDetector):
    """YOLOv8/YOLO11 detection backend using Ultralytics.
    
    By default, only returns detections for animal-related COCO classes
    to avoid false positives from non-animal objects (potted plants, 
    umbrellas, kites, etc.) being detected in outdoor wildlife scenes.
    """
    
    single_threshold = True  # see BaseDetector

    # COCO class IDs that are animals (or ambiguous enough to keep)
    # Full COCO has 80 classes; these are the animal-relevant ones:
    ANIMAL_CLASS_IDS = {
        14,  # bird
        15,  # cat
        16,  # dog
        17,  # horse
        18,  # sheep
        19,  # cow
        20,  # elephant
        21,  # bear
        22,  # zebra
        23,  # giraffe
    }
    
    def __init__(
        self, 
        model_path: str = "yolov8n.pt", 
        class_map: dict[int, str] | None = None,
        animal_only: bool = True,
    ) -> None:
        """
        Args:
            model_path: Path to YOLO model weights
            class_map: Optional class ID to name mapping
            animal_only: If True, only return animal COCO classes (filters out
                        chairs, potted plants, etc. that cause false positives)
        """
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError:
            raise RuntimeError(
                "Ultralytics YOLO not installed - run: pip install ultralytics"
            )
        
        with MODEL_LOAD_GATE.loading():   # see ModelLoadGate
            self.model = YOLO(model_path)
        self.class_map = class_map or self.model.names
        self.animal_only = animal_only
        LOGGER.info(f"Loaded YOLO model from {model_path} (animal_only={animal_only})")

    @property
    def backend_name(self) -> str:
        return "yolo"

    def infer(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.5,
        generic_confidence: float = None,
        return_filtered: bool = False,
    ):
        """Run YOLO inference on a frame.
        
        Args:
            frame: Input image as numpy array
            conf_threshold: Minimum confidence threshold
            generic_confidence: Ignored for YOLO (only used by SpeciesNet)
            return_filtered: Also return the detections the backend rejected.
                YOLO rejects nothing itself, so that list is always empty.
                The post-processor passes this to every backend; without the
                parameter each sampled frame raised TypeError, the clip came
                back as "no animal" and the live path deleted it.
            
        Returns:
            List of Detection objects (animal classes only if animal_only=True)
        """
        # Pass classes filter to YOLO to only detect animals (much faster & fewer FPs)
        predict_kwargs = dict(source=frame, conf=conf_threshold, verbose=False)
        if self.animal_only:
            predict_kwargs['classes'] = list(self.ANIMAL_CLASS_IDS)
        
        with self.model_lock:
            results = self.model.predict(**predict_kwargs)
        detections: List[Detection] = []
        
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                bbox = box.xyxy[0].tolist()
                species = self.class_map.get(cls, f"class_{cls}")
                detections.append(Detection(
                    species=species, 
                    confidence=conf, 
                    bbox=bbox
                ))
        
        if return_filtered:
            return detections, []
        return detections


# ============================================================================
# MegaDetector Backend (SpeciesNet detect-only mode)
# ============================================================================

class MegaDetectorBackend(BaseDetector):
    """MegaDetector via SpeciesNet's detect-only mode.
    
    Uses SpeciesNet's detection component (MegaDetector v5) without the
    slower species classification step. Ideal for real-time PTZ tracking
    where you need fast bounding boxes but don't need species labels.
    
    MegaDetector categories:
        1 = animal
        2 = person  
        3 = vehicle
    
    Performance: ~100-150ms per frame (vs ~300-500ms for full SpeciesNet)
    """
    
    single_threshold = True  # see BaseDetector

    # MegaDetector category mapping
    CATEGORY_MAP = {
        1: "animal",
        2: "person",
        3: "vehicle",
    }
    
    def __init__(
        self,
        model_version: str = "v4.0.3a",
        cache_dir: Optional[str] = None,
    ) -> None:
        """Initialize MegaDetector backend.
        
        Args:
            model_version: Model version (v4.0.3a or v4.0.3b)
            cache_dir: Directory for model weights cache
        """
        try:
            # We bypass the high-level SpeciesNet wrapper and drive the
            # detector component directly so we can feed it numpy frames
            # without round-tripping through a JPEG-on-disk on every call.
            # The wrapper's filepaths= API was costing ~50-150ms/frame in
            # JPEG encode + tempfile + JPEG decode -- the GTX 1080 was
            # idle most of that time. SpeciesNetDetector exposes a
            # preprocess(PIL) -> predict(filepath, preprocessed) split
            # that lets us skip disk entirely.
            from speciesnet.detector import SpeciesNetDetector as _SNDetector  # type: ignore
            import PIL.Image as _PILImage  # type: ignore
        except ImportError:
            raise RuntimeError(
                "SpeciesNet not installed - run: pip install speciesnet"
            )

        self.model_version = model_version
        self._PILImage = _PILImage

        # Initialize the detector directly (downloads weights via SpeciesNet's
        # model registry under the hood the first time).
        LOGGER.info(f"Loading MegaDetector (SpeciesNet {model_version} detect-only, in-memory)...")
        model_name = f"kaggle:google/speciesnet/pyTorch/{model_version}/1"
        _resolve_model_files(model_name)
        with MODEL_LOAD_GATE.loading():   # see ModelLoadGate
            self._detector = _SNDetector(model_name)
        LOGGER.info(
            "MegaDetector loaded on %s (in-memory inference path)",
            getattr(self._detector, "device", "?"),
        )

        # Per-stage timing accumulators (seconds). Reset by pop_perf_stats().
        # _stage_count is the number of infer() calls covered by the totals.
        # We split the per-call cost into three buckets so the [PERF] log can
        # tell us whether time is being spent in CPU pre-processing
        # (BGR->RGB + PIL + letterbox), the GPU forward + NMS, or our own
        # bbox post-processing loop.
        self._stage_t_prep: float = 0.0
        self._stage_t_infer: float = 0.0
        self._stage_t_post: float = 0.0
        self._stage_t_prep_max: float = 0.0
        self._stage_t_infer_max: float = 0.0
        self._stage_t_post_max: float = 0.0
        self._stage_count: int = 0

    @property
    def backend_name(self) -> str:
        return "megadetector"

    def pop_perf_stats(self) -> Dict[str, float]:
        """Return per-stage timing averages for the calls since last pop, then reset.

        Returns a dict with millisecond averages and maxima for each stage:
            prep_avg_ms, prep_max_ms,
            infer_avg_ms, infer_max_ms,
            post_avg_ms, post_max_ms,
            count

        Empty dict if no calls have been made since the last reset.
        """
        n = self._stage_count
        if n == 0:
            return {}
        stats = {
            'count': n,
            'prep_avg_ms': self._stage_t_prep / n * 1000.0,
            'prep_max_ms': self._stage_t_prep_max * 1000.0,
            'infer_avg_ms': self._stage_t_infer / n * 1000.0,
            'infer_max_ms': self._stage_t_infer_max * 1000.0,
            'post_avg_ms': self._stage_t_post / n * 1000.0,
            'post_max_ms': self._stage_t_post_max * 1000.0,
        }
        self._stage_t_prep = 0.0
        self._stage_t_infer = 0.0
        self._stage_t_post = 0.0
        self._stage_t_prep_max = 0.0
        self._stage_t_infer_max = 0.0
        self._stage_t_post_max = 0.0
        self._stage_count = 0
        return stats

    def infer(
        self, 
        frame: np.ndarray, 
        conf_threshold: float = 0.5, 
        generic_confidence: float = None,  # Ignored for MegaDetector
        return_filtered: bool = False,  # For API compatibility with SpeciesNetBackend
    ) -> List[Detection]:
        """Run MegaDetector inference on a frame.

        Uses the in-memory SpeciesNetDetector path: BGR ndarray -> PIL ->
        preprocess -> direct YOLOv5 forward on GPU. No tempfile, no JPEG
        encode/decode round-trip. On a GTX 1080 this brings per-frame
        inference from ~300-500ms (filepaths= API) down to ~30-60ms.

        Args:
            frame: Input image as numpy array (BGR, as from cv2.VideoCapture)
            conf_threshold: Minimum confidence threshold
            generic_confidence: Ignored (MegaDetector only outputs "animal")
            return_filtered: If True, returns (detections, filtered_list) tuple.

        Returns:
            List of Detection objects with species="animal" and bounding boxes,
            or tuple (detections, filtered_list) if return_filtered=True
        """
        import time as _time

        # --- Stage 1: prep (BGR->RGB, PIL wrap, letterbox to 1280) ---
        _t0 = _time.perf_counter()
        pil_img = self._PILImage.fromarray(_to_rgb(frame))
        preprocessed = self._detector.preprocess(pil_img)
        _t1 = _time.perf_counter()

        # --- Stage 2: infer (GPU forward + NMS + bbox scaling inside SN) ---
        # filepath is used only for reporting in the result dict; we don't
        # need it because we never look at it. predict() reads the result
        # tensor on CPU (NMS, .item() for conf), which implicitly
        # synchronises CUDA so the elapsed time here is real wall clock.
        # Serialised: see BaseDetector.model_lock. Prep above stays outside
        # the lock, it is per-call CPU work with no shared state.
        with self.model_lock:
            pred = self._detector.predict("inmem", preprocessed)
        _t2 = _time.perf_counter()

        detections: List[Detection] = []
        filtered_detections = []
        h, w = frame.shape[:2]

        if pred is None or pred.get("failures"):
            # Still record the timing for the two stages we did run.
            t_prep = _t1 - _t0
            t_infer = _t2 - _t1
            self._stage_t_prep += t_prep
            self._stage_t_infer += t_infer
            if t_prep > self._stage_t_prep_max:
                self._stage_t_prep_max = t_prep
            if t_infer > self._stage_t_infer_max:
                self._stage_t_infer_max = t_infer
            self._stage_count += 1
            if return_filtered:
                return detections, []
            return detections

        raw_detections = pred.get("detections", []) or []

        for det in raw_detections:
            conf = det.get("conf", 0.0)
            if conf < conf_threshold:
                continue

            category = det.get("category", 1)
            # Category in this path is a string like "1"/"2"/"3".
            try:
                cat_int = int(category)
            except (TypeError, ValueError):
                cat_int = 1
            species = self.CATEGORY_MAP.get(cat_int, "animal")

            # Skip non-animal detections for wildlife tracking
            if species != "animal":
                continue

            # Convert bbox from normalized [x, y, w, h] to pixel [x1, y1, x2, y2]
            bbox_norm = det.get("bbox", [0, 0, 1, 1])
            if len(bbox_norm) == 4:
                bx, by, bw, bh = bbox_norm
                bbox = [
                    bx * w,
                    by * h,
                    (bx + bw) * w,
                    (by + bh) * h
                ]
            else:
                bbox = [0, 0, w, h]

            detection = Detection(
                species=species,
                confidence=conf,
                bbox=bbox,
            )
            if _is_edge_anchored_elongated_bbox(bbox, frame.shape):
                LOGGER.debug(
                    "MegaDetector skipping edge-anchored elongated animal bbox=%s conf=%.2f",
                    bbox, conf,
                )
                if return_filtered:
                    filtered_detections.append((detection, "edge-anchored elongated animal"))
                continue

            detections.append(detection)

        # --- Record per-stage timings for this call ---
        _t3 = _time.perf_counter()
        t_prep = _t1 - _t0
        t_infer = _t2 - _t1
        t_post = _t3 - _t2
        self._stage_t_prep += t_prep
        self._stage_t_infer += t_infer
        self._stage_t_post += t_post
        if t_prep > self._stage_t_prep_max:
            self._stage_t_prep_max = t_prep
        if t_infer > self._stage_t_infer_max:
            self._stage_t_infer_max = t_infer
        if t_post > self._stage_t_post_max:
            self._stage_t_post_max = t_post
        self._stage_count += 1

        if return_filtered:
            return detections, filtered_detections
        return detections


# ============================================================================
# SpeciesNet Backend
# ============================================================================

# Regional species blocklists - species that are definitely NOT in these regions
# SpeciesNet's geofencing isn't always complete, so this provides additional filtering
# Users can customize via config's `species_blocklist` option
REGIONAL_BLOCKLISTS = {
    # North America (USA, CAN, MEX) - no wild primates, African megafauna, etc.
    "north_america": {
        # Primates (no wild primates in North America)
        "gibbon", "hylobatidae", "primate", "primates", "ape", "monkey", "chimpanzee", "gorilla",
        "orangutan", "baboon", "macaque", "lemur", "marmoset", "tamarin", "spider_monkey",
        "howler_monkey", "capuchin",
        # African megafauna
        "elephant", "lion", "leopard", "cheetah", "hyena", "zebra", "giraffe", "hippopotamus",
        "rhinoceros", "warthog", "wildebeest", "gnu", "impala", "springbok", "kudu", "oryx",
        "african_buffalo", "cape_buffalo", "aardvark", "pangolin", "okapi", "serval", "caracal",
        # Scientific names for the family/genus rollup labels SpeciesNet emits when it
        # can't get to species level ("elephantidae family", "tapirus species"). The
        # common-name entries above don't reach these, since "elephant" is only a stem
        # of "elephantidae", not a whole token.
        "elephantidae", "elephas", "loxodonta",
        # Asian megafauna
        "tiger", "asian_elephant", "gaur", "banteng", "sambar", "chital", "nilgai", "blackbuck",
        "water_buffalo", "yak", "takin", "serow", "goral", "giant_panda",
        "clouded_leopard", "snow_leopard", "dhole", "sloth_bear", "sun_bear", "asian_black_bear",
        # Australian animals
        "kangaroo", "wallaby", "koala", "wombat", "platypus", "echidna", "tasmanian_devil",
        "cassowary", "emu",
        # South American (not in North America proper)
        "jaguar", "tapir", "capybara", "anteater", "sloth", "llama", "alpaca", "vicuna", 
        "guanaco", "mara", "chinchilla",
        "tapiridae", "tapirus",
    },
    # Europe - different set of impossible species
    "europe": {
        "kangaroo", "wallaby", "koala", "platypus", "echidna", "tasmanian_devil",
        "lion", "elephant", "giraffe", "zebra", "hippopotamus", "rhinoceros",
        "tiger", "giant_panda", "gibbon", "orangutan", "gorilla", "chimpanzee",
        "capybara", "tapir", "jaguar", "anteater", "sloth",
        "elephantidae", "elephas", "loxodonta", "tapiridae", "tapirus",
    },
    # Australia - filter out non-Australian species often misidentified
    "australia": {
        "lion", "tiger", "leopard", "cheetah", "elephant", "giraffe", "zebra",
        "gorilla", "chimpanzee", "orangutan", "gibbon", "rhinoceros", "hippopotamus",
        "elephantidae", "elephas", "loxodonta",
    },
}

# Map country codes to regional blocklists
COUNTRY_TO_REGION = {
    "USA": "north_america", "CAN": "north_america", "MEX": "north_america",
    "GBR": "europe", "DEU": "europe", "FRA": "europe", "ITA": "europe", 
    "ESP": "europe", "POL": "europe", "NLD": "europe", "BEL": "europe",
    "AUT": "europe", "CHE": "europe", "SWE": "europe", "NOR": "europe",
    "FIN": "europe", "DNK": "europe", "IRL": "europe", "PRT": "europe",
    "AUS": "australia",
}

# Runs of anything that isn't alphanumeric: spaces, hyphens, and the ';' field
# separators SpeciesNet uses in its taxonomy strings.
_SPECIES_TOKEN_SEP_RE = re.compile(r"[^a-z0-9]+")


def _tokenize_species(text: str) -> str:
    """Normalize a species label to `_token_token_` form for whole-word matching.

    Collapsing every separator to a single underscore and padding both ends
    means a plain `in` test against the result only succeeds on whole-token
    boundaries. Without the padding, blocklist entries match mid-word and throw
    away real species: "lion" hits "vespertilionidae" (the vesper bats), "gnu"
    hits "cygnus" (swans), and "ape" hits "red-naped sapsucker".
    """
    return "_" + _SPECIES_TOKEN_SEP_RE.sub("_", text.lower()).strip("_") + "_"


@dataclass
class _Crop:
    """One image waiting for SpeciesNet's classifier, and where its verdict goes."""
    key: str
    image: object            # what the classifier's preprocess returned
    detector_result: dict    # the box or boxes combine() weighs it against
    predictions: List[Optional[dict]]
    slot: int                # the place in ``predictions`` this one fills


class SpeciesNetDetector(BaseDetector):
    """Google SpeciesNet detection backend for wildlife camera traps.
    
    SpeciesNet is an ensemble of MegaDetector (object detection) and a
    species classifier trained on 65M+ camera trap images, supporting
    2000+ species with geographic filtering.
    """

    # A MegaDetector box gets its own verdict (see _plan_verdicts) when its
    # confidence reaches this. It is the ensemble's own "mid-confidence" gate:
    # combine_predictions_for_single_item never lets a box below 0.2 decide
    # anything, so weaker boxes are left to the whole-frame path.
    PER_BOX_MIN_CONF = 0.2
    # Above this a human/vehicle box is what the detector says it is. The
    # ensemble's rule for such a box (#1a/#2b) returns the detector label
    # without consulting the classifier, so we do the same and skip the crop.
    NON_ANIMAL_DETECTOR_CONF = 0.7
    # Cap on classifier crops per frame, so a crowded frame stays near the
    # cost of a plain one (a crop is ~90 ms on a GTX 1080, ~55 ms batched).
    PER_BOX_MAX_BOXES = 8
    # Crops per classifier forward pass. A larger batch costs less per crop,
    # but a live check that arrives meanwhile waits on the GPU for all of it.
    CLASSIFIER_BATCH = 4
    # The classifier's last layer, whose input is a crop's look.
    LOOK_LAYER = "SpeciesNet/dense/MatMul"

    # Names the classifier whose looks these are; None when it has no such
    # layer, and nothing can be recognised.
    look_model: Optional[str] = None
    _looks = None       # of the forward pass just made, under the model lock

    def __init__(
        self,
        model_version: str = "v4.0.3a",
        country: Optional[str] = None,
        admin1_region: Optional[str] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        generic_confidence: float = 0.9,
        detection_threshold: float = 0.1,  # NOT USED - see the arg docs below
        cache_dir: Optional[str] = None,
    ) -> None:
        """Initialize SpeciesNet detector.
        
        Args:
            model_version: Model version (v4.0.3a = crop, v4.0.3b = full-image)
            country: ISO 3166-1 alpha-3 country code for geofencing (e.g., "USA")
            admin1_region: State/province code for US (e.g., "TX")
            latitude: Camera latitude for species range filtering (-90 to 90)
            longitude: Camera longitude for species range filtering (-180 to 180)
            generic_confidence: Higher threshold for generic categories (animal, bird)
            detection_threshold: NOT USED - the detector's threshold lives on the
                                library's own SpeciesNetDetector.DETECTION_THRESHOLD
                                class constant (0.01), which is shared with
                                MegaDetectorBackend, so we don't touch it here.
            cache_dir: Directory for model weights cache
        """
        try:
            from speciesnet import SpeciesNet  # type: ignore
            # We drive the three components (detector -> classifier -> ensemble)
            # directly rather than going through SpeciesNet.predict(filepaths=...).
            # That wrapper only accepts paths, so each frame had to be JPEG-encoded
            # to a tempfile and decoded back off disk, and predict() defaults to
            # run_mode="multi_thread", standing up a thread pool per call to
            # process a batch of one. The time saved is small -- ~4ms of a ~230ms
            # frame at 512x896 on an M-series Mac (MPS); inference dominates --
            # the real effect is fidelity: going through the JPEG meant the
            # classifier scored a recompressed image rather than the frame we
            # captured, which measurably shifts its scores.
            # MegaDetectorBackend above already takes the in-memory route for the
            # detector alone; this does the same for the full ensemble.
            from speciesnet.constants import Classification  # type: ignore
            from speciesnet.geolocation import find_admin1_region  # type: ignore
            from speciesnet.utils import BBox  # type: ignore
            import PIL.Image as _PILImage  # type: ignore
        except ImportError:
            raise RuntimeError(
                "SpeciesNet not installed - run: pip install speciesnet"
            )

        self._PILImage = _PILImage
        self._BBox = BBox
        # The labels the ensemble itself returns for a confident human/vehicle
        # box; _plan_verdicts hands them out for such boxes without a crop.
        self._label_human = Classification.HUMAN.value
        self._label_vehicle = Classification.VEHICLE.value

        self.country = country
        self.admin1_region = admin1_region
        self.latitude = latitude
        self.longitude = longitude
        self.generic_confidence = generic_confidence
        self.model_version = model_version
        # Note: detection_threshold is accepted but NOT used - the library's own
        # SpeciesNetDetector.DETECTION_THRESHOLD is a shared class constant.
        
        # Initialize SpeciesNet model (downloads weights automatically from Kaggle)
        LOGGER.info(f"Loading SpeciesNet {model_version}...")
        model_name = f"kaggle:google/speciesnet/pyTorch/{model_version}/1"
        _resolve_model_files(model_name)
        # Under the gate: unpickling the classifier traces a GraphModule,
        # which breaks any forward pass running meanwhile (ModelLoadGate).
        with MODEL_LOAD_GATE.loading():
            self._model = SpeciesNet(model_name)

        # Bind the individual components. SpeciesNet(multiprocessing=False)
        # exposes them as plain attributes. Fail here at startup if a future
        # release stops doing so, rather than silently regressing to the slow
        # file-based path at runtime.
        missing = [
            name for name in ("detector", "classifier", "ensemble")
            if not hasattr(self._model, name)
        ]
        if missing:
            raise RuntimeError(
                f"SpeciesNet is missing the {', '.join(missing)} component(s) needed "
                f"for in-memory inference (tested against speciesnet 5.0.3)."
            )
        self._sn_detector = self._model.detector
        self._sn_classifier = self._model.classifier
        self._sn_ensemble = self._model.ensemble

        self._watch_looks(model_version)

        # Geolocation depends only on the fixed camera location, so resolve it
        # once here instead of per frame. find_admin1_region() derives the
        # admin1 region from lat/long when it wasn't configured explicitly.
        self._geolocation = {
            "country": country,
            "admin1_region": find_admin1_region(
                country, admin1_region, latitude, longitude
            ),
            "latitude": latitude,
            "longitude": longitude,
        }

        location_info = []
        if country:
            location_info.append(f"country={country}")
        if admin1_region:
            location_info.append(f"region={admin1_region}")
        if latitude is not None and longitude is not None:
            location_info.append(f"coords=({latitude:.4f}, {longitude:.4f})")
        
        loc_str = ", ".join(location_info) if location_info else "no location priors"
        LOGGER.info(f"SpeciesNet loaded ({loc_str}, generic_conf={generic_confidence})")
    
    def _watch_looks(self, model_version: str) -> None:
        """Keep what each forward pass hands the classifier's last layer.

        Not of a model that is given the whole picture whatever the box
        (v4.0.3b): the dog's look would be that of the yard it stands in.
        """
        if getattr(getattr(self._sn_classifier, "model_info", None), "type_", None) == "full_image":
            LOGGER.info("SpeciesNet %s looks at whole pictures; pets and people are not told by their looks",
                        model_version)
            return
        layer = dict(self._sn_classifier.model.named_modules()).get(self.LOOK_LAYER)
        if layer is None:
            LOGGER.warning("SpeciesNet %s has no layer %s; pets cannot be recognised",
                           model_version, self.LOOK_LAYER)
            return

        def keep(_module, inputs):
            self._looks = inputs[0]

        layer.register_forward_pre_hook(keep)
        self.look_model = f"speciesnet-{model_version}"

    def _take_looks(self, count: int) -> list:
        """The looks of the ``count`` crops just classified, None for each if
        there are none. Call it under the lock the pass was made under."""
        looks, self._looks = self._looks, None
        if looks is None or looks.ndim != 2 or len(looks) != count:
            return [None] * count
        return list(looks.detach().float().cpu().numpy())

    def looks_of(self, frame: np.ndarray, boxes: List[List[float]]) -> list:
        """The looks of animals whose boxes ([x1, y1, x2, y2] pixels) are known.

        Cropped as ``_plan_verdicts`` crops them, so they compare with the
        looks ``infer`` returns. None for a box that gave none.
        """
        return [look for look, _ in self.looks_and_classes_of(frame, boxes)]

    def looks_and_classes_of(self, frame: np.ndarray, boxes: List[List[float]]) -> List[Tuple[object, str]]:
        """``looks_of``, each with the class the classifier put first for the
        box: its own label, "<id>;<class>;<order>;...;<common name>", before
        the ensemble has had a say. "" for a box it could not classify."""
        height, width = frame.shape[:2]
        image = self._PILImage.fromarray(_to_rgb(frame))
        found: List[Tuple[object, str]] = []
        for start in range(0, len(boxes), self.CLASSIFIER_BATCH):
            crops = [
                self._sn_classifier.preprocess(image, bboxes=[self._BBox(
                    x1 / width, y1 / height, (x2 - x1) / width, (y2 - y1) / height)])
                for x1, y1, x2, y2 in boxes[start:start + self.CLASSIFIER_BATCH]
            ]
            with self.model_lock:
                answers = self._sn_classifier.batch_predict([str(i) for i in range(len(crops))], crops)
                looks = self._take_looks(len(crops))
            found.extend((look, next(iter((answer.get("classifications") or {}).get("classes") or ()), ""))
                         for look, answer in zip(looks, answers))
        return found

    @property
    def backend_name(self) -> str:
        return "speciesnet"

    def infer(
        self, 
        frame: np.ndarray, 
        conf_threshold: float = 0.5, 
        generic_confidence: float = None,
        return_filtered: bool = False,
    ) -> List[Detection]:
        """Run SpeciesNet inference on a frame.
        
        Args:
            frame: Input image as numpy array
            conf_threshold: Minimum confidence for specific species detections
            generic_confidence: Higher threshold for generic categories (animal, bird).
                               If None, uses the detector's default generic_confidence.
            return_filtered: If True, also returns filtered detections with reason.
                            Returns (detections, filtered_list) tuple instead.
        
        Runs the detector -> classifier -> ensemble chain on an in-memory frame
        instead of round-tripping it through a JPEG tempfile (see __init__: the
        win is fidelity more than speed), and runs the classifier + ensemble
        once per MegaDetector box rather than once per frame, so an animal is
        judged on its own crop even when a person or a parked bike outscores
        it (see _plan_verdicts). Inference dominates the per-frame cost, so
        whole-clip work goes through ``infer_batch``, which pools the
        classifier crops of several frames.

        Note: detection_threshold is not applied here. The library's
        SpeciesNetDetector.DETECTION_THRESHOLD class constant (0.01) is shared
        with MegaDetectorBackend, so it is left alone.
        """
        return self._read_predictions(
            self._predict_frames([frame])[0], frame.shape,
            conf_threshold, generic_confidence, return_filtered,
        )

    def infer_batch(
        self,
        frames: List[np.ndarray],
        conf_threshold: float = 0.5,
        generic_confidence: Optional[float] = None,
        return_filtered: bool = False,
    ) -> list:
        """``infer`` on several frames, their classifier crops pooled.

        Most sampled frames give the classifier one crop, and alone each
        costs about twice what it does in a batch. If anything in the batch
        raises, the frames are done again one at a time: one bad frame must
        not count as a whole chunk of them, and a batch too large for the
        GPU's memory may still fit frame by frame.
        """
        if len(frames) > 1:
            try:
                return [
                    self._read_predictions(predictions, frame.shape, conf_threshold,
                                           generic_confidence, return_filtered)
                    for frame, predictions in zip(frames, self._predict_frames(frames))
                ]
            except Exception as e:  # noqa: BLE001 - settled frame by frame below
                LOGGER.warning("SpeciesNet failed on %d frames together (%s: %s); "
                               "trying them one at a time", len(frames), type(e).__name__, e)
        return super().infer_batch(
            frames, conf_threshold=conf_threshold, generic_confidence=generic_confidence,
            return_filtered=return_filtered,
        )

    def _predict_frames(self, frames: List[np.ndarray]) -> List[List[dict]]:
        """The ensemble's verdicts for each frame, one per box the detector found.

        Each forward pass takes the model lock for itself, so live checks on
        the same instance get their turn between them.
        """
        verdicts: List[List[Optional[dict]]] = []
        crops: List[_Crop] = []
        for idx, frame in enumerate(frames):
            pil_img = self._PILImage.fromarray(_to_rgb(frame))
            # The three components join their results on a filepath key.
            # Nothing loads an image from it -- both predict() docstrings note
            # the filepath is "used for reporting purposes only" -- so a name
            # of our own stands in for the tempfile we used to write.
            key = f"inmem{idx}"
            preprocessed = self._sn_detector.preprocess(pil_img)
            with self.model_lock:  # see BaseDetector.model_lock
                detector_result = self._sn_detector.predict(key, preprocessed)
            predictions, to_classify = self._plan_verdicts(key, pil_img, detector_result)
            verdicts.append(predictions)
            crops.extend(to_classify)

        for start in range(0, len(crops), self.CLASSIFIER_BATCH):
            batch = crops[start:start + self.CLASSIFIER_BATCH]
            keys = [crop.key for crop in batch]
            with self.model_lock:
                classified = self._sn_classifier.batch_predict(keys, [crop.image for crop in batch])
                looks = self._take_looks(len(batch))
            combined = self._sn_ensemble.combine(
                filepaths=keys,
                classifier_results=dict(zip(keys, classified)),
                detector_results={crop.key: crop.detector_result for crop in batch},
                geolocation_results={key: self._geolocation for key in keys},
                partial_predictions={},
            )
            for crop, prediction, look in zip(batch, combined, looks):
                if look is not None:
                    prediction["look"] = look   # of its first box, see _read_predictions
                crop.predictions[crop.slot] = prediction

        return [[pred for pred in predictions if pred is not None] for predictions in verdicts]

    def _read_predictions(
        self,
        predictions_list: List[dict],
        frame_shape: Tuple[int, ...],
        conf_threshold: float,
        generic_confidence: Optional[float],
        return_filtered: bool,
    ):
        """One frame's verdicts as the detections ``infer`` returns."""
        # Track filtered detections if requested
        filtered_detections: List[Tuple[Detection, str]] = []  # (detection, reason)
        
        # Use instance default if not specified
        if generic_confidence is None:
            generic_confidence = self.generic_confidence

        detections: List[Detection] = []

        # Generic categories that require higher confidence
        GENERIC_CATEGORIES = {
            "animal", "bird", "mammalia", "mammal", "aves",
            "reptilia", "reptile", "amphibia", "amphibian", "fish",
            "carnivora", "rodentia",
            "passeriformes", "artiodactyla"
        }
        
        for pred in predictions_list:
            if not isinstance(pred, dict):
                continue
                
            # Skip failures
            if pred.get("failures"):
                LOGGER.warning(f"SpeciesNet prediction failed: {pred['failures']}")
                continue
            
            # Get final ensemble prediction
            species = pred.get("prediction", "unknown")
            score = pred.get("prediction_score", 0.0)
            
            # Debug: Log raw SpeciesNet output to understand classifier results
            classifier_output = pred.get("classifier_output", {})
            top_k = classifier_output.get("top_k_prediction", []) if classifier_output else []
            detections_info = pred.get("detections", [])
            det_count = len(detections_info) if detections_info else 0
            LOGGER.debug(
                "SpeciesNet raw: prediction='%s' (%.2f), detections=%d, top_k=%s",
                species, score, det_count, 
                [(p.get("prediction", "?"), p.get("score", 0)) for p in top_k[:3]] if top_k else "none"
            )
            
            # Track blank/empty frames for debugging (MegaDetector found no animals)
            species_clean = species.lower().strip(";").split(";")[-1].strip().replace(" ", "_")
            if species_clean in ("blank", "unknown", "empty", "", "no_cv_result") or "no cv result" in species.lower():
                # Log at debug level that this frame had no detection
                if det_count == 0:
                    LOGGER.debug("SpeciesNet: No animal detected in frame (blank prediction)")
                if return_filtered:
                    # Count blank frames as filtered with special reason so caller knows why
                    filtered_detections.append((Detection(
                        species="blank", confidence=0.0, bbox=[0, 0, 1, 1], taxonomy=""
                    ), "no_animal_detected"))
                continue
            
            # Broad labels (animal, a class, one of the big orders) need the
            # higher generic threshold.
            is_generic = self._is_generic_label(species, GENERIC_CATEGORIES)
            
            # Apply tiered confidence threshold
            required_conf = generic_confidence if is_generic else conf_threshold
            if score < required_conf:
                if is_generic:
                    LOGGER.debug("Skipping generic '%s' (%.2f < %.2f generic threshold)", 
                                species_clean, score, required_conf)
                continue
            
            # Map common SpeciesNet labels to simpler names
            display_species = self._simplify_species_name(species)
            
            # Extract bounding box from detections if available
            bbox = [0.0, 0.0, 1.0, 1.0]  # Default to full frame
            look = None
            raw_detections = pred.get("detections", [])
            if raw_detections:
                # Prefer the MegaDetector box whose class matches the frame's
                # label, so a "canidae" frame carries the dog's box even when
                # the person walking it scored higher.
                top_det = self._pick_detection_box(raw_detections, display_species)
                # The classifier was shown the first box alone, however many
                # there are (see _plan_verdicts): a look is that box's, and an
                # animal placed in another one has none.
                if top_det is raw_detections[0]:
                    look = pred.get("look")
                # SpeciesNet bbox format: [xmin, ymin, width, height] normalized
                if "bbox" in top_det:
                    bx, by, bw, bh = top_det["bbox"]
                    # Convert to [x1, y1, x2, y2] pixel format
                    h, w = frame_shape[:2]
                    bbox = [
                        bx * w,
                        by * h,
                        (bx + bw) * w,
                        (by + bh) * h
                    ]
            
            # Double-check: skip blank/unknown/generic after simplification too
            skip_display = ("blank", "unknown", "empty", "no cv result", "no_cv_result")
            display_lower = display_species.lower()
            if display_lower in skip_display or "no cv result" in display_lower:
                if return_filtered:
                    filtered_detections.append((Detection(
                        species=display_species, confidence=score, bbox=bbox, taxonomy=species
                    ), "blank/unknown"))
                continue
            # Also skip if it looks like a UUID (wasn't properly cleaned)
            if len(display_species) > 30 and "-" in display_species and display_species.count("-") >= 3:
                LOGGER.debug("Skipping UUID-like species: %s", display_species[:50])
                if return_filtered:
                    filtered_detections.append((Detection(
                        species=display_species, confidence=score, bbox=bbox, taxonomy=species
                    ), "UUID-like identifier"))
                continue
            
            # People and vehicles are not wildlife, but they are not noise
            # either: the post-processor needs their boxes to recognise an
            # animal label that is really a person (SpeciesNet occasionally
            # calls a seated person a bird or a rodent for a frame or two).
            # This has to run BEFORE the regional blocklist, which lists
            # primates and would otherwise discard every human as "exotic".
            non_animal = self._non_animal_label(display_species) or self._non_animal_label(species_clean)
            if non_animal:
                if return_filtered:
                    filtered_detections.append((Detection(
                        species=non_animal, confidence=score, bbox=bbox, taxonomy=species
                    ), f"{NON_ANIMAL_REASON_PREFIX}{non_animal}"))
                continue

            # Geographic filter: reject species impossible for configured region
            if self._is_exotic_species(display_species, species):
                LOGGER.debug("Filtering exotic species '%s' (impossible in %s)", 
                            display_species, self.country)
                if return_filtered:
                    filtered_detections.append((Detection(
                        species=display_species, confidence=score, bbox=bbox, taxonomy=species
                    ), f"exotic species (impossible in {self.country})"))
                continue

            if self._is_edge_anchored_generic_reptile(display_species, bbox, frame_shape):
                LOGGER.debug(
                    "Filtering edge-anchored elongated generic reptile detection: %s bbox=%s",
                    display_species, bbox,
                )
                if return_filtered:
                    filtered_detections.append((Detection(
                        species=display_species, confidence=score, bbox=bbox, taxonomy=species
                    ), "edge-anchored elongated generic reptile"))
                continue
            
            detections.append(Detection(
                species=display_species,
                confidence=score,
                bbox=bbox,
                taxonomy=species,  # Keep full taxonomy
                look=look,
            ))
        
        if return_filtered:
            return detections, filtered_detections
        return detections

    def _plan_verdicts(
        self, key: str, pil_img, detector_result: dict
    ) -> Tuple[List[Optional[dict]], List["_Crop"]]:
        """What one frame needs for an ensemble verdict per MegaDetector box.

        Returns the frame's verdicts in box order, None where one waits for
        the classifier, and the crops that will fill those places.

        The library's ensemble gives one label per image, decided by the
        highest-confidence box: the crop classifier is fed that box alone and
        ``combine_predictions_for_single_item`` reads only ``detections[0]``.
        On a camera whose view holds a permanent person or vehicle that
        outscores the wildlife -- cam1's porch bike is a 0.94 "vehicle" in
        every frame -- the whole frame comes back "vehicle" and the animal
        beside it is never looked at. The 2026-09-07 dog clip had a dog box in
        141 sampled frames and kept 8 of them, the ones where the dog happened
        to outscore the bike.

        So every box worth considering gets its own classifier crop and its
        own combine() call with ``detections=[box]``: exactly what the
        ensemble would have decided had that box been alone in the picture.
        Boxes below ``PER_BOX_MIN_CONF`` never decide anything for their own
        class in the ensemble, so they are left to the whole-frame path. A
        frame with no box at all is blank without asking the classifier: on
        the rare one where it named an animal there was no box to say where,
        and a one-pixel dot in the corner went on record and counted as
        evidence. A human/vehicle box above
        ``NON_ANIMAL_DETECTOR_CONF`` is returned as the detector's label
        straight away -- the ensemble's rule for it does not consult the
        classifier either -- so the bike costs nothing per frame; the caller
        still gets its box for the person-shadow filter. A mid-confidence
        human/vehicle box is still shown to the classifier, keeping the
        ensemble's ability to overrule the detector (a deer the detector
        called "human 0.4" can still come back a deer).
        """
        raw_dets = detector_result.get("detections") or []
        if not raw_dets and not detector_result.get("failures"):
            return [{"prediction": "blank", "prediction_score": 0.0,
                     "prediction_source": "detector", "detections": []}], []

        candidates = [
            det for det in raw_dets
            if det.get("conf", 0.0) >= self.PER_BOX_MIN_CONF and det.get("bbox")
        ][: self.PER_BOX_MAX_BOXES]

        if not candidates:
            # Whole-frame path, as SpeciesNet.predict() does it: the
            # classifier crops to the top box if there is one and combine()
            # sees every box. combine() returns the prediction list directly,
            # where predict() wrapped it in {"predictions": [...]}.
            bboxes = [self._BBox(*det["bbox"]) for det in raw_dets]
            image = self._sn_classifier.preprocess(pil_img, bboxes=bboxes)
            predictions: List[Optional[dict]] = [None]
            return predictions, [_Crop(key, image, detector_result, predictions, 0)]

        predictions = [None] * len(candidates)
        to_classify: List[_Crop] = []
        for idx, det in enumerate(candidates):
            kind = self._box_kind(det)
            if kind != "animal" and det["conf"] > self.NON_ANIMAL_DETECTOR_CONF:
                predictions[idx] = {
                    "prediction": self._label_human if kind == "human" else self._label_vehicle,
                    "prediction_score": det["conf"],
                    "prediction_source": "detector",
                    "detections": [det],
                }
                continue
            image = self._sn_classifier.preprocess(pil_img, bboxes=[self._BBox(*det["bbox"])])
            to_classify.append(_Crop(f"{key}:{idx}", image, {"detections": [det]}, predictions, idx))

        return predictions, to_classify

    @staticmethod
    def _box_kind(det: dict) -> str:
        """"animal", "human" or "vehicle" for a MegaDetector box dict.

        The library attaches a ``Detection`` str-enum as ``label`` and the
        MegaDetector category ("1"/"2"/"3") as ``category``; either will do.
        """
        label = det.get("label")
        label = str(getattr(label, "value", label) or "").lower()
        if label in ("animal", "human", "vehicle"):
            return label
        return {"1": "animal", "2": "human", "3": "vehicle"}.get(
            str(det.get("category", "")), "animal"
        )

    @staticmethod
    def _non_animal_label(display_name: str) -> Optional[str]:
        """Canonical non-animal label ("person" or "vehicle") for a SpeciesNet
        display name, or None when the name is an animal."""
        normalized = str(display_name or "").lower().strip().replace(" ", "_").replace("-", "_")
        if normalized in ("person", "human", "homo_sapiens", "people"):
            return "person"
        if normalized in NON_ANIMAL_LABELS:
            return normalized
        return None

    @staticmethod
    def _pick_detection_box(raw_detections: list, display_species: str) -> dict:
        """Choose the MegaDetector detection a frame-level label refers to.

        SpeciesNet gives one label per frame but several boxes. The label is
        about the animal when it names one and about the person when it says
        human, so the box comes from the matching MegaDetector class
        ("1" animal, "2" human, "3" vehicle). The most confident box of any
        class is the fallback when no box has the wanted class.
        """
        non_animal = SpeciesNetDetector._non_animal_label(display_species)
        if non_animal == "person":
            wanted = {"2", "human", "person"}
        elif non_animal == "vehicle":
            wanted = {"3", "vehicle"}
        else:
            wanted = {"1", "animal"}
        matching = [
            d for d in raw_detections
            if str(d.get("category", "")).lower() in wanted
            or str(d.get("label", "")).lower() in wanted
        ]
        pool = matching or raw_detections
        return max(pool, key=lambda d: d.get("conf", 0))

    def _is_exotic_species(self, display_name: str, taxonomy: str) -> bool:
        """Check if a species is impossible for the configured region.
        
        Uses regional blocklists based on country setting. SpeciesNet's
        geofencing isn't always complete, so this provides extra filtering.
        """
        if not self.country:
            return False  # No filtering if no location set
        
        # Get blocklist for this region
        region = COUNTRY_TO_REGION.get(self.country)
        if not region:
            return False  # Country not in our regional mappings
        
        blocklist = REGIONAL_BLOCKLISTS.get(region, set())
        if not blocklist:
            return False
        
        # Match whole tokens in the display name and in the taxonomy string
        # (which also lets a family/order entry like "hylobatidae" fire on the
        # "mammalia;primates;hylobatidae" part of the label).
        haystacks = (_tokenize_species(display_name), _tokenize_species(taxonomy))
        for exotic in blocklist:
            needle = _tokenize_species(exotic)
            if any(needle in haystack for haystack in haystacks):
                return True

        return False

    @staticmethod
    def _is_edge_anchored_generic_reptile(display_name: str, bbox: List[float], frame_shape) -> bool:
        """Reject pipe/hose-like generic reptile detections anchored to the frame edge."""
        normalized = display_name.lower().replace(" ", "_").replace("-", "_").strip()
        if normalized not in {
            "reptile", "reptilia", "reptilia_reptile",
            "amphibian", "amphibia", "amphibia_amphibian",
        }:
            return False
        return _is_edge_anchored_elongated_bbox(bbox, frame_shape)
    
    @staticmethod
    def _is_generic_label(label: str, generic_categories) -> bool:
        """Whether a SpeciesNet label is one of the broad ones that need ``generic_confidence``.

        The library's labels are ``uuid;class;order;family;genus;species;common
        name``. A rollup leaves the levels it was unsure of empty:
        ``...;mammalia;rodentia;;;;rodent``. It is generic when it names no
        family, genus or species and every taxon it does name is in
        ``generic_categories`` (which lists the classes and the four big
        orders), or when it names no taxon at all and its common name is
        listed ("animal").

        The test used to run over every non-empty field, the common name
        included. "rodent", "carnivorous mammal" and "passeriformes order" are
        in no list, so every order-level rollup failed it and was accepted at
        the specific-species threshold: in post-processing 0.3 where 0.5 was
        meant, while "mammal" and "bird" at the same score were dropped. The
        order entries of the list had never matched anything.
        """
        fields = [f.strip().lower().replace(" ", "_") for f in label.split(";")]
        if len(fields) >= 7:
            taxa = fields[1:6]                    # class, order, family, genus, species
            named = [t for t in taxa if t and t not in {"unknown", "blank", "empty", "no_cv_result"}]
            if not named:
                return fields[6] in generic_categories
            if any(taxa[2:]):                     # a family or below: specific, whatever it is called
                return False
            return all(t in generic_categories for t in named)

        # Not the library's format (a bare "bird", a label without its uuid):
        # the last field, or every field, must be listed.
        parts = [f for f in fields if f and f not in {"unknown", "blank", "empty", "no_cv_result"}
                 and not (re.match(r'^[0-9a-f-]+$', f) and len(f) > 10)]
        if not parts:
            return False
        return parts[-1] in generic_categories or all(p in generic_categories for p in parts)

    def _simplify_species_name(self, taxonomy: str) -> str:
        """Convert taxonomy label to display-friendly name.
        
        SpeciesNet returns complex labels like:
        - 'odocoileus_virginianus' (scientific name)
        - '1F689929-...;;;;;;Animal' (UUID + hierarchy)
        - 'B1352069-...;Aves;;;;;Bird' (UUID + taxonomy path)
        
        A label that names a genus or species keeps every level
        ('mammalia_carnivora_canidae_canis_latrans', see
        ``species_names.species_label``). It used to be cut off at the family,
        so a coyote, a fox and a dog all came out as "Dog/Canid". Broader
        labels keep their class, order and family, or the common name they
        end with.
        """
        import re
        
        SPECIES_MAP = {
            # Deer
            "odocoileus_virginianus": "whitetail deer",
            "odocoileus_hemionus": "mule deer",
            "cervus_elaphus": "elk",
            "alces_alces": "moose",
            # Bears
            "ursus_americanus": "black bear",
            "ursus_arctos": "grizzly bear",
            # Cats
            "felis_catus": "cat",
            "puma_concolor": "mountain lion",
            "lynx_rufus": "bobcat",
            "lynx_canadensis": "lynx",
            # Dogs/Canids
            "canis_familiaris": "dog",
            "canis_latrans": "coyote",
            "canis_lupus": "wolf",
            "vulpes_vulpes": "red fox",
            "urocyon_cinereoargenteus": "gray fox",
            # Other mammals
            "procyon_lotor": "raccoon",
            "didelphis_virginiana": "opossum",
            "mephitis_mephitis": "skunk",
            "sylvilagus": "rabbit",
            "sylvilagus_floridanus": "cottontail rabbit",
            "lepus": "hare",
            "sciurus": "squirrel",
            "sciurus_carolinensis": "gray squirrel",
            "sus_scrofa": "wild boar",
            "pecari_tajacu": "javelina",
            "nasua_narica": "coati",
            "taxidea_taxus": "badger",
            "lontra_canadensis": "river otter",
            "mustela": "weasel",
            "neovison_vison": "mink",
            "castor_canadensis": "beaver",
            "erethizon_dorsatum": "porcupine",
            "marmota": "marmot",
            # Birds - common species
            "meleagris_gallopavo": "wild turkey",
            "aves": "bird",
            "bird": "bird",
            "corvus_brachyrhynchos": "american crow",
            "corvus_corax": "common raven",
            "haliaeetus_leucocephalus": "bald eagle",
            "buteo_jamaicensis": "red-tailed hawk",
            "buteo": "hawk",
            "accipiter": "hawk",
            "strix_varia": "barred owl",
            "bubo_virginianus": "great horned owl",
            "megascops": "screech owl",
            "zenaida_macroura": "mourning dove",
            "branta_canadensis": "canada goose",
            "anas_platyrhynchos": "mallard duck",
            "ardea_herodias": "great blue heron",
            "cathartes_aura": "turkey vulture",
            "coragyps_atratus": "black vulture",
            "phasianus_colchicus": "pheasant",
            "colinus_virginianus": "bobwhite quail",
            "geococcyx_californianus": "roadrunner",
            # Class-level labels
            "reptilia": "reptile",
            "reptile": "reptile",
            "amphibia": "amphibian",
            "amphibian": "amphibian",
            # Humans/vehicles
            "homo_sapiens": "person",
            "human": "person",
            "animal": "animal",
            "vehicle": "vehicle",
        }
        
        # Check direct match first
        tax_lower = taxonomy.lower()
        if tax_lower in SPECIES_MAP:
            return SPECIES_MAP[tax_lower]
        
        # Handle SpeciesNet's complex taxonomy format with UUIDs and semicolons
        # Format: UUID;Class;Order;Family;Genus;Species;CommonName
        # Example: "1F689929-...;Aves;Passeriformes;Corvidae;Corvus;corvus_brachyrhynchos;American Crow"
        # Or generic: "UUID;Aves;;;;;Bird"
        
        # Split by + to handle multiple detections
        parts = taxonomy.split("+")
        clean_names = []
        
        for part in parts:
            # Remove UUID prefix (8-4-4-4-12 hex pattern)
            part = re.sub(r'^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}[;]*', '', part)
            
            # Split by semicolons - taxonomy levels are: Class;Order;Family;Genus;Species;CommonName
            segments = [s.strip() for s in part.split(";")]
            
            # Named down to the genus or species: all of it is the name. (The
            # human label is one too, and is answered by its common name below.)
            if len(segments) == 6 and all(segments[:4]) and segments[5].lower() not in SPECIES_MAP:
                name = species_label(*segments[:5])
                if name not in clean_names:
                    clean_names.append(name)
                continue
            
            # Filter out empty and useless values
            meaningful = []
            for seg in segments:
                seg_lower = seg.lower()
                if seg_lower in ("no cv result", "unknown", "blank", "empty", ""):
                    continue
                # Skip if it looks like a UUID
                if re.match(r'^[0-9a-fA-F-]+$', seg) and len(seg) > 10:
                    continue
                meaningful.append(seg)
            
            if not meaningful:
                continue
            
            # Build a taxonomy string with available levels
            # Priority: use common name if specific, otherwise build from class/order/family
            taxonomy_parts = []
            
            # Check if we have a specific species (last meaningful segment that's in SPECIES_MAP or looks specific)
            last_seg = meaningful[-1].lower()
            if last_seg in SPECIES_MAP:
                # Use the friendly name from our map
                taxonomy_parts.append(SPECIES_MAP[last_seg])
            else:
                # Build from available taxonomy levels
                for seg in meaningful:
                    seg_lower = seg.lower()
                    # Map known classes/orders to friendly names or keep as-is
                    if seg_lower in SPECIES_MAP:
                        taxonomy_parts.append(SPECIES_MAP[seg_lower])
                    elif len(seg) > 1:
                        clean_seg = seg.replace("_", "-").lower()
                        # Only add if not redundant
                        if clean_seg not in [t.lower() for t in taxonomy_parts]:
                            taxonomy_parts.append(clean_seg)
            
            if taxonomy_parts:
                # Join with underscore for filename compatibility, limit to 3 levels
                name = "_".join(taxonomy_parts[:3])
                if name not in clean_names:
                    clean_names.append(name)
        
        if clean_names:
            # Return names joined by + for multiple detections
            return "+".join(clean_names)
        
        # Fallback: check if it starts with a known genus
        for key, value in SPECIES_MAP.items():
            if tax_lower.startswith(key.split("_")[0]):
                return value
        
        # Last resort: clean up and return
        return taxonomy.replace("_", "-").lower()[:50]  # Truncate if too long


# ============================================================================
# Detector Factory
# ============================================================================

def create_detector(
    backend: DetectorBackend | str = DetectorBackend.YOLO,
    **kwargs
) -> BaseDetector:
    """Factory function to create a detector instance.
    
    Args:
        backend: Which detection backend to use ("yolo", "speciesnet", or "megadetector")
        **kwargs: Backend-specific configuration
        
    YOLO kwargs:
        - model_path: Path to YOLO weights (default: "yolov8n.pt")
        - class_map: Optional class ID to name mapping
        
    MegaDetector kwargs:
        - model_version: "v4.0.3a" (crop) or "v4.0.3b" (full-image)
        
    SpeciesNet kwargs:
        - model_version: "v4.0.3a" (crop) or "v4.0.3b" (full-image)
        - country: ISO 3166-1 alpha-3 code (e.g., "USA")
        - admin1_region: State code for US (e.g., "TX")
        - latitude: Camera latitude for species range filtering
        - longitude: Camera longitude for species range filtering
        - generic_confidence: Higher threshold for generic categories (default 0.9)
        - detection_threshold: MegaDetector confidence for initial detection (default 0.1)
                              Lower values catch more distant/small animals
        - cache_dir: Model weights cache directory
    
    Returns:
        Configured detector instance
    """
    if isinstance(backend, str):
        backend = DetectorBackend(backend.lower())
    
    if backend == DetectorBackend.YOLO:
        return YoloDetector(
            model_path=kwargs.get("model_path", "yolov8n.pt"),
            class_map=kwargs.get("class_map"),
        )
    
    elif backend == DetectorBackend.MEGADETECTOR:
        return MegaDetectorBackend(
            model_version=kwargs.get("model_version", "v4.0.3a"),
            cache_dir=kwargs.get("cache_dir"),
        )
    
    elif backend == DetectorBackend.SPECIESNET:
        return SpeciesNetDetector(
            model_version=kwargs.get("model_version", "v4.0.3a"),
            country=kwargs.get("country"),
            admin1_region=kwargs.get("admin1_region"),
            latitude=kwargs.get("latitude"),
            longitude=kwargs.get("longitude"),
            generic_confidence=kwargs.get("generic_confidence", 0.9),
            cache_dir=kwargs.get("cache_dir"),
        )
    
    else:
        raise ValueError(f"Unknown detector backend: {backend}")


def create_realtime_detector(detector_cfg) -> BaseDetector:
    """Create detector optimized for real-time streaming and PTZ tracking.
    
    Uses the realtime_backend setting (default: YOLO for speed).
    Falls back to legacy 'backend' setting if realtime_backend not specified.
    
    Args:
        detector_cfg: DetectorSettings from config
        
    Returns:
        Fast detector for real-time use (~50-150ms inference)
    """
    backend = getattr(detector_cfg, 'realtime_backend', None) or detector_cfg.backend
    
    LOGGER.info(f"Creating realtime detector: {backend}")
    
    detector = create_detector(
        backend=backend,
        model_path=detector_cfg.model_path,
        model_version=detector_cfg.speciesnet_version,
        country=detector_cfg.country,
        admin1_region=detector_cfg.admin1_region,
        latitude=detector_cfg.latitude,
        longitude=detector_cfg.longitude,
        generic_confidence=detector_cfg.generic_confidence,
    )
    detector.usage = "live"       # ModelBusyMeter
    return detector


def create_postprocess_detector(detector_cfg) -> BaseDetector:
    """Create detector optimized for post-clip species identification.
    
    Uses the postprocess_backend setting (default: SpeciesNet for accuracy).
    Falls back to legacy 'backend' setting if postprocess_backend not specified.
    
    Args:
        detector_cfg: DetectorSettings from config
        
    Returns:
        Accurate detector for post-processing (~200-500ms inference)
    """
    backend = getattr(detector_cfg, 'postprocess_backend', None) or detector_cfg.backend
    
    LOGGER.info(f"Creating postprocess detector: {backend}")
    
    detector = create_detector(
        backend=backend,
        model_path=detector_cfg.model_path,
        model_version=detector_cfg.speciesnet_version,
        country=detector_cfg.country,
        admin1_region=detector_cfg.admin1_region,
        latitude=detector_cfg.latitude,
        longitude=detector_cfg.longitude,
        generic_confidence=detector_cfg.generic_confidence,
    )
    detector.usage = "analysis"   # ModelBusyMeter
    return detector


# Keep backward compatibility
__all__ = [
    "Detection",
    "DetectorBackend",
    "BaseDetector",
    "YoloDetector",
    "MegaDetectorBackend",
    "SpeciesNetDetector",
    "create_detector",
    "create_realtime_detector",
    "create_postprocess_detector",
    "cleanup_gpu_memory",
]
