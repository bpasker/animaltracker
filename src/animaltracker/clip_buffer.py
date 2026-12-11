"""Circular clip buffer utilities."""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple

import numpy as np

from .storage import measured_frame_rate

FramePayload = Tuple[float, np.ndarray]


@dataclass
class ClipBuffer:
    max_seconds: float
    fps: float

    def __post_init__(self) -> None:
        self._buffer: Deque[FramePayload] = deque(maxlen=int(self.max_seconds * self.fps))
        self._lock = threading.Lock()

    @property
    def frame_count(self) -> int:
        """Current number of frames in the buffer."""
        return len(self._buffer)

    @property
    def max_frames(self) -> int:
        """Maximum buffer capacity in frames."""
        return int(self.max_seconds * self.fps)

    @property
    def duration(self) -> float:
        """Seconds between the oldest and the newest frame in the buffer."""
        with self._lock:
            return self._buffer[-1][0] - self._buffer[0][0] if self._buffer else 0.0

    @property
    def capacity_seconds(self) -> float:
        """How much time a full buffer holds at the rate frames arrive.

        ``fps`` only sizes the ring. A camera that delivers more than that
        fills it sooner: 450 frames are 30 s at 15 fps, 22.5 s at 20 and 15 s
        at 30, while the Monitor and the save button promised 30 s of all of
        them. ``max_seconds`` until enough frames are in to tell.
        """
        rate = measured_frame_rate([ts for ts, _frame in self.dump()])
        return min(self.max_seconds, self.max_frames / rate) if rate else self.max_seconds

    def push(self, timestamp: float, frame: np.ndarray) -> None:
        # Store the frame by reference; cv2.VideoCapture.read() returns a fresh
        # ndarray on each call, so no defensive copy is needed here. Avoiding
        # the copy saves significant RAM in the rolling pre/post buffer.
        with self._lock:
            self._buffer.append((timestamp, frame))

    def dump(self) -> List[FramePayload]:
        with self._lock:
            return list(self._buffer)

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()
