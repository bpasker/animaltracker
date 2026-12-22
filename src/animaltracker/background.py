"""Work the service hands to a process of its own.

The yard (``yard.py``) and the pictures (``pictures.py``) are made from clips
that are already saved. None of it is urgent and all of it is decoding video,
so it runs outside the process that watches the cameras, at the lowest
priority: a crash or a leak in there never touches them.
"""
from __future__ import annotations

import logging
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple


class Keeper(threading.Thread):
    """Starts a run of ``python -m <module>`` whenever there is something new.

    Every couple of minutes it asks ``wanted()``: everything a run depends on,
    or None when there is to be none. Another answer than last time, another
    run. An event that is still being analysed is waited for, because its
    clip's name is about to change anyway; but not for ever, on a camera where
    something is always going on.
    """

    CHECK_S = 120.0
    FIRST_S = 180.0
    # A run that failed is tried again after this long, or when a clip is new.
    AGAIN_S = 3600.0
    WAIT_FOR_LIVE = 10              # checks
    LONGEST_RUN_S = 6 * 3600.0

    # What the run's lines start with in the log, and a last line of its that
    # says it found nothing to do.
    TAG = ""
    NOTHING_DONE = ""
    log = logging.getLogger(__name__)

    def __init__(self, name: str, storage_root, busy: Callable[[], bool] = lambda: False) -> None:
        super().__init__(name=name, daemon=True)
        self.storage_root = Path(storage_root)
        self.busy = busy
        self._halt = threading.Event()
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._seen: Optional[tuple] = None
        self._failed_at: Optional[float] = None
        self._waited = 0
        self._running = False

    # --- what a keeper of its own says -------------------------------------

    def wanted(self) -> Optional[tuple]:
        raise NotImplementedError

    def make(self, wanted: tuple) -> bool:
        """One run for what ``wanted()`` said; False when it failed."""
        raise NotImplementedError

    # --- the thread --------------------------------------------------------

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
                self.log.exception("[%s] the archive could not be checked", self.TAG)

    def check(self) -> bool:
        """Start a run if there is something new; True when one was made."""
        wanted = self.wanted()
        if wanted is None:
            return False
        if wanted == self._seen:
            if self._failed_at is None or time.monotonic() - self._failed_at < self.AGAIN_S:
                return False
        if self.busy() and self._waited < self.WAIT_FOR_LIVE:
            self._waited += 1
            return False
        self._waited = 0
        self._running = True
        try:
            ok = self.make(wanted)
        finally:
            self._running = False
        self._seen = wanted
        self._failed_at = None if ok else time.monotonic()
        return True

    def run_command(self, command: List[str]) -> bool:
        """Run ``command`` to its end, its lines going to this log."""
        with self._lock:
            if self._halt.is_set():
                return True
            self._proc = proc = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace")
        killer = threading.Timer(self.LONGEST_RUN_S, proc.kill)
        killer.daemon = True
        killer.start()
        try:
            last = self._relay(proc)
            code = proc.wait()
        finally:
            killer.cancel()
            proc.stdout.close()
            with self._lock:
                self._proc = None
        if self._halt.is_set():
            return True
        if code == 0:
            if not (self.NOTHING_DONE and last[1].startswith(self.NOTHING_DONE)):
                self.log.info("[%s] %s", self.TAG, last[1])
            return True
        self.log.warning("[%s] the run ended with code %s: %s", self.TAG, code, " ".join(last))
        return False

    def _relay(self, proc: subprocess.Popen) -> Tuple[str, str]:
        """Log what the run says; its last line as ``(level, text)``."""
        last = ("", "")
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            level, _, text = line.partition(" ")
            last = (level, text)
            if level in ("WARNING", "ERROR"):
                self.log.warning("[%s] %s", self.TAG, text)
            else:
                self.log.debug("[%s] %s", self.TAG, text if level == "INFO" else line)
        return last
