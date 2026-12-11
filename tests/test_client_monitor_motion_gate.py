"""The motion gate's note in a camera's row on the Monitor.

Observing, the gate counts the skipped frames that held a detection in two
heaps: "missed", which its next check did not find either (the number that
must stay at zero before the gate goes on), and "late", which its next check
did find a few seconds on and cost nothing. The note says both, so a late
sighting is not read as a reason to keep the gate off.
"""
from __future__ import annotations

import pytest

from client_dom import run_client

SETUP = r"""
  const camera = summary => ({
    id: 'jessDahuaBack', name: 'Jess Dahua Back Yard', location: 'Back Yard', status: 'connected',
    detect_enabled: true,
    detection: { window_s: 10, capture_fps: 30, checked_fps: 3.7, busy_fps: 0, blurry_fps: 0,
                 settling_fps: 0, no_motion_fps: 0, frame_age_ms: 130 },
    motion_gate: { mode: 'observe', summary },
  });
  const reading = summary => ({ json: {
    timestamp: '2026-12-11T13:04:28-06:00', timezone: 'America/Chicago',
    cameras: [camera(summary)],
    system: { cpu_percent: 10, memory_percent: 20, memory_used_gb: 8, memory_total_gb: 64,
              disk_percent: 30, disk_used_gb: 90, disk_total_gb: 298 },
    capacity: { window_s: 60, busy_pct: 40, live_pct: 40, analysis_pct: 0, live_ms_avg: 102,
                available: true, analysis_waiting: 0 },
    detector: { backend: 'megadetector' } } });
  const row = () => document.querySelector('main').textContent;
"""


@pytest.fixture()
def run(tmp_path):
    return lambda script: run_client(tmp_path, SETUP + script)


def note(run, summary: str) -> str:
    out = run(r"""
      server.get['/api/monitor'] = () => reading(%s);
      await startApp('/app/monitor');
      report({ text: row() });
    """ % summary)
    return out["text"]


def test_late_sightings_are_named_apart_from_missed_ones(run):
    text = note(run, "{ frames: 220, skip_pct: 94, missed: 0, late: 3 }")
    assert "motion gate would skip 94%, none with a detection missed, 3 seen a few seconds late" in text


def test_missed_ones_are_counted(run):
    text = note(run, "{ frames: 220, skip_pct: 61, missed: 5, late: 0 }")
    assert "motion gate would skip 61%, 5 with a detection missed" in text
    assert "late" not in text.split("motion gate")[1].split("Species")[0]


def test_a_summary_from_before_late_was_counted_still_reads(run):
    text = note(run, "{ frames: 220, skip_pct: 95, missed: 0 }")
    assert "motion gate would skip 95%, none with a detection missed" in text
