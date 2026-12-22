"""Run a client-side view under Node, on the small browser in
``fixtures/client_dom.mjs``, and hand back what the script recorded.

The scripts drive the real modules: press a button, move the clock, hold an
answer back, and read what is on the page. ``page(tmp_path, script)`` returns
the object the script passed to ``report``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
STATIC = HERE.parent / "src" / "animaltracker" / "static"
FIXTURES = HERE / "fixtures"

PRELUDE = """
const base = %s;
const dom = await import(%s);
const { boot, serve, status, asked, requests, hold, settle, tick, fire, click, show,
        $, $$, toasts, button, screen, snapshot, kept, depth } = dom;
const url = dom.at;
const { Archive, clip, clips, PLACES } = await import(%s);
const report = value => console.log('REPORT ' + JSON.stringify(value));
const at = iso => Date.parse(iso) / 1000;
/* What Find shows, in order. */
const tiles = () => $$('.tile').filter(t => !t.hidden);
const wall = () => tiles().map(t => t.getAttribute('aria-label'));
"""


def page(tmp_path: Path, script: str, tz: str = "UTC"):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    prelude = PRELUDE % tuple(json.dumps(u) for u in (
        STATIC.as_uri() + "/",
        (FIXTURES / "client_dom.mjs").as_uri(),
        (FIXTURES / "client_archive.mjs").as_uri(),
    ))
    path = tmp_path / "page.mjs"
    path.write_text(prelude + script)
    run = subprocess.run([node, str(path)], capture_output=True, text=True, timeout=60,
                         env=dict(os.environ, TZ=tz))
    assert run.returncode == 0, run.stderr + run.stdout
    lines = [l for l in run.stdout.splitlines() if l.startswith("REPORT ")]
    assert lines, run.stdout + run.stderr
    return json.loads(lines[-1][len("REPORT "):])
