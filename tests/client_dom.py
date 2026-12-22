"""Run the client's real modules under Node against ``js/minidom.mjs``.

Not a test module: the ``test_client_*`` files that need a page import it.
``run_client`` writes the script to a temporary file with the helpers below in
scope, runs it, and returns what the script passed to ``report()``.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import yaml

from animaltracker import configstore

STATIC = Path(__file__).resolve().parents[1] / "src" / "animaltracker" / "static"
MINIDOM = Path(__file__).resolve().parent / "js" / "minidom.mjs"

PREAMBLE = r"""
import { readFileSync } from 'node:fs';
import { tick, settle, sleep, server, asked, openAt, setHidden, type, press, choose, tickBox,
  byText, toasts, report } from %(minidom)s;

const DATA = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const copy = v => JSON.parse(JSON.stringify(v));
const load = name => import(%(static)s + '/' + name);

/* The whole app, at a URL: the shell is what moves focus and polls. */
async function startApp(url) {
  const root = document.createElement('div');
  root.id = 'app';
  document.body.appendChild(root);
  openAt(url);
  server.get['/api/cameras'] = server.get['/api/cameras'] || (() => ({ json: { cameras: [], timezone: 'UTC', process: 'one' } }));
  server.get['/api/monitor'] = server.get['/api/monitor'] || (() => ({ json: { system: {}, cameras: [] } }));
  server.get['/api/visits'] = server.get['/api/visits'] || (() => ({ json: { visits: [], cameras: [], names: [], pets: {}, timezone: 'UTC' } }));
  server.get['/api/logs'] = server.get['/api/logs'] || (() => ({ json: { logs: [] } }));
  await load('app.js');
  await tick(400);
}

/* A settings field by the words of its label. */
const field = label => {
  const at = document.querySelectorAll('.field__label').find(n => n.textContent.startsWith(label));
  return at ? at.closest('.field') : null;
};
const box = label => field(label).querySelector('input');
const section = async id => { document.querySelector('[data-section="' + id + '"]').click(); await tick(50); };
const unsaved = () => {
  const bar = document.querySelector('.selbar__count');
  return bar ? parseInt(bar.textContent, 10) : 0;
};
const button = (words, root) => byText('button', words, root);

/* The service as the settings page sees it: GET hands out the file, POST
   merges the payload into it. */
const file = { now: DATA.config ? copy(DATA.config) : null };
function merge(into, from) {
  for (const k of Object.keys(from)) {
    const v = from[k];
    if (v && typeof v === 'object' && !Array.isArray(v) && into[k] && typeof into[k] === 'object') merge(into[k], v);
    else into[k] = v;
  }
  return into;
}
function saveToFile(body) {
  merge(file.now.general, copy(body.general));
  file.now.cameras = body.cameras.map(c => merge(
    file.now.cameras.find(x => x.id === c.id) || { runtime: { running: false }, recent_detections: {} }, copy(c)));
  return { json: { status: 'saved', restart: file.now.restart, applied_live: [] } };
}
if (file.now) {
  server.get['/api/config'] = () => ({ json: copy(file.now) });
  server.post['/api/config'] = (url, body) => saveToFile(body);
}
"""


def config_payload(tmp_path: Path, general: Optional[Dict[str, Any]] = None,
                   cameras: Optional[List[Dict[str, Any]]] = None,
                   recent: Optional[Dict[str, Dict[str, int]]] = None) -> Dict[str, Any]:
    """What GET /api/config answers for a small configuration."""
    raw = {
        "general": {
            "storage_root": "storage", "logs_root": "logs",
            "notification": {"pushover_app_token_env": "PUSHOVER_APP_TOKEN",
                             "pushover_user_key_env": "PUSHOVER_USER_KEY"},
            **(general or {}),
        },
        "cameras": cameras or [
            {"id": "cam1", "name": "Front", "rtsp": {"uri": "rtsp://10.0.0.1/a"}},
            {"id": "cam2", "name": "Back", "rtsp": {"uri": "rtsp://10.0.0.2/a"}},
        ],
    }
    path = tmp_path / "cameras.yml"
    path.write_text(yaml.safe_dump(raw))
    running = configstore.validate(configstore.load_raw(path))
    payload = configstore.describe(path, running, {c["id"]: None for c in raw["cameras"]},
                                   lambda cid: {"running": True, "state": "live"}, recent)
    payload["restart"] = {"required": False, "reasons": [], "supported": True, "unit": "animaltracker"}
    payload["unapplied"] = {"count": 0, "keys": []}
    return json.loads(json.dumps(payload))


def run_client(tmp_path: Path, script: str, **data: Any) -> Any:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "data.json").write_text(json.dumps(data))
    harness = tmp_path / "harness.mjs"
    harness.write_text(PREAMBLE % {
        "minidom": json.dumps(MINIDOM.as_uri()), "static": json.dumps(STATIC.as_uri()),
    } + script)
    out = subprocess.run([node, str(harness), str(tmp_path / "data.json")],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-4000:]
    assert "failed" not in out.stderr, out.stderr[-4000:]   # router / store / toast log what they swallow
    return json.loads(out.stdout.strip().splitlines()[-1])
