"""The Live page opened in a background tab, and what it says of a saved clip.

Background (code review, 2026-12-11). The page learned that it was hidden from
``visibilitychange`` alone, and a tab opened in the background never fires it:
every camera streamed and every poll ran behind it. And "Save last 30 s"
promised more than the buffer often holds; the server now says how much it
saved, and the page repeats that.
"""
from __future__ import annotations

import pytest

from client_page import page

LIVE = r"""
const cams = ['cam1', 'cam2'].map(id => ({ id, name: id, online: true, status: 'online', frame_age: 0.1 }));
let saved = { filename: 'manual_cam1_1.mp4', path: 'manual_cam1_1.mp4', seconds: 21.7 };
serve(req => {
  if (req.path === '/api/cameras') return { cameras: cams };
  if (req.path === '/api/monitor') return { cameras: [] };
  if (req.path.indexOf('/save_clip/') === 0) return saved;
  return {};
});
const streams = () => $$('img').filter(i => /^\/stream\//.test(i.src || '')).length;
"""


def test_a_background_tab_streams_and_polls_nothing_until_shown(tmp_path):
    r = page(tmp_path, LIVE + r"""
await show(false);
await boot(base, '/app/live', ['live']);
await tick(30000);
const hidden = { streams: streams(), asked: requests.length };
await show(true);
await tick(1000);
report({ hidden, shown: { streams: streams() > 0, asked: asked('/api/cameras').length > 0 } });
""")
    assert r["hidden"] == {"streams": 0, "asked": 0}
    assert r["shown"] == {"streams": True, "asked": True}


def test_a_visible_tab_starts_at_once(tmp_path):
    r = page(tmp_path, LIVE + r"""
await boot(base, '/app/live', ['live']);
report({ streams: streams() > 0 });
""")
    assert r == {"streams": True}


@pytest.mark.parametrize("seconds, said", [
    ("21.7", "Clip saved from cam1 | The last 22 s · manual_cam1_1.mp4"),
    ("undefined", "Clip saved from cam1 | manual_cam1_1.mp4"),      # an older server
])
def test_a_saved_clip_says_how_much_it_holds(tmp_path, seconds, said):
    r = page(tmp_path, LIVE + "saved.seconds = %s;" % seconds + r"""
await boot(base, '/app/live', ['live']);
const btn = $$('button').filter(b => /^Save/.test(b.textContent))[0];
const label = btn.textContent;
await click(btn);
report({ label, toasts: toasts() });
""")
    assert "30" not in r["label"]
    assert r["toasts"] == [said]
