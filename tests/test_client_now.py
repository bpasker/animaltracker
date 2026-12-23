"""Now: is anybody out there, and is all well? (views/now.js), and the page of
one camera (views/live.js), on the real modules.

The pictures of Now are single snapshots, one at a time; only the camera's own
page holds a stream. Friday 11 December 2026, noon UTC.
"""
from __future__ import annotations

import pytest

from client_page import page

NOW = r"""
const archive = new Archive([clip(at('2026-12-11T03:04:00Z'), 'Raccoon', 'back'), clip(at('2026-12-11T09:00:00Z'), 'Golden dog', 'back', { pet: true }),
  clip(at('2026-12-08T09:00:00Z'), 'Squirrel', 'cam1')]);
const cams = PLACES.map(c => Object.assign({ state: 'live', frame_age: 0.2, snapshot_url: '/snapshot/' + c.id, stream_url: '/stream/' + c.id }, c));
const well = () => ({ system: { disk_percent: 40, memory_percent: 30, recording_disk: { percent: 50 } }, cameras: cams.map(c => ({ id: c.id, status: 'connected', event_active: false })) });
let monitor = well();
const answer_ = req => {
  if (req.path === '/api/cameras') return { cameras: cams, timezone: 'UTC' };
  if (req.path === '/api/monitor') return monitor;
  if (req.path.indexOf('/snapshot/') === 0) return snapshot(false);
  return archive.answer(req);
};
serve(answer_);
const start = async () => {
  const { store } = await import(base + 'core/store.js');
  store.set({ cameras: cams });                                      // the shell polls them
  return boot(base, '/app/now', ['now', 'find', 'visit', 'live']);
};
const says = () => $$('.now__cam').map(c => c.querySelector('b').textContent + ': ' + c.querySelector('span').textContent);
const health = () => $$('.well__say p').map(p => p.textContent);
const pictures = () => requests.filter(r => r.path.indexOf('/snapshot/') === 0);
const headline = () => $('.now .big').textContent;
"""


@pytest.fixture()
def now(tmp_path):
    return lambda script: page(tmp_path, NOW + script)


def test_nobody_is_there_and_all_is_well(now):
    out = now(r"""
      await start(); await tick(100);
      report({ say: headline(), last: $('.now .answer').textContent, link: $('.now .answer a').getAttribute('href') === '/app/clips/' + archive.clips[0].path,
        cams: says(), health: health(), hrefs: $$('.now__cam').map(a => a.getAttribute('href')), shown: $$('.now__cam img').every(i => /^blob:/.test(i.src) && !i.hidden) });
    """)
    assert out["say"] == "Nobody out there"
    # The dog came later; wild is what is asked for.
    assert out["last"] == "The last wild visitor was a raccoon, today at 3:04 AM, in the back." and out["link"]
    assert out["cams"] == ["Front door: Last: a squirrel, Tuesday 9:00 AM", "Back yard: Last: the golden dog, 9:00 AM"]
    assert out["health"] == ["All cameras and disks are well."]
    assert out["hrefs"] == ["/app/live?camera=cam1", "/app/live?camera=back"] and out["shown"]


def test_somebody_is_there(now):
    out = now(r"""
      const app = await start();
      monitor.cameras[1].event_active = true; await tick(3100);
      const one = [headline(), says()[1], app.store.get('chrome').title];
      monitor.cameras[0].event_active = true; await tick(3100);
      report({ one, both: headline() });
    """)
    assert out["one"] == ["Somebody is in the back", "Back yard: Somebody is here", "Somebody is in the back"]
    assert out["both"] == "Somebody is in front and in the back"


def test_a_camera_that_is_down_does_not_look_like_one_that_is_quiet(now):
    out = now(r"""
      const app = await start(); await tick(100);
      const seen = pictures().length;
      cams[1].state = 'down'; cams[1].frame_age = 250; monitor.cameras[1] = { id: 'back', status: 'disconnected', frame_age: 250 };
      app.store.set({ cameras: cams.map(c => Object.assign({}, c)) }); await tick(3100);
      const asked_ = pictures().slice(seen).filter(r => r.path === '/snapshot/back').length;
      const el = $$('.now__cam')[1];
      report({ says: says()[1], grey: el.classList.contains('is-down'), health: health(), label: el.getAttribute('aria-label'), asked: asked_ <= 1 });
    """)
    assert out == {"says": "Back yard: No picture for 4 minutes", "grey": True, "asked": True,
                   "health": ["Back yard has sent no picture for 4 minutes."],
                   "label": "Back yard. No picture for 4 minutes"}


def test_an_old_picture_is_not_shown_as_the_newest(now):
    # The server answers with the last frame it had and marks it.
    out = now(r"""
      let down = false;
      serve(req => (req.path === '/snapshot/back' ? snapshot(down) : answer_(req)));
      await start(); await tick(100);
      const shown = () => $$('.now__cam')[1].querySelector('img').src;
      const before = shown();
      down = true; await tick(2000);
      const marked = [says()[1], shown() === before];
      down = false; await tick(2000);
      report({ marked, again: [says()[1], shown() !== before], kept: kept() });
    """)
    assert out["marked"] == ["Back yard: No picture", True]
    assert out["again"] == ["Back yard: Last: the golden dog, 9:00 AM", True]
    assert out["kept"] <= 3, "the pictures before are let go of"


def test_the_next_picture_is_shown_only_once_it_is_decoded(now):
    # An <img> on the page that gets another src is empty until the new
    # picture is decoded: every camera went dark for a moment, all the time.
    out = now(r"""
      const make = document.createElement.bind(document);
      document.createElement = tag => {
        const el = make(tag);
        if (tag === 'img') el.decode = () => new Promise(r => setTimeout(() => { el.ready = el.src; r(); }, 300));
        return el;
      };
      await start();
      let empty = 0; const seen = new Set();
      for (let i = 0; i < 100; i += 1) {
        await tick(50);
        $$('.now__cam').forEach(c => {
          const all = c.querySelectorAll('img');
          if (all.length !== 1 || c.children[0] !== all[0]) empty += 1;
          else if (all[0].src) { seen.add(all[0].src); if (all[0].ready !== all[0].src) empty += 1; }
        });
      }
      report({ empty, seen: seen.size, says: says(), kept: kept() });
    """)
    assert out["empty"] == 0 and out["seen"] > 4
    assert out["says"][0] == "Front door: Last: a squirrel, Tuesday 9:00 AM"
    assert out["kept"] <= 3


def test_the_pictures_come_one_at_a_time_and_stop_when_nobody_looks(now):
    out = now(r"""
      let open_ = 0, most = 0;
      serve(req => {
        if (req.path.indexOf('/snapshot/') !== 0) return answer_(req);
        open_ += 1; most = Math.max(most, open_);
        return new Promise(r => setTimeout(() => { open_ -= 1; r(snapshot(false)); }, 300));
      });
      const app = await start(); await tick(5000);
      const seen = pictures().length;
      await show(false); await tick(1000);
      const n = requests.length; await tick(60000);
      const hidden = requests.length - n;
      await show(true); await tick(1000);
      const back = requests.length > n;
      app.router.navigate('/app/find'); await tick(1000);
      const m = pictures().length; await tick(20000);
      report({ most, seen: seen > 4, hidden, back, left: pictures().length - m, kept: kept(), wide: pictures()[0].url || pictures()[0].path });
    """)
    assert out["most"] == 1 and out["seen"] and out["back"]
    assert out["hidden"] == 0 and out["left"] == 0 and out["kept"] == 0


def test_a_picture_that_never_comes_does_not_hold_up_the_others(now):
    out = now(r"""
      serve(req => (req.path === '/snapshot/cam1' ? hold() : answer_(req)));
      await start(); await tick(100);
      const before = pictures().length;
      await tick(9000);
      report({ before, after: pictures().filter(r => r.path === '/snapshot/back').length > 0, says: says() });
    """)
    assert out["before"] == 1 and out["after"]
    assert out["says"][0] == "Front door: No picture"


def test_a_server_that_does_not_answer_is_not_a_quiet_yard(now):
    out = now(r"""
      const app = await start(); await tick(100);
      serve(() => { throw new TypeError('Failed to fetch'); });
      await tick(7000);
      const down = [headline(), health()];
      serve(answer_); await tick(7000);
      const up = [headline(), health()];
      serve(req => (req.path === '/api/monitor' ? status(500, { error: 'nvidia-smi hangs' }) : answer_(req)));
      await tick(7000);
      report({ down, up, half: [headline(), health()[0].slice(0, 41)] });
    """)
    assert out["down"][0] == "Now" and out["down"][1][0].startswith("No answer from ")
    assert out["up"] == ["Nobody out there", ["All cameras and disks are well."]]
    assert out["half"] == ["Now", "The server does not say how it is doing. "]


# --- one camera -----------------------------------------------------------------

LIVE = NOW + r"""
let saved = { filename: 'manual_cam1_1.mp4', path: 'cam1/2026/12/11/1_manual.mp4', seconds: 21.7 };
serve(req => (req.path.indexOf('/save_clip/') === 0 ? saved : answer_(req)));
const streams = () => $$('img').filter(i => /^\/stream\//.test(i.src || '')).map(i => i.src.split('?')[0]);
const open = camera => boot(base, '/app/live?camera=' + camera, ['live', 'now', 'visit']);
"""


def test_a_camera_s_page_streams_that_camera_and_lets_go_of_it(tmp_path):
    out = page(tmp_path, LIVE + r"""
      const app = await open('back'); await tick(100);
      const one = [streams(), $('.cam__words .big').textContent, app.store.get('chrome').title];
      app.router.navigate('/app/live?camera=cam1'); await tick(100);
      const other = streams();
      app.router.navigate('/app/now'); await tick(100);
      report({ one, other, left: streams() });
    """)
    assert out["one"] == [["/stream/back"], "Back yard", "Back yard"]
    assert out["other"] == ["/stream/cam1"] and out["left"] == []


def test_every_stream_that_is_left_is_closed_at_the_server(tmp_path):
    """Safari goes on loading a stream whatever becomes of its picture, and
    allows six connections: four minutes on this page and the app stood still."""
    out = page(tmp_path, LIVE + r"""
      const opened = new Set();
      const look = () => $$('img').map(i => i.src || '').filter(u => /^\/stream\//.test(u)).forEach(u => opened.add(u.split('viewer=')[1]));
      const closed = () => asked('/stream/close').map(r => r.query.viewer);
      const app = await open('back');
      for (let i = 0; i < 200; i++) { await tick(1000); look(); }    // it checks its socket now and then
      const watching = opened.size - closed().length;
      app.router.navigate('/app/live?camera=cam1'); await tick(100); look();
      await show(false); await tick(100);
      const hidden = [opened.size - closed().length, streams().length];
      await show(true); await tick(100); look();
      app.router.navigate('/app/now'); await tick(100);
      report({ watching, hidden, many: opened.size > 5, all: [...opened].join() === closed().join() });
    """)
    assert out == {"watching": 1, "hidden": [0, 0], "many": True, "all": True}


def test_a_background_tab_streams_and_polls_nothing_until_shown(tmp_path):
    # A tab opened in the background never fires visibilitychange.
    out = page(tmp_path, LIVE + r"""
      await show(false);
      await open('back'); await tick(30000);
      const hidden = { streams: streams().length, asked: requests.filter(r => r.path !== '/api/visits').length };
      await show(true); await tick(1000);
      report({ hidden, shown: { streams: streams().length, asked: asked('/api/cameras').length > 0 } });
    """)
    assert out == {"hidden": {"streams": 0, "asked": 0}, "shown": {"streams": 1, "asked": True}}


@pytest.mark.parametrize("seconds, said", [
    ("21.7", "Clip saved from Back yard | The last 22 seconds."),
    ("undefined", "Clip saved from Back yard"),      # an older server
])
def test_a_saved_clip_says_how_much_it_holds_and_can_be_seen(tmp_path, seconds, said):
    out = page(tmp_path, LIVE + "saved.seconds = %s;" % seconds + r"""
      await open('back'); await tick(100);
      const btn = $$('button').find(b => /^Save/.test(b.textContent));
      const label = btn.textContent;
      await click(btn);
      const told = toasts();
      await click(button('Show it')); await tick(50);
      report({ label, told, url: url() });
    """)
    assert "30" not in out["label"], "the buffer often holds less"
    assert out["told"] == [said] and out["url"] == "/app/clips/cam1/2026/12/11/1_manual.mp4"


def test_a_camera_there_is_not_and_a_server_that_does_not_answer(tmp_path):
    out = page(tmp_path, LIVE + r"""
      const app = await open('cam9'); await tick(100);
      const none = $('.cam__words p').textContent;
      app.router.navigate('/app/now'); await tick(50);
      serve(() => { throw new TypeError('Failed to fetch'); });
      app.store.set({ cameras: [] });
      app.router.navigate('/app/live?camera=back'); await tick(100);
      const down = $('.cam__words p').textContent;
      serve(answer_);
      await click(button('Try again')); await tick(100);
      report({ none, down, up: streams() });
    """)
    assert out["none"] == "There is no camera “cam9”."
    assert out["down"].startswith("No answer from ")
    assert out["up"] == ["/stream/back"]
