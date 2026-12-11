"""The clip page, on the real module: its neighbours, its player, its log, and
a reanalysis whose connection drops.

Background (code review, 2026-12-11). The page downloaded 500 clips to find the
two beside it. A phone that locked during a reanalysis lost the request, and
the page called that a failure while the server carried on. Pausing before the
first frame was reported as blocked playback. The log panel read keys the
server does not write, and fetched the whole sidecar every two seconds of a
job. Times were shown in UTC, and an arrow key in the key-frame strip also
moved the video.
"""
from __future__ import annotations

from client_page import page

OPEN = r"""
const archive = new Archive(clips(5, at('2026-12-11T11:00:00Z')));
const me = archive.clips[2].path;
let wrap = (req, answer) => answer;
serve(req => wrap(req, archive.answer(req)));
"""


def test_previous_and_next_come_from_the_neighbours_call(tmp_path):
    r = page(tmp_path, OPEN + r"""
const { router } = await boot(base, '/app/clips/' + me + '?cameras=cam1&species=deer', ['detail']);
const call = asked('/api/recordings/neighbors')[0];
const out = { query: call && call.query, lists: asked('/api/recordings').length,
              me, position: $$('*').filter(x => !x.children.length && /^\d+ of \d+$/.test(x.textContent)).map(x => x.textContent) };
const arrow = which => $$('button').filter(b => (b.getAttribute('aria-label') || '').indexOf(which + ' clip') === 0)[0];
out.enabled = [arrow('Previous').disabled, arrow('Next').disabled];
await click(arrow('Next'));
out.next = router.current.path;
out.want = '/clips/' + archive.clips[3].path;
report(out);
""")
    assert r["query"] == {"path": r["me"], "camera": "cam1", "species": "deer"}
    assert r["lists"] == 0
    assert r["position"] == ["3 of 5"]
    assert r["enabled"] == [False, False]
    assert r["next"] == r["want"]


def test_the_page_works_without_the_neighbours_call(tmp_path):
    """An older server has no such call; a failing one is said, once."""
    for answer, said in (("status(404, { error: 'no' })", []),
                         ("status(500, { error: 'no' })", ["Could not load the previous and next clips"])):
        r = page(tmp_path, OPEN + r"""
wrap = (req, answer) => (req.path === '/api/recordings/neighbors' ? %s : answer);
await boot(base, '/app/clips/' + me, ['detail']);
const arrow = which => $$('button').filter(b => (b.getAttribute('aria-label') || '').indexOf(which + ' clip') === 0)[0];
fire(document.body, 'keydown', { key: 'k' });
report({ video: $$('video').length, off: [arrow('Previous').disabled, arrow('Next').disabled],
         toasts: toasts().map(t => t.split(' | ')[0]) });
""" % answer)
        assert r == {"video": 1, "off": [True, True], "toasts": said}


def test_a_clip_outside_the_results_has_no_neighbours(tmp_path):
    r = page(tmp_path, OPEN + r"""
await boot(base, '/app/clips/' + me + '?species=fox', ['detail']);
fire(document.body, 'keydown', { key: 'k' });
report({ said: $('[role="status"]').textContent, toasts: toasts() });
""")
    assert "not among these results" in r["said"]
    assert r["toasts"] == [], "k said it was the last clip of a set it is not in"


def test_pausing_before_the_first_frame_is_not_an_error(tmp_path):
    r = page(tmp_path, OPEN + r"""
const { router } = await boot(base, '/app/clips/' + me, ['detail']);
const errors = [];
process.on('unhandledRejection', e => errors.push(String(e)));
const fail = async (name) => {
  const video = $('video');
  const e = new Error(name); e.name = name;
  video.plays[video.plays.length - 1].reject(e);
  await settle();
};
const out = {};
fire(document.body, 'keydown', { key: ' ' });
fire(document.body, 'keydown', { key: ' ' });
await fail('AbortError');
out.paused = toasts();
fire(document.body, 'keydown', { key: ' ' });
await fail('NotAllowedError');
out.blocked = toasts().length;
await tick(7000);
$('video').paused = true;
fire(document.body, 'keydown', { key: ' ' });
const play = $('video').plays.pop();
router.register('/live', { mount() {}, unmount() {} });
router.go('/live');
play.reject(new Error('gone'));
await settle();
report(Object.assign(out, { left: toasts(), errors }));
""")
    assert r["paused"] == []
    assert r["blocked"] == 1
    assert r["left"] == []
    assert r["errors"] == []


def test_an_arrow_key_used_by_the_key_frames_leaves_the_video_alone(tmp_path):
    r = page(tmp_path, OPEN + r"""
wrap = (req, answer) => (req.path.indexOf('/api/clip/') === 0 ? Object.assign({}, answer, {
  thumbnails: [1, 2].map(i => ({ url: '/t' + i + '.jpg', species: 'deer', track_id: i, start_frame: i * 30, end_frame: i * 45 }))
}) : answer);
await boot(base, '/app/clips/' + me, ['detail']);
const video = $('video');
video.duration = 60; video.currentTime = 20;
const frames = $$('.keystrip__frame');
frames[0].focus();
const ev = fire(frames[0], 'keydown', { key: 'ArrowRight' });
const strip = { frames: frames.length, moved: document.activeElement === frames[1], time: video.currentTime };
fire(document.body, 'keydown', { key: 'ArrowRight' });
report({ strip, page: video.currentTime });
""")
    assert r["strip"] == {"frames": 2, "moved": True, "time": 20}
    assert r["page"] == 25


# --- the processing log ------------------------------------------------------

LOG = r"""
const log = {
  video: { width: 1280, height: 720, fps: 20, total_frames: 400 },
  analysis_summary: { frames_analyzed: 40, frames_with_detections: 12, frames_with_no_animal: 27, frames_filtered_other: 1 },
  tracking_summary: { tracks: [] },
  log_entries: [
    { frame_idx: 0, event: 'detector_filtered', species: '', confidence: 0, reason: 'no_animal_detected' },
    { frame_idx: 50, event: 'tracked', species: 'fox', confidence: 0.81, track_id: 3 },
    { frame_idx: 60, event: 'detector_filtered', species: 'person', confidence: 0.9, reason: 'non_animal: person' },
    { frame_idx: -1, event: 'track_consolidated', species: 'fox', confidence: 0.81, track_id: 3, reason: 'Selected from 1 candidates' }
  ],
  ptz_decisions: [{ timestamp: at('2026-12-11T11:00:05Z'), event: 'mode_change', mode: 'tracking', details: { to: 'tracking' } }]
};
let reads = 0;
wrap = (req, answer) => {
  if (req.path.indexOf('/recordings/log/') === 0) { reads++; return { exists: true, data: log }; }
  return answer;
};
const rows = () => $$('.logrow').map(r => [r.querySelector('.logrow__ts').textContent, r.querySelector('.logrow__msg').textContent]);
"""


def test_the_log_panel_shows_what_the_server_wrote(tmp_path):
    r = page(tmp_path, OPEN + LOG + r"""
await boot(base, '/app/clips/' + me, ['detail']);
const closed = rows().length;
await click(button('Processing log'));
const open = rows();
log.log_entries = Array.from({ length: 5000 }, (x, i) => ({ frame_idx: i, event: 'tracked', species: 'fox', confidence: 0.5, track_id: 1 }));
await click(button('Processing log'));
const { router } = await import(base + 'core/router.js');
router.navigate('/app/clips/' + archive.clips[1].path);
await settle();
await click(button('Processing log'));
const long = rows();
report({ closed, open, n: long.length, last: long[long.length - 1][1] });
""")
    assert r["closed"] == 0, "rows were built for a panel nobody opened"
    assert ["2.5 s", "tracked · track 3 · fox · 81%"] in r["open"]
    assert ["3.0 s", "detector filtered · person · 90% · non_animal: person"] in r["open"]
    assert ["clip", "track consolidated · track 3 · fox · 81% · Selected from 1 candidates"] in r["open"]
    assert ["11:00:05 AM", 'PTZ mode change · tracking · {"to":"tracking"}'] in r["open"]
    assert ["summary", "40 frames analyzed · 12 with detections · 27 with no animal · 1 filtered"] in r["open"]
    assert not [x for x in r["open"] if "no_animal_detected" in x[1]]
    assert r["n"] < 250
    assert "Copy JSON has them all" in r["last"]


def test_the_log_is_read_once_when_a_job_ends(tmp_path):
    r = page(tmp_path, OPEN + LOG + r"""
let running = true;
const base_wrap = wrap;
wrap = (req, answer) => (req.path.indexOf('/api/clip/') === 0
  ? Object.assign({}, answer, { reprocessing: running }) : base_wrap(req, answer));
await boot(base, '/app/clips/' + me, ['detail']);
const opened = reads;
await tick(60000);
const during = reads - opened;
running = false;
await tick(10000);
report({ opened, during, after: reads - opened });
""")
    assert r == {"opened": 1, "during": 0, "after": 1}


def test_times_of_this_page_are_local(tmp_path):
    """The clock here is 12:00 UTC, 6:00 in the camera's zone."""
    r = page(tmp_path, OPEN + LOG + r"""
const answer = hold();
const base_wrap = wrap;
wrap = (req, a) => (req.path === '/recordings/reprocess' ? answer : base_wrap(req, a));
await boot(base, '/app/clips/' + me, ['detail']);
await click(button('Processing log'));
await click(button('Reanalyze'));
const mine = rows().filter(r => /requested from this browser/.test(r[1])).map(r => r[0]);
answer.give(status(409, { error: 'Already processing.' }));
await settle();
report({ mine, text: document.body.textContent.match(/started [^)]*/)[0] });
""", tz="America/Chicago")
    assert r["mine"] == ["6:00:00 AM"]
    assert r["text"] == "started 6:00 AM"


# --- a reanalysis whose connection drops --------------------------------------

LOST = OPEN + r"""
let state = 'idle';                              // what the server is doing
let fail;
const gone = new Promise((resolve, reject) => { fail = () => reject(new TypeError('Load failed')); });
wrap = (req, answer) => {
  if (req.path === '/recordings/reprocess') { return gone; }
  if (req.path.indexOf('/api/clip/') === 0) return Object.assign({}, answer, { reprocessing: state === 'running' });
  return answer;
};
await boot(base, '/app/clips/' + me, ['detail']);
await click(button('Reanalyze'));
const titles = () => toasts().map(t => t.split(' | ')[0]);
"""


def test_a_dropped_connection_does_not_end_the_reanalysis(tmp_path):
    r = page(tmp_path, LOST + r"""
state = 'running';
await tick(3000);
fail();
await settle();
const dropped = { toasts: titles(), busy: button('Reanalyze').disabled };
await tick(30000);
const later = { toasts: titles(), busy: button('Reanalyze').disabled,
                said: /already running/.test(document.body.textContent) };
state = 'idle';
await tick(3000);
report({ dropped, later, ended: { toasts: titles(), busy: button('Reanalyze').disabled } });
""")
    assert r["dropped"] == {"toasts": ["Reanalyzing deer"], "busy": True}
    assert r["later"] == {"toasts": ["Reanalyzing deer"], "busy": True, "said": False}
    assert r["ended"] == {"toasts": ["Reanalysis ended"], "busy": False}


def test_a_reanalysis_the_server_never_took_up_can_be_tried_again(tmp_path):
    r = page(tmp_path, LOST + r"""
fail();
await settle();
await tick(3000);
const out = { toasts: titles(), busy: button('Reanalyze').disabled };
await click(button('Retry'));
report(Object.assign(out, { sent: asked('/recordings/reprocess').length }));
""")
    assert r["toasts"] == ["Could not confirm the reanalysis"]
    assert r["busy"] is False
    assert r["sent"] == 2
