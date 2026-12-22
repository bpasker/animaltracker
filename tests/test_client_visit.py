"""The page of one visit (views/visit.js), on the real module.

It opens at once from the list in the page, plays from just before the animal,
and goes along when its clip is renamed: an analysis that ends, or somebody who
says who it is. Friday 11 December 2026, noon UTC.
"""
from __future__ import annotations

import pytest

from client_page import page

VISIT = r"""
const day = d => new Date(Date.parse('2026-12-11T00:00:00Z') - d * 864e5).toISOString().slice(0, 10);
const deer = [1, 2, 3, 4].map(d => clip(at(day(d) + 'T22:10:00Z'), 'Deer', 'back'));
const coons = ['03:00', '03:04'].map(t => clip(at(day(0) + 'T' + t + ':00Z'), 'Raccoon', 'back', { visit: 'r' }));
const archive = new Archive(deer.concat(coons, clip(at(day(2) + 'T18:00:00Z'), 'Golden dog', 'back', { pet: true })));
serve(req => archive.answer(req));
const pathOf = c => '/app/clips/' + c.path;
const open = (c, q) => boot(base, pathOf(c) + (q || ''), ['visit', 'find', 'now']);
const video = () => $('.stage__video');
/** The header of the file has come: 60 seconds. */
const loaded = async () => { const v = video(); v.duration = 60; v.readyState = 4; fire(v, 'loadedmetadata'); fire(v, 'seeked'); await settle(); return v; };
const acts = () => $$('.visit__acts .link').map(b => b.textContent);
const stands = () => [$('.visit .big').textContent, $('.visit__when').textContent];
const key = async (k, more) => { fire(document.body, 'keydown', Object.assign({ key: k }, more)); await tick(50); };
"""


@pytest.fixture()
def visit(tmp_path):
    return lambda script: page(tmp_path, VISIT + script)


def test_the_words_are_there_before_the_clip_has_answered(visit):
    out = visit(r"""
      const slow = hold();
      serve(req => (req.path.indexOf('/api/clip/') === 0 ? slow : archive.answer(req)));
      await open(coons[0]);
      const early = [stands(), $('.visit__known').textContent, $('.visit__clips').textContent, acts()];
      slow.give(archive.clip(coons[0].path)); await settle();
      report({ early, later: stands(), src: video().getAttribute('src') === '/clips/' + coons[0].path });
    """)
    names, known, clips, acts = out["early"]
    assert names == ["Raccoon", "Today, 3:00 AM, in the back"] == out["later"]
    assert known == "The only one in 5 days" and clips.startswith("One visit, 2 clips: 3:00 AM 3:04 AM")
    assert "Save the video" in acts and "Not a raccoon?" in acts
    assert out["src"]


def test_it_plays_from_just_before_the_animal_to_just_after(visit):
    out = visit(r"""
      await open(deer[0]);
      const before = video().currentTime;                            // nothing to go to before the header
      const v = await loaded();
      const start = v.currentTime, playing = !v.paused;
      v.currentTime = 22.5; fire(v, 'timeupdate');
      const round = v.currentTime;
      await key('ArrowRight'); await key('ArrowRight'); await key('ArrowRight');       // 5 s each, past the animal
      const gone = v.currentTime;
      v.currentTime = 40; fire(v, 'timeupdate');
      report({ before, start, playing, round, gone, free: v.currentTime });
    """)
    assert out == {"before": 0, "start": 10.5, "playing": True, "round": 10.5, "gone": 25.5, "free": 40}


def test_the_page_stays_where_somebody_put_it_when_late_answers_come(visit):
    out = visit(r"""
      archive.busy[deer[0].path] = true;                             // asked again every three seconds
      await open(deer[0]);
      const v = await loaded();
      await key(' ');                                                // stopped
      await key('ArrowLeft');
      const put = [v.currentTime, v.paused];
      await tick(7000);
      archive.busy[deer[0].path] = false; await tick(7000);
      report({ put, after: [v.currentTime, v.paused], asked: asked('/api/clip/' + deer[0].path).length });
    """)
    assert out["put"] == out["after"] == [5.5, True]
    assert out["asked"] >= 3


def test_a_phone_that_does_not_let_it_start_waits_for_a_tap(visit):
    out = visit(r"""
      await open(deer[0]);
      const v = await loaded();
      v.pause(); v.plays[v.plays.length - 1].reject(Object.assign(new Error('no'), { name: 'NotAllowedError' })); await settle();
      const n = v.plays.length;
      const waits = $('.visit__play').getAttribute('aria-label');
      await click($('.visit__play'));
      report({ waits, note: $('.stage__note').hidden, again: v.plays.length - n, playing: !v.paused });
    """)
    assert out == {"waits": "Play", "note": True, "again": 1, "playing": True}


def test_a_video_that_stops_coming_says_so_and_goes_on_from_there(visit):
    out = visit(r"""
      await open(deer[0]);
      const v = await loaded();
      v.currentTime = 14; v.pause(); v.error = { code: 2 }; fire(v, 'error');
      const said = $('.stage__note').textContent;
      let reloaded = 0; v.load = () => { reloaded += 1; v.currentTime = 0; v.duration = NaN; };
      await click($('.stage')); await loaded(); fire(v, 'playing');
      report({ said, reloaded, at: v.currentTime, note: $('.stage__note').hidden });
    """)
    assert out == {"said": "The video stopped coming. Tap to try again.", "reloaded": 1, "at": 14, "note": True}


def test_earlier_and_later_stay_in_the_question_and_do_not_pile_up(visit):
    out = visit(r"""
      const app = await boot(base, '/app/find?who=Deer&when=week', ['visit', 'find']);
      await click(tiles()[1]); await tick(50);
      const first = url();
      const there = acts().slice(0, 2);
      await click(button('Earlier')); await tick(50);
      const second = url();
      await key('k'); await key('k');
      const newest = [url(), !!button('Later')];
      const back = depth();
      await click(button('Back')); await tick(300);
      report({ first, there, second, newest, back, found: url() });
    """)
    q = "?who=Deer&when=week"
    assert out["first"].endswith("_deer.mp4" + q) and "/12/09/" in out["first"]
    assert out["there"] == ["Earlier", "Later"]
    assert "/12/08/" in out["second"] and out["second"].endswith(q)
    assert "/12/10/" in out["newest"][0] and out["newest"][1] is False
    assert out["back"] == 1 and out["found"] == "/app/find" + q


def test_a_link_from_an_alert_goes_back_to_find(visit):
    out = visit(r"""
      await open(deer[0]);
      await click(button('Back')); await tick(300);
      report(url());
    """)
    assert out == "/app/find"


# --- renamed, being analysed, gone ------------------------------------------------

def test_an_old_name_leads_to_the_clip(visit):
    # The link in an alert, after another analysis or a hand gave another name.
    out = visit(r"""
      const old = pathOf(deer[0]);
      archive.rename(deer[0].path, 'Coyote');
      await boot(base, old, ['visit']); await tick(100);
      report([url() === pathOf(deer[0]), stands()[0], depth()]);
    """)
    assert out == [True, "Coyote", 0]


def test_the_page_goes_along_when_the_analysis_ends(visit):
    out = visit(r"""
      const c = deer[0]; c.who = 'Animal'; c.analysis = 'running';
      await open(c);
      const during = [stands()[0], $('.visit__state').textContent, acts()];
      c.analysis = undefined; archive.rename(c.path, 'Raccoon');
      await tick(4000);
      report({ during, after: [stands()[0], $('.visit__state').hidden, url() === pathOf(c)], depth: depth() });
    """)
    name, state, acts = out["during"]
    assert name == "Analyzing…" and state.startswith("It is being analyzed right now.")
    assert not any("Not a" in a or "Who" in a for a in acts), "its name is still being made"
    assert out["after"] == ["Raccoon", True, True] and out["depth"] == 0


def test_a_clip_that_is_gone_says_so_and_offers_nothing(visit):
    out = visit(r"""
      const old = deer[0]; archive.drop(old.path);
      await open(old); await tick(50);
      const gone = [stands()[0], $('.visit__state').textContent, $('.visit__acts').hidden, video().paused, $$('.toast').length];
      await click(button('Back')); await tick(300);
      report({ gone, back: url() });
    """)
    assert out["gone"] == ["Gone", "This clip is no longer there. Somebody may have deleted it, or the cleanup did.", True, True, 0]
    assert out["back"] == "/app/find"


def test_no_answer_for_the_clip_can_be_asked_for_again(visit):
    out = visit(r"""
      let up = false;
      serve(req => (req.path.indexOf('/api/clip/') === 0 && !up ? status(500, { error: 'Archive offline' }) : archive.answer(req)));
      await open(deer[0]);
      const said = [$('.visit__state').textContent, acts()];
      up = true;
      await click(button('Try again')); await tick(50);
      report({ said, state: $('.visit__state').hidden, acts: acts() });
    """)
    # The list of visits had come: who it was and how to go on stay there.
    assert out["said"][0].startswith("Could not get this clip.")
    assert out["said"][1] == ["Earlier", "Try again", "Save the video", "Not a deer?"]
    assert out["state"] and out["acts"] == ["Earlier", "Save the video", "Not a deer?"]


def test_without_any_answer_the_page_still_has_a_button(visit):
    out = visit(r"""
      let up = false;
      serve(req => { if (!up) return status(500, { error: 'Archive offline' }); return archive.answer(req); });
      await open(deer[0]);
      const said = [stands()[0], $('.visit__state').textContent.slice(0, 24), acts()];
      up = true;
      await click(button('Try again')); await tick(50);
      report({ said, after: [stands(), $('.visit__state').hidden] });
    """)
    assert out["said"] == ["No answer", "Could not get this clip.", ["Try again"]]
    assert out["after"] == [["Deer", "Yesterday, 10:10 PM, in the back"], True]


# --- who is it, deleting ------------------------------------------------------------

def test_a_wrong_name_is_put_right_and_the_visit_s_other_clip_with_it(visit):
    out = visit(r"""
      await open(coons[0]);
      await click(button('Not a raccoon?')); await tick(400);
      const names = $$('.choose__pick').map(b => b.textContent);
      await click($$('.choose__pick').find(b => b.textContent === 'Bobcat')); await tick(100);
      const one = { name: stands()[0], url: url() === pathOf(coons[0]), toasts: toasts(), depth: depth(), other: coons[1].who };
      await click(button('Name it too')); await tick(100);
      report({ names, one, other: coons[1].who, sent: asked('/recordings/name').map(r => [r.body.animal, r.body.path.split('_')[1]]) });
    """)
    assert out["names"][0] == "Golden dog", "the camera's own dog comes first"
    assert out["names"][1] == "Deer", "then who comes there most" and "Raccoon" not in out["names"]
    assert out["one"] == {"name": "Bobcat", "url": True, "toasts": ["Now a bobcat | The visit has 1 more clip."], "depth": 0, "other": "Raccoon"}
    assert out["other"] == "Bobcat"
    assert out["sent"] == [["Bobcat", "raccoon.mp4"], ["Bobcat", "raccoon.mp4"]]


def test_a_name_given_by_hand_can_be_taken_back(visit):
    out = visit(r"""
      archive.detail[deer[0].path] = { named: { was: 'Deer' } };
      await open(deer[0]);
      await click(button('Not a deer?')); await tick(400);
      const first = $$('.choose__pick')[0].textContent;
      await click($$('.choose__pick')[0]); await tick(100);
      report([first, asked('/recordings/name')[0].body.animal]);
    """)
    assert out == ["What the analysis said", None]


def test_a_name_the_server_refuses_changes_nothing_and_says_why(visit):
    out = visit(r"""
      serve(req => (req.path === '/recordings/name' ? status(409, { error: 'The clip is being analyzed' }) : archive.answer(req)));
      await open(deer[0]);
      await click(button('Not a deer?')); await tick(400);
      await click($$('.choose__pick')[1]); await tick(100);
      report([stands()[0], toasts(), !!button('Retry')]);
    """)
    assert out == ["Deer", ["Could not change the name | The clip is being analyzed"], False]


def test_deleting_one_clip_goes_on_to_the_visit_s_other_one(visit):
    out = visit(r"""
      await boot(base, '/app/find', ['visit', 'find']);
      await click(tiles().find(t => /Raccoon/.test(t.getAttribute('aria-label')))); await tick(50);
      const more = $('.more'); more.open = true; fire(more, 'toggle'); await tick(50);
      const offers = $$('.more .link--danger').map(b => b.textContent);
      const here = url();
      await click(button('Delete this clip')); await tick(50);
      const next = [url() !== here && /raccoon/.test(url()), $('.visit__clips').hidden, toasts()];
      const again = $('.more'); again.open = true; fire(again, 'toggle'); await tick(50);
      await click(button('Delete this clip')); await tick(300);
      const gone = [url(), wall().some(w => /Raccoon/.test(w))];
      await click(button('Undo')); await tick(100);
      report({ offers, next, gone, back: wall().some(w => /Raccoon/.test(w)) });
    """)
    assert out["offers"] == ["Delete this clip", "Delete all 2 clips of the visit"]
    assert out["next"][:2] == [True, True] and out["next"][2][0].startswith("1 clip deleted | Raccoon, 3:0")
    assert out["gone"] == ["/app/find", False]
    assert out["back"] is True


def test_nobody_there_deletes_the_clip_and_goes_back(visit):
    out = visit(r"""
      await boot(base, '/app/find?who=Deer&when=week', ['visit', 'find']);
      await click(tiles()[0]); await tick(50);
      await click(button('Not a deer?')); await tick(400);
      await click(button('Delete this clip')); await tick(400);
      const after = [url(), wall().length, !!$('[role=dialog]')];
      await tick(8000);
      report({ after, sent: asked('/recordings/bulk_delete')[0].body.paths.length, left: archive.clips.filter(c => c.who === 'Deer').length });
    """)
    assert out == {"after": ["/app/find?who=Deer&when=week", 3, False], "sent": 1, "left": 3}


# --- more, and leaving -----------------------------------------------------------------

def test_what_the_analysis_saw_is_asked_for_when_somebody_wants_it(visit):
    out = visit(r"""
      const log = { exists: true, data: { video: { fps: 15, total_frames: 900, width: 2688, height: 1520 },
        analysis_summary: { frames_analyzed: 110, frames_with_detections: 40, frames_with_no_animal: 70 },
        tracking_summary: { tracks: [{ track_id: 1, first_frame: 180, last_frame: 300, best_species: 'Deer', best_confidence: 0.97 }] },
        log_entries: [{ event: 'detection', frame_idx: 180, species: 'Deer', confidence: 0.97 }, { frame_idx: 3, reason: 'no_animal_detected' }] } };
      serve(req => (req.path.indexOf('/recordings/log/') === 0 ? log : archive.answer(req)));
      archive.detail[deer[0].path] = { thumbnails: [{ start_time: 12, end_time: 20, who: 'Deer', confidence: 0.97, track_id: 1, url: '/clips/x.jpg' }] };
      await open(deer[0]);
      const v = await loaded();
      const logs = () => requests.filter(r => r.path.indexOf('/recordings/log/') === 0).length;
      const before = logs();
      const more = $('.more'); more.open = true; fire(more, 'toggle'); await tick(50);
      const seen = $$('.more__seen button span').map(s => s.textContent);
      await key(' ');
      await click($('.more__seen button'));
      await click(button('Show the log')); 
      report({ before, after: logs(), seen, at: v.currentTime, playing: !v.paused, lines: $$('.more__log li').map(l => l.textContent),
        facts: $$('.more__facts dd').map(d => d.textContent) });
    """)
    assert out["before"] == 0 and out["after"] == 1
    assert "sure, 97%" in out["seen"] and "Track 1, frames 180 to 300" in out["seen"]
    assert out["at"] == 11.5 and out["playing"]
    assert out["lines"][0] == "Summary110 frames analyzed, 40 with an animal, 70 without, 0 filtered out"
    assert out["lines"][-1] == "12.0 sdetection, Deer, 97%"
    assert "1:00, 900 frames at 15 a second" in out["facts"] and "2688 by 1520" in out["facts"]


def test_a_reanalysis_started_here_is_watched_here(visit):
    out = visit(r"""
      const run = hold();
      serve(req => { if (req.path === '/recordings/reprocess') { archive.busy[deer[0].path] = true; return run; } return archive.answer(req); });
      await open(deer[0]);
      const more = $('.more'); more.open = true; fire(more, 'toggle'); await tick(50);
      await click(button('Reanalyze')); await tick(100);
      const during = [$('.visit__state').textContent, toasts()];
      archive.busy[deer[0].path] = false; archive.rename(deer[0].path, 'Coyote'); run.give({ status: 'success' });
      await tick(3500);
      report({ during, after: [stands()[0], url() === pathOf(deer[0]), toasts()] });
    """)
    assert out["during"][0].startswith("It is being analyzed right now.")
    assert out["during"][1] == ["Reanalyzing 1 clip | You can leave this page."]
    assert out["after"] == ["Coyote", True, ["1 clip reanalyzed | It says a coyote."]]


def test_leaving_lets_go_of_the_video_and_a_late_answer_touches_nothing(visit):
    out = visit(r"""
      const slow = hold();
      serve(req => (req.path.indexOf('/api/clip/') === 0 ? slow : archive.answer(req)));
      const app = await open(deer[0]);
      const v = video();
      app.router.navigate('/app/find'); await tick(50);
      slow.give(archive.clip(deer[0].path)); await tick(5000);
      fire(document.body, 'keydown', { key: 'ArrowRight' });
      report({ src: v.getAttribute('src'), paused: v.paused, url: url(), asked: asked('/api/clip/' + deer[0].path).length });
    """)
    assert out == {"src": None, "paused": True, "url": "/app/find", "asked": 1}


def test_a_reanalysis_that_begins_late_is_watched_to_its_end(visit):
    """The server says "busy" only once it has begun, and it waits for a second
    opinion first. The page took that for finished and kept the old pictures."""
    out = visit(r"""
      const run = hold();
      const seen = n => ({ thumbnails: [{ start_time: 12, end_time: 20, who: 'Deer', confidence: 0.9, track_id: 1, url: '/clips/' + n + '.jpg' }] });
      serve(req => (req.path === '/recordings/reprocess' ? run : archive.answer(req)));
      archive.detail[deer[0].path] = seen('old');
      await open(deer[0]);
      const more = $('.more'); more.open = true; fire(more, 'toggle'); await tick(50);
      await click(button('Reanalyze')); await tick(9000);
      const during = [$('.visit__state').textContent, !!button('Being analyzed…'), $('.more__seen img').src];
      archive.detail[deer[0].path] = seen('new'); run.give({ success: true });
      await tick(500);
      report({ during, after: [$('.visit__state').hidden, !!button('Reanalyze'), $('.more__seen img').src, stands()[0]] });
    """)
    assert out["during"][0].startswith("It is being analyzed right now.") and out["during"][1]
    assert out["during"][2].endswith("/clips/old.jpg")
    assert out["after"][:2] == [True, True] and out["after"][2].endswith("/clips/new.jpg") and out["after"][3] == "Deer"


def test_the_whole_visit_can_be_deleted_from_an_alert_s_link_too(visit):
    out = visit(r"""
      const list_ = hold();
      serve(req => (req.path === '/api/visits' ? list_ : archive.answer(req)));
      await open(coons[0]);
      const more = $('.more'); more.open = true; fire(more, 'toggle'); await tick(50);
      const offers = () => $$('.more .link--danger').map(b => b.textContent);
      const early = offers();
      list_.give(archive.visits()); await tick(50);
      report([early, offers()]);
    """)
    assert out == [["Delete this clip"], ["Delete this clip", "Delete all 2 clips of the visit"]]


@pytest.mark.parametrize("who, analysis", [("Manual clip", None), ("Not identified", "queued"), ("Not identified", "running")])
def test_nobody_is_asked_for_a_name_the_server_would_refuse(visit, who, analysis):
    out = visit(r"""
      const one = clip(at(day(1) + 'T20:00:00Z'), '%s', 'back', { analysis: %s });
      archive.clips.push(one);
      await open(one); await tick(50);
      report(acts());
    """ % (who, "'%s'" % analysis if analysis else "undefined"))
    assert not [say for say in out if say.endswith("?")] and "Save the video" in out
