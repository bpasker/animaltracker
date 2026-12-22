"""Play starts just before the animal, not on the empty yard before it.

Every clip opens with the seconds from before the event. In 222 clips the
first animal came 9 s in at the median, and Play showed the yard until then
(UI review, 2026-12-21).
"""
from __future__ import annotations

import re

from client_page import STATIC, page

OPEN = r"""
const archive = new Archive(clips(3, at('2026-12-11T11:00:00Z')));
const me = archive.clips[1].path;
let seen = [9, 20];
serve(req => {
  const answer = archive.answer(req);
  return req.path.indexOf('/api/clip/') !== 0 ? answer : Object.assign({}, answer, {
    thumbnails: seen.map((s, i) => ({ url: '/t' + i + '.jpg', species: 'deer', track_id: i, start_time: s, end_time: s + 5 })) });
});
const press = key => fire(document.body, 'keydown', { key });
const ready = () => { const v = $('video'); v.duration = 60; fire(v, 'loadedmetadata'); return v; };
const now = () => $('.scrub').getAttribute('aria-valuenow');
"""


def test_play_starts_just_before_the_first_animal(tmp_path):
    r = page(tmp_path, OPEN + r"""
await boot(base, '/app/clips/' + me, ['detail']);
const video = ready();
const waiting = { video: video.currentTime, knob: now() };
press(' ');
const played = video.currentTime;
video.paused = true; video.ended = true; video.currentTime = 60;
press(' ');
report({ waiting, played, again: video.currentTime, plays: video.plays.length });
""")
    assert r["waiting"] == {"video": 0, "knob": "8"}, "a seek before Play would take the poster down"
    assert r["played"] == 7.5
    assert r["again"] == 7.5
    assert r["plays"] == 2


def test_whoever_moves_the_clip_first_is_obeyed(tmp_path):
    r = page(tmp_path, OPEN + r"""
await boot(base, '/app/clips/' + me, ['detail']);
const video = ready();
fire($('.scrub'), 'keydown', { key: 'Home' });
press(' ');
const home = video.currentTime;
report({ home });
""")
    assert r["home"] == 0


def test_an_arrow_key_goes_on_from_there(tmp_path):
    r = page(tmp_path, OPEN + r"""
await boot(base, '/app/clips/' + me, ['detail']);
const video = ready();
press('ArrowRight');
report({ at: video.currentTime });
""")
    assert r["at"] == 12.5


def test_a_phone_that_loads_nothing_before_play_gets_there_too(tmp_path):
    r = page(tmp_path, OPEN + r"""
await boot(base, '/app/clips/' + me, ['detail']);
const video = $('video');
press(' ');
const before = video.currentTime;
ready();
report({ before, after: video.currentTime });
""")
    assert r == {"before": 0, "after": 7.5}


def test_an_animal_there_from_the_start_is_not_skipped_to(tmp_path):
    for seen in ("[]", "[0, 30]", "[1]"):
        r = page(tmp_path, OPEN + "seen = %s;" % seen + r"""
await boot(base, '/app/clips/' + me, ['detail']);
const video = ready();
press(' ');
report({ at: video.currentTime });
""")
        assert r["at"] == 0, seen


def test_a_clip_played_from_the_archive_does_the_same(tmp_path):
    r = page(tmp_path, OPEN + r"""
await boot(base, '/app/recordings', ['recordings']);
await click($$('button').filter(b => b.dataset.play === me)[0]);
await settle();
const video = $('video');
const before = video.currentTime;
ready();
report({ before, after: video.currentTime });
""")
    assert r == {"before": 0, "after": 7.5}


def test_the_dog_goes_by_its_name(tmp_path):
    r = page(tmp_path, OPEN + r"""
archive.clips[0].pets = ['Golden dog'];
archive.clips[1].pets = ['Golden dog', 'Spotted dog'];
await boot(base, '/app/recordings', ['recordings']);
report({ titles: $$('.clip__title').map(t => t.textContent), label: $('.clip__open').textContent });
""")
    assert r["titles"] == ["Golden dog", "Golden dog and Spotted dog", "deer"]
    assert r["label"].startswith("Golden dog, ")


def test_and_on_its_page(tmp_path):
    r = page(tmp_path, OPEN + r"""
archive.clips[1].pets = ['Golden dog'];
await boot(base, '/app/clips/' + me, ['detail']);
report({ heading: $('h1').textContent, badge: $('.badge').textContent });
""")
    assert r["heading"].startswith("Golden dog, ")
    assert "Golden dog" in r["badge"]


def test_the_controls_leave_the_play_button_its_taps():
    """On a phone the control bar's shade lay over the lower half of the play
    button, and a clip that played could not be paused by touch at all."""
    css = re.sub(r"/\*.*?\*/", "", (STATIC / "app.css").read_text(), flags=re.S)
    rules = {" ".join(sel.split()): body for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)}

    assert "pointer-events:none" in rules[".player__bar"]
    assert "pointer-events:auto" in rules[".player__bar .scrub, .player__bar .icon-btn"]
    assert "pointer-events" not in rules[".player--playing .player__play"]
