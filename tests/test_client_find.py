"""Find: one page that is asked in words, on the real module.

Friday 11 December 2026, noon UTC (fixtures/client_dom.mjs).
"""
from __future__ import annotations

import pytest

from client_page import page

FIND = r"""
const day = d => new Date(Date.parse('2026-12-11T00:00:00Z') - d * 864e5).toISOString().slice(0, 10);
const list = [];
for (let d = 1; d <= 6; d++) list.push(clip(at(day(d) + 'T22:10:00Z'), 'Deer', 'back'));
list.push(clip(at(day(1) + 'T18:00:00Z'), 'Golden dog', 'back', { pet: true }), clip(at(day(3) + 'T09:00:00Z'), 'Squirrel', 'cam1'));
const archive = new Archive(list);
serve(req => archive.answer(req));
const words = () => $('.find__say').textContent;
const said = () => $('.answer').textContent;
const link_ = words => $$('.find .link, .find__after .link, .ask__ideas .link').find(b => b.textContent === words);
const type_ = async text => { const f = $('#at-find'); f.focus(); f.value = text; fire(f, 'input'); await settle(); };
const asks = () => asked('/api/visits').length;
"""


@pytest.fixture()
def find(tmp_path):
    return lambda script: page(tmp_path, FIND + script)


def test_the_page_opens_on_the_week_without_the_dogs(find):
    out = find(r"""
      const app = await boot(base, '/app/find', ['find', 'visit']);
      report({ words: words(), said: said(), wall: wall(), title: app.store.get('chrome').title,
        hidden: $('.find__after p').textContent, big: tiles()[0].className });
    """)
    assert out["words"] == "Everyone this week front and back"
    assert out["said"] == "7 wild visits. Nothing out of the ordinary."
    assert len(out["wall"]) == 7 and not any("dog" in w for w in out["wall"])
    assert out["hidden"] == "Not shown: the golden dog once."
    assert out["title"] == "Everyone this week"


def test_typing_answers_at_once_keeps_the_caret_and_piles_up_nothing(find):
    out = find(r"""
      await boot(base, '/app/find', ['find']);
      const before = depth();
      for (const text of ['s', 'sq', 'squ', 'squirrel']) await type_(text);
      const typed = { url: url(), words: words(), wall: wall().length, focus: document.activeElement.id, back: depth() - before, value: $('#at-find').value };
      fire($('#at-find'), 'keydown', { key: 'Escape' }); await tick(300);
      report({ typed, asked: asks(), cleared: { url: url(), value: $('#at-find').value, focus: document.activeElement.id || null } });
    """)
    assert out["typed"] == {"url": "/app/find?q=squirrel", "words": "Squirrels at any time front and back", "wall": 1,
                            "focus": "at-find", "back": 0, "value": "squirrel"}
    assert out["asked"] == 1, "every answer comes from the list in the page"
    assert out["cleared"] == {"url": "/app/find", "value": "", "focus": None}


def test_a_part_of_the_headline_is_changed_by_tapping_it(find):
    out = find(r"""
      await boot(base, '/app/find', ['find']);
      await click($$('.find__say button')[0]); await tick(400);
      const who = $('[role=dialog]');
      const options = who.querySelectorAll('button').map(b => b.textContent);
      await click(who.querySelectorAll('button').find(b => /^Deer/.test(b.textContent))); await tick(400);
      const deer = { url: url(), open: !!$('[role=dialog]'), words: words(), depth: depth() };
      history.back(); await tick(400);
      report({ options, deer, back: [url(), words()] });
    """)
    assert out["options"][:2] == ["Close", "Everyone7"] and "Golden dog1" in out["options"] and "Deer6" in out["options"]
    assert out["deer"] == {"url": "/app/find?who=Deer&when=week", "open": False, "words": "Deer this week front and back", "depth": 1}
    assert out["back"] == ["/app/find", "Everyone this week front and back"]


def test_a_suggestion_is_a_question_already_typed(find):
    out = find(r"""
      await boot(base, '/app/find', ['find']);
      const idea = $$('.ask__ideas .link')[0];
      await click(idea); await tick(400);
      report({ idea: idea.textContent, value: $('#at-find').value, url: url(), any: tiles().length > 0 });
    """)
    assert out["value"].lower() == out["idea"].lower() and "q=" in out["url"] and out["any"]


def test_a_picture_leads_to_its_visit_with_the_question_and_back(find):
    out = find(r"""
      await boot(base, '/app/find?who=Deer&when=week', ['find', 'visit']);
      window.scrollTo(0, 640);
      await click(tiles()[2]); await tick(400);
      const there = url();
      await click(button('Back')); await tick(400);
      report({ there, back: url(), wall: wall().length });
    """)
    assert out["there"].startswith("/app/clips/back/2026/12/08/") and out["there"].endswith("_deer.mp4?who=Deer&when=week")
    assert out["back"] == "/app/find?who=Deer&when=week" and out["wall"] == 6


def test_a_new_visitor_appears_while_the_page_is_looked_at_and_not_behind_it(find):
    out = find(r"""
      await boot(base, '/app/find', ['find']);
      archive.clips.push(clip(at('2026-12-11T11:58:00Z'), 'Raccoon', 'back')); archive.tag += 1;
      await tick(61000);
      const here = wall()[0];
      await show(false);
      const n = asks(); await tick(600000);
      const behind = asks() - n;
      await show(true); await tick(100);
      report({ here, first: wall().length, behind, again: asks() - n });
    """)
    assert out["here"] == "Raccoon, today 11:58 AM, in the back" and out["first"] == 8
    assert out["behind"] == 0 and out["again"] == 1


def test_a_server_that_does_not_answer_is_said_and_can_be_asked_again(find):
    out = find(r"""
      let up = false;
      serve(req => { if (!up) throw new TypeError('Failed to fetch'); return archive.answer(req); });
      await boot(base, '/app/find', ['find']);
      const down = said();
      up = true;
      await click(link_('Try again') || button('Try again')); await tick(200);
      const good = wall().length;
      up = false;
      await tick(61000);
      report({ down, good, still: wall().length });
    """)
    assert out["down"].startswith("Could not get the visits.")
    assert out["good"] == out["still"] == 7, "what is there stays readable"


# --- selecting ------------------------------------------------------------------

def test_selecting_deletes_with_an_undo_and_the_disk_comes_last(find):
    out = find(r"""
      await boot(base, '/app/find', ['find', 'visit']);
      await click(button('Select'));
      await click(tiles()[0]); await click(tiles()[1]);
      const bar = { says: $('.pickbar p').textContent, here: url(), role: tiles()[0].getAttribute('aria-checked') };
      await click(button('Delete')); await settle();
      const gone = { wall: wall().length, toasts: toasts(), sent: asked('/recordings/bulk_delete').length, said: said() };
      await click(button('Undo')); await tick(8000);
      const undone = { wall: wall().length, sent: asked('/recordings/bulk_delete').length };
      await click(button('Select')); await click(tiles()[0]); await click(button('Delete')); await tick(8000);
      report({ bar, gone, undone, sent: asked('/recordings/bulk_delete')[0].body.paths, wall: wall().length, left: archive.clips.length });
    """)
    assert out["bar"] == {"says": "2 visits selected", "here": "/app/find", "role": "true"}
    assert out["gone"] == {"wall": 5, "toasts": ["2 clips deleted"], "sent": 0, "said": "5 wild visits. Nothing out of the ordinary."}
    assert out["undone"] == {"wall": 7, "sent": 0}
    assert len(out["sent"]) == 1 and out["wall"] == 6 and out["left"] == 7


def test_a_visit_is_deleted_with_all_its_clips(find):
    out = find(r"""
      archive.clips.push(clip(at('2026-12-11T03:00:00Z'), 'Raccoon', 'back', { visit: 'r' }), clip(at('2026-12-11T03:04:00Z'), 'Raccoon', 'back', { visit: 'r' }));
      await boot(base, '/app/find', ['find']);
      await click(button('Select')); await click(tiles().find(t => /Raccoon/.test(t.getAttribute('aria-label'))));
      const says = $('.pickbar p').textContent;
      await click(button('Delete')); await tick(8000);
      report({ says, sent: asked('/recordings/bulk_delete')[0].body.paths.length });
    """)
    assert out == {"says": "1 visit selected, 2 clips", "sent": 2}


def test_a_long_press_starts_selecting_and_the_next_tap_counts(find):
    out = find(r"""
      await boot(base, '/app/find', ['find', 'visit']);
      const t = tiles()[1];
      fire(t, 'pointerdown', { clientX: 5, clientY: 5 }); await tick(700);
      fire(t, 'pointerup'); fire(t, 'click');                        // what a finger lifted sends
      const pressed = $('.pickbar p').textContent;
      await click(tiles()[2]);
      const two = $('.pickbar p').textContent;
      await click(button('Done'));
      fire(tiles()[1], 'pointerdown', { clientX: 5, clientY: 5 });
      fire(tiles()[1], 'pointermove', { clientX: 5, clientY: 40 }); await tick(700);
      report({ pressed, two, here: url(), scrolled: $('.pickbar').hidden });
    """)
    assert out == {"pressed": "1 visit selected", "two": "2 visits selected", "here": "/app/find", "scrolled": True}


def test_a_clip_that_was_renamed_while_its_undo_was_up_is_deleted_all_the_same(find):
    out = find(r"""
      await boot(base, '/app/find?who=Squirrel', ['find']);
      const old = archive.clips.find(c => c.who === 'Squirrel').path;
      await click(button('Select')); await click(tiles()[0]); await click(button('Delete'));
      archive.rename(old, 'Rabbit');                                 // its analysis ended
      await tick(9000);
      report({ sent: asked('/recordings/bulk_delete').map(r => r.body.paths[0].split('_')[1]),
        there: archive.clips.some(c => c.who === 'Rabbit'), errors: $$('.toast--error').length });
    """)
    assert out == {"sent": ["squirrel.mp4", "rabbit.mp4"], "there": False, "errors": 0}


SAVED = r"""
      ['1796854200', '1796681400', '1796600000'].forEach(n =>
        archive.clips.push(Object.assign(clip(+n, 'Manual clip', 'back'), { path: 'manual_back_' + n + '.mp4' })));
"""


def test_clips_saved_by_hand_are_not_one_clip(find):
    """Their names all begin alike. Told apart by that beginning, one tap
    selected them all, and deleting one that was gone deleted another."""
    out = find(SAVED + r"""
      await boot(base, '/app/find?who=Manual%20clip', ['find']);
      const before = wall().length;
      await click(button('Select')); await click(tiles()[0]);
      const one = document.body.textContent.match(/[0-9]+ visits? selected/)[0];
      archive.drop('manual_back_1796854200.mp4');                    // another device was quicker
      await click(button('Delete')); await tick(9000);
      report({ before, one, sent: asked('/recordings/bulk_delete').map(r => r.body.paths), left: archive.clips.filter(c => c.who === 'Manual clip').length,
        shown: wall().length });
    """)
    assert out["before"] == 3 and out["one"] == "1 visit selected"
    assert out["sent"] == [["manual_back_1796854200.mp4"]] and out["left"] == 2
    assert out["shown"] == 2


def test_a_delete_the_server_refused_puts_the_visit_back(find):
    out = find(r"""
      serve(req => (req.path === '/recordings/bulk_delete'
        ? { results: req.body.paths.map(path => ({ path, success: false, message: 'Permission denied' })) } : archive.answer(req)));
      await boot(base, '/app/find', ['find']);
      await click(button('Select')); await click(tiles()[0]); await click(button('Delete'));
      const during = wall().length;
      await tick(8000);
      report({ during, after: wall().length, toasts: toasts() });
    """)
    assert out == {"during": 6, "after": 7, "toasts": ["Could not delete 1 clip | Permission denied."]}


# --- analysing again --------------------------------------------------------------

def test_a_reanalysis_goes_on_after_the_page_and_says_how_it_ended(find):
    out = find(r"""
      const holds = [];
      serve(req => { if (req.path === '/recordings/reprocess') { const p = hold(); holds.push(p); return p; } return archive.answer(req); });
      const app = await boot(base, '/app/find', ['find', 'now']);
      await click(button('Select')); await click(tiles()[0]); await click(tiles()[1]); await click(button('Reanalyze')); await settle();
      const during = [toasts(), holds.length];                       // one after the other
      app.router.navigate('/app/now'); await tick(100);
      holds[0].give({ status: 'success' }); await tick(100);
      const half = [toasts(), holds.length];
      holds[1].give({ status: 'success' }); await tick(500);
      report({ during, half, end: toasts() });
    """)
    assert out["during"] == [["Reanalyzing 2 clips | 0 of 2 done"], 1]
    assert out["half"] == [["Reanalyzing 2 clips | 1 of 2 done"], 2]
    assert out["end"] == ["2 clips reanalyzed"]


@pytest.mark.parametrize("answer", [
    # Somebody else's is running on the clip; or the phone was locked and the
    # connection went, while the server carried on.
    "status(409, { error: 'The clip is being analyzed' })",
    "Promise.reject(new TypeError('Failed to fetch'))",
])
def test_a_reanalysis_waits_for_the_server_to_be_done_with_the_clip(find, answer):
    out = find(r"""
      const path = archive.clips.find(c => c.who === 'Squirrel').path;
      serve(req => { if (req.path === '/recordings/reprocess') { archive.busy[path] = true; return %s; } return archive.answer(req); });
      await boot(base, '/app/find?who=Squirrel', ['find']);
      await click(button('Select')); await click(tiles()[0]); await click(button('Reanalyze')); await tick(9000);
      const during = toasts().filter(t => !/^Disconnected/.test(t));
      archive.busy[path] = false; archive.rename(path, 'Rabbit');
      await tick(2500);
      report({ during, end: toasts().filter(t => !/^Disconnected/.test(t)) });
    """ % answer)
    assert out["during"] == ["Reanalyzing 1 clip | You can leave this page."]
    assert out["end"] == ["1 clip reanalyzed | It says a rabbit."]


def test_a_reanalysis_that_fails_says_so_and_can_be_tried_again(find):
    out = find(r"""
      let broken_ = true;
      serve(req => (req.path === '/recordings/reprocess' && broken_ ? status(500, { error: 'No memory left on the card' }) : archive.answer(req)));
      await boot(base, '/app/find', ['find']);
      await click(button('Select')); await click(tiles()[0]); await click(button('Reanalyze')); await tick(500);
      const failed = toasts();
      broken_ = false;
      await click(button('Try again') || button('Retry')); await tick(500);
      report({ failed, end: toasts() });
    """)
    assert len(out["failed"]) == 1 and out["failed"][0].startswith("Could not reanalyze 1 clip | ")
    assert out["end"] == ["1 clip reanalyzed | It says a deer."]


def test_a_list_that_stops_halfway_is_given_up_and_asked_for_again(find):
    out = find(r"""
      await boot(base, '/app/find', ['find']);
      const body = hold();
      let stuck = true;
      const real = globalThis.fetch;
      globalThis.fetch = (path, init) => real(path, init).then(res => {
        if (path !== '/api/visits' || !stuck) return res;
        // The headers came, the rest never does; giving up is what ends it.
        return Object.assign(Object.create(res), { ok: true, status: 200, headers: res.headers, json: () => new Promise((_, no) =>
          init.signal.addEventListener('abort', () => no(Object.assign(new Error('aborted'), { name: 'AbortError' })))) });
      });
      await tick(65000);
      const during = asks();
      stuck = false;
      archive.clips.push(clip(at(day(0) + 'T02:00:00Z'), 'Coyote', 'back')); archive.tag += 1;
      await tick(120000);
      report({ more: asks() > during, coyote: wall().some(w => /Coyote/.test(w)) });
    """)
    assert out == {"more": True, "coyote": True}


def test_a_list_that_did_not_change_draws_nothing_anew(find):
    out = find(r"""
      await boot(base, '/app/find', ['find']);
      const { archive: copy_ } = await import(base + 'core/archive.js');
      const world = copy_.world, n = asks();
      await tick(61000);
      const same = copy_.world === world && asks() > n;
      archive.tag += 1; await tick(61000);
      report([same, copy_.world === world]);
    """)
    assert out == [True, False]
