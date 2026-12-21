"""Selecting and deleting clips, across the archive and the clip page.

Background (code review, 2026-12-11). iOS sends no click after a long press,
so the click the press meant to swallow was the reader's next tap. A clip
deleted from its own page stayed in the grid for up to a minute, and opening
it was an error. And a bulk delete gave up on the answer after 15 seconds,
reporting a failure while the server went on removing the clips. The month
picker, a long menu, closed as soon as its own list was scrolled.
"""
from __future__ import annotations

import re

from client_page import STATIC, page


def test_the_first_tap_after_a_long_press_counts(tmp_path):
    r = page(tmp_path, r"""
const archive = new Archive(clips(4, at('2026-12-11T11:00:00Z')));
serve(req => archive.answer(req));
await boot(base, '/app/recordings', ['recordings']);
const link = i => $$('.clip__open')[i];
const ticked = () => $$('.clip__check').filter(x => x.checked).map(x => cards().indexOf(x.dataset.path));
fire(link(0), 'pointerdown', { clientX: 5, clientY: 5 });
await tick(600);
fire(link(0), 'pointerup', { clientX: 5, clientY: 5 });      // an iPhone: no click follows
const pressed = ticked();
await click(link(1));
const tapped = ticked();
/* A mouse does send one, and that one is still swallowed. */
fire(link(2), 'pointerdown', { clientX: 5, clientY: 5 });
await tick(600);
fire(link(2), 'pointerup', { clientX: 5, clientY: 5 });
fire(link(2), 'click');
report({ pressed, tapped, mouse: ticked() });
""")
    assert r == {"pressed": [0], "tapped": [0, 1], "mouse": [0, 1, 2]}


def test_a_press_on_a_card_selects_no_text():
    css = (STATIC / "app.css").read_text()
    rule = re.search(r"\n\.clip\{(.*?)\n\}", css, re.S).group(1)
    assert "-webkit-user-select:none" in rule


DELETE = r"""
const archive = new Archive(clips(4, at('2026-12-11T11:00:00Z')));
serve(req => archive.answer(req));
const gone = archive.clips[1].path;
const { router } = await boot(base, '/app/clips/' + gone, ['recordings', 'detail']);
const count = () => $('.count').textContent;
/* Delete is in the clip's ⋯ menu, not on the page. */
await click(button('More actions for this clip'));
await click(button('Delete clip'));
"""


def test_a_clip_deleted_on_its_own_page_is_off_the_grid_at_once(tmp_path):
    r = page(tmp_path, DELETE + r"""
const out = { path: router.current.path, waiting: cards().indexOf(gone), count: count() };
await tick(7000);                                // the undo window closes
out.asked = asked('/recordings', 'DELETE').map(x => x.query.path);
out.gone = gone;
out.cards = cards();
out.left = archive.clips.map(c => c.path);
out.after = count();
report(out);
""")
    assert r["path"] == "/recordings"
    assert r["waiting"] == -1
    assert r["count"] == "3 clips"
    assert r["asked"] == [r["gone"]]
    assert r["cards"] == r["left"]
    assert len(r["left"]) == 3
    assert r["after"] == "3 clips"


def test_undo_puts_the_clip_back(tmp_path):
    r = page(tmp_path, DELETE + r"""
const waiting = cards().length;
await click(button('Undo'));
await tick(7000);
report({ waiting, cards: cards(), all: archive.clips.map(c => c.path), count: count(),
         asked: asked('/recordings', 'DELETE').length });
""")
    assert r["waiting"] == 3
    assert r["cards"] == r["all"]
    assert len(r["all"]) == 4
    assert r["count"] == "4 clips"
    assert r["asked"] == 0


def test_a_delete_the_server_refused_puts_the_clip_back(tmp_path):
    r = page(tmp_path, DELETE + r"""
const waiting = cards().length;
serve(req => (req.method === 'DELETE' ? status(409, { error: 'It is being analyzed.' }) : archive.answer(req)));
await tick(7000);
report({ waiting, n: cards().length, toasts: toasts().map(t => t.split(' | ')[0]) });
""")
    assert r["waiting"] == 3
    assert r["n"] == 4
    assert "Could not delete 1 clip" in r["toasts"]


def test_a_bulk_delete_waits_for_its_answer(tmp_path):
    r = page(tmp_path, r"""
const archive = new Archive(clips(5, at('2026-12-11T11:00:00Z')));
const disk = hold();
serve(req => (req.path === '/recordings/bulk_delete' ? disk.then(() => archive.answer(req)) : archive.answer(req)));
await boot(base, '/app/recordings', ['recordings']);
await click(button('Select'));
await click($$('.clip__open')[0]);
await click($$('.clip__open')[1]);
await click(button('Delete'));
await tick(7000);
await tick(50000);                               // a slow share, hundreds of clips
const waiting = { toasts: toasts(), cards: cards().length, aborted: asked('/recordings/bulk_delete')[0].aborted };
disk.give();
await settle();
report({ waiting, toasts: toasts(), cards: cards().length });
""")
    assert r["waiting"] == {"toasts": [], "cards": 3, "aborted": False}
    assert r["toasts"] == ["2 clips removed from disk"]
    assert r["cards"] == 3


def test_scrolling_a_menu_does_not_close_it(tmp_path):
    r = page(tmp_path, r"""
const { menu } = await import(base + 'core/overlay.js');
const anchor = document.body.appendChild(document.createElement('button'));
menu(anchor, Array.from({ length: 40 }, (x, i) => ({ label: 'Month ' + i, onSelect() {} })));
await tick(10);
fire($('.menu'), 'scroll', { bubbles: false });
await tick(500);
const own = $$('.menu').length;
fire(document, 'scroll', { bubbles: false });    // the page moved under it
await tick(500);
report({ own, page: $$('.menu').length });
""")
    assert r == {"own": 1, "page": 0}
