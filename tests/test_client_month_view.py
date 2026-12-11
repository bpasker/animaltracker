"""The recordings page's Month view, on the real module.

Background (code review, 2026-12-11). Pressing Month from the grid showed "0
clips" under a calendar full of counts: the month's clips were fetched only
when the filters or the month changed, and going from one layout to the other
changes neither. The month then never renewed itself, counted only the first
500 clips of a busy month and called the day where they ran out the busiest. A
day closed before its clips arrived opened again by itself. And in select mode
a tap on a card in the day panel opened the clip instead of selecting it.
"""
from __future__ import annotations

from client_page import page

# Cells as { day: count } for the days that have any, and the line above them.
HELPERS = r"""
const stats = () => $('p.t-sm.t-3').textContent;
const counts = () => {
  const out = {};
  $$('button.calendar__cell').forEach(c => {
    const n = c.querySelector('.calendar__count').textContent;
    if (n) out[Number(c.dataset.date.slice(-2))] = Number(n);
  });
  return out;
};
const dayCell = d => $$('.calendar__cell').filter(c => c.dataset.date === d)[0];
const emptyMonth = () => $$('.empty__title').map(x => x.textContent);
"""


def test_month_from_the_grid_fetches_the_month(tmp_path):
    r = page(tmp_path, HELPERS + r"""
const archive = new Archive(clips(4, at('2026-12-11T11:00:00Z')).concat(clips(3, at('2026-12-09T11:00:00Z'), 60, 'fox')));
serve(req => archive.answer(req));
await boot(base, '/app/recordings', ['recordings']);
await click(button('Month'));
report({ stats: stats(), counts: counts(), empty: emptyMonth() });
""")
    assert r["counts"] == {"9": 3, "11": 4}
    assert r["stats"].startswith("7 clips")
    assert r["empty"] == []


def test_month_does_not_show_the_counts_of_another_filter(tmp_path):
    r = page(tmp_path, HELPERS + r"""
const archive = new Archive(clips(4, at('2026-12-11T11:00:00Z')).concat(clips(3, at('2026-12-09T11:00:00Z'), 60, 'fox')));
serve(req => archive.answer(req));
const { router } = await boot(base, '/app/recordings?view=month', ['recordings']);
const all = counts();
await click(button('Grid'));
router.setQuery({ species: 'fox' });
await settle();
let wait = hold();
serve(req => { const a = archive.answer(req); return wait ? wait.then(() => a) : a; });
await click(button('Month'));
const meanwhile = { stats: stats(), counts: counts() };
wait.give(); wait = null;
await settle();
report({ all, meanwhile, counts: counts(), stats: stats() });
""")
    assert r["all"] == {"9": 3, "11": 4}
    assert r["meanwhile"] == {"stats": "Counting this month…", "counts": {}}
    assert r["counts"] == {"9": 3}
    assert r["stats"].startswith("3 clips")


def test_coming_back_to_the_tab_renews_the_month_and_the_open_day(tmp_path):
    r = page(tmp_path, HELPERS + r"""
const archive = new Archive(clips(2, at('2026-12-11T10:00:00Z')));
serve(req => archive.answer(req));
await boot(base, '/app/recordings?view=month&date=2026-12-11', ['recordings']);
const before = { counts: counts(), panel: cards($('.daypanel')).length };
await show(false);
archive.clips = clips(3, at('2026-12-11T11:30:00Z'), 60, 'fox').concat(archive.clips);
let blank = false;
serve(req => { if (/Counting/.test(stats()) || !cards($('.daypanel')).length) blank = true; return archive.answer(req); });
await show(true);
report({ before, counts: counts(), panel: cards($('.daypanel')).length, blank });
""")
    assert r["before"] == {"counts": {"11": 2}, "panel": 2}
    assert r["counts"] == {"11": 5}
    assert r["panel"] == 5
    assert not r["blank"], "the month on screen was blanked to renew it"


def test_a_busy_month_is_counted_in_full(tmp_path):
    """700 clips, 70 a day: the request stops at 500, in the middle of a day."""
    r = page(tmp_path, HELPERS + r"""
const list = [];
for (let d = 1; d <= 10; d++) for (let i = 0; i < 70; i++) {
  list.push(clip(at('2026-12-' + (d < 10 ? '0' : '') + d + 'T20:00:00Z') - i * 60, i % 2 ? 'fox' : 'deer'));
}
list.push(clip(at('2026-12-10T21:00:00Z'), 'bear'));
const archive = new Archive(list.reverse());
serve(req => archive.answer(req));
const { router } = await boot(base, '/app/recordings?view=month', ['recordings']);
const out = { counts: counts(), stats: stats() };
router.setQuery({ species: 'fox,deer' });
await settle();
report(Object.assign(out, { filtered: counts(), filteredStats: stats() }));
""")
    assert r["counts"] == {str(d): 71 if d == 10 else 70 for d in range(1, 11)}
    assert r["stats"].startswith("701 clips · 3 species")
    assert "busiest Thursday 10 (71)" in r["stats"]
    assert "only" not in r["stats"]
    assert r["filtered"] == {str(d): 70 for d in range(1, 11)}
    assert "700 clips" in r["filteredStats"]


def test_a_day_closed_before_its_clips_arrive_stays_closed(tmp_path):
    r = page(tmp_path, HELPERS + r"""
const archive = new Archive(clips(2, at('2026-12-11T10:00:00Z')).concat(clips(1, at('2026-12-09T10:00:00Z'), 60, 'fox')));
let wait = null;
serve(req => { const a = archive.answer(req);
  return wait && /\/day\//.test(req.path) ? wait.then(() => a) : a; });
screen.wide = false;                             // a phone: the day is a sheet
const { router } = await boot(base, '/app/recordings?view=month', ['recordings']);
wait = hold();
await click(dayCell('2026-12-11'));
const opened = $$('.daypanel').length;
router.setQuery({ date: null });                 // what dismissing the sheet does
await tick(1000);
wait.give(); wait = null;
await tick(1000);
report({ opened, left: $$('.daypanel').length, sheets: $$('.sheet').length, trail: dom.trail.slice(-1)[0] });
""")
    assert r["opened"] == 1
    assert r["left"] == 0
    assert r["sheets"] == 0


def test_select_mode_works_in_the_day_panel(tmp_path):
    r = page(tmp_path, HELPERS + r"""
const archive = new Archive(clips(3, at('2026-12-11T10:00:00Z')));
serve(req => archive.answer(req));
const { router } = await boot(base, '/app/recordings?view=month&date=2026-12-11', ['recordings']);
router.register('/clips/:path*', { mount() {}, unmount() {} });
const panel = () => $('.daypanel');
await click(button('Select'));
await click(panel().querySelectorAll('.clip__open')[1]);
const out = { path: router.current.path };
const ticked = () => panel().querySelectorAll('.clip__check').filter(x => x.checked).map(x => x.dataset.path);
out.byCard = ticked();
const box = panel().querySelectorAll('.clip__check')[2];
box.checked = true;
fire(box, 'change');
await settle();
out.byBox = ticked();
out.bar = $('.selbar').textContent;
await click(button('Delete'));
out.deleted = cards(panel());
await tick(7000);                                // past the undo window
out.after = cards(panel());
out.left = archive.clips.map(c => c.path);
out.paths = clips(3, at('2026-12-11T10:00:00Z')).map(c => c.path);
await click(panel().querySelector('.clip__open'));
out.opened = router.current.path;
report(out);
""")
    assert r["path"] == "/recordings"
    assert r["byCard"] == [r["paths"][1]]
    assert r["byBox"] == r["paths"][1:]
    assert "2 clips selected" in r["bar"]
    assert r["after"] == r["paths"][:1] == r["left"]
    assert r["opened"] == "/clips/" + r["paths"][0], "outside select mode the card is a link"
