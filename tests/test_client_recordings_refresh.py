"""The silent refresh of the recordings grid, on the real view.

Background (code review, 2026-12-11). Every minute, and on coming back to the
tab, the grid fetches its first page again and merges it into what is already
there. The merge put every clip it did not know at the top: after a delete
pulled an older clip onto the page, an older day stood above Today and was
announced as new. When more clips had arrived than one page holds, the ones in
between never loaded and "Load more" stuck. After a first load that failed,
the refresh that got through showed 60 clips, no way to the rest, and the
error toast still up. And a refresh sent before a filter was picked could land
after it, showing the old list under the new filter.
"""
from __future__ import annotations

import pytest

from client_page import page


def test_a_clip_pulled_onto_the_page_by_a_delete_is_old_not_new(tmp_path):
    r = page(tmp_path, r"""
const archive = new Archive(clips(40, at('2026-12-11T11:00:00Z')).concat(clips(40, at('2026-12-10T11:00:00Z'))));
serve(req => archive.answer(req));
await boot(base, '/app/recordings', ['recordings']);
archive.clips.splice(2, 1);                      // deleted elsewhere
await tick(60000);
const heads = $$('.dayhead__title').map(x => x.textContent);
report({ cards: cards(), want: archive.clips.slice(0, 60).map(c => c.path), heads,
         said: $('[aria-atomic="true"]').textContent });
""")
    assert r["cards"] == r["want"]
    assert r["heads"] == ["Today", "Yesterday"]
    assert "new clip" not in r["said"]


def test_a_new_clip_goes_on_top_and_is_announced(tmp_path):
    r = page(tmp_path, r"""
const archive = new Archive(clips(80, at('2026-12-11T11:00:00Z')));
serve(req => archive.answer(req));
await boot(base, '/app/recordings', ['recordings']);
const fresh = clip(at('2026-12-11T11:30:00Z'), 'fox');
archive.clips.unshift(fresh);
await tick(60000);
report({ first: cards()[0], want: fresh.path, n: cards().length,
         said: $('[aria-atomic="true"]').textContent });
""")
    assert r["first"] == r["want"]
    assert r["n"] == 61
    assert r["said"] == "1 new clip added"


def test_a_day_away_leaves_no_hole(tmp_path):
    """150 clips arrived: the refresh asks for enough to reach the list, so
    everything is there, in order, and the selection stays."""
    r = page(tmp_path, r"""
const old = clips(200, at('2026-12-10T11:00:00Z'));
const archive = new Archive(old.slice());
serve(req => archive.answer(req));
await boot(base, '/app/recordings', ['recordings']);
await click(button('Select'));
await click($$('.clip__open')[3]);
const before = cards().length;
archive.clips = clips(150, at('2026-12-11T11:00:00Z')).concat(old);
await tick(60000);
const merged = cards();
await click($$('button').filter(b => /^Load \d+ more$/.test(b.textContent))[0]);
report({ before, merged, want: archive.clips.slice(0, merged.length).map(c => c.path),
         more: cards(), wantMore: archive.clips.slice(0, cards().length).map(c => c.path),
         checked: $$('.clip__check').filter(x => x.checked).map(x => x.dataset.path),
         picked: old[3].path });
""")
    assert r["before"] == 60
    assert len(r["merged"]) >= 150 + 60
    assert r["merged"] == r["want"]
    assert len(r["more"]) == len(r["merged"]) + 60
    assert r["more"] == r["wantMore"]
    assert r["checked"] == [r["picked"]]


def test_a_gap_no_page_can_span_starts_the_list_again(tmp_path):
    r = page(tmp_path, r"""
const old = clips(100, at('2026-12-01T11:00:00Z'));
const archive = new Archive(old.slice());
serve(req => archive.answer(req));
await boot(base, '/app/recordings', ['recordings']);
archive.clips = clips(700, at('2026-12-11T11:00:00Z')).concat(old);
await tick(60000);
const first = cards();
for (let i = 0; i < 6; i++) await click($$('button').filter(b => /^Load \d+ more$/.test(b.textContent))[0]);
report({ n: first.length, all: cards(), want: archive.clips.map(c => c.path),
         asked: asked('/api/recordings').length });
""")
    assert r["n"] == 500
    assert r["all"] == r["want"]


def test_a_refresh_that_follows_a_failed_load_recovers_completely(tmp_path):
    r = page(tmp_path, r"""
const archive = new Archive(clips(80, at('2026-12-11T11:00:00Z')));
let down = true;
serve(req => { if (down) return status(500, { error: 'disk asleep' }); return archive.answer(req); });
await boot(base, '/app/recordings', ['recordings']);
const failed = toasts();
down = false;
await tick(60000);
report({ failed, toasts: toasts(), n: cards().length,
         error: $$('.empty--error').filter(e => !e.parentNode.hidden).length,
         more: $$('button').filter(b => b.textContent === 'Load 20 more' && !b.hidden).length,
         said: $('[aria-atomic="true"]').textContent });
""")
    assert [t.split(" | ")[0] for t in r["failed"]] == ["Could not load the archive"]
    assert r["n"] == 60
    assert r["toasts"] == []
    assert r["error"] == 0
    assert r["more"] == 1
    assert "new clip" not in r["said"]


@pytest.mark.parametrize("what", ["refresh", "more"])
def test_an_answer_for_the_old_filter_does_not_land_on_the_new_one(tmp_path, what):
    """Both the refresh and "Load more" are cancelled by a filter change."""
    r = page(tmp_path, "const what = '%s';" % what + r"""
const deer = clips(90, at('2026-12-11T11:00:00Z'));
const fox = clips(3, at('2026-12-11T11:00:30Z'), 600, 'fox');
const archive = new Archive(deer.concat(fox).sort((a, b) => b.epoch - a.epoch));
let holding = null;
serve(req => {
  const a = archive.answer(req);
  if (!holding || req.path !== '/api/recordings' || req.query.species || req.query.limit === '1') return a;
  return holding.then(() => a);
});
const { router } = await boot(base, '/app/recordings', ['recordings']);
holding = hold();
if (what === 'refresh') await tick(60000);
else await click($$('button').filter(b => /^Load \d+ more$/.test(b.textContent))[0]);
router.setQuery({ species: 'fox' });
await settle();
holding.give(); holding = null;
await settle();
report({ cards: cards(), want: fox.map(c => c.path) });
""")
    assert r["cards"] == r["want"]


def test_the_reader_keeps_their_place_when_clips_land_above(tmp_path):
    """Safari does not anchor the scroll itself. Cards are 100 px tall here,
    one under the other."""
    r = page(tmp_path, r"""
const archive = new Archive(clips(120, at('2026-12-11T09:00:00Z')));
serve(req => archive.answer(req));
await boot(base, '/app/recordings', ['recordings']);
const groups = $('#at-rec-groups');
groups.offsetTopOf = () => 200;
const proto = Object.getPrototypeOf(groups);
const real = proto.getBoundingClientRect;
proto.getBoundingClientRect = function () {
  if (!this.classList.contains('cliptile')) return real.call(this);
  const top = 200 + 100 * groups.querySelectorAll('.cliptile').indexOf(this) - window.pageYOffset;
  return { top, bottom: top + 100, left: 0, right: 100, width: 100, height: 100 };
};
const inView = () => cards()[Math.ceil((window.pageYOffset - 200) / 100)];
const out = {};
archive.clips.unshift(clip(at('2026-12-11T10:00:00Z')));
await tick(60000);
out.atTop = window.pageYOffset;                  // nothing to hold: they are meant to be seen
window.pageYOffset = 2200;
const reading = inView();
archive.clips = clips(5, at('2026-12-11T11:00:00Z')).concat(archive.clips);
await tick(60000);
report(Object.assign(out, { reading, now: inView(), y: window.pageYOffset }));
""")
    assert r["atTop"] == 0
    assert r["now"] == r["reading"]
    assert r["y"] == 2700


def test_a_renamed_clip_keeps_its_card_its_selection_and_its_place(tmp_path):
    r = page(tmp_path, r"""
const archive = new Archive(clips(5, at('2026-12-11T11:00:00Z'), 60, 'animal'));
serve(req => archive.answer(req));
await boot(base, '/app/recordings', ['recordings']);
await click(button('Select'));
await click($$('.clip__open')[2]);
const tile = $$('.cliptile')[2];
const named = clip(archive.clips[2].epoch, 'fox');
archive.clips[2] = named;
await tick(60000);
report({ path: cards()[2], want: named.path, same: $$('.cliptile')[2] === tile,
         checked: $$('.clip__check').filter(x => x.checked).map(x => x.dataset.path) });
""")
    assert r["path"] == r["want"]
    assert r["same"]
    assert r["checked"] == [r["want"]]
