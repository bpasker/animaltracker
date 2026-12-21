"""The row of animals at the top of Recordings, and the Hide menu beside it."""
from __future__ import annotations

from client_page import page

SETUP = r"""
const t0 = at('2026-12-20T10:00:00Z');
const some = (n, kind, from, extra) => Array.from({ length: n }, (x, i) =>
  Object.assign(clip(t0 - (from + i) * 60, kind), { kind }, extra));
const archive = new Archive([].concat(some(6, 'Dog', 0), some(4, 'Squirrel', 10),
  some(1, 'Coyote', 20, { unusual: true })));
serve(req => archive.answer(req));
const tiles = () => $$('.animal').map(b => b.dataset.animal + ' ' + b.querySelector('.animal__count').textContent
  + (b.getAttribute('aria-pressed') === 'true' ? ' on' : ''));
const tile = name => $$('.animal').filter(b => b.dataset.animal === name)[0];
const hideButton = () => $$('.rec-toolbar button').slice(-1)[0];
const item = name => $$('.menu__item').filter(b => b.textContent.indexOf(name) === 0)[0];
"""


def test_the_rarest_animal_comes_first(tmp_path):
    r = page(tmp_path, SETUP + r"""
await boot(base, '/app/recordings', ['recordings']);
report({ tiles: tiles(), cards: cards().length });
""")
    assert r["tiles"] == ["*unusual 1", "Coyote 1", "Squirrel 4", "Dog 6"]
    assert r["cards"] == 11


def test_a_tap_shows_one_animal_and_a_second_tap_shows_them_all(tmp_path):
    r = page(tmp_path, SETUP + r"""
await boot(base, '/app/recordings', ['recordings']);
const seen = [];
const look = () => seen.push([location.search, cards().length, tiles().filter(t => / on$/.test(t))]);
await click(tile('Squirrel')); look();
await click(tile('*unusual')); look();
await click(tile('*unusual')); look();
report({ seen });
""")
    assert r["seen"] == [["?kind=Squirrel", 4, ["Squirrel 4 on"]],
                         ["?unusual=1", 1, ["*unusual 1 on"]],
                         ["", 11, []]]


def test_hiding_animals_keeps_the_menu_open_and_is_remembered(tmp_path):
    r = page(tmp_path, SETUP + r"""
await boot(base, '/app/recordings', ['recordings']);
await click(hideButton());
await click(item('Dog'));
const open = $$('.menu__item').length;
await click(item('Squirrel'));
report({ open, search: decodeURIComponent(location.search), tiles: tiles(), cards: cards().length,
         kept: JSON.parse(localStorage.getItem('at:hideAnimals')),
         checked: $$('.menu__item').filter(b => b.getAttribute('aria-checked') === 'true').length });
""")
    assert r["open"] == 3 and r["checked"] == 2
    assert r["search"] == "?hide=Dog,Squirrel"
    assert r["tiles"] == ["*unusual 1", "Coyote 1"] and r["cards"] == 1
    assert r["kept"] == ["Dog", "Squirrel"]


def test_a_device_that_hid_the_dogs_still_does(tmp_path):
    r = page(tmp_path, SETUP + r"""
localStorage.setItem('at:hideDogs', 'true');
await boot(base, '/app/recordings', ['recordings']);
report({ asked: asked('/api/recordings')[0].query.hide, cards: cards().length });
""")
    assert r["asked"] == "Dog" and r["cards"] == 5


def test_a_link_to_a_hidden_animal_shows_its_tile(tmp_path):
    r = page(tmp_path, SETUP + r"""
localStorage.setItem('at:hideAnimals', '["Dog"]');
await boot(base, '/app/recordings?kind=Dog', ['recordings']);
report({ tiles: tiles(), cards: cards().length });
""")
    assert "Dog 6 on" in r["tiles"] and r["cards"] == 6


def test_a_few_clips_over_many_days_are_listed_by_month(tmp_path):
    r = page(tmp_path, SETUP + r"""
archive.clips = [0, 3, 6, 9, 25].map(d => Object.assign(clip(t0 - d * 86400, 'Coyote'),
  { kind: 'Coyote', unusual: true })).concat(some(6, 'Dog', 0));
const heads = () => $$('.dayhead__title').map(x => x.textContent);
await boot(base, '/app/recordings?unusual=1', ['recordings']);
report({ heads: heads(), notes: $$('.clip__flag').filter(x => !x.hidden).length });
""")
    assert r["heads"] == ["December 2026", "November 2026"]
    assert r["notes"] == 0          # every clip in this list is unusual
