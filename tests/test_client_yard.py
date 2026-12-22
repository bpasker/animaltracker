"""The yard page: everybody who came on a day, in one picture.

The real page runs under Node. Its canvas takes any drawing order and its
films play on the test's clock (fixtures/client_yard.mjs), so what is tested is
what a visitor can do with it, not how it looks.
"""
from __future__ import annotations

import json

import pytest

from client_page import FIXTURES, page

HEAD = """
const { back, broken, choices, drawn, films, mode, placeOf, server, touch, visit, words, world, yard, Y } =
  await import(%s);
const press = async (el, ms) => { await click(el); await tick(ms || 900); };
const title = () => $('.yard__title');
const act = () => $('.yard__top .yard__act');
const tag = id => Y().scene.items.find(i => i.v.id === id).tag;
const up = () => $$('.yard__reels video').length;
""" % json.dumps((FIXTURES / "client_yard.mjs").as_uri())


def run(tmp_path, script):
    return page(tmp_path, HEAD + script)


def test_the_newest_day_opens_and_everybody_in_it_moves(tmp_path):
    seen = run(tmp_path, """
        await yard(base, '/app/yard');
        report({ title: title().textContent, act: act().textContent, hint: words('.yard__hint'), tags: $$('.yard__tag').map(t => t.getAttribute('aria-label')),
                 playing: !films[0].paused, drawn: drawn.length > 0, wide: Y().wide });
    """)
    assert seen["title"] == "Yesterday" and seen["act"] == "Pause" and seen["playing"] and seen["drawn"]
    assert seen["hint"] == "Click somebody" and not seen["wide"], "the whole yard first, then in among them"
    assert seen["tags"] == ["Deer, Yesterday 6:06 PM", "Deer, Yesterday 6:06 PM", "Spotted dog, Yesterday 6:06 PM"]


def test_touching_somebody_picks_them_and_everyone_brings_the_rest_back(tmp_path):
    seen = run(tmp_path, """
        await yard(base, '/app/yard');
        const it = Y().scene.items.find(i => i.on && i.a > 0.5);
        await touch(...placeOf(it.v.id));
        const one = { mode: mode(), same: Y().sel === it, url: url(), name: words('.yard__name'), when: words('.yard__when'),
                      others: Y().scene.items.filter(i => i.wanted).length };
        await press(act());
        report({ one, id: it.v.id, after: { mode: mode(), url: url(), depth: depth(), all: Y().scene.items.every(i => i.wanted) } });
    """)
    assert seen["one"]["mode"] == "one" and seen["one"]["same"] and seen["one"]["others"] == 1
    assert seen["one"]["url"] == f"/app/yard?visit={seen['id']}"
    assert seen["one"]["when"] == "Yesterday, 6:06 PM"
    assert seen["after"] == {"mode": "yard", "url": "/app/yard", "depth": 0, "all": True}


def test_leaving_a_visit_goes_back_in_history_instead_of_piling_up(tmp_path):
    seen = run(tmp_path, """
        await yard(base, '/app/yard');
        await press(tag('1796990001'));
        await press($$('.yard__one .yard__act')[1], 2500);
        const whole = { mode: mode(), depth: depth(), url: url(), button: $$('.yard__one .yard__act')[1].textContent, loop: Y().scene.el.paused };
        await press($$('.yard__one .yard__act')[1], 1500);
        const best = { mode: mode(), depth: depth(), playing: !Y().scene.el.paused };
        fire(document, 'keydown', { key: 'Escape' }); await tick(900);
        report({ whole, best, end: { mode: mode(), depth: depth() } });
    """)
    assert seen["whole"] == {"mode": "whole", "depth": 2, "url": "/app/yard?visit=1796990001&whole=1",
                             "button": "Back to the best part", "loop": True}
    assert seen["best"] == {"mode": "one", "depth": 1, "playing": True}
    assert seen["end"] == {"mode": "yard", "depth": 0}


def test_back_and_a_link_lead_to_the_same_place(tmp_path):
    seen = run(tmp_path, """
        await yard(base, '/app/yard?show=2026-12-10&visit=1796990002&whole=1', 6000);
        const link = [mode(), Y().sel.v.id];
        await press(act());
        const all = [mode(), url(), depth()];
        await press(title());
        await back();
        report({ link, all, back: [mode(), url()] });
    """)
    assert seen["link"] == ["whole", "1796990002"]
    assert seen["all"] == ["yard", "/app/yard?show=2026-12-10", 0], "there was nothing to go back to"
    assert seen["back"] == ["yard", "/app/yard?show=2026-12-10"]


def test_an_animal_goes_where_the_finger_leads_it(tmp_path):
    seen = run(tmp_path, """
        await yard(base, '/app/yard?visit=1796990001');
        const s = Y(), v = s.sel.v;
        s.scene.seek(v.off + 20); await tick(200);
        s.scene.el.pause();
        await tick(1500);
        const from = placeOf(v.id);
        const c = $('.yard__picture');
        const p = (type, x) => fire(c, type, { pointerId: 1, pointerType: 'touch', clientX: x, clientY: from[1] });
        const u0 = s.scene.into(s.sel);
        p('pointerdown', from[0]);
        for (let k = 1; k <= 8; k++) { p('pointermove', from[0] + k * 12); await tick(70); }
        const led = { u: s.scene.into(s.sel), held: s.scene.el.paused, mode: mode() };
        p('pointerup', from[0] + 96); await tick(300);
        report({ u0, led, after: { playing: !s.scene.el.paused, mode: mode(), url: url() } });
    """)
    assert seen["led"]["u"] > seen["u0"] + 5 and seen["led"]["held"] and seen["led"]["mode"] == "one"
    assert seen["after"] == {"playing": True, "mode": "one", "url": "/app/yard?visit=1796990001"}, "a drag is not a tap"


def test_the_days_and_the_animals_are_there_to_choose_from(tmp_path):
    seen = run(tmp_path, """
        await yard(base, '/app/yard');
        await press(title());
        const choose = { mode: mode(), sum: words('.yard__sum'), choices: choices(), open: title().getAttribute('aria-expanded') };
        await press($$('.yard__choose .yard__pick').find(b => /Raccoon/.test(b.textContent)), 3000);
        const raccoon = { mode: mode(), title: title().textContent, url: url(), depth: depth(), up: up() };
        await back();
        await tick(2500);
        report({ choose, raccoon, back: { url: url(), title: title().textContent, up: up() } });
    """)
    assert seen["choose"]["sum"] == "2 deer and the spotted dog" and seen["choose"]["open"] == "true"
    assert seen["choose"]["choices"] == ["Yesterday10th", "Wednesday9th", "Spotted dog9", "Deer2", "Raccoon1"]
    assert seen["raccoon"] == {"mode": "yard", "title": "Raccoon", "url": "/app/yard?show=raccoon", "depth": 1, "up": 1}
    assert seen["back"] == {"url": "/app/yard", "title": "Yesterday", "up": 1}, "one film at a time"


def test_all_visits_of_an_animal_open_with_the_same_one_in_hand(tmp_path):
    seen = run(tmp_path, """
        await yard(base, '/app/yard?visit=1796990001');
        const label = words('.yard__act--other');
        await press($('.yard__act--other'), 3500);
        const own = { title: title().textContent, act: act().textContent, url: url() };
        await press(tag('1796990002'));
        const back_ = words('.yard__act--other');
        report({ label, own, back_ });
    """)
    assert seen["label"] == "See all 2 visits"
    assert seen["own"] == {"title": "Deer", "act": "Pause", "url": "/app/yard?show=deer"}
    assert seen["back_"] == "See everyone yesterday"


def test_the_only_visit_of_an_animal_says_so(tmp_path):
    seen = run(tmp_path, """
        await yard(base, '/app/yard?show=2026-12-09&visit=1796900001');
        const raccoon = [words('.yard__when'), words('.yard__act--other'), $('.yard__name').disabled, $('.yard__act--clip').href];
        report({ raccoon });
    """)
    assert seen["raccoon"] == ["Wednesday, 5:20 AM. The only raccoon in seven days.", None, True,
                               "/app/clips/back/2026/12/10/1796900001_x.mp4"]


def test_a_clip_that_does_not_load_leaves_the_best_part_playing(tmp_path):
    seen = run(tmp_path, """
        const { api } = await import(base + 'core/api.js');
        broken.add(api.clipUrl('back/2026/12/10/1796990001_x.mp4'));
        await yard(base, '/app/yard?visit=1796990001');
        await press($$('.yard__one .yard__act')[1], 2500);
        report({ mode: mode(), url: url(), said: toasts(), playing: !Y().scene.el.paused, button: $$('.yard__one .yard__act')[1].textContent });
    """)
    assert seen["mode"] == "one" and seen["url"] == "/app/yard?visit=1796990001" and seen["playing"]
    assert seen["said"] == ["Could not play the whole visit | The clip did not load. The best part of it still plays here."]
    assert seen["button"] == "Watch the whole visit"


def test_a_day_that_does_not_load_leaves_the_one_that_is_up(tmp_path):
    seen = run(tmp_path, """
        broken.add('/yard/back/films/eve-1.mp4');
        await yard(base, '/app/yard');
        await press(title());
        await press($$('.yard__choose .yard__pick').find(b => /Wednesday/.test(b.textContent)), 3000);
        report({ said: toasts(), title: title().textContent, url: url(), up: up(), playing: !Y().scene.el.paused });
    """)
    assert seen["said"][0].startswith("Could not load Wednesday")
    assert seen["title"] == "Yesterday" and seen["url"] == "/app/yard?show=2026-12-10" and seen["up"] == 1 and seen["playing"]


@pytest.mark.parametrize("change, title, action, asks", [
    ("enabled: false", "The yard is switched off", "Open Settings", False),
    ("preparing: true", "The yard is being prepared", "Find a visit", True),
    ("days: 7", "Nobody to show yet", "Find a visit", True),
])
def test_without_a_yard_the_page_says_why(tmp_path, change, title, action, asks):
    seen = run(tmp_path, """
        const full = server.index;
        server.index = Object.assign({}, full, { views: [], cameras: [], camera: null, %s });
        const { store } = await yard(base, '/app/yard');
        const note = { title: words('.yard__notetitle'), action: $('.yard__note a').textContent, top: $('.yard__top').hidden };
        server.index = full;
        await tick(61000 + 5000);
        const waited = $('.yard__note').hidden;
        store.set({ visible: false }); await tick(1000);
        store.set({ visible: true }); await tick(5000);
        report({ note, waited, later: { title: title().textContent, note: $('.yard__note').hidden } });
    """ % change)
    assert seen["note"] == {"title": title, "action": action, "top": True}
    assert seen["waited"] == asks, "it comes by itself once there is one"
    assert seen["later"] == {"title": "Yesterday", "note": True}, "or when the page is looked at again"


def test_a_server_that_does_not_answer_can_be_asked_again(tmp_path):
    seen = run(tmp_path, """
        server.answer = req => { throw new TypeError('Failed to fetch'); };
        await yard(base, '/app/yard');
        const note = words('.yard__notetitle');
        server.answer = null;
        await press(button('Try again'), 5000);
        report({ note, title: title().textContent, gone: $('.yard__note').hidden });
    """)
    assert seen == {"note": "Could not load the yard", "title": "Yesterday", "gone": True}


def test_a_browser_that_cannot_draw_it_is_told_so(tmp_path):
    seen = run(tmp_path, """
        world.webgl = false;
        const app = await yard(base, '/app/yard');
        const note = words('.yard__notetitle');
        app.router.navigate('/app/find'); await tick(500);
        report({ note, left: $$('.yard').length });
    """)
    assert seen == {"note": "This browser cannot draw the yard", "left": 0}


def test_a_phone_saving_power_starts_at_a_touch(tmp_path):
    seen = run(tmp_path, """
        world.plays = false;
        await yard(base, '/app/yard');
        const stuck = act().textContent;
        world.plays = true;
        await press(act());
        report({ stuck, after: act().textContent, playing: !Y().scene.el.paused });
    """)
    assert seen == {"stuck": "Play", "after": "Pause", "playing": True}


@pytest.mark.parametrize("wait", [0, 30, 60, 90, 130, 500, 2500])
def test_leaving_at_any_moment_leaves_nothing_behind(tmp_path, wait):
    seen = run(tmp_path, """
        let late = 0;
        process.on('unhandledRejection', () => { late += 1; });
        const app = await yard(base, '/app/yard?visit=1796990001&whole=1', %d);
        app.router.navigate('/app/find');
        await tick(8000);
        report({ late, videos: up(), left: films.filter(f => f.src).length, textures: world.textures,
                 mark: document.documentElement.className, meta: $$('meta').length });
    """ % wait)
    assert seen["late"] == 0 and seen["videos"] == 0 and seen["left"] == 0
    assert seen["mark"] == "" and seen["meta"] == 0


def test_going_from_yard_to_yard_does_not_fill_the_graphics_card(tmp_path):
    seen = run(tmp_path, """
        const app = await yard(base, '/app/yard');
        const count = [];
        for (let k = 0; k < 4; k++) {
          app.router.navigate('/app/yard?show=2026-12-09'); await tick(3000);
          app.router.navigate('/app/yard?show=2026-12-10'); await tick(3000);
          count.push(world.textures);
        }
        report({ count, up: up() });
    """)
    assert len(set(seen["count"])) == 1 and seen["up"] == 1


def test_a_clip_being_deleted_is_not_shown_and_comes_back_with_undo(tmp_path):
    seen = run(tmp_path, """
        const app = await yard(base, '/app/yard');
        const ids = () => Y().scene.items.map(i => i.v.id.slice(-1)).join('');
        app.store.set({ deletingClips: { 'back/2026/12/10/1796990002': 'pending' } }); await tick(3000);
        const during = ids();
        app.store.set({ deletingClips: {} }); await tick(3000);
        report({ during, after: ids() });
    """)
    assert seen == {"during": "13", "after": "123"}


def test_a_new_visitor_is_there_when_the_phone_comes_out_of_the_pocket(tmp_path):
    seen = run(tmp_path, """
        const { store } = await yard(base, '/app/yard');
        store.set({ visible: false });
        const asleep = Y().scene.el.paused;
        await tick(300000);
        server.index = JSON.parse(JSON.stringify(server.index));
        server.index.views[0].film = 'day-2.mp4';
        server.visits['2026-12-10'] = server.visits['2026-12-10'].concat(visit('1796990009', 'Coyote', 120, 400, 900));
        store.set({ visible: true });
        await tick(3000);
        report({ asleep, names: Y().scene.items.map(i => i.v.name), up: up() });
    """)
    assert seen == {"asleep": True, "names": ["Deer", "Deer", "Spotted dog", "Coyote"], "up": 1}


def test_the_words_for_who_came(tmp_path):
    seen = run(tmp_path, """
        const { whoCame, allVisitsLabel, dayInFull } = await import(base + 'views/yard.js');
        const { manyOf } = await import(base + 'core/words.js');
        const some = (...names) => whoCame(names.map(n => ({ name: n, pet: n === 'Spotted dog' || n === 'Rex' })));
        report([some('Deer'), some('Opossum', 'Squirrel', 'Squirrel'), some('Spotted dog', 'Rex', 'Coyote'), some(),
                manyOf('Red Fox'), manyOf('Deer'), manyOf('Bobcat'), manyOf('Canada Goose'), manyOf('Turkey'),
                allVisitsLabel({ count: 7, came: 21 }), allVisitsLabel({ count: 5, came: 5 }),
                ['2026-12-11', '2026-12-10', '2026-12-05', '2026-12-04', '2026-12-02'].map(dayInFull)]);
    """)
    assert seen == ["A deer", "2 squirrels and an opossum", "The spotted dog, Rex and a coyote", "",
                    "red foxes", "deer", "bobcats", "canada geese", "turkeys", "See 7 of 21 visits", "See all 5 visits",
                    ["Today", "Yesterday", "Saturday", "Friday the 4th", "Wednesday the 2nd"]]


def test_a_line_says_what_the_last_night_brought(tmp_path):
    seen = run(tmp_path, """
        await yard(base, '/app/yard');
        const line = $('.yard__night');
        const up_ = { text: line.textContent, on: line.classList.contains('is-on') };
        await press(tag('1796990001'));
        const one = line.classList.contains('is-on');
        await press(act());
        const again = line.classList.contains('is-on');
        await press(title());
        report({ up_, one, again, choosing: line.classList.contains('is-on') });
    """)
    assert seen["up_"] == {"text": "Last night: a raccoon at 9:04 PM. Nothing out of the ordinary.", "on": True}
    assert (seen["one"], seen["again"], seen["choosing"]) == (False, True, False), "it belongs to the whole yard"
