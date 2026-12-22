"""Asking the archive in plain words (core/ask.js), and the words it answers with.

The search this replaced matched the letters typed against file names; of
eleven plain questions it failed eight (2026-12-22). Here a small archive of
thirty nights is asked, on Friday 11 December 2026 at noon.
"""
from __future__ import annotations

import json

import pytest

from client_page import page

NIGHTS = r"""
const A = await import(base + 'core/ask.js');
const W = await import(base + 'core/words.js');
const list = [];
for (let d = 1; d <= 30; d++) {
  const day = new Date(Date.parse('2026-12-11T00:00:00Z') - d * 864e5).toISOString().slice(0, 10);
  list.push(clip(at(day + 'T22:10:00Z'), 'Deer', 'back'), clip(at(day + 'T18:00:00Z'), 'Golden dog', 'back', { pet: true }));
  if (d % 2) list.push(clip(at(day + 'T09:00:00Z'), 'Squirrel', 'cam1', { species: ['Fox Squirrel'] }));
  if (d % 5 === 0) list.push(clip(at(day + 'T03:00:00Z'), 'Raccoon', 'back'));
}
list.push(clip(at('2026-12-07T02:30:00Z'), 'Coyote', 'back', { species: ['Coyote'] }));
const world = A.makeWorld(new Archive(list).visits());
const say = ask => { const h_ = A.headline(ask, world); return [h_.who.say, h_.when.say, h_.where.say].join(' | '); };
const put = q => { const ask = A.fromQuery(q, world); const r = A.answer(ask, world); return [say(ask), r.visits.length, r.text]; };
"""


@pytest.fixture()
def ask(tmp_path):
    return lambda script: page(tmp_path, NIGHTS + script)


@pytest.mark.parametrize("typed, headline, visits, text", [
    ("", "Everyone | this week | front and back", 11, "11 wild visits. Nothing out of the ordinary."),
    ("raccoons", "Raccoons | at any time | front and back", 6, "6 visits. Last seen on Sunday at 3:00 AM."),
    ("deer on saturday night", "Deer | on Saturday night | front and back", 1, "1 visit, at 10:10 PM."),
    ("golden dog this week", "The golden dog | this week | front and back", 6, "6 visits."),
    ("what came last night", "Everyone | last night | front and back", 1, "1 wild visit. Nothing out of the ordinary."),
    ("dec 7", "Everyone | on Monday | front and back", 2, "2 wild visits. Nothing out of the ordinary."),
    # one letter short, and still squirrels
    ("squirels", "Squirrels | at any time | front and back", 15,
     "15 visits, mostly between 8 AM and 10 AM. Last seen yesterday at 9:00 AM."),
    # the species the model named, not only the kind; and no fox
    ("fox squirrel", "Fox squirrels | at any time | front and back", 15,
     "15 visits, mostly between 8 AM and 10 AM. Last seen yesterday at 9:00 AM."),
])
def test_a_question_becomes_the_headline_and_an_answer(ask, typed, headline, visits, text):
    assert ask("report(put({ q: %s }));" % json.dumps(typed)) == [headline, visits, text]


@pytest.mark.parametrize("typed, visits, text", [
    # Nothing that fits is no empty page: it says so and shows the nearest thing.
    ("coyote last week", 1, "None last week. The nearest was here on Monday at 2:30 AM. These are all the visits."),
    ("deer in front", 30, "Never in front in 31 days. These are all the visits."),
    ("bobcat", 1, "A bobcat has not been here in 31 days. These are the rarest visitors so far."),
    ("qwerty", 1, "“qwerty” means nothing to me. These are the rarest visitors so far."),
])
def test_a_question_without_a_visit_is_no_dead_end(ask, typed, visits, text):
    assert ask("report(put({ q: %s }).slice(1));" % json.dumps(typed)) == [visits, text]


@pytest.mark.parametrize("typed, headline, visits", [
    # The last animal of a sentence used to be the only one that counted.
    ("deer and raccoons", "Deer and raccoons | at any time | front and back", 36),
    ("coyote, raccoon or squirrel this week", "Coyotes, raccoons and squirrels | this week | front and back", 5),
    ("raccoons and the golden dog", "Raccoons and the golden dog | at any time | front and back", 36),
    # And whoever was to be left out was the one shown.
    ("no deer", "Everyone but deer | this week | front and back", 5),
    ("everyone except the golden dog", "Everyone but the golden dog | this week | front and back", 11),
    ("everything but the dogs or deer", "Everyone but deer and dogs | this week | front and back", 5),
    ("not the deer last night but raccoons", "Raccoons | last night | front and back", 6),
    ("without dogs raccoons", "Raccoons | at any time | front and back", 6),
    ("nothing but deer", "Deer | at any time | front and back", 30),
    ("dogs but not the golden dog", "All dogs but the golden dog | at any time | front and back", 0),
    ("not identified", "Rare visitors | at any time | front and back", 1),
    ("strange deer", "Deer | at any time | front and back", 30),
    ("fox squirrels and deer", "Squirrels and deer | at any time | front and back", 45),
    ("bobcats and deer", "Deer | at any time | front and back", 30),
])
def test_several_animals_and_all_but_some(ask, typed, headline, visits):
    assert ask("report(put({ q: %s }).slice(0, 2));" % json.dumps(typed)) == [headline, visits]


def test_one_of_several_that_never_came_is_said(ask):
    assert ask("report(put({ q: 'bobcats and deer' })[2]);") == "A bobcat has not been here in 31 days. These are the deer."


def test_last_friday_is_not_today(ask):
    out = ask("report(['friday', 'last friday', 'last sunday', 'sunday'].map(q => A.fromQuery({ q }, world).when));")
    assert out == ["2026-12-11", "2026-12-04", "2026-12-06", "2026-12-06"]


def test_visits_of_one_day_name_the_day_once(ask):
    out = ask(r"""
      const w = A.makeWorld(new Archive(['11-30T02:51', '11-30T03:25', '11-30T03:50'].map(t => clip(at('2026-' + t + ':00Z'), 'Opossum'))
        .concat(clip(at('2026-11-29T21:00:00Z'), 'Fox'), list)).visits());
      report(['opossums in november', 'fox in november'].map(q => A.answer(A.fromQuery({ q }, w), w).text));
    """)
    assert out == ["3 visits, all on Nov 30 at 2:51 AM, 3:25 AM and 3:50 AM.", "1 visit, on Nov 29 at 9:00 PM."]


def test_a_clip_s_number_finds_that_visit(ask):
    # What a log line or an old message holds.
    assert ask("report(put({ q: String(at('2026-12-07T02:30:00Z')) }));")[1:] == [1, "The visit with clip 1796610600."]


def test_the_dogs_are_left_out_only_when_nobody_is_named(ask):
    out = ask(r"""
      const all = A.answer(A.fromQuery({}, world), world);
      const dogs = A.answer(A.fromQuery({ who: 'Golden dog', when: 'week' }, world), world);
      report({ who: [...new Set(all.visits.map(v => v.who))].sort(), hidden: all.hidden.map(d => [d.say, d.times]), dogs: dogs.visits.length });
    """)
    assert out == {"who": ["Coyote", "Deer", "Raccoon", "Squirrel"], "hidden": [["the golden dog", "6 times"]], "dogs": 6}


def test_a_choice_counts_what_it_will_show(ask):
    # "Everyone 17" led to a page of 11: the dogs were counted and not shown.
    out = ask(r"""
      const now_ = A.fromQuery({}, world);
      const wrong = [];
      for (const list of [A.whoChoices, A.whenChoices, A.whereChoices]) {
        for (const c of list(now_, world)) {
          const r = A.answer(c.to, world);
          const shown = /^(None|Never)/.test(r.text) ? 0 : r.visits.length;
          if (c.n !== shown) wrong.push([c.say, c.n, shown, r.text]);
        }
      }
      for (const d of A.dayChoices(now_, world, 5)) {
        if (!d.to) continue;
        const r = A.answer(d.to, world);
        const shown = /^None/.test(r.text) ? 0 : r.visits.length;
        if (d.n !== shown) wrong.push([d.say, d.n, shown, r.text]);
      }
      report({ wrong, everyone: A.whoChoices(now_, world)[0].n, current: A.whenChoices(now_, world).filter(c => c.current).map(c => c.say) });
    """)
    assert out == {"wrong": [], "everyone": 11, "current": ["This week"]}


def test_the_address_holds_the_question(ask):
    out = ask(r"""
      const there = [{ q: 'raccoons last week' }, { q: 'deer in the back on dec 5' }, { q: 'fox squirrel' }, { q: 'anything rare' },
        { q: 'deer and raccoons in the back' }, { q: 'everyone but deer and the golden dog' }, {}]
        .map(q => A.fromQuery(q, world));
      const clean = q => Object.fromEntries(Object.entries(q).filter(e => e[1] !== null));
      report(there.map(a => { const q = clean(A.toQuery(a)); return [q, say(a) === say(A.fromQuery(q, world))]; }));
    """)
    assert all(same for _, same in out), out
    assert out[-1][0] == {}, "the usual page has a bare address"


@pytest.mark.parametrize("old, new", [
    # The archive page there was before: bookmarks and the links in old alerts.
    ("species=Raccoon&view=month&year=2026&month=12", "Raccoons | in December | front and back"),
    ("date=2026-12-05&cameras=back", "Everyone | on Saturday | in the back"),
    ("from=2026-12-01&to=2026-12-03", "Everyone | from Dec 1 to Dec 3 | front and back"),
    ("kind=Deer", "Deer | at any time | front and back"),
    ("kind=Deer,Raccoon", "Deer and raccoons | at any time | front and back"),
    ("location=Asker", "Everyone | this week | in front"),
    ("location=Back Yard&kind=Raccoon", "Raccoons | at any time | in the back"),
    ("unusual=1", "Rare visitors | at any time | front and back"),
    ("q=coyote", "Coyotes | at any time | front and back"),
    ("sort=oldest&hide=Dog", "Everyone | this week | front and back"),
])
def test_an_old_link_still_leads_there(ask, old, new):
    out = ask("report(say(A.fromQuery(A.fromOldQuery(Object.fromEntries(new URLSearchParams(%s))), world)));" % json.dumps(old))
    assert out.lower() == new.lower()


def test_what_is_typed_goes_before_what_the_address_says(ask):
    assert ask("report(say(A.fromQuery({ q: 'deer last night', who: 'Raccoon', when: 'week', where: 'cam1' }, world)));") \
        == "Deer | last night | in front"


def test_a_clip_that_is_being_deleted_is_nowhere(ask):
    out = ask(r"""
      const gone = list.find(c => c.who === 'Coyote').path;
      const w = A.makeWorld(new Archive(list).visits(), p => p === gone);
      report([w.visits.some(v => v.who === 'Coyote'), w.total.Coyote || 0, world.total.Coyote]);
    """)
    assert out == [False, 0, 1]


def test_the_line_about_the_last_night(ask):
    out = ask(r"""
      const none = A.makeWorld(new Archive([clip(at('2026-12-08T12:00:00Z'), 'Deer', 'back')]).visits());
      report([A.lastNight(world, 'back'), A.lastNight(world, 'cam1'), A.lastNight(none, 'back')]);
    """)
    assert out[0] == "Last night: a deer at 10:10 PM. Nothing out of the ordinary."
    assert out[1] == out[2] == "A quiet night. No wild visitor came."


def test_the_words_for_animals_days_and_places(ask):
    out = ask(r"""
      const t = W.dayFromKey('2026-12-11');
      const two = [{ id: 'a', name: 'Front Door', location: 'Asker' }, { id: 'b', name: 'Front Door', location: 'Otteson' },
        { id: 'c', name: 'Jess Dahua Back Yard', location: 'Back Yard' }];
      report({
        many: ['Red Fox', 'Deer', 'Canada Goose', 'Turkey', 'Domestic Pony'].map(W.manyOf),
        one: [W.oneOf('Opossum'), W.oneOf('Spotted dog', true), W.oneOf('Rex', true), W.oneOf('Golden dog and Rex', true), W.oneOf('Person')],
        days: ['2026-12-11', '2026-12-10', '2026-12-05', '2026-12-04', '2025-12-04'].map(k => W.onDay(W.dayFromKey(k), t)),
        long: [0, 59, 60, 7300, 200000].map(W.howLong),
        place: two.map(c => W.placeName(c.id, two)), inside: two.map(c => W.inPlace(c.id, two)),
        twins: ['a', 'b'].map(id => W.placeName(id, [{ id: 'a', name: 'Shed' }, { id: 'b', name: 'Shed' }]))
      });
    """)
    assert out["many"] == ["red foxes", "deer", "canada geese", "turkeys", "domestic ponies"]
    assert out["one"] == ["an opossum", "the spotted dog", "Rex", "the golden dog and Rex", "somebody"]
    assert out["days"] == ["today", "yesterday", "on Saturday", "on Dec 4", "on Dec 4, 2025"]
    assert out["long"] == ["1 second", "59 seconds", "1 minute", "2 hours", "2 days"]
    assert out["place"] == ["Front door, Asker", "Front door, Otteson", "Back yard"]
    assert out["inside"] == ["in front, Asker", "in front, Otteson", "in the back"]
    assert out["twins"] == ["Shed, a", "Shed, b"]


def test_a_phone_in_another_zone_reads_the_yard_s_clock(tmp_path):
    out = page(tmp_path, r"""
      const W = await import(base + 'core/words.js');
      const iso = '2026-12-10T21:04:00-06:00';                       // now is 6 AM on the 11th in the yard
      report([W.clockOf(W.wall(iso)), W.dayWord(W.dayOf(W.wall(iso)), W.dayOf(W.wallNow(iso))), W.clockOf(W.wallNow(iso))]);
    """, tz="Asia/Tokyo")
    assert out == ["9:04 PM", "yesterday", "6:00 AM"]


def test_the_video_is_laid_so_that_the_animal_stays_in_the_picture(tmp_path):
    out = page(tmp_path, r"""
      const F = await import(base + 'core/follow.js');
      const follow = { width: 2688, height: 1520, size: 200, points: [[2, 100, 1400], [4, 1300, 800], [6, 2650, 100]] };
      const places = [0, 2, 3, 4, 5, 6, 9].map(t => F.placeOf(follow, 390, 520, t));
      const seen = places.map((p, i) => { const a = F.animalAt(follow.points, [0, 2, 3, 4, 5, 6, 9][i]), k = p.width / 2688;
        return [a[0] * k - p.x, a[1] * k - p.y]; });
      report({
        covered: places.every(p => p.x >= 0 && p.y >= 0 && p.width - p.x >= 390 - 1e-6 && p.height - p.y >= 520 - 1e-6),
        inside: seen.every(([x, y]) => x >= 0 && x <= 390 && y >= 0 && y <= 520), middle: seen[3].map(Math.round),
        between: F.animalAt(follow.points, 3),
        part: F.sightedIn([{ start_time: 12, end_time: 20 }, { start_time: 9 }, { species: 'x' }]), none: F.sightedIn([])
      });
    """)
    assert out["covered"], "never an edge of the video in the picture"
    assert out["inside"] and out["middle"] == [195, 239]
    assert out["between"] == [700, 1100]
    assert out["part"] == {"from": 7.5, "to": 22} and out["none"] == {"from": 0, "to": None}


def test_what_is_wrong_is_said_and_a_figure_that_is_missing_is_no_good_one(tmp_path):
    out = page(tmp_path, r"""
      const H = await import(base + 'core/health.js');
      const well = { cameras: [{ id: 'cam1', status: 'connected' }], system: { disk_percent: 70, memory_percent: 50, recording_disk: { percent: 60 } } };
      const off = (cam, sys) => H.troubles({ cameras: [Object.assign({ id: 'back', status: 'connected' }, cam)], system: Object.assign({}, well.system, sys) }, PLACES);
      report({ well: [H.troubles(well, PLACES), H.allWell(well)],
        camera: off({ status: 'disconnected', frame_age: 250 }), never: off({ status: 'disconnected', frame_age: null }),
        unread: off({}, { disk_percent: null }), full: off({}, { disk_percent: 95.7 }), own: off({}, { recording_disk: { percent: 97 } }),
        kept: off({}, { unsaved_recordings: { count: 2 } }), nothing: H.allWell({ system: {} }) });
    """)
    assert out["well"] == [[], "All cameras and disks are well."]
    assert out["camera"] == ["Back yard has sent no picture for 4 minutes."]
    assert out["never"] == ["Back yard has sent no picture."]
    assert out["unread"] == ["How full the archive is could not be read."]
    assert out["full"] == ["The archive is 95% full. When it is full, nothing more is kept."]
    assert out["own"] == ["The computer’s own disk is 97% full. When it is full, clips stop short."]
    assert out["kept"] == ["2 recordings could not be moved to the archive yet. They are tried again every few minutes."]
    assert out["nothing"] == "All cameras are well."
