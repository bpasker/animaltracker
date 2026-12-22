"""The frame around the pages: the three places, focus, the keyboard, old links, polls."""
from __future__ import annotations

import pytest

from client_dom import config_payload, run_client


@pytest.fixture()
def run(tmp_path):
    return lambda script: run_client(tmp_path, script, config=config_payload(tmp_path))


VISITS = r"""
  const clip = (n, iso) => ({ path: 'back/2026/12/10/' + n + '_x.mp4', time: iso, size: 9, thumb: '/clips/' + n + '.jpg' });
  server.get['/api/visits'] = () => ({ json: { tag: '1', timezone: 'UTC', names: ['Deer', 'Raccoon'], pets: {},
    cameras: [{ id: 'back', name: 'Back Yard' }], visits: [
      { who: 'Raccoon', camera: 'back', best: 0, clips: [clip(2, '2026-12-10T21:04:00Z')] },
      { who: 'Deer', camera: 'back', best: 0, clips: [clip(1, '2026-12-10T18:06:00Z')] }] } });
  const place = () => [...document.querySelectorAll('.places__item')].filter(a => a.getAttribute('aria-current')).map(a => a.textContent);
"""


def test_focus_goes_to_the_heading_of_a_new_view_only(run):
    out = run(r"""
      await startApp('/app/settings');
      const arrived = document.activeElement.tagName;
      const said = [...document.querySelectorAll('[aria-live="polite"]')].some(n => n.textContent === 'Settings');
      await section('cam1');
      const heading = document.activeElement.tagName + ' ' + document.activeElement.textContent;
      const { router } = await load('core/router.js');
      router.go('/monitor');
      await tick(100);
      report({ arrived, said, heading, next: document.activeElement.tagName + ' ' + document.activeElement.textContent });
    """)
    assert out["arrived"] == "H1" and out["said"] is True
    assert out["heading"] == "H2 Front"            # the section's own heading keeps it
    assert out["next"] == "H1 Monitor"


def test_a_server_error_in_another_section_stays_on_its_field(run):
    out = run(r"""
      await startApp('/app/settings?section=cam1');
      type(box('Location'), 'By the pond');
      server.post['/api/config'] = () => ({ status: 400, json: { error: 'invalid', problems: [
        { path: 'general.metrics_port', message: 'Port 9500 is taken' }] } });
      button('Save changes').click();
      await tick(500);
      const at = field('Metrics port');
      report({ section: location.search, error: at.querySelector('.field__error').textContent,
        focused: document.activeElement === at.querySelector('input') });
    """)
    assert out == {"section": "?section=general.system", "error": "Port 9500 is taken", "focused": True}


def test_hiding_the_page_during_a_poll_does_not_add_a_second_one(run):
    out = run(r"""
      server.get['/api/cameras'] = () => ({ json: { cameras: [], timezone: 'UTC' }, delay: 300 });
      await startApp('/app/settings');
      await tick(20000);
      const count = async () => { const at = asked('/api/cameras').length; await tick(60000); return asked('/api/cameras').length - at; };
      const before = await count();
      for (let i = 0; i < 4; i++) {
        while (asked('/api/cameras').some(e => e.end === null) === false) await tick(50);
        setHidden(true); await tick(20); setHidden(false); await tick(20);
      }
      await tick(1000);
      report({ before, after: await count() });
    """)
    assert out["before"] > 1
    assert abs(out["after"] - out["before"]) <= 1


def test_every_page_belongs_to_one_of_the_three_places(run):
    out = run(VISITS + r"""
      await startApp('/app/');
      const { router } = await load('core/router.js');
      const seen = { first: [location.pathname, place()] };
      for (const path of ['/monitor', '/settings', '/yard', '/find', '/clips/back/2026/12/10/2_x.mp4']) {
        router.go(path); await tick(100);
        seen[path.split('/')[1]] = place();
      }
      report({ seen, title: document.title });
    """)
    assert out["seen"] == {"first": ["/app/now", ["Now"]], "monitor": ["Now"], "settings": ["Now"], "yard": ["Yard"],
                           "find": ["Find"], "clips": ["Find"]}
    assert out["title"] == "Raccoon, Animal Tracker"


@pytest.mark.parametrize("old, new", [
    ("/app/live", "/app/now"),
    ("/app/live?camera=back", "/app/live?camera=back"),
    ("/app/recordings", "/app/find"),
    ("/app/recordings?species=Raccoon&sort=oldest", "/app/find?q=Raccoon"),
])
def test_an_old_address_leads_to_its_new_page_and_back_is_not_a_trap(run, old, new):
    out = run(VISITS + r"""
      let pushed = 0;
      const push = history.pushState;
      history.pushState = function (...a) { pushed += 1; return push.apply(this, a); };
      await startApp(%r);
      report([location.pathname + location.search, pushed]);
    """ % old)
    assert out == [new, 0], "replaced, or Back would lead straight here again"


def test_a_page_that_is_not_there_says_so_and_leads_on(run):
    out = run(VISITS + r"""
      await startApp('/app/nowhere');
      report([document.querySelector('.head h1').textContent, document.querySelector('.head p').textContent, !!byText('a', 'Find somebody')]);
    """)
    assert out == ["Nothing here", "No page answers to /app/nowhere.", True]


def test_the_keyboard_goes_everywhere_but_not_while_somebody_types(run):
    out = run(VISITS + r"""
      await startApp('/app/monitor');
      const keys = async (...all) => { for (const k of all) press(document.activeElement || document.body, k); await tick(100); };
      await keys('/');
      const find = [location.pathname, document.activeElement.id];
      await keys('g', 'y');                                          // two letters of a name, in the field
      const typing = location.pathname;
      document.activeElement.blur();
      await keys('g', 'n');
      const now = location.pathname;
      await keys('?');
      const help = document.querySelector('[role="dialog"]').textContent.includes('Find somebody');
      await keys('g', 's');
      const under = location.pathname;                               // not from under a dialog
      await keys('Escape'); await tick(500);
      report({ find, typing, now, help, under, closed: !document.querySelector('[role="dialog"]') });
    """)
    assert out == {"find": ["/app/find", "at-find"], "typing": "/app/find", "now": "/app/now", "help": True,
                   "under": "/app/now", "closed": True}


def test_a_new_question_leaves_the_focus_where_it_was_asked(run):
    out = run(VISITS + r"""
      await startApp('/app/find');
      const field_ = document.getElementById('at-find');
      field_.focus();
      type(field_, 'de'); await tick(400);
      type(field_, 'deer'); await tick(400);
      report([document.activeElement === field_, field_.value, location.search, document.querySelector('.find__say').textContent]);
    """)
    assert out == [True, "deer", "?q=deer", "Deer at any time"]
