"""The shell around the views: focus, search, the rail, polls, saved clips."""
from __future__ import annotations

import pytest

from client_dom import config_payload, run_client


@pytest.fixture()
def run(tmp_path):
    return lambda script: run_client(tmp_path, script, config=config_payload(tmp_path))


SEARCH = r"""
  const search = () => document.querySelector('header .search__input') || document.querySelector('.search__input');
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


def test_focus_is_not_left_nowhere_when_a_filter_takes_its_button_with_it(run):
    out = run(r"""
      await startApp('/app/recordings?q=zzz');
      const clear = button('Clear all');
      clear.focus(); clear.click();
      await tick(500);
      report({ gone: !clear.isConnected, url: location.search, focus: document.activeElement.tagName });
    """)
    assert out == {"gone": True, "url": "", "focus": "H1"}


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


def test_typing_a_search_keeps_the_caret(run):
    out = run(SEARCH + r"""
      await startApp('/app/recordings');
      const input = search();
      type(input, 'ea'); await tick(400);
      const here = { focused: document.activeElement === input, url: location.search };
      const { router } = await load('core/router.js');
      router.go('/monitor'); await tick(100);
      type(input, 'ea'); await tick(400);
      report({ here, away: { focused: document.activeElement === input, url: location.pathname + location.search } });
    """)
    assert out["here"] == {"focused": True, "url": "?q=ea"}
    assert out["away"] == {"focused": True, "url": "/app/recordings?q=ea"}


def test_escape_takes_the_filter_with_the_words(run):
    out = run(SEARCH + r"""
      await startApp('/app/recordings');
      const input = search();
      type(input, 'deer'); await tick(400);
      press(input, 'Escape'); await tick(400);
      const here = { value: input.value, url: location.search, focused: document.activeElement === input };
      const { router } = await load('core/router.js');
      router.go('/monitor'); await tick(100);
      type(input, 'deer'); press(input, 'Escape'); await tick(400);     // before the pause is over
      report({ here, away: location.pathname });
    """)
    assert out["here"] == {"value": "", "url": "", "focused": False}
    assert out["away"] == "/app/monitor"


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


def test_picking_a_camera_in_the_health_sheet_closes_it(run):
    out = run(r"""
      globalThis.innerWidth = 390;
      server.get['/api/cameras'] = () => ({ json: { cameras: [{ id: 'cam1', name: 'Front' }], timezone: 'UTC' } });
      await startApp('/app/monitor');
      document.querySelector('.topbar__status').click(); await tick(50);
      const sheet = document.querySelector('.sheet');
      const row = sheet.querySelector('a');
      row.click(); await tick(500);
      report({ opened: sheet.textContent.includes('Camera health'), open: !!document.querySelector('.sheet'),
        inert: document.getElementById('app').hasAttribute('inert'), path: location.pathname });
    """)
    assert out == {"opened": True, "open": False, "inert": False, "path": "/app/live"}


def test_the_rail_says_the_disk_could_not_be_read(run):
    out = run(r"""
      server.get['/api/monitor'] = () => ({ json: { cameras: [], system: { cpu_percent: 5, disk_percent: null } } });
      await startApp('/app/recordings');
      const at = document.querySelectorAll('.readout__label').find(n => n.textContent === 'Disk');
      report(at.closest('.readout').parentElement.textContent);
    """)
    assert "unavailable" in out and "0%" not in out and "nominal" not in out


@pytest.mark.parametrize("answer, detail", [
    ({"filename": "x.mp4", "path": "cam1/x.mp4", "seconds": 22.4}, "The last 22 s · x.mp4"),
    ({"filename": "x.mp4", "path": "cam1/x.mp4"}, "x.mp4"),       # an older server
])
def test_a_saved_clip_says_how_much_it_holds(tmp_path, answer, detail):
    out = run_client(tmp_path, r"""
      server.get['/api/cameras'] = () => ({ json: { cameras: [{ id: 'cam1', name: 'Front' }], timezone: 'UTC' } });
      server.post['/save_clip/cam1'] = () => ({ json: DATA.answer, delay: 500 });
      await startApp('/app/monitor');
      press(document.body, 'k', { metaKey: true });
      await tick(50);
      byText('[role="option"]', 'Save recent video from Front').click();
      await tick(100);
      const during = toasts().map(t => t.title);
      await tick(1000);
      report({ during, after: toasts().map(t => [t.title, t.detail]) });
    """, answer=answer)
    assert out["during"] == ["Saving recent video from Front…"]
    assert out["after"] == [["Clip saved from Front", detail]]
