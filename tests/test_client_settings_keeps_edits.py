"""Unsaved edits on the settings page survive everything but the operator.

A restart rebuilt the form from the file and threw the draft away; a quiet
reload that landed while a save was out replaced the draft with the old file,
so a save that then failed had nothing to give back; a page hidden before its
first load had finished showed the skeleton for good; and leaving while a save
was out cut the request off and left its progress toast spinning.
"""
from __future__ import annotations

import pytest

from client_dom import config_payload, run_client


@pytest.fixture()
def run(tmp_path):
    def go(script, **config):
        return run_client(tmp_path, script, config=config_payload(tmp_path, **config))
    return go


def test_a_restart_keeps_the_draft_and_shows_what_else_changed(run):
    out = run(r"""
      let process_ = 'one';
      server.get['/api/cameras'] = () => ({ json: { cameras: [], process: process_ } });
      server.post['/api/system/restart'] = () => ({ json: { status: 'restarting', process: 'one' } });
      file.now.restart = { required: true, reasons: ['x'], supported: true, unit: 'animaltracker' };
      await startApp('/app/settings?section=cam1');
      type(box('Location'), 'By the pond');
      document.activeElement.blur();
      const before = unsaved();
      button('Restart now').click();
      await tick(50);
      byText('.dialog button', 'Restart service').click();
      await tick(500);
      /* While it is down the file is edited by hand, and the process changes. */
      file.now.cameras[0].name = 'Front gate';
      file.now.restart.required = false;
      process_ = 'two';
      await tick(6000);
      const banner = document.querySelector('.notice');
      report({
        before, after: unsaved(), location: box('Location').value, name: box('Name').value,
        banner: !!banner, toasts: toasts().map(t => t.title),
      });
    """)
    assert out["before"] == 1 and out["after"] == 1
    assert out["location"] == "By the pond"
    assert out["name"] == "Front gate"                       # untouched, so the file's value
    assert out["banner"] is False
    assert "Animal Tracker is back" in out["toasts"]


def test_a_restart_does_not_take_the_field_being_typed_in(run):
    out = run(r"""
      let process_ = 'one';
      server.get['/api/cameras'] = () => ({ json: { cameras: [], process: process_ } });
      server.post['/api/system/restart'] = () => ({ json: { status: 'restarting', process: 'one' } });
      file.now.restart = { required: true, reasons: ['x'], supported: true, unit: 'animaltracker' };
      await startApp('/app/settings?section=cam1');
      button('Restart now').click();
      await tick(50);
      byText('.dialog button', 'Restart service').click();
      await tick(500);
      const input = box('Location');
      type(input, 'By the p');
      file.now.restart.required = false;
      process_ = 'two';
      await tick(6000);
      report({ same: document.activeElement === input && input.isConnected, unsaved: unsaved(),
        banner: !!document.querySelector('.notice') });
    """)
    assert out == {"same": True, "unsaved": 1, "banner": False}


def test_a_failed_save_gives_the_edits_back_after_a_look_at_another_tab(run):
    out = run(r"""
      await startApp('/app/settings?section=cam1');
      type(box('Location'), 'By the pond');
      document.activeElement.blur();
      server.post['/api/config'] = () => ({ delay: 5000, down: true });
      button('Save changes').click();
      await tick(100);
      setHidden(true);
      await tick(1000);
      setHidden(false);
      await tick(1000);
      const during = box('Location').value;
      await tick(5000);
      report({ during, after: box('Location').value, unsaved: unsaved(), toasts: toasts() });
    """)
    assert out["during"] == out["after"] == "By the pond"
    assert out["unsaved"] == 1
    failed = [t for t in out["toasts"] if t["title"].startswith("Changes not saved")]
    assert len(failed) == 1 and "still here" in failed[0]["detail"]


def test_coming_back_to_the_tab_refreshes_a_form_with_unsaved_edits(run):
    out = run(r"""
      await startApp('/app/settings?section=cam1');
      type(box('Location'), 'By the pond');
      document.activeElement.blur();
      setHidden(true);
      file.now.cameras[0].name = 'Front gate';
      file.now.cameras[1].name = 'Back gate';
      setHidden(false);
      await tick(200);
      const shown = { location: box('Location').value, name: box('Name').value, unsaved: unsaved() };
      button('Save changes').click();
      await tick(200);
      report({ ...shown, saved: file.now.cameras.map(c => [c.name, c.location]) });
    """)
    assert out["location"] == "By the pond" and out["name"] == "Front gate" and out["unsaved"] == 1
    # The save writes the edit and does not put the old names back.
    assert out["saved"] == [["Front gate", "By the pond"], ["Back gate", None]]


def test_added_and_removed_cameras_survive_a_reload(run):
    out = run(r"""
      await startApp('/app/settings?section=cam2');
      button('Remove camera').click();
      await tick(50);
      byText('.dialog button', 'Remove camera').click();
      await tick(400);
      button('Add camera').click();
      await tick(50);
      const dlg = document.querySelector('.dialog');
      const of = label => dlg.querySelector('#' + byText('label', label, dlg).getAttribute('for'));
      type(of('Camera id'), 'cam9');
      type(of('Name'), 'Feeder');
      type(of('RTSP URI'), 'rtsp://10.0.0.9/a');
      byText('button', 'Add camera', dlg).click();
      await tick(400);
      document.activeElement.blur();
      setHidden(true);
      file.now.cameras[0].name = 'Front gate';
      setHidden(false);
      await tick(200);
      report({ unsaved: unsaved(), nav: document.querySelectorAll('[data-section^="cam"]')
        .map(b => b.dataset.section + ' ' + b.querySelector('[data-role="label"]').textContent) });
    """)
    assert out == {"unsaved": 2, "nav": ["cam1 Front gate", "cam9 Feeder"]}


def test_a_page_hidden_before_its_first_load_loads_when_it_is_shown(run):
    out = run(r"""
      server.get['/api/config'] = () => ({ json: copy(file.now), delay: 3000 });
      await startApp('/app/settings');
      setHidden(true);
      await tick(1000);
      setHidden(false);
      await tick(4000);
      report({ skeleton: !!document.querySelector('.skel'), form: !!document.querySelector('.settings__panel'),
        loads: asked('/api/config').map(e => e.end) });
    """)
    assert out == {"skeleton": False, "form": True, "loads": ["aborted", "ok"]}


@pytest.mark.parametrize("fails", [False, True])
def test_leaving_while_a_save_is_out_lets_it_finish_and_says_how(run, fails):
    out = run(r"""
      const FAILS = %s;
      await startApp('/app/settings?section=cam1');
      type(box('Location'), 'By the pond');
      server.post['/api/config'] = (url, body) => FAILS
        ? { status: 500, json: { error: 'disk full' }, delay: 2000 }
        : { ...saveToFile(body), delay: 2000 };
      button('Save changes').click();
      await tick(100);
      const { router } = await load('core/router.js');
      router.go('/live');
      await tick(100);
      const during = toasts().map(t => t.kind);
      await tick(3000);
      report({ path: location.pathname, during, end: server.log.filter(e => e.method === 'POST').map(e => e.end),
        toasts: toasts() });
    """ % ("true" if fails else "false"))
    assert out["path"] == "/app/live"
    assert out["during"] == ["progress"]
    assert out["end"] == ["ok"]                              # answered, not cut off
    assert [t["kind"] for t in out["toasts"]] == (["error"] if fails else ["success"])
    if fails:
        assert out["toasts"][0]["title"].startswith("Changes not saved")
        assert "disk full" in out["toasts"][0]["detail"]


def test_a_save_that_ends_during_the_next_visit_leaves_that_visit_alone(run):
    out = run(r"""
      await startApp('/app/settings?section=cam1');
      type(box('Location'), 'By the pond');
      server.post['/api/config'] = () => ({ down: true, delay: 2000 });
      button('Save changes').click();
      await tick(100);
      const { router } = await load('core/router.js');
      router.go('/live');
      await tick(100);
      router.go('/settings', { section: 'cam1' });
      await tick(200);
      type(box('Location'), 'On the fence');
      await tick(3000);
      report({ location: box('Location').value, unsaved: unsaved() });
    """)
    assert out == {"location": "On the fence", "unsaved": 1}
