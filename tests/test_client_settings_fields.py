"""What the settings controls accept, offer and count as a change."""
from __future__ import annotations

import pytest

from client_dom import config_payload, run_client

NOTIFY = {"pushover_app_token_env": "PUSHOVER_APP_TOKEN", "pushover_user_key_env": "PUSHOVER_USER_KEY"}


def camera(cid, name, **more):
    return {"id": cid, "name": name, "rtsp": {"uri": f"rtsp://10.0.0.1/{cid}"}, **more}


@pytest.fixture()
def run(tmp_path):
    def go(script, **config):
        return run_client(tmp_path, script, config=config_payload(tmp_path, **config))
    return go


def test_patrol_presets_are_ordered_and_species_are_not(run):
    cam = camera("cam1", "Front", exclude_species=["deer", "dog"],
                 onvif={"host": "10.0.0.1", "username_env": "A", "password_env": "B"},
                 ptz_tracking={"enabled": True, "self_track": True, "patrol_presets": ["Gate", "Pond"]})
    out = run(r"""
      await startApp('/app/settings?section=cam1');
      const presets = document.querySelectorAll('input').find(i => i.value === 'Gate, Pond');
      const counts = {};
      type(presets, 'Pond, Gate'); counts.reordered = unsaved();
      type(presets, 'gate, Pond'); counts.recased = unsaved();
      type(presets, 'Gate,Pond'); counts.same = unsaved();
      const chip = byText('section.field', 'Always ignore these species')
        .querySelectorAll('.chip').find(c => c.dataset.species === 'deer');
      chip.click(); counts.speciesOff = unsaved();
      chip.click(); counts.speciesBackLast = unsaved();
      report(counts);
    """, cameras=[cam])
    assert out == {"reordered": 1, "recased": 1, "same": 0, "speciesOff": 1, "speciesBackLast": 0}


def test_tabbing_through_a_rounded_number_changes_nothing(run):
    out = run(r"""
      await startApp('/app/settings?section=general.notifications');
      const input = box('Alert again after');
      const seen = { shown: input.value };
      input.focus(); input.blur();
      seen.passed = unsaved();
      type(input, '20'); input.blur();
      seen.edited = unsaved();
      type(input, '99999'); input.blur();
      seen.clamped = input.value;
      report(seen);
    """, general={"notification": {**NOTIFY, "cooldown_minutes": 7.5}})
    assert out == {"shown": "8", "passed": 0, "edited": 1, "clamped": "10080"}


def test_a_number_that_can_be_negative_gets_a_keyboard_with_a_minus(run):
    out = run(r"""
      await startApp('/app/settings');
      const longitude = box('Longitude').getAttribute('inputmode');
      await section('general.notifications');
      report({ longitude, minutes: box('Alert again after').getAttribute('inputmode') });
    """)
    assert out == {"longitude": None, "minutes": "decimal"}


def test_a_timezone_the_server_cannot_use_is_a_field_error(run):
    out = run(r"""
      await startApp('/app/settings?section=general.system');
      const input = box('Timezone');
      const verdict = {};
      for (const name of ['Central', '+05:00', 'america/chicago', 'utc', 'America/Chicago', 'US/Central', 'UTC', '']) {
        type(input, name); input.blur();
        verdict[name] = input.getAttribute('aria-invalid') === 'true';
      }
      type(input, 'Central');
      button('Save changes').click();
      await tick(100);
      report({ verdict, error: field('Timezone').querySelector('.field__error').textContent,
        posted: server.log.filter(e => e.method === 'POST').length, toast: toasts()[0].title });
    """)
    assert out["verdict"] == {
        "Central": True, "+05:00": True, "america/chicago": True, "utc": True,
        "America/Chicago": False, "US/Central": False, "UTC": False, "": False,
    }
    assert "America/Chicago" in out["error"]
    assert out["posted"] == 0 and out["toast"].startswith("Changes not saved")


def test_a_timezone_already_in_the_file_never_blocks_another_save(run):
    out = run(r"""
      await startApp('/app/settings?section=cam1');
      type(box('Location'), 'By the pond');
      button('Save changes').click();
      await tick(100);
      report(server.log.filter(e => e.method === 'POST').map(e => [e.body.general.timezone, e.end]));
    """, general={"notification": NOTIFY, "timezone": "America/Newer_Than_This_Browser"})
    assert out == [["America/Newer_Than_This_Browser", "ok"]]


def test_the_review_server_address_is_checked_before_it_is_sent(run):
    out = run(r"""
      await startApp('/app/settings?section=general.recording');
      const input = box('Ollama server');
      const verdict = {};
      for (const url of ['127.0.0.1:11434', 'http://127.0.0.1:11434/api', 'http://127.0.0.1:11434', 'https://box/']) {
        type(input, url); input.blur();
        verdict[url] = field('Ollama server').querySelector('.field__error').textContent;
      }
      report(verdict);
    """)
    assert "http://127.0.0.1:11434" in out["127.0.0.1:11434"]
    assert out["http://127.0.0.1:11434/api"]
    assert out["http://127.0.0.1:11434"] == out["https://box/"] == ""


def test_the_onvif_variables_shown_follow_the_camera_id(run):
    out = run(r"""
      await startApp('/app/settings');
      button('Add camera').click();
      await tick(50);
      const dlg = document.querySelector('.dialog');
      const hint = () => byText('p', 'Credentials are read from', dlg).textContent;
      const before = hint();
      type(dlg.querySelector('#' + byText('label', 'Camera id', dlg).getAttribute('for')), 'back-yard');
      report({ before, after: hint() });
    """)
    assert "CAM3_ONVIF_USER" in out["before"]
    assert "BACK_YARD_ONVIF_USER" in out["after"] and "BACK_YARD_ONVIF_PASS" in out["after"]


def test_animal_is_not_offered_as_a_species_to_ignore(run):
    out = run(r"""
      await startApp('/app/settings?section=cam1');
      const groups = () => Object.fromEntries(byText('section.field', 'Always ignore these species')
        .querySelectorAll('.chip-row').map(r => [r.getAttribute('aria-label'),
          r.querySelectorAll('.chip').map(c => c.dataset.species)]));
      const cam1 = groups();
      await section('cam2');
      const cam2 = groups();
      report({ recent: cam1['Recent detections'], listed: cam2['In this list'] });
    """, cameras=[camera("cam1", "Front"), camera("cam2", "Back", exclude_species=["animal"])],
        recent={"cam1": {"animal": 40, "deer": 3, "Animal": 2}})
    assert out["recent"] == ["deer"]
    assert out["listed"] == ["animal"]          # one set before still shows, to be taken out


# --- removing a Pushover destination ----------------------------------------

DESTS = [{"id": "ann", "name": "Ann", "user_key_env": "PUSHOVER_USER_KEY_ANN"},
         {"id": "bob", "name": "Bob", "user_key_env": "PUSHOVER_USER_KEY_BOB"}]

REMOVE = r"""
  await startApp('/app/settings?section=general.notifications');
  const remove = async name => { byText('button', 'Remove ' + name).click(); await tick(20); return toasts().pop().detail; };
  const picks = async () => {
    const at = server.log.length;
    button('Save changes').click();
    await tick(100);
    return server.log.slice(at).find(e => e.method === 'POST').body.cameras.map(c => c.notification.destinations);
  };
"""


def test_a_camera_that_loses_its_last_destination_is_named(run):
    out = run(REMOVE + r"""
      const said = await remove('Ann');
      const sent = await picks();
      await section('cam1');
      report({ said, sent, page: byText('section.field', 'Send alerts to').textContent });
    """, general={"notification": {**NOTIFY, "destinations": DESTS}}, cameras=[
        camera("cam1", "Front", notification={"destinations": ["ann"]}),
        camera("cam2", "Back", notification={"destinations": ["ann", "bob"]}),
        camera("cam3", "Side")])
    assert out["sent"] == [[], ["bob"], None]
    assert "Front has no destination left and will send no alerts" in out["said"]
    assert "Back" not in out["said"]
    assert "this camera sends no alerts" in out["page"]


def test_with_no_destination_left_the_cameras_go_back_to_the_fallback_key(run):
    out = run(REMOVE + r"""
      const said = await remove('Ann');
      const sent = await picks();
      await section('cam1');
      const picked = byText('section.field', 'Send alerts to').textContent;
      await section('cam2');
      report({ said, sent, picked, muted: byText('section.field', 'Send alerts to').textContent });
    """, general={"notification": {**NOTIFY, "destinations": DESTS[:1]}}, cameras=[
        camera("cam1", "Front", notification={"destinations": ["ann"]}),
        camera("cam2", "Back", notification={"destinations": []})])
    # cam2 was told to alert no one; removing a destination is not asking it to start.
    assert out["sent"] == [None, []]
    assert "no alerts" not in out["said"]
    assert "go to the fallback user key variable" in out["picked"] and "no alerts" not in out["picked"]
    assert "sends no alerts" in out["muted"]


def test_a_muted_camera_can_be_let_out_of_it_without_destinations(run):
    out = run(r"""
      await startApp('/app/settings?section=cam1');
      const recipients = () => byText('section.field', 'Send alerts to');
      const before = recipients().textContent;
      button('Let it alert again', recipients()).click();
      const after = { text: recipients().textContent, unsaved: unsaved(), focus: document.activeElement.textContent };
      button('Save changes').click();
      await tick(100);
      report({ before, ...after, sent: server.log.find(e => e.method === 'POST').body.cameras[0].notification.destinations });
    """, cameras=[camera("cam1", "Front", notification={"destinations": []})])
    assert "sends no alerts" in out["before"]
    assert "sends no alerts" not in out["text"] and "fallback user key variable" in out["text"]
    assert out["unsaved"] == 1 and out["focus"] == "Define destinations"
    assert out["sent"] is None
