"""Settings watches for the service to come back from a restart.

Five minutes were counted on the clock alone, before asking: a phone that
slept through the restart woke to "the service has not come back" about a
service that had been up all along.
"""
from __future__ import annotations

import pytest

from client_dom import config_payload, run_client

START = r"""
  let answer = () => ({ json: { cameras: [], process: 'one' } });
  server.get['/api/cameras'] = () => answer();
  server.post['/api/system/restart'] = () => ({ json: { status: 'restarting', process: 'one' } });
  await startApp('/app/settings?section=general.system');
  button('Restart service').click();
  await tick(50);
  byText('.dialog button', 'Restart service').click();
  await tick(500);
  const back = () => ({ json: { cameras: [], process: 'two' } });
  const down = () => ({ down: true });
"""


@pytest.fixture()
def run(tmp_path):
    return lambda script: run_client(tmp_path, START + script, config=config_payload(tmp_path))


def test_a_phone_that_slept_through_the_restart_asks_before_it_gives_up(run):
    out = run(r"""
      sleep(6 * 60 * 1000);
      answer = down;                       // the radio is still coming up
      await tick(4000);
      const waking = toasts().map(t => t.title);
      answer = back;
      await tick(4000);
      report({ waking, after: toasts().map(t => t.title) });
    """)
    assert out["waking"] == ["Restarting Animal Tracker…"]
    assert out["after"] == ["Animal Tracker is back"]


def test_a_service_that_never_answers_is_given_up_on(run):
    out = run(r"""
      answer = down;
      await tick(290 * 1000);
      const before = toasts().map(t => t.title);
      await tick(20 * 1000);
      report({ before, after: toasts().map(t => t.title) });
    """)
    assert out["before"] == ["Restarting Animal Tracker…"]
    assert "The service has not come back" in out["after"]
    assert "Restarting Animal Tracker…" not in out["after"]
