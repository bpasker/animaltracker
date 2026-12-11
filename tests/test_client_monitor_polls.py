"""The Monitor's polls, and what it makes of the answers.

Each tick used to abort the request before it, so an answer slower than the
interval never reached the screen and neither did its timeout. And a figure
the server sends as null ("could not be read") became 0: an idle CPU, an
empty disk, and an alarm taken down by a reading nobody had.
"""
from __future__ import annotations

import pytest

from client_dom import run_client

SETUP = r"""
  const reading = (system, more = {}) => ({ json: {
    timestamp: '2026-12-11T06:31:20.5-06:00', timezone: 'America/Chicago', cameras: [],
    system: { cpu_percent: 10, memory_percent: 20, memory_used_gb: 8, memory_total_gb: 64,
      disk_percent: 30, disk_used_gb: 90, disk_total_gb: 298, ...system }, ...more } });
  const page = () => document.querySelector('main').textContent;
  const gauge = name => document.querySelectorAll('.gauge').find(g => g.textContent.startsWith(name));
"""


@pytest.fixture()
def run(tmp_path):
    return lambda script: run_client(tmp_path, SETUP + script)


def test_an_answer_slower_than_the_interval_still_arrives(run):
    out = run(r"""
      server.get['/api/monitor'] = () => ({ ...reading(), delay: 2600 });
      server.get['/api/logs'] = () => ({ json: { logs: [{ timestamp: '2026-12-11T06:31:00', level: 'INFO', logger: 'pipeline', message: 'slow line' }] }, delay: 6000 });
      globalThis.innerWidth = 800;             // the rail's own poll of /api/monitor stays quiet
      await startApp('/app/monitor');
      await tick(20000);
      report({ monitor: asked('/api/monitor').map(e => e.end), logs: asked('/api/logs').map(e => e.end),
        cpu: gauge('CPU').textContent.includes('10%'), line: page().includes('slow line') });
    """)
    assert "aborted" not in out["monitor"] and "aborted" not in out["logs"]
    assert out["monitor"].count("ok") >= 4 and out["logs"].count("ok") >= 1
    assert out["cpu"] and out["line"]


def test_polls_stop_while_hidden_and_start_again(run):
    out = run(r"""
      server.get['/api/monitor'] = () => ({ ...reading(), delay: 500 });
      globalThis.innerWidth = 800;
      await startApp('/app/monitor');
      await tick(1900);                        // a request is out
      setHidden(true);
      const at = asked('/api/monitor').length;
      await tick(30000);
      const hidden = asked('/api/monitor').length - at;
      setHidden(false);
      await tick(10000);
      report({ hidden, after: asked('/api/monitor').slice(at).filter(e => e.end === 'ok').length });
    """)
    assert out["hidden"] == 0 and out["after"] >= 4


def test_a_figure_the_server_could_not_read_is_unavailable_not_zero(run):
    out = run(r"""
      server.get['/api/monitor'] = () => reading({ cpu_percent: null, disk_percent: null, disk_used_gb: null, disk_total_gb: null });
      await startApp('/app/monitor');
      report({ cpu: gauge('CPU').textContent, disk: gauge('Disk').textContent, memory: gauge('Memory').textContent,
        foot: document.querySelector('.rail__foot') ? document.querySelector('.rail__foot').textContent : null,
        toasts: toasts() });
    """)
    for words in (out["cpu"], out["disk"]):
        assert "unavailable" in words and "0%" not in words and "of --" not in words
    assert "20%" in out["memory"] and "8 of 64 GB" in out["memory"]
    assert out["toasts"] == []


def test_a_missing_reading_neither_raises_nor_clears_an_alarm(run):
    out = run(r"""
      let disk = 95;
      server.get['/api/monitor'] = () => reading({ disk_percent: disk });
      await startApp('/app/monitor');
      const alarm = () => toasts().filter(t => t.title.includes('is critical')).map(t => t.title);
      const raised = alarm();
      disk = null; await tick(6000);
      const unread = alarm();
      disk = 40; await tick(6000);
      const recovered = alarm();
      disk = null; await tick(6000);
      report({ raised, unread, recovered, quiet: alarm() });
    """)
    assert len(out["raised"]) == 1 and "Disk" in out["raised"][0]
    assert out["unread"] == out["raised"]
    assert out["recovered"] == out["quiet"] == []


def test_the_analysis_count_leaves_out_reviews_and_the_waiting(run):
    out = run(r"""
      const job = source => ({ path: 'cam1/' + Math.random() + '.mp4', source, seconds: 3 });
      let active = [job('live'), job('recovery'), job('review')];
      server.get['/api/monitor'] = () => reading({}, { analysis_active: active, capacity: { analysis_waiting: 1 } });
      await startApp('/app/monitor');
      const shown = () => document.querySelectorAll('main *').filter(n => !n.children.length)
        .map(n => n.textContent).find(t => t.startsWith('Species analysis: '));
      const one = shown();
      active = [job('review')];
      server.get['/api/monitor'] = () => reading({}, { analysis_active: active, capacity: { analysis_waiting: 0 } });
      await tick(3000);
      report({ one, none: shown() });
    """)
    assert out["one"] == "Species analysis: 1 clip in progress · 1 waiting"
    assert out["none"] == "Species analysis: idle · none waiting"


def test_a_log_range_that_is_over_is_read_once(run):
    out = run(r"""
      server.get['/api/monitor'] = () => reading();
      await startApp('/app/monitor');
      choose(document.querySelectorAll('select').find(s => s.options.some(o => o.value === 'custom')), 'custom');
      choose(document.querySelector('#mon-log-start'), '2026-12-11T05:00');
      choose(document.querySelector('#mon-log-end'), '2026-12-11T06:00');
      await tick(1000);
      const at = asked('/api/logs').length;
      await tick(30000);
      const past = asked('/api/logs').length - at;
      const words = page().includes('past range');
      choose(document.querySelector('#mon-log-end'), '2026-12-11T07:00');      // not over yet
      await tick(1000);
      const then = asked('/api/logs').length;
      await tick(30000);
      report({ past, words, open: asked('/api/logs').length - then, sent: asked('/api/logs')[at - 1].query });
    """)
    assert out["sent"]["start"] == "2026-12-11T05:00" and out["sent"]["end"] == "2026-12-11T06:00"
    assert out["past"] == 0 and out["words"] is True
    assert out["open"] >= 5


def test_the_log_filter_tells_cameras_of_one_name_apart(run):
    out = run(r"""
      const cameras = [{ id: 'cam1', name: 'Front' }, { id: 'cam2', name: 'Front' }, { id: 'cam3', name: 'Back' }, { id: 'cam4' }];
      server.get['/api/monitor'] = () => reading({}, { cameras });
      await startApp('/app/monitor');
      const select = document.querySelectorAll('select').find(s => s.options.some(o => o.value === 'cam1'));
      report(select.options.map(o => [o.value, o.textContent]));
    """)
    assert out == [["", "All cameras"], ["cam1", "Front · cam1"], ["cam2", "Front · cam2"],
                   ["cam3", "Back"], ["cam4", "cam4"]]


def test_the_pause_button_says_it_pauses_the_figures_too(run):
    out = run(r"""
      globalThis.innerWidth = 800;
      server.get['/api/monitor'] = () => reading();
      await startApp('/app/monitor');
      const btn = button('Auto-refresh page');
      const before = btn.getAttribute('aria-label');
      btn.click();
      const at = server.log.filter(e => e.path !== '/api/cameras').length;
      await tick(20000);
      report({ before, after: btn.getAttribute('aria-label'),
        asked: server.log.filter(e => e.path !== '/api/cameras').length - at });
    """)
    assert "pause the figures and the log" in out["before"]
    assert "resume the figures and the log" in out["after"]
    assert out["asked"] == 0
