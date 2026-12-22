/* ============================================================================
   views/visit_more.js — "More about this clip" on the page of a visit: what the
   analysis saw and how sure it was, the recording itself, another analysis, the
   log, and deleting. Closed until somebody wants it, and nothing is asked for
   before that: a long clip's log has megabytes.

     moreAbout(details, {
       path,                 the clip
       seek(t),              show the video at t
       drop(paths),          delete clips
       analysing(job)        the clip is being analysed until `job` ends
     }) -> { update(clip), of(visit), close() }
   ========================================================================= */

import { h, clear, on, copyText } from '../core/dom.js';
import { api } from '../core/api.js';
import { reanalyzeClips } from '../core/clips.js';
import { dialog } from '../core/overlay.js';
import { toast } from '../core/toast.js';
import { store } from '../core/store.js';
import { clockTime, dayKey, durationClock, fileSize, longDate, parseServerTime, pct, plural } from '../core/format.js';

var LOG_ROWS = 200;             /* on the page; "Copy the log" has them all */

function link(text, act) {
  return h('button.link', { type: 'button', onClick: act }, h('span', { text: text }));
}
function said() { return Array.prototype.filter.call(arguments, Boolean).join(', '); }
function num(v) { return typeof v === 'number' && isFinite(v) ? v : null; }

/** How sure the analysis was, in a word; the number follows it. */
function sure(c) {
  if (c === null) return '';
  return (c >= 0.9 ? 'sure' : c >= 0.7 ? 'likely' : c >= 0.5 ? 'possibly' : 'unsure') + ', ' + pct(c);
}

function copy(text, done) {
  copyText(text).then(function () { toast.success(done); }, function (err) {
    toast.error('Could not copy to the clipboard', { detail: (err && err.message) || 'Select the text and copy it by hand.' });
  });
}

export function moreAbout(box, o) {
  var clip = null;
  var visit = null;
  var log = null;               /* the clip's sidecar */
  var why = '';                 /* why there is none */
  var opened = false;
  var closed = false;
  var form = null;
  var abort = typeof AbortController === 'function' ? new AbortController() : null;

  var seen = h('div.more__seen');
  var facts = h('dl.more__facts');
  var again = h('div.more__acts');
  var lines = h('ol.more__log', { hidden: true });
  var showLog = link('Show the log', function () {
    lines.hidden = !lines.hidden;
    showLog.firstChild.textContent = lines.hidden ? 'Show the log' : 'Hide the log';
    showLog.setAttribute('aria-expanded', String(!lines.hidden));
    if (!lines.hidden) drawLog();
  });
  showLog.setAttribute('aria-expanded', 'false');
  var acts = h('div.more__acts');
  box.appendChild(h('div.more__body', h('h2', 'What the analysis saw'), seen, h('h2', 'The recording'), facts,
    h('h2', 'Analysis'), again, h('div.more__acts', showLog, link('Copy the log', function () {
      if (log) copy(JSON.stringify(log, null, 2), 'Log copied');
      else toast.info('This clip has no log yet');
    })), lines, h('h2', 'The clip'), acts));

  var off = on(box, 'toggle', function () {
    if (box.open && !opened) { opened = true; draw(); getLog(); }
  });

  function getLog() {
    api.processingLog(o.path, { signal: abort && abort.signal, timeout: 20000 }).then(function (res) {
      if (closed) return;
      log = res && res.exists ? res.data || null : null;
      why = log ? '' : 'There is no log. Reanalyze the clip to get one.';
      draw();
    }, function (err) {
      if (closed || api.isAbort(err)) return;
      why = 'Could not read the log. ' + api.describe(err);
      draw();
    });
  }

  /* --- drawing ------------------------------------------------------------- */
  function draw() {
    if (!opened || !clip) return;
    drawSeen();
    drawFacts();
    clear(again);
    var busy = clip.reprocessing || clip.analysis === 'running';
    var go = link(busy ? 'Being analyzed…' : 'Reanalyze', function () { analyse(null); });
    var other = link('With other settings', settings);
    go.disabled = other.disabled = !!busy;
    again.appendChild(go);
    again.appendChild(other);
    clear(acts);
    acts.appendChild(link('Copy its address', function () { copy(window.location.href, 'Address copied'); }));
    acts.appendChild(link('Copy its path', function () { copy(o.path, 'Path copied'); }));
    acts.appendChild(h('a.link', { href: api.clipUrl(o.path), target: '_blank', rel: 'noopener' }, h('span', 'Open the file')));
    if (window.isSecureContext && navigator.share) {
      acts.appendChild(h('a.link', { href: api.clipUrl(o.path), download: clip.filename || 'clip.mp4' }, h('span', 'Save the video')));
    }
    /* The server does not delete a clip from under its analysis. */
    var drop = link(busy ? 'Delete (after its analysis)' : 'Delete this clip', function () { o.drop([o.path]); });
    drop.classList.add('link--danger');
    drop.disabled = !!busy;
    acts.appendChild(drop);
    if (visit && visit.clips.length > 1) {
      var all = link('Delete all ' + visit.clips.length + ' clips of the visit', function () {
        o.drop(visit.clips.map(function (c) { return c.path; }));
      });
      all.classList.add('link--danger');
      acts.appendChild(all);
    }
    if (!lines.hidden) drawLog();
  }

  /* One row per animal the analysis followed; a tap shows the video there. */
  function drawSeen() {
    clear(seen);
    var spans = {};
    ((log && log.tracking_summary && log.tracking_summary.tracks) || []).forEach(function (t) { if (t) spans[t.track_id] = t; });
    (clip.thumbnails || []).slice().sort(function (a, b) { return (a.start_time || 0) - (b.start_time || 0); }).forEach(function (t) {
      var from = num(t.start_time);
      var to = num(t.end_time);
      var span = spans[t.track_id];
      seen.appendChild(h('button', { type: 'button', onClick: function () { o.seek(Math.max(0, (from || 0) - 0.5)); } },
        h('img', { src: t.url || api.thumbUrl(t.path), alt: '', loading: 'lazy', decoding: 'async' }),
        h('span', h('b', { text: t.who || t.species || 'Unknown' }), h('span', { text: sure(num(t.confidence)) }),
          h('span', { text: from === null ? '' : durationClock(from) + (to === null ? '' : ' to ' + durationClock(to)) }),
          span ? h('span', { text: 'Track ' + t.track_id + ', frames ' + span.first_frame + ' to ' + span.last_frame }) : null)));
    });
    if (!seen.firstChild) seen.appendChild(h('p', 'Nothing yet.'));
  }

  function drawFacts() {
    var video = (log && log.video) || {};
    var frames = num(video.total_frames) !== null ? video.total_frames : num(video.frames);
    var fps = num(video.fps) || clip.fps;
    var time = parseServerTime(clip.time);
    var day = dayKey(clip.time);
    var name = (store.get('cameras') || []).filter(function (c) { return c.id === clip.camera; }).map(function (c) { return c.name; })[0] || clip.camera_name;
    clear(facts);
    [
      ['Camera', name && name !== clip.camera ? name + ' (' + clip.camera + ')' : clip.camera],
      ['Started', said(day && longDate(day), clockTime(clip.time, { seconds: true })) + (time && time.offset ? ' ' + time.offset : '')],
      ['Length', frames && fps ? durationClock(frames / fps) + ', ' + frames + ' frames at ' + fps + ' a second' : ''],
      ['Picture', video.width ? video.width + ' by ' + video.height : ''],
      ['Size', fileSize(clip.size)],
      ['Named', clip.named ? 'By hand. The analysis said ' + clip.named.was + '.' : ''],
      ['Model’s label', clip.raw_species],
      ['Second opinion', opinion(log && log.review)],
      ['Path', clip.path]
    ].forEach(function (row) {
      if (!row[1]) return;
      facts.appendChild(h('dt', { text: row[0] }));
      facts.appendChild(h('dd', { text: row[1] }));
    });
  }

  function drawLog() {
    clear(lines);
    var rows = log ? logRows(log) : [{ at: '', say: why || 'Reading the log…' }];
    rows.slice(0, LOG_ROWS).forEach(function (r) {
      lines.appendChild(h('li', { 'class': r.bad ? 'is-bad' : null }, h('span', { text: r.at }), h('span', { text: r.say })));
    });
    if (rows.length > LOG_ROWS) {
      lines.appendChild(h('li', h('span'), h('span', { text: 'And ' + plural(rows.length - LOG_ROWS, 'more line') + '. “Copy the log” has them all.' })));
    }
  }

  /* --- another analysis ------------------------------------------------------ */
  function analyse(how) {
    clip.reprocessing = true;
    o.analysing(reanalyzeClips([o.path], how));
    draw();
  }

  function settings() {
    var draft = {};
    form = dialog({
      role: 'dialog', title: 'Reanalyze with other settings', width: 560,
      body: 'For this clip and this once. The cameras’ own settings stay as they are.',
      content: settingsForm((clip && clip.global_settings) || {}, draft),
      actions: [
        { label: 'Cancel', variant: 'secondary', value: null },
        { label: 'Reanalyze', variant: 'primary', value: 'run', onSelect: function () { analyse(draft); } }
      ],
      onClose: function () { form = null; }
    });
  }

  return {
    update: function (newer) {
      clip = newer;
      if (opened) { draw(); getLog(); }
    },
    /* The visit is known when the archive is, which may be after the clip. */
    of: function (itsVisit) {
      var before = visit ? visit.clips.length : 0;
      visit = itsVisit;
      if ((visit ? visit.clips.length : 0) !== before) draw();
    },
    close: function () {
      closed = true;
      off();
      if (form) form.close(null);
      if (abort) abort.abort();
    }
  };
}

/* The local vision model's verdict (review.py). It only observes. */
function opinion(review) {
  if (!review || typeof review !== 'object') return '';
  if (review.error) return 'No verdict (' + review.error + ')';
  if (typeof review.real_animal !== 'boolean') return '';
  var head = review.real_animal
    ? 'A real animal' + (review.animal && review.animal !== 'none' ? ' (' + review.animal + ')' : '') : 'Not an animal';
  return review.description ? head + '. ' + review.description : head;
}

/* --------------------------------------------------------------------------
   THE LOG, line by line
   ------------------------------------------------------------------------ */
export function logRows(data) {
  var rows = [];
  var fps = num(data.video && data.video.fps) || 0;
  function add(at, say, bad) { rows.push({ at: at, say: say, bad: !!bad }); }

  var settings = data.settings || {};
  if (Object.keys(settings).length) {
    add('Settings', Object.keys(settings).map(function (k) { return k.replace(/_/g, ' ') + ' ' + settings[k]; }).join(', '));
  }
  var sum = data.analysis_summary;
  if (sum) {
    add('Summary', said(plural(sum.frames_analyzed || 0, 'frame') + ' analyzed', (sum.frames_with_detections || 0) + ' with an animal',
      (sum.frames_with_no_animal || 0) + ' without', (sum.frames_filtered_other || 0) + ' filtered out'));
  }
  ((data.tracking_summary && data.tracking_summary.tracks) || []).forEach(function (t) {
    if (t) add('Track ' + t.track_id, said('frames ' + t.first_frame + ' to ' + t.last_frame, t.best_species, num(t.best_confidence) !== null && pct(t.best_confidence)));
  });
  (Array.isArray(data.log_entries) ? data.log_entries : []).forEach(function (e) {
    /* One for every empty frame, most of a clip; the summary counts them. */
    if (!e || e.reason === 'no_animal_detected') return;
    var event = String(e.event || 'entry');
    add(!(e.frame_idx >= 0) ? 'Clip' : fps ? (e.frame_idx / fps).toFixed(1) + ' s' : 'Frame ' + e.frame_idx,
      said(event.replace(/_/g, ' '), e.track_id !== null && e.track_id !== undefined && 'track ' + e.track_id, e.species,
        e.confidence && pct(e.confidence), e.reason && String(e.reason).replace(/_/g, ' ')), /error/.test(event));
  });
  (Array.isArray(data.ptz_decisions) ? data.ptz_decisions : []).forEach(function (m) {
    if (m) add(clockTime(m.timestamp, { seconds: true }), said('Camera steering: ' + String(m.event || 'decision').replace(/_/g, ' '), m.mode,
      m.details && Object.keys(m.details).length > 0 && JSON.stringify(m.details)));
  });
  return rows;
}

/* --------------------------------------------------------------------------
   ONE ANALYSIS WITH OTHER SETTINGS
   ------------------------------------------------------------------------ */
var FIELDS = [
  ['sample_rate', 'Look at every … frame', 'A lower number is slower and more thorough.', 1, 30, 1],
  ['confidence_threshold', 'How sure it has to be', 'From 0 to 1. What it is less sure of is left out.', 0, 1, 0.05],
  ['generic_confidence', 'How sure for a vague name', 'From 0 to 1, for names like “animal” or “bird”.', 0, 1, 0.05],
  ['same_species_merge_gap', 'Longest gap in one animal’s track', 'In frames. After a longer one it counts as another animal.', 0, 900, 10],
  ['spatial_merge_iou', 'Overlap that makes two tracks one', 'From 0 to 1.', 0, 1, 0.05],
  ['tracking_enabled', 'Follow animals from frame to frame'],
  ['spatial_merge_enabled', 'Join tracks that lie on each other'],
  ['hierarchical_merge_enabled', 'Join a vague name into an exact one'],
  ['single_animal_mode', 'There is one animal at most'],
  ['thumbnail_cropped', 'Cut the key frames around the animal']
];

function settingsForm(base, draft) {
  return h('div.stack', FIELDS.map(function (f) {
    var key = f[0];
    var value = base[key];
    if (value !== undefined) draft[key] = value;
    if (f.length === 2) {
      var row = h('button.switch-row', {
        type: 'button', role: 'switch', 'aria-checked': value ? 'true' : 'false',
        onClick: function () {
          draft[key] = row.getAttribute('aria-checked') !== 'true';
          row.setAttribute('aria-checked', String(draft[key]));
        }
      }, h('span.switch-row__text', h('span.switch-row__title', { text: f[1] })), h('span.switch', h('span.switch__knob')));
      return row;
    }
    var id = 'at-set-' + key;
    var input = h('input.input#' + id, {
      type: 'number', min: String(f[3]), max: String(f[4]), step: String(f[5]), inputmode: 'decimal',
      value: value === undefined ? '' : String(value), 'aria-describedby': id + '-hint',
      onInput: function () {
        var n = Number(input.value);
        if (input.value === '' || !isFinite(n)) delete draft[key];
        else draft[key] = n;
      }
    });
    return h('div.field', h('label.field__label', { 'for': id, text: f[1] }), input, h('span.field__hint#' + id + '-hint', { text: f[2] }));
  }));
}
