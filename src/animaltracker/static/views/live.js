/* ============================================================================
   views/live.js — one camera, live, with its controls. Route /app/live?camera=…
   (Now, views/now.js, has a picture of every camera and leads here.)

   THE ONE THING THIS FILE EXISTS FOR: a dead stream must never read as live.

   An <img> pointed at a multipart MJPEG endpoint freezes on its last decoded
   frame when the connection drops. Nothing in the DOM changes. The picture is
   still there, still sharp, still wrong. So this view never trusts the <img>.
   It cross-checks four independent signals:

     1. the server's own opinion  — /api/cameras state + frame_age, polled
     2. the <img> error event     — the socket died loudly
     3. <img> load recency        — WebKit fires load per MJPEG part; a long
                                    gap is a stall even when nothing errored
     4. a stall deadline          — no part and no error for STALL_MS is
                                    treated as a drop and forces a reconnect

   Any of them going bad applies the degraded treatment (.cam--stale /
   .cam--offline: no colour, a hatch over the picture, "Last picture … ago" on
   it) and starts a backoff reconnect with a live attempt counter. The picture
   is never left looking healthy.

   The second thing this file exists for: a lost PTZ stop leaves a camera
   slewing until the server's 10s dead-man fires. Every path that can end
   motion — pointerup, pointercancel, touchcancel, lostpointercapture, keyup,
   Escape, window blur, visibilitychange, pagehide, unmount — routes through
   stopAllMotion(), and a held jog re-sends its move every REPEAT_MS so the
   backstop can later be tightened. That covers held jogs (stopJog) AND the
   bounded pulses click-to-centre and frame-a-box send (flushPulse): a pulse
   is a move plus a stop on a timer, and cancelling that timer without
   sending the stop is exactly the lost stop this file exists to prevent.

   iOS 15 floor: var/function style, no optional chaining, no ??, no top-level
   await, no .at().
   ========================================================================= */

import { h, on, delegate, keyedList, clear } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { store } from '../core/store.js';
import { router } from '../core/router.js';
import { api } from '../core/api.js';
import { toast } from '../core/toast.js';
import { dialog, requiredField } from '../core/overlay.js';
import { shortAgo } from '../core/format.js';
import { archive } from '../core/archive.js';
import { today } from '../core/ask.js';
import { capital, clockOf, dayWord, oneOf, placeName } from '../core/words.js';

/* --- tuning -------------------------------------------------------------- */

var CAMERAS_MS = 3000;       /* /api/cameras poll */
var MONITOR_MS = 5000;       /* /api/monitor poll */
var POSITION_MS = 2500;      /* /ptz/{id}/position poll */
var TICK_MS = 1000;          /* age pills + retry countdowns */
var REPEAT_MS = 1800;        /* re-send a held move under the dead-man */
var STALL_MS = 12000;        /* no MJPEG part and no error for this long */
var VERIFY_MS = 45000;       /* quiet-engine socket proof-of-life */
var WATCH_MS = 2000;         /* how often the watchdog re-examines a card */
var STALE_AGE = 5;           /* seconds of frame_age before "stale" */
var DEAD_AGE = 30;           /* seconds of frame_age before "offline" */
var BACKOFF = [1000, 2000, 4000, 8000, 15000, 30000];
var PULSE_MS = 420;          /* click-to-centre move pulse */
var BLANK = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';
var SPEEDS = { slow: 0.25, normal: 0.55, fast: 0.9 };

/* --- tiny utils ---------------------------------------------------------- */

function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
function num(v) { return typeof v === 'number' && isFinite(v) ? v : null; }
function fixed(v, places) {
  var n = num(v);
  return n === null ? '—' : n.toFixed(places === undefined ? 2 : places);
}
function setText(el, text) {
  var s = String(text === null || text === undefined ? '' : text);
  if (el.textContent !== s) el.textContent = s;
}
function toggleClass(el, cls, want) {
  if (!el) return;
  if (want) el.classList.add(cls); else el.classList.remove(cls);
}
/* Engines disagree about MJPEG: WebKit fires `load` for every part, Blink
   fires it once per attachment. Timing the gap between loads is therefore
   only a valid stall signal on an engine that has PROVED it is chatty — one
   that has delivered a second load on a single attachment. Until then the
   watchdog leans on the server's frame_age and on a periodic re-attach. */
var CHATTY = false;

/* Failure noise control: a poll that fails every 3s must not emit a toast
   every 3s. Inline error text is always updated; the toast is throttled. */
var lastShout = Object.create(null);
var shouted = Object.create(null);     /* key -> the toast its shout raised */
function shout(key, message, err, opts) {
  var now = Date.now();
  if (lastShout[key] && now - lastShout[key] < 30000) return null;
  lastShout[key] = now;
  var o = opts || {};
  /* The cause first, then what the caller adds; the caller's words used to
     be overwritten, so a failed stop never said the head may still move. */
  o.detail = api.describe(err) + (o.detail ? ' ' + o.detail : '');
  shouted[key] = toast.error(message, o);
  return shouted[key];
}

/* The call behind a shout succeeded again: its toast comes down (it used to
   stay up, stale, until dismissed), and the next failure is news at once
   rather than after the 30 s hush. unmount() takes down whatever is left. */
function hush(key) {
  if (shouted[key]) shouted[key].close();
  delete shouted[key];
  delete lastShout[key];
}

/* An ApiError with status 0 is a timeout or a network failure: the server
   never answered, so nothing it might have said about the pipeline is known
   and "the pipeline stopped" would be a guess. Anything else is the server
   talking, and its words are shown. */
function isUnreachable(err) {
  return !!err && err.name === 'ApiError' && err.status === 0;
}

function setUnreachable(on) {
  if (S.unreachable === on) return;
  S.unreachable = on;
  S.cards.forEach(function (card) { paintCard(card); });
}

/* ========================================================================
   Small components. Each returns { el, set } and patches in place, because
   a refresh must never blow away focus or a half-finished gesture.
   ===================================================================== */

function makeSwitchRow(title, hint, onToggle) {
  var stateEl = h('span.switch-row__state', { text: 'Off' });
  var el = h('button.switch-row', {
    type: 'button', role: 'switch', 'aria-checked': 'false'
  },
    h('span.switch-row__text',
      h('span.switch-row__title', { text: title }),
      hint ? h('span.switch-row__hint', { text: hint }) : null),
    stateEl,
    h('span.switch', h('span.switch__knob')));
  el.addEventListener('click', function () {
    if (el.getAttribute('aria-busy') === 'true') return;
    if (el.getAttribute('aria-disabled') === 'true') return;
    onToggle(el.getAttribute('aria-checked') !== 'true');
  });
  return {
    el: el,
    set: function (checked, busy) {
      el.setAttribute('aria-checked', checked ? 'true' : 'false');
      setText(stateEl, busy ? 'Working' : (checked ? 'On' : 'Off'));
      if (busy) el.setAttribute('aria-busy', 'true');
      else el.removeAttribute('aria-busy');
    },
    disable: function (why) {
      el.setAttribute('aria-disabled', 'true');
      setText(stateEl, why || 'N/A');
    },
    enable: function () { el.removeAttribute('aria-disabled'); }
  };
}

/**
 * Pointer + keyboard slider. role=slider with real arrow-key support; the
 * knob's left is a percentage of the .slider box, so no .slider__output is
 * placed inside it (that would shorten the box and skew the knob).
 */
function makeSlider(opts) {
  var o = opts || {};
  var min = o.min === undefined ? 0 : o.min;
  var max = o.max === undefined ? 1 : o.max;
  var step = o.step || 0.01;
  var value = o.value === undefined ? min : o.value;

  var el = h('div.slider', {
    role: 'slider', tabIndex: 0,
    'aria-label': o.label || 'Slider',
    'aria-valuemin': String(min), 'aria-valuemax': String(max)
  }, h('div.slider__rail', h('div.slider__fill')), h('div.slider__knob'));

  function render() {
    var frac = max === min ? 0 : (value - min) / (max - min);
    el.style.setProperty('--v', String(clamp(frac, 0, 1)));
    el.setAttribute('aria-valuenow', String(value));
    el.setAttribute('aria-valuetext', o.format ? o.format(value) : String(value));
  }
  function quantise(v) {
    var stepped = Math.round((v - min) / step) * step + min;
    return clamp(Math.round(stepped * 1e6) / 1e6, min, max);
  }
  function fromClient(clientX) {
    var r = el.getBoundingClientRect();
    if (!r.width) return value;
    return quantise(min + ((clientX - r.left) / r.width) * (max - min));
  }
  function commitInput(v) {
    if (v === value) return;
    value = v;
    render();
    if (o.onInput) o.onInput(value);
  }

  var dragging = false;
  el.addEventListener('pointerdown', function (ev) {
    if (el.getAttribute('aria-disabled') === 'true') return;
    dragging = true;
    el.classList.add('slider--dragging');
    try { el.setPointerCapture(ev.pointerId); } catch (e) { /* Safari 15 */ }
    el.focus();
    if (o.onStart) o.onStart(value);
    commitInput(fromClient(ev.clientX));
    ev.preventDefault();
  });
  el.addEventListener('pointermove', function (ev) {
    if (!dragging) return;
    commitInput(fromClient(ev.clientX));
  });
  function endDrag() {
    if (!dragging) return;
    dragging = false;
    el.classList.remove('slider--dragging');
    if (o.onCommit) o.onCommit(value);
  }
  el.addEventListener('pointerup', endDrag);
  el.addEventListener('pointercancel', endDrag);
  el.addEventListener('lostpointercapture', endDrag);
  el.addEventListener('touchcancel', endDrag);
  el.addEventListener('keydown', function (ev) {
    var k = ev.key;
    var big = (max - min) / 10;
    var next = value;
    if (k === 'ArrowRight' || k === 'ArrowUp') next = quantise(value + (ev.shiftKey ? step : big));
    else if (k === 'ArrowLeft' || k === 'ArrowDown') next = quantise(value - (ev.shiftKey ? step : big));
    else if (k === 'Home') next = min;
    else if (k === 'End') next = max;
    else if (k === 'PageUp') next = quantise(value + big);
    else if (k === 'PageDown') next = quantise(value - big);
    else return;
    ev.preventDefault();
    if (o.onStart) o.onStart(value);
    commitInput(next);
    if (o.onCommit) o.onCommit(next);
  });

  render();
  return {
    el: el,
    get: function () { return value; },
    set: function (v) { if (dragging) return; value = clamp(v, min, max); render(); },
    isDragging: function () { return dragging; }
  };
}

function makeSegmented(label, options, initial, onPick) {
  var el = h('div.seg', { role: 'group', 'aria-label': label });
  var btns = [];
  options.forEach(function (opt) {
    var b = h('button.seg__btn', {
      type: 'button',
      'aria-pressed': opt.value === initial ? 'true' : 'false'
    }, opt.label);
    b.addEventListener('click', function () {
      btns.forEach(function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
      onPick(opt.value);
    });
    btns.push(b);
    el.appendChild(b);
  });
  return { el: el };
}

/* ========================================================================
   View state
   ===================================================================== */

var S = null;

function newState() {
  return {
    root: null,
    disposers: [],
    timers: [],
    aborter: (typeof AbortController === 'function') ? new AbortController() : null,
    id: '',                /* the camera this page is of */
    cams: [],              /* raw /api/cameras rows */
    loaded: false,         /* whether the server has sent them yet */
    monitor: Object.create(null),
    cards: new Map(),      /* its card, by id; empty until the list has it */
    full: null,            /* the card pinned full screen (setFull) */
    fullApi: false,        /* ...and the Fullscreen API holds it too */
    /* Opened in a background tab it is hidden from the start, and no
       visibilitychange says so. */
    hidden: document.visibilityState === 'hidden',
    dead: false,
    jog: null,
    speed: 'normal',
    host: null,            /* where the card goes, or the words that say why there is none */
    said: '',              /* those words */
    liveRegion: null,
    camsError: null,
    unreachable: false,    /* the camera poll got no answer at all (timeout or network) */
    tickTimer: null, camTimer: null, monTimer: null, posTimer: null
  };
}

function reg(off) { if (off) S.disposers.push(off); return off; }
function every(fn, ms) {
  var id = window.setInterval(fn, ms);
  S.timers.push(id);
  return id;
}
function later(fn, ms) {
  var id = window.setTimeout(function () {
    var i = S.timers.indexOf(id);
    if (i >= 0) S.timers.splice(i, 1);
    fn();
  }, ms);
  S.timers.push(id);
  return id;
}
function cancel(id) {
  if (id === null || id === undefined) return;
  window.clearTimeout(id);
  window.clearInterval(id);
  var i = S.timers.indexOf(id);
  if (i >= 0) S.timers.splice(i, 1);
}
function signal() { return S.aborter ? S.aborter.signal : undefined; }

/* ========================================================================
   PTZ command plumbing
   ===================================================================== */

function ptzIdFor(cam) {
  /* cam1 (wide) drives cam2's head in this rig; ptz_target names it. Manual
     control has to follow the same wire or the buttons lie. */
  return cam.ptz_target || cam.id;
}

function sendMove(card, vec) {
  api.ptz.move(card.ptzId, vec, { signal: signal(), timeout: 6000 })
    .then(function () { hush('ptz-move-' + card.ptzId); }, function (err) {
      if (api.isAbort(err)) return;
      shout('ptz-move-' + card.ptzId, 'Could not move ' + card.ptzId, err);
    });
}

function sendStop(card) {
  /* keepalive so a stop issued during pagehide still leaves the machine. */
  api.ptz.stop(card.ptzId, { timeout: 6000, keepalive: true })
    .then(function () { hush('ptz-stop-' + card.ptzId); }, function (err) {
      if (api.isAbort(err)) return;
      shout('ptz-stop-' + card.ptzId, 'Could not stop ' + card.ptzId, err, {
        detail: 'The camera may still be moving; press Stop again.'
      });
    });
}

function speedFactor(fine) {
  var f = SPEEDS[S.speed] || SPEEDS.normal;
  return fine ? f * 0.3 : f;
}

/**
 * Start a held jog. Any previously held jog is stopped first, so two pointers
 * can never leave one of them latched.
 */
function startJog(card, vec, btn, fine) {
  if (card.controlDown) return;
  /* Pulses too: one still counting down would send its Stop in the middle
     of this jog. */
  stopAllMotion();
  var f = speedFactor(fine);
  var v = {
    pan: clamp((vec.pan || 0) * f, -1, 1),
    tilt: clamp((vec.tilt || 0) * f, -1, 1),
    zoom: clamp((vec.zoom || 0) * f, -1, 1)
  };
  S.jog = { card: card, vec: v, btn: btn || null, repeat: null };
  if (btn) btn.classList.add('is-jogging');
  card.stageEl.classList.add('is-jogging');
  sendMove(card, v);
  S.jog.repeat = every(function () {
    if (S.jog) sendMove(S.jog.card, S.jog.vec);
  }, REPEAT_MS);
  announce(card.name + ' moving');
}

function stopJog() {
  if (!S || !S.jog) return;
  var j = S.jog;
  S.jog = null;
  cancel(j.repeat);
  if (j.btn) j.btn.classList.remove('is-jogging');
  if (j.card && j.card.stageEl) j.card.stageEl.classList.remove('is-jogging');
  sendStop(j.card);
}

/** A bounded nudge: move, then stop. Used by click-to-centre and taps. */
function pulse(card, vec, ms) {
  /* Same gate as startJog: no command while the controls are locked out. */
  if (card.controlDown) return;
  stopAllMotion();
  sendMove(card, vec);
  card.stageEl.classList.add('is-jogging');
  card.pulseTimer = later(function () {
    card.pulseTimer = null;
    card.stageEl.classList.remove('is-jogging');
    sendStop(card);
  }, ms || PULSE_MS);
}

/** End a pulse now: drop its timer and send the stop it was going to send.
    A pulse queued to start later (frame-a-box's zoom step) is dropped too. */
function flushPulse(card) {
  if (!card) return;
  if (card.queuedPulse !== null && card.queuedPulse !== undefined) {
    cancel(card.queuedPulse);
    card.queuedPulse = null;
  }
  if (card.pulseTimer === null || card.pulseTimer === undefined) return;
  cancel(card.pulseTimer);
  card.pulseTimer = null;
  if (card.stageEl) card.stageEl.classList.remove('is-jogging');
  sendStop(card);
}

/** Every way motion can end: a held jog, and any pulse still counting down. */
function stopAllMotion() {
  if (!S) return;
  stopJog();
  if (S.cards) S.cards.forEach(function (card) { flushPulse(card); });
}

function announce(text) {
  if (S && S.liveRegion) setText(S.liveRegion, text);
}

/* ========================================================================
   Camera card
   ===================================================================== */

function buildCard(cam) {
  var card = {
    id: cam.id,
    name: placeName(cam.id, S.cams),
    cam: cam,
    ptzId: ptzIdFor(cam),
    /* stream watchdog */
    attached: false,
    lastLoad: 0,
    loads: 0,
    verifying: false,
    imgError: false,
    attempt: 0,
    nextTryAt: 0,
    retryTimer: null,
    stallTimer: null,
    pulseTimer: null,
    queuedPulse: null,
    faultCause: '',
    state: 'unknown',
    frameAge: null,
    /* ptz */
    position: null,
    posError: null,
    presets: [],
    presetsError: null,
    mode: null,
    dragStart: null,
    controlDown: false
  };

  /* --- on the picture --------------------------------------------------
     The stage captures every pointer that lands on it and reads a tap as
     "centre here"; a button on it has to stay a button press. */
  function onPicture(btn) {
    btn.addEventListener('pointerdown', function (ev) { ev.stopPropagation(); });
    return btn;
  }
  card.backBtn = onPicture(h('button', { type: 'button', onClick: function () { router.back(router.href('/now')); } }, 'Back'));
  card.fsBtn = onPicture(h('button', { type: 'button', 'aria-label': 'Full screen (F)' }, 'Full screen'));
  card.fsBtn.addEventListener('click', function () { toggleFullscreen(card); });
  card.exitBtn = onPicture(h('button', { type: 'button', 'aria-label': 'Exit full screen (Esc)' }, 'Close'));
  card.exitBtn.hidden = true;
  card.exitBtn.addEventListener('click', function () { toggleFullscreen(card); });

  /* --- under it -------------------------------------------------------- */
  card.nameEl = h('h1.big', { tabIndex: -1, text: card.name });
  card.stateEl = h('p.cam__state', { role: 'status' });
  card.saveBtn = h('button.link', { type: 'button' }, h('span', 'Save the last seconds'));
  card.saveBtn.addEventListener('click', function () { saveClip(card); });
  card.lastEl = h('p');
  card.acts = h('div.cam__acts', card.saveBtn,
    h('a.link', { href: router.href('/find', { where: cam.id }) }, h('span', 'Everybody who came here')));

  /* --- stage ----------------------------------------------------------- */
  card.imgEl = h('img.frame__img', {
    alt: '', decoding: 'async', draggable: false
  });
  card.imgEl.addEventListener('load', function () {
    /* Tearing a socket down assigns a blank data URI, and THAT fires load
       too. Honouring it would clear the fault cause and cancel the pending
       reconnect, so a dropped stream would sit dark for ever. Only a load
       that happens while we believe we are attached counts. */
    if (!card.attached) return;
    card.loads += 1;
    if (card.loads > 1) CHATTY = true;
    card.lastLoad = Date.now();
    /* The picture's own shape, which full screen fits (4:3 on cam1, 16:9
       on the STREAM DOWN placeholder the same socket can switch to). */
    var nw = card.imgEl.naturalWidth, nh = card.imgEl.naturalHeight;
    if (nw > 1 && nh > 1 && nw / nh !== card.ratio) {
      card.ratio = nw / nh;
      /* The large picture takes its own shape (cam1 is 4:3), so nothing
         at the edge of the yard is cropped away; app.css --cam-ratio. */
      card.stageEl.style.setProperty('--cam-ratio', String(card.ratio));
      if (S.full === card) fitFull(card);
    }
    card.imgError = false;
    card.verifying = false;
    card.faultCause = '';
    if (card.attempt) {
      card.attempt = 0;
      cancel(card.retryTimer);
      card.retryTimer = null;
    }
    armStall(card);
    paintCard(card);
  });
  card.imgEl.addEventListener('error', function () {
    if (!card.attached) return;
    card.imgError = true;
    onStreamDrop(card, 'The browser could not read the MJPEG stream.');
  });

  card.ageEl = h('div.cam__age');
  card.ageEl.hidden = true;

  card.handoff = h('p', { hidden: true });
  card.crossEl = h('div.ptzstage__cross');
  card.crossEl.hidden = true;
  card.marqueeEl = h('div.ptzstage__marquee');
  card.marqueeEl.hidden = true;

  card.frameEl = h('div.frame', card.imgEl);

  card.stageEl = h('div.cam__stage.ptzstage', {
    role: 'group',
    tabIndex: 0,
    'aria-label': card.name + ', live' + (cam.has_ptz ? '. Click to centre, drag to frame, arrow keys to pan.' : '')
  },
    card.frameEl,
    h('div.cam__veil'),
    card.ageEl,
    h('div.ptzstage__layer', card.crossEl, card.marqueeEl),
    h('div.stage__top', card.backBtn, h('span'), card.exitBtn),
    /* Down here on the left no camera writes its clock or its maker's name. */
    h('div.stage__top.stage__foot', card.fsBtn));

  wireStage(card);

  /* --- fault block ----------------------------------------------------- */
  card.faultCauseEl = h('p');
  card.faultRetryEl = h('p');
  card.reconnectBtn = h('button.link', { type: 'button' }, h('span', 'Try now'));
  card.reconnectBtn.addEventListener('click', function () { reconnectNow(card); });
  card.faultEl = h('div.cam__fault', { role: 'group', 'aria-label': 'What is wrong' }, card.faultCauseEl, card.faultRetryEl,
    h('div.cam__acts', card.reconnectBtn,
      h('a.link', { href: router.href('/monitor', { camera: card.id, tab: 'logs' }) }, h('span', 'Its log'))));
  card.faultEl.hidden = true;

  /* --- ptz cluster ----------------------------------------------------- */
  buildPtz(card, cam);

  card.noControl = h('p.cam__nocontrol', {
    text: 'It cannot be steered while there is no picture.'
  });
  card.noControl.hidden = true;

  /* The frame age, buffer, tracks and scores are the Monitor's. */
  card.bodyEl = h('div.cam__words', card.nameEl, card.stateEl, card.handoff, card.faultEl, card.lastEl, card.acts,
    card.ptzEl || null, card.noControl);

  card.el = h('article.cam', { 'data-cam': cam.id, 'aria-label': card.name }, card.stageEl, card.bodyEl);

  return card;
}

/* ------------------------------------------------------------------ PTZ UI */

var DIRS = [
  { key: 'nw', pan: -1, tilt: 1, rot: -45, label: 'Pan left and tilt up' },
  { key: 'n', pan: 0, tilt: 1, rot: 0, label: 'Tilt up' },
  { key: 'ne', pan: 1, tilt: 1, rot: 45, label: 'Pan right and tilt up' },
  { key: 'w', pan: -1, tilt: 0, rot: -90, label: 'Pan left' },
  { key: 'stop', pan: 0, tilt: 0, rot: 0, label: 'Stop all movement' },
  { key: 'e', pan: 1, tilt: 0, rot: 90, label: 'Pan right' },
  { key: 'sw', pan: -1, tilt: -1, rot: -135, label: 'Pan left and tilt down' },
  { key: 's', pan: 0, tilt: -1, rot: 180, label: 'Tilt down' },
  { key: 'se', pan: 1, tilt: -1, rot: 135, label: 'Pan right and tilt down' }
];

function buildPtz(card, cam) {
  if (!cam.has_ptz) { card.ptzEl = null; return; }

  /* d-pad ------------------------------------------------------------- */
  card.pad = h('div.ptz__pad', { role: 'group', 'aria-label': 'Pan and tilt' });
  card.jogBtns = Object.create(null);
  DIRS.forEach(function (d) {
    var glyph;
    if (d.key === 'stop') glyph = icon('square', { size: 'sm' });
    else {
      glyph = icon('chevron-up');
      glyph.style.transform = 'rotate(' + d.rot + 'deg)';
    }
    var b = h('button.ptz__jog', {
      type: 'button',
      'class': d.key === 'stop' ? 'ptz__home' : null,
      'data-dir': d.key,
      'aria-label': d.label + (d.key === 'stop' ? ' (0)' : '')
    }, glyph);
    card.jogBtns[d.key] = b;
    card.pad.appendChild(b);
  });
  wirePad(card);

  /* zoom -------------------------------------------------------------- */
  card.zoomOut = h('button.ptz__zoombtn', {
    type: 'button', 'data-zoom': '-1', 'aria-label': 'Zoom out (hold)'
  }, icon('minus', { size: 'sm' }));
  card.zoomIn = h('button.ptz__zoombtn', {
    type: 'button', 'data-zoom': '1', 'aria-label': 'Zoom in (hold)'
  }, icon('plus', { size: 'sm' }));
  card.zoomOutput = h('output', { text: '—' });
  card.zoomSlider = makeSlider({
    label: 'Zoom', min: 0, max: 1, step: 0.01, value: 0,
    format: function (v) { return Math.round(v * 100) + '%'; },
    onStart: function (v) { card.zoomFrom = v; },
    onInput: function (v) {
      setText(card.zoomOutput, Math.round(v * 100) + '%');
      var from = card.zoomFrom === undefined ? v : card.zoomFrom;
      var dir = v > from ? 1 : (v < from ? -1 : 0);
      if (dir === 0) return;
      /* The head takes a velocity, not a position, so dragging the slider is
         a held zoom in the drag's direction and release stops it. The move is
         re-sent under REPEAT_MS for the same reason a held d-pad is: so the
         server's dead-man can be tightened without stranding a long drag. */
      var now = Date.now();
      if (card.zoomDir !== dir || now - (card.zoomSentAt || 0) > REPEAT_MS) {
        card.zoomDir = dir;
        card.zoomSentAt = now;
        sendMove(card, { pan: 0, tilt: 0, zoom: clamp(dir * speedFactor(), -1, 1) });
      }
    },
    onCommit: function () {
      var wasMoving = !!card.zoomDir;
      card.zoomDir = 0;
      card.zoomSentAt = 0;
      card.zoomFrom = undefined;
      if (wasMoving) sendStop(card);
    }
  });
  card.zoomRow = h('div.ptz__zoomrow',
    card.zoomOut, card.zoomSlider.el, card.zoomIn, card.zoomOutput);
  wireHold(card, card.zoomOut, function () {
    return { pan: 0, tilt: 0, zoom: -1 };
  });
  wireHold(card, card.zoomIn, function () {
    return { pan: 0, tilt: 0, zoom: 1 };
  });

  /* speed ------------------------------------------------------------- */
  card.speedSeg = makeSegmented('Jog speed', [
    { value: 'slow', label: 'Slow' },
    { value: 'normal', label: 'Normal' },
    { value: 'fast', label: 'Fast' }
  ], S ? S.speed : 'normal', function (v) { S.speed = v; });

  /* presets ----------------------------------------------------------- */
  card.presetsEl = h('div.ptz__presets', { role: 'group', 'aria-label': 'Presets' });
  card.presetNote = h('p.t-xs.t-3', { text: 'Loading presets…' });
  card.savePresetBtn = h('button.chip.chip--tonal', { type: 'button' },
    icon('bookmark', { size: 'sm' }), h('span', 'Save preset'));
  card.savePresetBtn.addEventListener('click', function () { savePresetFlow(card); });
  reg(delegate(card.presetsEl, 'click', '[data-preset]', function (ev, node) {
    gotoPreset(card, node.getAttribute('data-preset'), node.getAttribute('data-name'));
  }));

  /* switches ---------------------------------------------------------- */
  card.trackSwitch = makeSwitchRow('Auto-track', 'Follow detections with the head',
    function (next) { setMode(card, 'track', next); });
  card.patrolSwitch = makeSwitchRow('Patrol', 'Cycle the patrol presets when idle',
    function (next) { setMode(card, 'patrol', next); });
  card.debugSwitch = makeSwitchRow('PTZ debug logging', 'Verbose tracker logs on the server',
    function (next) { setDebug(card, next); });

  card.returnOut = h('span.readout__value', { text: '—' });
  card.returnSlider = makeSlider({
    label: 'Return to patrol after', min: 0, max: 300, step: 5, value: 5,
    format: function (v) { return v + ' seconds'; },
    onInput: function (v) { setText(card.returnOut, v + ' s'); },
    onCommit: function (v) { setReturnDelay(card, v); }
  });
  card.returnBlock = h('div.stack.stack--tight',
    h('div.row.row--between',
      h('span.readout__label', { text: 'Return to patrol' }),
      card.returnOut),
    card.returnSlider.el);

  /* banner + readout -------------------------------------------------- */
  card.banner = h('div.ptz__banner', icon('info', { size: 'sm' }), h('span'));
  card.banner.hidden = true;
  card.bannerText = card.banner.lastChild;

  card.readoutEl = h('div.ptz__readout');
  card.pEl = h('b', { text: '—' });
  card.tEl = h('b', { text: '—' });
  card.zEl = h('b', { text: '—' });
  card.posNote = h('span');
  card.readoutEl.appendChild(h('span', 'P ', card.pEl));
  card.readoutEl.appendChild(h('span', 'T ', card.tEl));
  card.readoutEl.appendChild(h('span', 'Z ', card.zEl));
  card.readoutEl.appendChild(card.posNote);

  /* calibration ------------------------------------------------------- */
  card.calibEl = buildCalibration(card, cam);

  card.ptzEl = h('div.ptz', { 'aria-label': 'PTZ controls for ' + card.ptzId },
    card.banner,
    card.pad,
    card.zoomRow,
    card.speedSeg.el,
    h('div.stack.stack--tight', card.presetsEl, card.presetNote),
    h('div.ptz__switches', card.trackSwitch.el, card.patrolSwitch.el, card.debugSwitch.el),
    card.returnBlock,
    card.readoutEl,
    card.calibEl || null);

  if (card.ptzId !== card.id) {
    card.banner.hidden = false;
    setText(card.bannerText, 'These controls drive ' + card.ptzId + ' — ' +
      card.id + ' is the wide camera that aims it.');
  }
}

function buildCalibration(card, cam) {
  /* Both of these physically slew the head for tens of seconds. They are
     confirmed first, then reported with a progress toast. */
  if (!cam.ptz_target) return null;
  var wide = cam.id;
  var zoom = cam.ptz_target;

  var visualBtn = h('button.btn.btn--secondary.btn--block', { type: 'button' },
    icon('sparkle', { size: 'sm', 'class': 'btn__icon' }),
    h('span.btn__label', 'Auto-calibrate PTZ'),
    h('span.btn__spinner', h('span.spinner')));
  var fovBtn = h('button.btn.btn--secondary.btn--block', { type: 'button' },
    icon('layers', { size: 'sm', 'class': 'btn__icon' }),
    h('span.btn__label', 'Calibrate zoom FOV'),
    h('span.btn__spinner', h('span.spinner')));

  visualBtn.addEventListener('click', function () {
    runCalibration(card, visualBtn, {
      title: 'Move the camera to calibrate?',
      body: 'This drives ' + zoom + ' through a 3×3 grid of positions and matches ' +
        'each view against ' + wide + '. The head will move for roughly a minute and ' +
        'tracking is unavailable until it finishes.',
      stakes: 'The camera physically moves. Nothing is recorded during the sweep.',
      endpoint: '/ptz/calibrate',
      body_json: { wide_camera_id: wide, zoom_camera_id: zoom, grid_size: 3 },
      running: 'Calibrating PTZ — sweeping the grid'
    });
  });
  fovBtn.addEventListener('click', function () {
    runCalibration(card, fovBtn, {
      title: 'Move the camera to map zoom FOV?',
      body: 'This steps ' + zoom + ' through 0 %, 50 % and 100 % zoom and records what ' +
        'part of ' + wide + ' each level sees. Expect around thirty seconds of movement.',
      stakes: 'The camera physically moves and the result overwrites zoom_fov_calibration.json.',
      endpoint: '/ptz/zoom-fov-calibrate',
      body_json: {
        wide_camera_id: wide, zoom_camera_id: zoom,
        zoom_levels: '0.0,0.5,1.0', settle_time: 2.0
      },
      running: 'Mapping zoom FOV — stepping zoom levels'
    });
  });

  return h('div.stack.stack--tight',
    h('span.overline.overline--strong', { text: 'Calibration' }),
    visualBtn, fovBtn);
}

/* ------------------------------------------------------------- PTZ actions */

function busy(btn, on) {
  if (!btn) return;
  if (on) btn.setAttribute('aria-busy', 'true');
  else btn.removeAttribute('aria-busy');
}

function runCalibration(card, btn, spec) {
  dialog({
    tone: 'danger',
    icon: 'alert',
    title: spec.title,
    body: spec.body,
    stakes: spec.stakes,
    actions: [
      { label: 'Cancel', value: false },
      { label: 'Move the camera', variant: 'danger-solid', value: true, focus: true }
    ]
  }).result.then(function (go) {
    if (!go) return;
    busy(btn, true);
    var t = toast.progress(spec.running, {
      timeout: 0, dismissible: true,
      detail: 'The head is moving. Leave it alone until this finishes.'
    });
    api.request('POST', spec.endpoint, { body: spec.body_json, timeout: 0, signal: signal() })
      .then(function (res) {
        t.close();
        busy(btn, false);
        var err = res && res.error;
        if (err) { toast.error('Could not calibrate ' + card.ptzId, { detail: String(err) }); return; }
        toast.success('Calibration finished', { detail: calibrationDetail(res) });
        announce('Calibration finished for ' + card.id);
      })
      .catch(function (err) {
        t.close();
        busy(btn, false);
        if (api.isAbort(err)) return;
        toast.error('Could not calibrate ' + card.ptzId, { detail: api.describe(err) });
      });
  });
}

/* What a calibration actually left behind. It said "Parameters written to
   config." for both, which neither does: the zoom-FOV run writes its own
   file (and says where), the grid run only measures. */
function calibrationDetail(res) {
  if (res && typeof res === 'object') {
    if (res.message) return String(res.message);
    if (res.num_points !== undefined) {
      return res.num_points + ' positions matched, pan ' + fixed(res.pan_to_pixel_x, 3) +
        ', tilt ' + fixed(res.tilt_to_pixel_y, 3) + ', center ' + fixed(res.center_x) +
        ', ' + fixed(res.center_y) + '. Measured only: nothing was saved.';
    }
  }
  return typeof res === 'string' ? res.slice(0, 200) : '';
}

function gotoPreset(card, token, name) {
  if (!token) return;
  api.ptz.gotoPreset(card.ptzId, token, { signal: signal(), timeout: 15000 })
    .then(function () {
      toast.success('Preset “' + (name || token) + '” recalled');
      announce('Recalled preset ' + (name || token));
    })
    .catch(function (err) {
      if (api.isAbort(err)) return;
      toast.error('Could not recall preset “' + (name || token) + '”', { detail: api.describe(err) });
    });
}

function savePresetFlow(card) {
  var input = h('input.input', {
    type: 'text', maxlength: '48',
    placeholder: 'Feeder, North gate, …',
    'aria-label': 'Preset name'
  });
  var field = h('label.field', h('span.field__label', { text: 'Preset name' }), input);
  var err = requiredField(field, input, 'A preset needs a name.');
  /* A missing name keeps the dialog open and says so on the field; it used
     to close the dialog and raise a trash-can toast. */
  function submit() {
    if (!input.value.trim()) { err.show(); return; }
    dlg.close('save');
  }
  var dlg = dialog({
    role: 'dialog',
    icon: 'bookmark',
    title: 'Save the current position',
    body: 'The head stays where it is; the name is what you will see on the chip.',
    content: function (box) { box.appendChild(field); },
    initialFocus: input,
    actions: [
      { label: 'Cancel', value: null },
      { label: 'Save preset', variant: 'primary', value: 'save', keepOpen: true, onSelect: submit }
    ]
  });
  input.addEventListener('keydown', function (ev) {
    if (ev.key === 'Enter') { ev.preventDefault(); submit(); }
  });
  dlg.result.then(function (v) {
    if (v !== 'save') return;
    var name = input.value.trim();
    api.ptz.savePreset(card.ptzId, name, { signal: signal(), timeout: 15000 })
      .then(function () {
        toast.success('Preset “' + name + '” saved');
        loadPresets(card, true);
      })
      .catch(function (e) {
        if (api.isAbort(e)) return;
        toast.error('Could not save preset “' + name + '”', { detail: api.describe(e) });
      });
  });
}

function setMode(card, which, next) {
  var sw = which === 'track' ? card.trackSwitch : card.patrolSwitch;
  sw.set(next, true);
  var call = which === 'track'
    ? api.ptz.track(card.ptzId, next, { signal: signal(), timeout: 10000 })
    : api.ptz.patrol(card.ptzId, next, { signal: signal(), timeout: 10000 });
  call.then(function () {
    sw.set(next, false);
    if (which === 'track') applyTrackBanner(card, next);
    announce((which === 'track' ? 'Auto-track ' : 'Patrol ') + (next ? 'on' : 'off'));
    loadMode(card);
  }).catch(function (err) {
    if (api.isAbort(err)) return;
    sw.set(!next, false);
    toast.error('Could not turn ' + (which === 'track' ? 'auto-track' : 'patrol') + ' ' +
      (next ? 'on' : 'off') + ' for ' + card.ptzId, { detail: api.describe(err) });
  });
}

function setDebug(card, next) {
  card.debugSwitch.set(next, true);
  api.ptz.setDebug(next, { signal: signal(), timeout: 10000 })
    .then(function () { card.debugSwitch.set(next, false); })
    .catch(function (err) {
      if (api.isAbort(err)) return;
      card.debugSwitch.set(!next, false);
      toast.error('Could not turn PTZ debug logging ' + (next ? 'on' : 'off'), { detail: api.describe(err) });
    });
}

function setReturnDelay(card, seconds) {
  api.ptz.returnDelay(card.ptzId, seconds, { signal: signal(), timeout: 10000 })
    .then(function () { toast.success('Return to patrol set to ' + seconds + ' s'); })
    .catch(function (err) {
      if (api.isAbort(err)) return;
      toast.error('Could not set the return delay', { detail: api.describe(err) });
    });
}

function applyTrackBanner(card, on) {
  if (!card.banner) return;
  if (card.ptzId !== card.id) return;      /* the hand-off banner wins */
  card.banner.hidden = !on;
  if (on) setText(card.bannerText,
    'Auto-track is engaged. Manual jogs are advisory and the tracker will take the head back.');
}

function saveClip(card) {
  busy(card.saveBtn, true);
  /* How far back it reaches depends on what the buffer holds; only the
     answer knows. */
  var t = toast.progress('Saving recent video from ' + card.name + '…', { timeout: 0 });
  api.saveClip(card.id, { signal: signal() })
    .then(function (res) {
      t.close();
      busy(card.saveBtn, false);
      /* { filename, path, seconds }, once the file exists. */
      var path = (res && res.path) || '';
      var secs = num(res && res.seconds);
      var held = secs === null ? '' : 'The last ' + Math.max(1, Math.round(secs)) + ' seconds';
      toast.success('Clip saved from ' + card.name, {
        detail: held + (held ? '.' : ''),
        action: path ? {
          label: 'Show it', onClick: function () { router.navigate(router.href('/clips/' + api.encodePath(path))); }
        } : null
      });
      archive.refresh();
      announce('Clip saved from ' + card.name + (held ? '. ' + held : ''));
    })
    .catch(function (err) {
      t.close();
      busy(card.saveBtn, false);
      if (api.isAbort(err)) return;
      var et = toast.error('Could not save a clip from ' + card.name, {
        detail: api.describe(err),
        retry: function () { saveClip(card); }
      });
      /* Its Retry needs this page (its signal, its button). */
      if (S) reg(function () { et.close(); });
    });
}

/* ------------------------------------------------------- press-and-hold ---
   pointerdown starts; pointerup, pointercancel, touchcancel,
   lostpointercapture, Escape, blur and visibilitychange all stop. Nothing
   here relies on the server's 10 s dead-man.                              */

function wireHold(card, btn, vecFor) {
  btn.addEventListener('pointerdown', function (ev) {
    if (btn.getAttribute('aria-disabled') === 'true') return;
    ev.preventDefault();
    try { btn.setPointerCapture(ev.pointerId); } catch (e) { /* older WebKit */ }
    startJog(card, vecFor(ev), btn, ev.shiftKey);
  });
  btn.addEventListener('pointerup', stopJog);
  btn.addEventListener('pointercancel', stopJog);
  btn.addEventListener('lostpointercapture', stopJog);
  btn.addEventListener('touchcancel', stopJog);
  btn.addEventListener('touchend', function (ev) { ev.preventDefault(); stopJog(); });
  btn.addEventListener('contextmenu', function (ev) { ev.preventDefault(); });
  /* Keyboard: Space/Enter held is a jog, released is a stop. */
  btn.addEventListener('keydown', function (ev) {
    if (ev.key !== ' ' && ev.key !== 'Enter') return;
    ev.preventDefault();
    if (ev.repeat) return;
    startJog(card, vecFor(ev), btn, ev.shiftKey);
  });
  btn.addEventListener('keyup', function (ev) {
    if (ev.key !== ' ' && ev.key !== 'Enter') return;
    ev.preventDefault();
    stopJog();
  });
  btn.addEventListener('blur', stopJog);
}

function wirePad(card) {
  DIRS.forEach(function (d) {
    var btn = card.jogBtns[d.key];
    if (d.key === 'stop') {
      btn.addEventListener('click', function () {
        stopJog();
        sendStop(card);
        announce('Stopped ' + card.ptzId);
      });
      return;
    }
    wireHold(card, btn, function (ev) {
      return { pan: d.pan, tilt: d.tilt, zoom: 0 };
    });
  });
}

/* ------------------------------------------------- stage pointer surface -- */

function stagePoint(card, ev) {
  var r = card.frameEl.getBoundingClientRect();
  if (!r.width || !r.height) return null;
  return {
    x: clamp((ev.clientX - r.left) / r.width, 0, 1),
    y: clamp((ev.clientY - r.top) / r.height, 0, 1),
    rect: r
  };
}

function flashCross(card, x, y) {
  card.crossEl.hidden = false;
  card.crossEl.style.setProperty('--x', (x * 100) + '%');
  card.crossEl.style.setProperty('--y', (y * 100) + '%');
  /* Restart the CSS animation without a reflow-heavy clone. */
  card.crossEl.style.animation = 'none';
  /* eslint-disable-next-line no-unused-expressions */
  card.crossEl.offsetHeight;
  card.crossEl.style.animation = '';
  cancel(card.crossTimer);
  card.crossTimer = later(function () { card.crossEl.hidden = true; }, 600);
}

function centreOn(card, x, y) {
  var dx = (x - 0.5) * 2;
  var dy = (y - 0.5) * 2;
  var f = speedFactor();
  var dist = Math.sqrt(dx * dx + dy * dy);
  if (dist < 0.02) return;
  pulse(card, {
    pan: clamp(dx * f, -1, 1),
    tilt: clamp(-dy * f, -1, 1),
    zoom: 0
  }, Math.round(clamp(180 + dist * 700, 180, 900)));
  flashCross(card, x, y);
  announce('Centring ' + card.ptzId);
}

function frameBox(card, box) {
  /* Centre on the box, then zoom in by however much of the frame it fills. */
  var cx = box.x + box.w / 2;
  var cy = box.y + box.h / 2;
  centreOn(card, cx, cy);
  var fill = Math.max(box.w, box.h);
  if (fill >= 0.85) return;
  var amount = clamp(1 - fill, 0.15, 1);
  /* Kept on the card so stopAllMotion (Escape, blur, a new jog) drops it:
     otherwise it zoomed a second later anyway and, through pulse(), ended
     whatever jog the operator had started meanwhile. */
  card.queuedPulse = later(function () {
    card.queuedPulse = null;
    pulse(card, { pan: 0, tilt: 0, zoom: clamp(speedFactor(), 0.2, 1) },
      Math.round(300 + amount * 900));
  }, 950);
  announce('Framing a region on ' + card.ptzId);
}

function wireStage(card) {
  var el = card.stageEl;

  el.addEventListener('pointerdown', function (ev) {
    if (!card.cam.has_ptz) return;
    /* controlDown is what hides the PTZ panel and shows "Controls
       unavailable while the stream is down"; the stage must obey the same
       flag. It used to test for a state of 'offline' or 'no-route': after a
       drop the state is 'reconnecting' (paintCard sets that whenever a retry
       is counted) and 'no-route' is assigned nowhere, so clicking the frozen
       frame still drove the head with no picture to aim by. */
    if (card.controlDown) return;
    if (ev.button !== undefined && ev.button !== 0) return;
    var p = stagePoint(card, ev);
    if (!p) return;
    /* Full screen letterboxes the picture, and stagePoint clamps: a tap on
       a bar would read as its edge and swing the head that way. */
    if (S.full === card && (ev.clientX < p.rect.left || ev.clientX > p.rect.right ||
        ev.clientY < p.rect.top || ev.clientY > p.rect.bottom)) return;
    card.dragStart = { x: p.x, y: p.y, id: ev.pointerId, moved: false };
    try { el.setPointerCapture(ev.pointerId); } catch (e) { /* older WebKit */ }
    ev.preventDefault();
  });

  el.addEventListener('pointermove', function (ev) {
    if (!card.dragStart) return;
    var p = stagePoint(card, ev);
    if (!p) return;
    var dx = Math.abs(p.x - card.dragStart.x) * p.rect.width;
    var dy = Math.abs(p.y - card.dragStart.y) * p.rect.height;
    if (!card.dragStart.moved && (dx > 8 || dy > 8)) card.dragStart.moved = true;
    if (!card.dragStart.moved) return;
    var box = {
      x: Math.min(card.dragStart.x, p.x),
      y: Math.min(card.dragStart.y, p.y),
      w: Math.abs(p.x - card.dragStart.x),
      h: Math.abs(p.y - card.dragStart.y)
    };
    card.dragStart.box = box;
    card.marqueeEl.hidden = false;
    card.marqueeEl.style.setProperty('--x', (box.x * 100) + '%');
    card.marqueeEl.style.setProperty('--y', (box.y * 100) + '%');
    card.marqueeEl.style.setProperty('--w', (box.w * 100) + '%');
    card.marqueeEl.style.setProperty('--h', (box.h * 100) + '%');
  });

  function endStage(ev, aborted) {
    if (!card.dragStart) return;
    var start = card.dragStart;
    card.dragStart = null;
    card.marqueeEl.hidden = true;
    if (aborted) return;
    if (start.moved && start.box && start.box.w > 0.03 && start.box.h > 0.03) {
      frameBox(card, start.box);
      return;
    }
    var p = stagePoint(card, ev);
    if (p) centreOn(card, p.x, p.y);
  }
  el.addEventListener('pointerup', function (ev) { endStage(ev, false); });
  el.addEventListener('pointercancel', function (ev) { endStage(ev, true); });
  el.addEventListener('touchcancel', function (ev) { endStage(ev, true); });
  el.addEventListener('lostpointercapture', function (ev) { endStage(ev, true); });
  el.addEventListener('contextmenu', function (ev) {
    if (card.cam.has_ptz) ev.preventDefault();
  });
  el.addEventListener('dragstart', function (ev) { ev.preventDefault(); });

  /* keyboard jog ------------------------------------------------------- */
  el.addEventListener('keydown', function (ev) {
    if (ev.altKey || ev.metaKey || ev.ctrlKey) return;
    var k = ev.key;
    if (k === 'Escape') {
      stopJog();
      /* The browser's own Escape ends API full screen (fullscreenchange). */
      if (S.full === card && !S.fullApi) setFull(null);
      return;
    }
    if (!card.cam.has_ptz) return;

    var vec = null;
    if (k === 'ArrowUp') vec = { pan: 0, tilt: 1, zoom: 0 };
    else if (k === 'ArrowDown') vec = { pan: 0, tilt: -1, zoom: 0 };
    else if (k === 'ArrowLeft') vec = { pan: -1, tilt: 0, zoom: 0 };
    else if (k === 'ArrowRight') vec = { pan: 1, tilt: 0, zoom: 0 };
    else if (k === '+' || k === '=') vec = { pan: 0, tilt: 0, zoom: 1 };
    else if (k === '-' || k === '_') vec = { pan: 0, tilt: 0, zoom: -1 };

    if (vec) {
      ev.preventDefault();
      if (ev.repeat) return;                 /* the jog is already running */
      card.heldKey = k;
      startJog(card, vec, null, ev.shiftKey);
      return;
    }
    if (k === '0') {
      ev.preventDefault();
      stopJog();
      sendStop(card);
      announce('Stopped ' + card.ptzId);
      return;
    }
    if (k >= '1' && k <= '9') {
      ev.preventDefault();
      var idx = parseInt(k, 10) - 1;
      var p = card.presets[idx];
      if (p) gotoPreset(card, p.token, p.name);
      else toast.info('No preset ' + k + ' on ' + card.ptzId);
      return;
    }
    if (k === 'f' || k === 'F') { ev.preventDefault(); toggleFullscreen(card); return; }
    if (k === 's' || k === 'S') { ev.preventDefault(); saveClip(card); return; }
  });
  el.addEventListener('keyup', function (ev) {
    if (card.heldKey && ev.key === card.heldKey) {
      card.heldKey = null;
      stopJog();
    }
  });
  el.addEventListener('blur', function () {
    card.heldKey = null;
    card.dragStart = null;
    card.marqueeEl.hidden = true;
    stopJog();
  });
}

/* ------------------------------------------------------------ full screen --
   iPhone Safari has no Fullscreen API for anything but a <video>, and this
   stage is an <img> under the veil, the hatch and the age pill that keep a
   frozen frame from reading as live, which a native video player would
   drop. So full screen is the stage pinned over the whole window (.is-full,
   app.css "FULL SCREEN"), and where the API exists it then lifts the pinned
   stage onto the screen itself. A refusal leaves it pinned. */

function toggleFullscreen(card) {
  var doc = document;
  if (doc.fullscreenElement || doc.webkitFullscreenElement) {
    if (doc.exitFullscreen) doc.exitFullscreen();
    else if (doc.webkitExitFullscreen) doc.webkitExitFullscreen();
    return;                        /* fullscreenchange unpins the stage */
  }
  if (S.full) { setFull(null); return; }
  setFull(card);
  var el = card.stageEl;
  var req = el.requestFullscreen || el.webkitRequestFullscreen;
  if (!req) return;
  try {
    var p = req.call(el);
    if (p && p.catch) p.catch(function () { /* stays pinned */ });
  } catch (err) { /* stays pinned */ }
}

/** Pin one card's stage over the window, or none. */
function setFull(card) {
  var prev = S.full;
  if (prev === card) return;
  markFull(card);
  var target = card ? card.stageEl : (prev && prev.fsBtn);
  if (target && target.isConnected) target.focus({ preventScroll: true });
  announce(card ? card.name + ' full screen' : 'Full screen closed');
}

/** The pin itself, the only writer of S.full. */
function markFull(card) {
  S.full = card;
  if (!card) S.fullApi = false;
  S.cards.forEach(function (c) {
    toggleClass(c.stageEl, 'is-full', c === card);
    c.exitBtn.hidden = c !== card;
    c.fsBtn.hidden = c.backBtn.hidden = c === card;
  });
  if (card) fitFull(card);
}

/**
 * Size the picture box: the largest rectangle of the picture's own shape
 * inside the stage's content box (its padding is the safe area). The frame
 * and everything drawn over it take this box, so taps, the crosshair and the
 * hatch all land on the picture.
 */
function fitFull(card) {
  var el = card.stageEl;
  var cs = window.getComputedStyle(el);
  var boxW = el.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
  var boxH = el.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
  if (!(boxW > 0 && boxH > 0)) return;
  var ratio = card.ratio || 16 / 9;
  var w = boxW;
  var ht = boxW / ratio;
  if (ht > boxH) { ht = boxH; w = boxH * ratio; }
  el.style.setProperty('--full-w', Math.floor(w) + 'px');
  el.style.setProperty('--full-h', Math.floor(ht) + 'px');
}

function onFullscreenChange() {
  if (!S) return;
  var el = document.fullscreenElement || document.webkitFullscreenElement || null;
  if (el && S.full && S.full.stageEl === el) {
    S.fullApi = true;
    fitFull(S.full);               /* the screen, not the window, now */
  } else if (!el && S.fullApi) {
    setFull(null);                 /* Escape, or the browser's own control */
  }
}

/* ========================================================================
   The stream watchdog
   ===================================================================== */

function attachStream(card) {
  if (S.hidden || S.dead) return;
  card.attached = true;
  card.imgError = false;
  card.loads = 0;
  card.lastLoad = Date.now();
  card.viewer = Date.now().toString(36) + Math.random().toString(36).slice(2, 10);
  card.imgEl.src = api.streamUrl(card.id, card.viewer);
  armStall(card);
  paintCard(card);
}

function detachStream(card) {
  card.attached = false;
  cancel(card.stallTimer); card.stallTimer = null;
  cancel(card.retryTimer); card.retryTimer = null;
  letGo(card);
}

/* Safari loads a stream for as long as it comes, whatever becomes of its
   picture: src changed or element removed, all the same (iOS 27, 2026-12-22).
   It allows six connections, and checkStall cost one more every 46 s: after
   four minutes the page and the whole app stood still. The server ends it. */
function letGo(card) {
  card.imgEl.removeAttribute('src');
  card.imgEl.src = BLANK;
  if (card.viewer) api.closeStream(card.viewer).catch(function () { /* no server, no stream */ });
  card.viewer = null;
}

function armStall(card) {
  cancel(card.stallTimer);
  card.stallTimer = later(function () { checkStall(card); }, WATCH_MS);
}

/**
 * The watchdog proper, run every WATCH_MS while a socket is attached.
 *
 *   · a load gap past STALL_MS on a chatty engine        -> hard drop
 *   · a load gap past STALL_MS while the SERVER also says the camera is not
 *     live                                               -> hard drop
 *   · a load gap past VERIFY_MS on a quiet engine, server still happy
 *     -> silently re-open the socket. A healthy stream loses a single frame
 *        and proves itself; a dead one produces no load and falls into the
 *        drop path on the next pass. This is the only way to catch "our
 *        socket died but the pipeline is fine" on an engine that will not
 *        tell us about parts.
 */
function checkStall(card) {
  if (!card.attached) return;
  var since = Date.now() - card.lastLoad;
  var cam = card.cam || {};
  var age = num(cam.frame_age);
  var serverBad = (!!cam.state && cam.state !== 'live') ||
    (age !== null && age >= STALE_AGE);

  if (since >= STALL_MS && (CHATTY || serverBad)) {
    onStreamDrop(card, CHATTY
      ? 'No MJPEG data for ' + Math.round(since / 1000) + ' s.'
      : (S.unreachable ? 'No answer from the server.' : 'The pipeline stopped producing frames.'));
    return;
  }
  if (since >= VERIFY_MS) {
    card.verifying = true;
    detachStream(card);          /* releases the old socket for certain */
    attachStream(card);          /* re-arms the watchdog on its way out */
    if (!card.attached) paintCard(card);
    return;
  }
  card.stallTimer = later(function () { checkStall(card); }, WATCH_MS);
}

function onStreamDrop(card, cause) {
  cancel(card.stallTimer); card.stallTimer = null;
  card.faultCause = cause;
  letGo(card);
  card.attached = false;
  scheduleReconnect(card);
}

function scheduleReconnect(card) {
  cancel(card.retryTimer);
  var delay = BACKOFF[Math.min(card.attempt, BACKOFF.length - 1)];
  card.attempt += 1;
  card.nextTryAt = Date.now() + delay;
  card.retryTimer = later(function () {
    card.retryTimer = null;
    attachStream(card);
  }, delay);
  paintCard(card);
}

function reconnectNow(card) {
  cancel(card.retryTimer);
  card.retryTimer = null;
  card.attempt = card.attempt || 1;
  card.nextTryAt = 0;
  announce('Reconnecting ' + card.name);
  attachStream(card);
}

/* An open socket is not a picture yet. Not every browser fires `load` for one,
   but each knows the size of what it shows; one re-opened to check a quiet
   stream keeps the word it had. */
function hasPicture(card) {
  return card.loads > 0 || card.verifying || card.imgEl.naturalWidth > 1;
}

/** The single source of truth for how a card looks. Cheap; called every tick. */
function paintCard(card) {
  var cam = card.cam || {};
  var age = num(cam.frame_age);
  var serverState = cam.state || 'unknown';
  var faulted = !!card.faultCause && !card.attached;

  var state;
  if (faulted || serverState === 'offline' || (age !== null && age >= DEAD_AGE)) {
    state = card.attempt ? 'reconnecting' : 'offline';
  } else if (serverState === 'stale' || (age !== null && age >= STALE_AGE)) {
    state = 'stale';
  } else if (!card.attached || !hasPicture(card)) {
    state = 'connecting';
  } else {
    state = 'live';
  }
  card.state = state;

  var hard = state === 'offline' || state === 'reconnecting';
  toggleClass(card.el, 'cam--ptz', !!cam.has_ptz);
  setText(card.stateEl, state === 'live' ? (card.recording ? 'Somebody is here. ' + capital(card.seen) + ' so far.' : 'Live')
    : state === 'connecting' ? 'Getting the picture…'
    : state === 'stale' ? 'The picture stands still.' : 'No picture.');
  toggleClass(card.stateEl, 'is-bad', hard || state === 'stale');
  toggleClass(card.el, 'cam--stale', state === 'stale');
  toggleClass(card.el, 'cam--offline', hard);
  toggleClass(card.el, 'cam--no-route', serverState === 'offline' && !card.attempt);

  /* On the picture itself: what stops a frozen one reading as live even when
     somebody only glances at it. */
  if (state === 'live' || age === null || (state === 'connecting' && age < STALE_AGE)) {
    card.ageEl.hidden = true;
  } else {
    card.ageEl.hidden = false;
    setText(card.ageEl, 'Last picture ' + shortAgo(age) + ' ago');
  }

  if (cam.ptz_target) {
    card.handoff.hidden = false;
    setText(card.handoff, 'It steers ' + placeName(cam.ptz_target, S.cams) + '.');
  } else {
    card.handoff.hidden = true;
  }

  /* fault block */
  var showFault = hard || (state === 'stale' && card.attempt > 0);
  card.faultEl.hidden = !showFault;
  if (showFault) {
    /* With no answer from the API either, it is between this device and the
       server; the camera is not known to be at fault. */
    setText(card.faultCauseEl, S.unreachable
      ? 'No answer from ' + window.location.host + '. Check this device’s network; recording may be going on all the same.'
      : card.faultCause || (serverState === 'offline' ? 'The camera sends nothing.' : 'The camera stopped sending.'));
    var line;
    if (card.retryTimer && card.nextTryAt) {
      var secs = Math.max(0, Math.ceil((card.nextTryAt - Date.now()) / 1000));
      line = 'Trying again in ' + secs + (secs === 1 ? ' second.' : ' seconds.');
    } else if (card.attempt) {
      line = 'Trying again now.';
    } else if (S.unreachable) {
      line = 'Waiting for the server to answer.';
    } else {
      line = 'It comes back here by itself.';
    }
    setText(card.faultRetryEl, line);
  }

  /* controls: a camera without a PTZ head has none, and says nothing */
  if (card.ptzEl) {
    var lock = hard;
    card.controlDown = lock;
    card.ptzEl.hidden = lock;
    card.noControl.hidden = !lock;
    /* The picture has gone: stop now rather than letting a pulse in flight
       run out its timer with nothing to aim by. */
    if (lock) { stopJog(); flushPulse(card); }
  }
  card.saveBtn.disabled = hard;
}

/* ========================================================================
   Polling
   ===================================================================== */

function pollCameras() {
  return api.cameras({ signal: signal(), timeout: 8000 })
    .then(function (res) {
      S.camsError = null;
      setUnreachable(false);
      hush('server');
      hush('cameras');
      var rows = (res && res.cameras) || [];
      S.cams = rows;
      store.set({ cameras: rows });
      S.loaded = true;
      syncCards(rows);
    })
    .catch(function (err) {
      if (api.isAbort(err)) return;
      S.camsError = err;
      setUnreachable(isUnreachable(err));
      if (!S.cards.size) sayWhy();
      if (S.unreachable) {
        /* A network-level failure already raised the app-wide
           "Disconnected" toast (core/api.js flips store.connected); a
           timeout is silent there and needs its own words. */
        if (store.get('connected') !== false) {
          shout('server', 'Could not reach the server', err, {
            retry: function () { pollCameras(); }
          });
        }
        return;
      }
      shout('cameras', 'Could not refresh the camera list', err, {
        retry: function () { pollCameras(); }
      });
    });
}

function pollMonitor() {
  return api.monitor({ signal: signal(), timeout: 8000 })
    .then(function (res) {
      var rows = (res && res.cameras) || [];
      var byId = Object.create(null);
      rows.forEach(function (r) { byId[r.id] = r; });
      S.monitor = byId;
      hush('monitor');
      S.cards.forEach(function (card) { paintTelemetry(card); });
    })
    .catch(function (err) {
      if (api.isAbort(err)) return;
      S.cards.forEach(function (card) {
        /* Not knowing is not recording. */
        card.recording = false;
        paintCard(card);
      });
      if (isUnreachable(err)) {
        /* The camera poll decides whether the server is gone. Give it one
           round before blaming telemetry, so an outage raises one toast,
           not two; the readouts above already show the dashes. */
        later(function () {
          if (!S.unreachable) shout('monitor', 'Could not read pipeline telemetry', err);
        }, CAMERAS_MS + 1000);
        return;
      }
      shout('monitor', 'Could not read pipeline telemetry', err);
    });
}

/** What the pipeline says of a camera beyond its stream: whether an event
    is recording, and why it thinks the stream is down. The frame age,
    buffer, tracks and scores it also sends are the Monitor's to show. */
function paintTelemetry(card) {
  var m = S.monitor[card.id];
  /* Who it is comes from the live detector, which mostly knows only "animal"
     until the analysis names it; where it is is drawn into the video itself
     (web.py _render_frame_jpeg). */
  var species = (m && m.event_species && m.event_species.length) ? String(m.event_species[0]) : '';
  card.recording = !!(m && m.event_active);
  card.seen = species && species !== 'Unknown' ? oneOf(species) : 'an animal';
  if (m && m.status && m.status !== 'connected') {
    card.faultCause = card.faultCause || 'The server says the camera is ' + m.status + '.';
  }
  paintCard(card);
}

/** Who was here last, from the archive. */
function paintLast() {
  var world = archive.world;
  S.cards.forEach(function (card) {
    var v = world && world.visits.filter(function (x) { return x.camera === card.id; })[0];
    clear(card.lastEl);
    if (!v) { if (world) setText(card.lastEl, 'It watches; nothing has been recorded here.'); return; }
    card.lastEl.appendChild(document.createTextNode('Here last: '));
    card.lastEl.appendChild(h('a', { href: router.href('/clips/' + api.encodePath(v.best.path)) },
      oneOf(v.who, v.pet) + ', ' + dayWord(v.day, today(world)) + ' at ' + clockOf(v.at)));
  });
}

function pollPositions() {
  S.cards.forEach(function (card) {
    if (!card.cam.has_ptz) return;
    if (card.posInFlight) return;
    card.posInFlight = true;
    api.ptz.position(card.ptzId, { signal: signal(), timeout: 6000 })
      .then(function (pos) {
        card.posInFlight = false;
        card.position = pos;
        card.posError = null;
        paintPosition(card);
      })
      .catch(function (err) {
        card.posInFlight = false;
        if (api.isAbort(err)) return;
        card.posError = err;
        paintPosition(card);
      });
  });
}

function paintPosition(card) {
  if (!card.readoutEl) return;
  var p = card.position;
  if (card.posError || !p || p.available === false) {
    setText(card.pEl, '—');
    setText(card.tEl, '—');
    setText(card.zEl, '—');
    setText(card.posNote, card.posError
      ? 'position unavailable — ' + api.describe(card.posError)
      : 'this head does not report its position');
    card.readoutEl.setAttribute('aria-label', 'PTZ position unavailable');
    return;
  }
  setText(card.pEl, fixed(p.pan));
  setText(card.tEl, fixed(p.tilt));
  setText(card.zEl, fixed(p.zoom));
  setText(card.posNote, '');
  card.readoutEl.setAttribute('aria-label',
    'Pan ' + fixed(p.pan) + ', tilt ' + fixed(p.tilt) + ', zoom ' + fixed(p.zoom));
  var z = num(p.zoom);
  if (z !== null && card.zoomSlider && !card.zoomSlider.isDragging()) {
    var v = clamp(z < 0 ? (z + 1) / 2 : z, 0, 1);
    card.zoomSlider.set(v);
    setText(card.zoomOutput, Math.round(v * 100) + '%');
  }
}

function loadPresets(card, force) {
  if (!card.cam.has_ptz) return;
  if (card.presetsLoaded && !force) return;
  card.presetsLoaded = true;
  api.ptz.presets(card.ptzId, { signal: signal(), timeout: 8000 })
    .then(function (res) {
      var list = (res && res.presets) || [];
      card.presets = list;
      card.presetsError = (res && res.error) || null;
      renderPresets(card);
    })
    .catch(function (err) {
      if (api.isAbort(err)) return;
      card.presets = [];
      card.presetsError = api.describe(err);
      renderPresets(card);
    });
}

function renderPresets(card) {
  var items = card.presets.filter(function (p) { return p && p.token; });
  keyedList(card.presetsEl, items, {
    key: function (p) { return String(p.token); },
    create: function () {
      return h('button.chip', { type: 'button' }, h('span'));
    },
    update: function (el, p, key, i) {
      el.setAttribute('data-preset', p.token);
      el.setAttribute('data-name', p.name || p.token);
      setText(el.firstChild, (i < 9 ? (i + 1) + '  ' : '') + (p.name || p.token));
      el.setAttribute('aria-label', 'Recall preset ' + (p.name || p.token) +
        (i < 9 ? ' (key ' + (i + 1) + ')' : ''));
    }
  });
  card.presetsEl.appendChild(card.savePresetBtn);
  if (card.presetsError) {
    card.presetNote.hidden = false;
    card.presetNote.classList.add('t-danger');
    setText(card.presetNote, 'Presets unavailable — ' + card.presetsError);
  } else if (!items.length) {
    card.presetNote.hidden = false;
    card.presetNote.classList.remove('t-danger');
    setText(card.presetNote, 'No presets stored on this head yet.');
  } else {
    card.presetNote.hidden = true;
  }
}

function loadMode(card) {
  if (!card.cam.has_ptz) return;
  api.ptz.mode(card.ptzId, { signal: signal(), timeout: 8000 })
    .then(function (m) {
      hush('mode-' + card.ptzId);
      card.mode = m;
      card.trackSwitch.enable();
      card.patrolSwitch.enable();
      card.trackSwitch.set(!!m.track_enabled, false);
      card.patrolSwitch.set(!!m.patrol_enabled, false);
      applyTrackBanner(card, !!m.track_enabled);
      var d = num(m.patrol_return_delay);
      if (d !== null) {
        card.returnSlider.set(d);
        setText(card.returnOut, d + ' s');
      }
    })
    .catch(function (err) {
      if (api.isAbort(err)) return;
      card.trackSwitch.disable('Unknown');
      card.patrolSwitch.disable('Unknown');
      shout('mode-' + card.ptzId, 'Could not read the PTZ mode for ' + card.ptzId, err);
    });
}

function loadDebug(card) {
  api.ptz.debug({ signal: signal(), timeout: 8000 })
    .then(function (res) {
      card.debugSwitch.set(!!(res && res.enabled), false);
    })
    .catch(function () {
      card.debugSwitch.disable('Unknown');
    });
}

/* ========================================================================
   Card list, filmstrip and layout
   ===================================================================== */

/** The card of this page's camera, made once the list has it. */
function syncCards(rows) {
  var cam = rows.filter(function (c) { return c.id === S.id; })[0];
  var card = S.cards.get(S.id);
  if (!cam) {
    if (card) {
      stopAllMotion();
      detachStream(card);
      S.cards.delete(S.id);
    }
    sayWhy();
    return;
  }
  if (card) {
    card.cam = cam;
    card.ptzId = ptzIdFor(cam);
    paintCard(card);
    return;
  }
  card = buildCard(cam);
  S.cards.set(cam.id, card);
  store.setChrome({ title: card.name });
  clear(S.host).appendChild(card.el);
  S.said = '';
  if (cam.has_ptz) {
    loadPresets(card);
    loadMode(card);
    loadDebug(card);
    /* Or pan, tilt and zoom would read "-" until the poll next comes round,
       which looks like a head without an encoder. */
    pollPositions();
  }
  attachStream(card);
  paintTelemetry(card);
  paintLast();
}

/** Why there is no picture: no answer, or no such camera. */
function sayWhy() {
  var why = S.camsError
    ? (S.unreachable ? 'No answer from ' + window.location.host + '. Check this device’s network; recording may be going on all the same.'
      : 'The cameras could not be asked for. ' + api.describe(S.camsError))
    : S.loaded ? 'There is no camera “' + S.id + '”.' : 'Getting the picture…';
  if (S.said === why) return;
  S.said = why;
  clear(S.host).appendChild(h('div.cam__words', h('h1.big', { tabIndex: -1, text: placeName(S.id, S.cams) }), h('p', { text: why }),
    h('div.cam__acts',
      S.camsError ? h('button.link', { type: 'button', onClick: function () { pollCameras(); } }, h('span', 'Try again')) : null,
      h('a.link', { href: router.href('/now') }, h('span', 'All cameras')))));
}

/* ========================================================================
   Visibility, global stops
   ===================================================================== */

function syncVisibility() {
  var hidden = document.visibilityState === 'hidden';
  if (hidden === S.hidden) return;
  S.hidden = hidden;
  /* No motion may survive the tab going away, a pulse mid-flight included. */
  stopAllMotion();
  if (hidden) {
    S.cards.forEach(function (card) { detachStream(card); });
    stopPolling();
  } else {
    startPolling();
    S.cards.forEach(function (card) {
      card.attempt = 0;
      card.faultCause = '';
      attachStream(card);
    });
  }
}

function stopPolling() {
  cancel(S.camTimer); S.camTimer = null;
  cancel(S.monTimer); S.monTimer = null;
  cancel(S.posTimer); S.posTimer = null;
}

function startPolling() {
  stopPolling();
  pollCameras();
  pollMonitor();
  pollPositions();
  S.camTimer = every(pollCameras, CAMERAS_MS);
  S.monTimer = every(pollMonitor, MONITOR_MS);
  S.posTimer = every(pollPositions, POSITION_MS);
}

function tick() {
  S.cards.forEach(function (card) {
    /* frame_age advances between polls; the pill must not sit still. */
    if (card.cam && num(card.cam.frame_age) !== null && !S.hidden) {
      card.cam.frame_age = card.cam.frame_age + TICK_MS / 1000;
    }
    paintCard(card);
  });
}

/* ========================================================================
   The view
   ===================================================================== */

export const view = {
  mount: function (root, ctx) {
    S = newState();
    S.root = root;

    S.id = String(ctx.query.camera);
    store.setChrome({ title: (store.get('cameras') || []).length ? placeName(S.id, store.get('cameras')) : 'Camera', mods: ['bare', 'camera'] });

    S.liveRegion = h('p.visually-hidden', { 'aria-live': 'polite', 'aria-atomic': 'true' });
    S.host = h('div');
    root.appendChild(S.liveRegion);
    root.appendChild(S.host);

    /* --- global stop guarantees --------------------------------------- */
    reg(on(document, 'visibilitychange', syncVisibility));
    reg(on(window, 'blur', function () { stopAllMotion(); }));
    reg(on(window, 'pagehide', function () { stopAllMotion(); }));
    reg(on(document, 'keydown', function (ev) {
      if (ev.key === 'Escape') stopAllMotion();
    }, true));
    /* A pointer released anywhere — outside the button, over the scrim,
       past the window edge — still ends the jog. */
    reg(on(window, 'pointerup', function () { stopJog(); }));   /* a pulse is bounded; let it run */
    reg(on(window, 'pointercancel', function () { stopJog(); }));
    reg(on(window, 'touchcancel', function () { stopJog(); }));

    /* --- full screen --------------------------------------------------- */
    reg(on(document, 'fullscreenchange', onFullscreenChange));
    reg(on(document, 'webkitfullscreenchange', onFullscreenChange));
    /* Rotating the phone, or Safari's bars sliding away, reshapes the box. */
    reg(on(window, 'resize', function () { if (S.full) fitFull(S.full); }));

    /* The frame has the cameras already, except when this page is the first. */
    var known = store.get('cameras');
    if (known && known.length) {
      S.cams = known;
      S.loaded = true;
      syncCards(known);
    } else sayWhy();
    reg(archive.watch(function () { if (S) paintLast(); }));

    S.tickTimer = every(tick, TICK_MS);
    if (!S.hidden) startPolling();      /* else syncVisibility does, once shown */

    return true;
  },

  /* Another camera is another page. */
  update: function (ctx) {
    if (!S || String(ctx.query.camera) === S.id) return;
    var root = S.root;
    view.unmount();
    view.mount(root, ctx);
  },

  unmount: function () {
    if (!S) return;
    S.dead = true;
    stopAllMotion();   /* flushes pending pulses: see flushPulse */
    stopPolling();
    cancel(S.tickTimer);

    S.cards.forEach(function (card) {
      cancel(card.retryTimer);
      cancel(card.stallTimer);
      cancel(card.crossTimer);
      detachStream(card);
    });
    /* Its failure toasts are about this page's polls and PTZ calls, and
       nothing here will ever take them down once it has gone. */
    Object.keys(shouted).forEach(hush);

    for (var i = 0; i < S.timers.length; i++) {
      window.clearTimeout(S.timers[i]);
      window.clearInterval(S.timers[i]);
    }
    S.timers.length = 0;

    for (var d = 0; d < S.disposers.length; d++) {
      try { S.disposers[d](); } catch (e) { /* a disposer must not block the rest */ }
    }
    S.disposers.length = 0;

    if (S.aborter) { try { S.aborter.abort(); } catch (e) { /* older WebKit */ } }
    S.cards.clear();
    if (S.root) clear(S.root);
    S = null;
  }
};

export default view;
