/* ============================================================================
   views/now.js — Now: is anybody out there? The headline says it, under it who
   came last, then every camera as it looks this second, and one line about
   whether all is well.

   The pictures are single snapshots fetched one after the other, not streams:
   three streams are most of the connections Safari allows, and nobody needs 20
   pictures a second to see an empty yard. A tap opens the camera's own page
   with the live video (views/live.js).

   A picture that is no longer coming must not look like one that is: a camera
   that is not live loses its colour and says since when.
   ========================================================================= */

import { h, clear, on, keyedList, picture } from '../core/dom.js';
import { router } from '../core/router.js';
import { store } from '../core/store.js';
import { api } from '../core/api.js';
import { archive } from '../core/archive.js';
import { lastWild, today } from '../core/ask.js';
import { clockOf, dayWord, howLong, inPlace, oneOf, onDay, placeName } from '../core/words.js';
import { allWell, troubles } from '../core/health.js';
import { visitHref } from './find.js';

var MONITOR_MS = 3000;
var PAUSE_MS = 700;             /* between one round of pictures and the next */
var GIVE_UP_MS = 8000;

var S = null;

function build(root) {
  var el = {};
  el.say = h('h1.big', { tabIndex: -1, text: 'Now' });
  el.last = h('p.answer', { 'aria-live': 'polite' });
  el.cams = h('div.cams');
  el.well = h('div.well__say', { role: 'status' });
  root.appendChild(h('div.now', el.say, el.last, el.cams, h('div.well', el.well,
    h('p', h('a.link', { href: router.href('/monitor') }, h('span', 'Monitor')), h('a.link', { href: router.href('/settings') }, h('span', 'Settings'))))));
  return el;
}

/** "in front", "in front and in the back" */
function places(ids) {
  var said = ids.map(function (id) { return inPlace(id, store.get('cameras') || []); });
  return said.length > 1 ? said.slice(0, -1).join(', ') + ' and ' + said[said.length - 1] : said[0];
}

function drawHead() {
  var here = ((S.monitor && S.monitor.cameras) || []).filter(function (c) { return c.event_active; }).map(function (c) { return c.id; });
  /* Without an answer nobody can say that nobody is there. */
  var say = !S.monitor || S.monitorError ? 'Now' : here.length ? 'Somebody is ' + places(here) : 'Nobody out there';
  if (S.el.say.textContent !== say) S.el.say.textContent = say;
  store.setChrome({ title: say });

  var world = archive.world;
  var v = world && lastWild(world);
  var key = v ? v.best.path + v.who + today(world) : '';
  if (S.last === key) return;
  S.last = key;
  clear(S.el.last);
  if (!v) { S.el.last.textContent = world ? 'No wild visitor has been seen yet.' : ''; return; }
  S.el.last.appendChild(document.createTextNode('The last wild visitor was '));
  S.el.last.appendChild(h('a', { href: visitHref(v), text: oneOf(v.who, v.pet) }));
  S.el.last.appendChild(document.createTextNode(', ' + onDay(v.day, today(world)) + ' at ' + clockOf(v.at) + ', ' + inPlace(v.camera, world.places) + '.'));
}

function drawCams() {
  var cams = store.get('cameras') || [];
  var world = archive.world;
  S.el.cams.className = 'cams' + (cams.length === 1 ? ' cams--one' : cams.length === 3 ? ' cams--three' : '');
  keyedList(S.el.cams, cams, {
    key: function (c) { return c.id; },
    create: function (c) {
      return h('a.now__cam', { href: router.href('/live', { camera: c.id }) },
        h('img', { alt: '', hidden: true }), h('b'), h('span'));
    },
    update: function (el, c) {
      var live = c.state === 'live' && !S.failed[c.id] && store.get('connected');
      var m = ((S.monitor && S.monitor.cameras) || []).filter(function (x) { return x.id === c.id; })[0];
      var v = world && world.visits.filter(function (x) { return x.camera === c.id; })[0];
      var say = !live ? 'No picture' + (c.state !== 'live' && c.frame_age ? ' for ' + howLong(c.frame_age) : '')
        : m && m.event_active ? 'Somebody is here'
        : v ? 'Last: ' + oneOf(v.who, v.pet) + ', ' + (v.day === today(world) ? '' : dayWord(v.day, today(world)) + ' ') + clockOf(v.at)
        : world ? 'It watches and records nothing' : '';
      el.classList.toggle('is-down', !live);
      el.children[1].textContent = placeName(c.id, cams);
      if (el.children[2].textContent !== say) el.children[2].textContent = say;
      el.setAttribute('aria-label', placeName(c.id, cams) + (say ? '. ' + say : ''));
    }
  });
}

function drawWell() {
  var bad = S.monitor ? troubles(S.monitor, store.get('cameras') || []) : [];
  if (S.monitorError) {
    bad = store.get('connected') ? ['The server does not say how it is doing. ' + api.describe(S.monitorError)]
      : ['No answer from ' + window.location.host + '. Recording may be going on all the same.'];
  }
  var say = bad.join('\n') || (S.monitor ? allWell(S.monitor) : '');
  if (S.well === say) return;
  S.well = say;
  clear(S.el.well);
  if (bad.length) bad.forEach(function (text) { S.el.well.appendChild(h('p.is-bad', { text: text })); });
  else if (say) S.el.well.appendChild(h('p', { text: say }));
}

function draw() {
  drawHead();
  drawCams();
  drawWell();
}

/* --------------------------------------------------------------------------
   ASKING
   ------------------------------------------------------------------------ */
function wait(ms, then) { S.timers.push(window.setTimeout(function () { if (S) then(); }, ms)); }

function askMonitor() {
  var mine = S;
  if (document.hidden) { S.monitorOff = true; return; }
  S.monitorOff = false;
  api.monitor({ signal: S.abort && S.abort.signal, timeout: 8000 }).then(function (m) {
    if (S !== mine) return;
    S.monitor = m;
    S.monitorError = null;
  }, function (err) {
    if (S === mine && !api.isAbort(err)) S.monitorError = err;
  }).then(function () {
    if (S !== mine) return;
    draw();
    wait(MONITOR_MS, askMonitor);
  });
}

/* One picture at a time, round and round: a slow line gets fewer of them, not
   a queue. The server says beside each whether it is of this moment; an old one
   is not shown again as if it were. The next picture takes the place of the one
   before only once it is decoded: a new src on the <img> that is on the page
   blanked the camera for a moment at nearly every picture. */
function askPictures(i) {
  var mine = S;
  var cams = store.get('cameras') || [];
  if (document.hidden) { S.picturesOff = true; return; }
  S.picturesOff = false;
  if (i >= cams.length) { wait(cams.length ? PAUSE_MS : 300, function () { askPictures(0); }); return; }
  var cam = cams[i];
  var el = S.el.cams.children[i];
  if (!el || cam.state !== 'live') { askPictures(i + 1); return; }
  var abort = typeof AbortController === 'function' ? new AbortController() : null;
  var url = null;
  var over = false;
  function done(img) {
    if (over) return;
    var ok = !!img;
    over = true;
    window.clearTimeout(limit);
    if (abort && !ok) abort.abort();
    if (url && (!ok || S !== mine)) URL.revokeObjectURL(url);
    if (S !== mine) return;
    if (ok) {
      img.alt = '';
      img.decoding = 'sync';
      el.replaceChild(img, el.firstChild);
      if (S.urls[cam.id]) URL.revokeObjectURL(S.urls[cam.id]);
      S.urls[cam.id] = url;
    }
    if (!!S.failed[cam.id] === ok) { S.failed[cam.id] = !ok; drawCams(); }
    askPictures(i + 1);
  }
  var limit = window.setTimeout(function () { done(null); }, GIVE_UP_MS);
  S.timers.push(limit);
  window.fetch(cam.snapshot_url + '?w=' + S.wide, { cache: 'no-store', signal: abort ? abort.signal : undefined }).then(function (r) {
    if (!r.ok || r.headers.get('X-Stream-Status') === 'down') throw new Error('no picture');
    return r.blob();
  }).then(function (blob) {
    if (over || S !== mine) return;
    url = URL.createObjectURL(blob);
    return picture(url).then(done);
  }).catch(function () { done(null); });
}

/* --------------------------------------------------------------------------
   THE VIEW
   ------------------------------------------------------------------------ */
export var view = {
  mount: function (root) {
    store.setChrome({ title: 'Now', mods: ['bare', 'now'] });
    S = {
      el: build(root), monitor: null, monitorError: null, failed: {}, last: null, well: null, timers: [], offs: [],
      monitorOff: false, picturesOff: false, urls: {},
      /* As sharp as this screen shows it; on a desktop they stand side by side. */
      wide: Math.min(1280, Math.max(640, Math.round((window.devicePixelRatio || 1) * Math.min(window.innerWidth, 720) / 160) * 160)),
      abort: typeof AbortController === 'function' ? new AbortController() : null
    };
    draw();
    S.offs.push(
      store.select(['cameras', 'connected'], function () { if (S) draw(); }),
      archive.watch(function () { if (S) draw(); }),
      on(document, 'visibilitychange', function () {
        if (document.hidden) return;
        if (S.monitorOff) askMonitor();
        if (S.picturesOff) askPictures(0);
      }));
    askMonitor();
    askPictures(0);
  },
  unmount: function () {
    var was = S;
    S = null;
    was.offs.forEach(function (off) { off(); });
    was.timers.forEach(function (t) { window.clearTimeout(t); });
    if (was.abort) was.abort.abort();
    Object.keys(was.urls).forEach(function (id) { URL.revokeObjectURL(was.urls[id]); });
  }
};
