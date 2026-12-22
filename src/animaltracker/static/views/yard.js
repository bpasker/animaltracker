/* ============================================================================
   views/yard.js — everybody who came on a day, in one picture of the yard.

   Route: /app/yard
     ?camera=   which camera's yard (only where there is more than one)
     ?show=     a day (2026-12-20) or an animal (spotted-dog); absent = the
                newest day anybody came
     ?visit=    the event epoch of the visitor that is picked
     ?whole=1   its full clip plays
     ?choose=1  the days and animals to pick from

   FOUR WAYS OF LOOKING (S.mode)
     yard     everybody moves at once, each with its time over its head
     one      one was touched: the others fade, its tracks show, and it goes
              where it is dragged
     whole    its light spreads over the yard and its clip plays through
     choose   the yard small, and the days and animals beside it

   THE URL COMES FIRST. A tap does not change the mode, it changes the URL
   (`go`, `upTo`); `follow` then makes the page what the URL says. Back,
   Forward, a reload and a link into a visit all take that same way, so there
   is no second copy of the state to disagree with it. Every entry this page
   pushes remembers the ones before it (`history.state.trail`), which is how
   leaving a visit goes back in history instead of piling up entries.

   WHAT IS DRAWN is prepared by the server (yard.py): one looping film that
   holds every visitor of a view, each in a cell of its own, because a phone
   plays one video well and eight badly; and where each of them is at every
   frame. Painting is core/yardgl.js. A position is in yard units there and
   here: the camera's picture taken as 2688 wide.

   A film can be on its way when the page is left, and an answer can come
   after that. Anything that runs late compares the session it began with
   (`me === S`) before it touches a thing.
   ========================================================================= */

import { h, clear, on } from '../core/dom.js';
import { store } from '../core/store.js';
import { router } from '../core/router.js';
import { api } from '../core/api.js';
import { toast } from '../core/toast.js';
import { isOverlayOpen } from '../core/overlay.js';
import {
  clockTime, dateFromKey, dayLabel, cameraLabel, DAY_NAMES, DAY_NAMES_SHORT, MONTH_NAMES_SHORT
} from '../core/format.js';
import { painter } from '../core/yardgl.js';

var NIGHT = '#0a0b0f';          /* --c-yard-night, for the browser's own bars */
var WAY_S = 0.25;               /* the way through a whole clip: one point each */
var FADE_S = 0.42;
var COME_IN_MS = 1900;          /* how long the whole yard shows before we go in */
var AGAIN_PREPARING_MS = 20000;
var AGAIN_EMPTY_MS = 60000;
var ASLEEP_MS = 6000;           /* no film after this long: it may want a touch */
var STALE_MS = 60000;           /* older than this, the list is asked for again */

var S = null;

/* --------------------------------------------------------------------------
   SMALL HELPERS
   ------------------------------------------------------------------------ */
function mix(a, b, p) { return a + (b - a) * p; }
function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
function ease(p) { return p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2; }
function clock() { return window.performance ? window.performance.now() : Date.now(); }

function calm() {
  try { return window.matchMedia('(prefers-reduced-motion: reduce)').matches; } catch (e) { return false; }
}

function byFinger() {
  try { return window.matchMedia('(pointer: coarse)').matches; } catch (e) { return false; }
}

/* --- words ---------------------------------------------------------------- */
var NUMBERS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',
  'eleven', 'twelve', 'thirteen', 'fourteen'];
function inWords(n) { return NUMBERS[n] || String(n); }
function capital(t) { return t ? t.charAt(0).toUpperCase() + t.slice(1) : t; }

function nth(d) {
  if (d % 100 > 10 && d % 100 < 14) return d + 'th';
  return d + (['th', 'st', 'nd', 'rd'][d % 10] || 'th');
}

/** "Today", "Yesterday", "Saturday". */
export function dayName(date) {
  var d = dateFromKey(date);
  return dayLabel(date).relative || (d ? DAY_NAMES[d.getDay()] : String(date || ''));
}

/* A weekday alone could be either of two. */
function longAgo(date) {
  var today = new Date();
  today.setHours(0, 0, 0, 0);
  return (today - dateFromKey(date)) / 86400000 > 6.5;
}

/** The day where no date stands beside it: "Saturday", or "Saturday the 12th". */
export function dayInFull(date) {
  var d = dateFromKey(date);
  return dayName(date) + (d && longAgo(date) ? ' the ' + nth(d.getDate()) : '');
}

/** The same inside a sentence: "today", "on Saturday". */
function dayInText(date) {
  var rel = dayLabel(date).relative;
  return rel ? rel.toLowerCase() : 'on ' + dayInFull(date);
}

/** Over a visitor's head in an animal's own yard: "Sat", or "8 Dec" once a
    weekday alone could be either of two. */
function dayShort(date) {
  var d = dateFromKey(date);
  if (!d) return '';
  if (longAgo(date)) return d.getDate() + ' ' + MONTH_NAMES_SHORT[d.getMonth()];
  return DAY_NAMES_SHORT[d.getDay()];
}

var MANY = { deer: 'deer', moose: 'moose', elk: 'elk', sheep: 'sheep', mouse: 'mice', goose: 'geese', wolf: 'wolves' };

/** An animal's name for several of them: "squirrels", "foxes", "deer". */
export function manyOf(name) {
  var words = String(name).toLowerCase().split(' ');
  var last = words.pop();
  words.push(MANY[last] || (/(s|x|z|ch|sh)$/.test(last) ? last + 'es'
    : (/[^aeiou]y$/.test(last) ? last.slice(0, -1) + 'ies' : last + 's')));
  return words.join(' ');
}

/** "3 squirrels, a raccoon and the spotted dog": who is in a view, most first. */
export function whoCame(visits) {
  var counts = {};
  var order = [];
  visits.forEach(function (v) {
    if (!counts[v.name]) { counts[v.name] = { n: 0, pet: !!v.pet }; order.push(v.name); }
    counts[v.name].n += 1;
  });
  order.sort(function (a, b) { return counts[b].n - counts[a].n; });
  var parts = order.map(function (name) {
    var c = counts[name];
    if (c.pet) return / (dog|cat|puppy|hound)$/i.test(name) ? 'the ' + name.toLowerCase() : name;
    if (c.n > 1) return c.n + ' ' + manyOf(name);
    return (/^[aeiou]/i.test(name) ? 'an ' : 'a ') + name.toLowerCase();
  });
  var last = parts.pop();
  return capital(parts.length ? parts.join(', ') + ' and ' + last : last || '');
}

/** The button to an animal's other visits. A dog is out there ten times a
    day and shown once, so there may have been more than it opens. */
export function allVisitsLabel(view) {
  return view.came > view.count
    ? 'See ' + view.count + ' of ' + view.came + ' visits'
    : 'See all ' + view.count + ' visits';
}

/* --- where somebody is ---------------------------------------------------- */
/** At frame `u` of its visit, between two frames too. */
export function position(v, u) {
  var a = clamp(Math.floor(u), 0, v.n - 1);
  var b = Math.min(a + 1, v.n - 1);
  var p = clamp(u - a, 0, 1);
  return { x: mix(v.x[a], v.x[b], p), y: mix(v.y[a], v.y[b], p),
    w: mix(v.w[a], v.w[b], p), h: mix(v.h[a], v.h[b], p), m: v.m[a] };
}

/** At second `t` of its clip. */
export function positionInClip(v, t) {
  var z = v.whole;
  var last = z.x.length - 1;
  var u = clamp((t - z.t0) / WAY_S, 0, last);
  var a = Math.floor(u);
  var b = Math.min(a + 1, last);
  var p = u - a;
  return { x: mix(z.x[a], z.x[b], p), y: mix(z.y[a], z.y[b], p),
    w: mix(z.w[a], z.w[b], p), h: mix(z.h[a], z.h[b], p), m: v.m[0] };
}

/** How big it is where it is seen well: what the camera and the tracks go by. */
function typical(v) {
  if (!v._size) {
    var w = v.w.slice().sort(function (a, b) { return a - b; });
    var tall_ = v.h.slice().sort(function (a, b) { return a - b; });
    v._size = Math.max(w[Math.floor(v.n * 0.8)], tall_[Math.floor(v.n * 0.8)] * 1.2);
  }
  return v._size;
}

/** The frame of the loop at which most of them are well on. */
export function bestMoment(view) {
  var best = 0;
  var most = -1;
  for (var g = 0; g < view.loop; g += 3) {
    var n = 0;
    for (var i = 0; i < view.visits.length; i++) {
      var v = view.visits[i];
      var u = (g - v.off + view.loop) % view.loop;
      if (u > 10 && u < v.n - 20) n += 1;
    }
    if (n > most) { most = n; best = g; }
  }
  return best;
}

/** Where to look, `half` the picture's width to each side, to have most of
    them in sight over the next ten seconds. */
export function busiest(view, g, half) {
  var first = view.W / 2;
  var last = first;
  var most = -1;
  var going = false;
  for (var x = half; x <= view.W - half; x += 40) {
    var n = 0;
    for (var i = 0; i < view.visits.length; i++) {
      var v = view.visits[i];
      for (var q = 0; q < 150; q += 5) {
        var u = (g + q - v.off + view.loop * 2) % view.loop;
        if (u < v.n && Math.abs(v.x[u] - x) < half * 0.8) n += q < 90 ? 1 : 0.5;
      }
    }
    if (n > most) { most = n; first = last = x; going = true; }
    else if (n === most && going) last = x;
    else going = false;
  }
  return (first + last) / 2;
}

/* ==========================================================================
   A VIEW ON SCREEN — one looping film, and who is in it when
   ========================================================================= */
function Scene(me, view) {
  this.P = me.P;
  this.view = view;
  this.frame = 0;               /* of the film, as last painted from */
  this.at = 0;                  /* when that was */
  this.shown = 0;               /* 0..1, while it takes over from another */
  this.want = null;             /* a seek waiting for the one before it */
  this.gone = false;
  this.asleep = false;
  this.items = view.visits.map(function (v) {
    return { v: v, there: 1, wanted: 1, on: false, a: 0, q: null, tag: null, dy: null, size: null };
  });
  var e = this.el = reel(me, 'auto');
  e.loop = true;
  this.tex = me.P.texture();
}

Scene.prototype.load = function (frame) {
  var me = S;
  var self = this;
  var e = this.el;
  var film = new Promise(function (ok, no) {
    /* A phone saving power fetches no film before it has been touched. */
    var late = window.setTimeout(function () {
      if (!self.gone && me === S && S.loading === self) { self.asleep = true; say('Touch to start', true); }
    }, ASLEEP_MS);
    e.onerror = function () { window.clearTimeout(late); no(new Error('The film did not load.')); };
    e.onloadeddata = function () {
      window.clearTimeout(late);
      self.asleep = false;
      e.onloadeddata = null;
      e.onseeked = function () { self.seen(); ok(); };
      e.currentTime = (frame + 0.5) / self.view.fps;
    };
  });
  e.src = this.view.film;
  e.load();
  var plates = this.items.map(function (it) {
    return picture(it.v.plate).then(function (img) { if (!self.gone) it.plate = self.P.texture(img); });
  });
  var ground = picture(this.view.ground).then(function (img) {
    if (self.gone) return;
    self.ground = self.P.texture(img);
    self.P.smooth(self.ground);
  });
  return Promise.all([film, ground].concat(plates)).then(function () {
    if (self.gone) return;
    if (!e.requestVideoFrameCallback) { self.poll = true; return; }
    var next = function (now, info) {
      if (self.gone) return;
      self.take(Math.round(info.mediaTime * self.view.fps));
      e.requestVideoFrameCallback(next);
    };
    e.requestVideoFrameCallback(next);
  });
};

Scene.prototype.take = function (frame) {
  if (this.gone || this.el.readyState < 2) return;
  this.P.put(this.tex, this.el);
  this.frame = ((frame % this.view.loop) + this.view.loop) % this.view.loop;
  this.at = clock();
};

Scene.prototype.seen = function () {
  if (this.gone) return;
  this.take(Math.floor(this.el.currentTime * this.view.fps + 0.01));
  if (this.want !== null) this.seek(this.want);
};

Scene.prototype.seek = function (frame) {
  var g = ((frame % this.view.loop) + this.view.loop) % this.view.loop;
  if (this.el.seeking) { this.want = g; return; }
  this.want = null;
  this.el.currentTime = (g + 0.5) / this.view.fps;
};

/** How far into its visit somebody is, in frames; past its end when away. */
Scene.prototype.into = function (it) {
  return (this.frame - it.v.off + this.view.loop) % this.view.loop;
};

/** The part of a frame that has passed since the film's last one. */
Scene.prototype.since = function () {
  if (this.el.paused || this.el.seeking) return 0;
  return clamp((clock() - this.at) / 1000 * this.view.fps, 0, 1);
};

Scene.prototype.drop = function () {
  var P = this.P;
  this.gone = true;
  this.el.onerror = this.el.onloadeddata = this.el.onseeked = null;
  putAway(this.el);
  P.free(this.tex);
  P.free(this.ground);
  this.items.forEach(function (it) {
    P.free(it.plate);
    if (it.tag) it.tag.remove();
  });
};

/* A video that is never seen itself, only painted from. In the document and
   of some size, or iOS does not decode it. */
function reel(me, preload) {
  var e = h('video', { muted: true, playsInline: true, preload: preload });
  e.defaultMuted = true;
  e.setAttribute('muted', '');
  e.setAttribute('playsinline', '');
  e.disableRemotePlayback = true;
  me.el.reels.appendChild(e);
  return e;
}

/* Taken off its source, or the browser goes on fetching a clip nobody sees. */
function putAway(e) {
  e.pause();
  e.removeAttribute('src');
  e.load();
  e.remove();
}

function picture(url) {
  return new Promise(function (ok, no) {
    var img = new Image();
    img.onload = function () {
      /* Decoded ahead, so the first paint does not hang on it. In a hidden
         tab decode() never answers, so it is not waited for long. */
      var ready = false;
      var done = function () { if (!ready) { ready = true; ok(img); } };
      if (!img.decode) { done(); return; }
      window.setTimeout(done, 600);
      img.decode().then(done, done);
    };
    img.onerror = function () { no(new Error('A picture did not load.')); };
    img.src = url;
  });
}

/* ==========================================================================
   THE URL
   ========================================================================= */
function hrefOf(more) {
  var q = {};
  if (S.q.camera) q.camera = S.q.camera;
  if (S.q.show) q.show = S.q.show;
  return router.href('/yard', Object.assign(q, more || {}));
}

function trail() {
  var state = window.history.state;
  return (state && Array.isArray(state.trail)) ? state.trail : [];
}

function go(url, replace) {
  if (S.leaving) return;
  var here = window.location.pathname + window.location.search;
  if (url === here) { follow(); return; }
  router.navigate(url, replace
    ? { replace: true, state: { trail: trail() } }
    : { state: { trail: trail().concat(here).slice(-20) } });
}

/** Back to a page this one was reached from, when there is one in history. */
function upTo(url) {
  var way = trail();
  var i = way.lastIndexOf(url);
  if (i < 0) { go(url, true); return; }
  if (S.leaving) return;
  var me = S;
  /* The answer (popstate) comes a moment later; another tap in between would
     go back twice. */
  S.leaving = true;
  window.setTimeout(function () { me.leaving = false; }, 600);
  window.history.go(i - way.length);
}

function up() {
  if (S.mode === 'whole' && S.sel) upTo(hrefOf({ visit: S.sel.v.id }));
  else if (S.mode !== 'yard') upTo(hrefOf());
}

/** Make the page what the URL says. */
function follow() {
  if (!S || !S.index || !S.P) return;
  var q = S.q;
  var index = S.index;
  if (q.camera && q.camera !== index.camera && index.cameras.some(function (c) { return c.id === q.camera; })) {
    loadIndex();
    return;
  }
  if (!index.views.length) return;
  var id = S.views[q.show] ? q.show : index.views[0].id;
  if (S.scene && S.scene.view.id === id && S.scene.view.camera === index.camera) {
    /* Changed their mind while another was on its way. */
    if (S.opening && S.opening !== index.camera + '/' + id) { S.asked += 1; S.opening = null; say(''); }
    arrive();
  } else if (S.opening !== index.camera + '/' + id) {
    open(id);
  }
}

/* The right yard is up: who is picked in it, and how it is looked at. */
function arrive() {
  var q = S.q;
  var it = q.visit ? S.scene.items.filter(function (i) { return i.v.id === q.visit; })[0] : null;
  if (it) {
    if (S.sel !== it) pick(it);
    if (q.whole) {
      if (S.mode !== 'whole') spread();
    } else if (S.mode === 'whole') {
      shut();
    } else if (S.whole && S.whole.then) {
      waitNoMore();
    }
  } else if (q.choose) {
    if (S.mode !== 'choose') chooser();
  } else if (S.mode !== 'yard') {
    everyone();
  }
}

/* ==========================================================================
   LOADING
   ========================================================================= */
function loadIndex() {
  var me = S;
  if (me.indexing) me.indexing.abort();
  var gone = me.indexing = new AbortController();
  window.clearTimeout(me.again);
  return api.yard({ camera: me.q.camera }, { signal: gone.signal }).then(function (index) {
    if (me !== S || gone !== S.indexing) return;
    S.indexing = null;
    takeIndex(index);
  }, function (err) {
    if (me !== S || gone !== S.indexing || api.isAbort(err)) return;
    S.indexing = null;
    /* With a yard on screen the list is only out of date. */
    if (S.scene) return;
    note('Could not load the yard', api.describe(err), [button('Try again', function () { note(null); loadIndex(); })]);
  });
}

function takeIndex(index) {
  S.index = index;
  S.indexAt = clock();
  S.views = {};
  index.views.forEach(function (v) { S.views[v.id] = v; });
  if (!S.P) return;
  if (!index.views.length) {
    takeDown();
    nobody();
    return;
  }
  note(null);
  fillChooser();
  if (S.sel) describePicked();
  follow();
}

function nobody() {
  var index = S.index;
  if (!index.enabled) {
    note('The yard is switched off', 'Nothing is being prepared for it. It can be switched on again in Settings, under Recording.',
      [link('Open Settings', router.href('/settings', { section: 'general.recording' })), link('Go to Recordings', router.href('/recordings'))]);
    return;
  }
  if (index.preparing) {
    note('The yard is being prepared', 'Every visitor is cut out of its clip first, which takes about half a minute each. The newest day appears here as soon as it is ready.',
      [link('Go to Recordings', router.href('/recordings'))]);
  } else {
    note('Nobody to show yet', 'An animal seen in the last ' + inWords(index.days) + ' days appears here some minutes after its visit.',
      [link('Go to Recordings', router.href('/recordings'))]);
  }
  var me = S;
  S.again = window.setTimeout(function () { if (me === S && store.get('visible') !== false) loadIndex(); },
    index.preparing ? AGAIN_PREPARING_MS : AGAIN_EMPTY_MS);
}

function labelOf(view) { return view.kind === 'day' ? dayName(view.date) : view.name; }

function beingDeleted(v) { return !!(store.get('deletingClips') || {})[v.clip]; }

function open(id) {
  var me = S;
  var asked = S.asked += 1;
  var entry = S.views[id];
  var label = labelOf(entry);
  var hold = S.hold;
  var camera = S.index.camera;
  var scene = null;
  S.hold = null;
  S.opening = camera + '/' + id;
  if (S.loading) S.loading.drop();
  S.loading = null;
  var late = function () { return me !== S || S.asked !== asked; };
  var slow = window.setTimeout(function () { if (!late()) say('Getting ' + label, true); }, 450);

  api.yardView(camera, id).then(function (view) {
    if (late()) return null;
    view.left = view.visits.filter(beingDeleted);
    view.visits = view.visits.filter(function (v) { return !beingDeleted(v); });
    if (!view.visits.length) throw new Error('Nobody is there any more.');
    view.entryFilm = entry.film;
    scene = S.loading = new Scene(S, view);
    var held = hold && scene.items.filter(function (i) { return i.v.id === hold.id; })[0];
    var picked = S.q.visit && scene.items.filter(function (i) { return i.v.id === S.q.visit; })[0];
    var from = held ? held.v.off + hold.into : (picked ? picked.v.off + Math.min(12, picked.v.n >> 1) : bestMoment(view));
    return scene.load(from % view.loop).then(function () {
      window.clearTimeout(slow);
      if (late()) return;
      say('');
      S.loading = S.opening = null;
      show(scene, held || null);
    });
  }).catch(function (err) {
    window.clearTimeout(slow);
    if (scene) scene.drop();
    if (late()) return;
    say('');
    S.loading = S.opening = null;
    if (S.scene) {
      /* The one that is up stays, and so does its address. */
      toast.error('Could not load ' + label, { detail: api.describe(err), timeout: 6000,
        retry: function () { if (me === S) go(hrefOf({ show: id }), true); } });
      S.q = Object.assign({}, S.q, { show: S.scene.view.id });
      go(hrefOf(S.sel ? { visit: S.sel.v.id } : null), true);
    } else {
      note('Could not load ' + label, api.describe(err), [button('Try again', function () { note(null); loadIndex(); })]);
    }
  });
}

/* A new yard takes over from the old one; whoever is held stays put. */
function show(scene, held) {
  if (S.whole) unload();
  if (S.scene) S.older.push(S.scene);
  else { scene.shown = 1; measure(); }
  var first = !S.scene;
  S.scene = scene;
  S.sel = null;
  S.el.yard.style.setProperty('--yard-shape', String(scene.view.H / scene.view.W));
  S.el.titleText.textContent = labelOf(scene.view);
  putTags(scene);
  fillChooser();
  if (held || first) S.wide = tall();
  S.pan = busiest(scene.view, scene.frame + (S.wide ? 35 : 0), S.vw / 2 / (S.vh / scene.view.H));
  S.paused = false;
  play();
  setMode('yard');
  S.el.top.hidden = false;
  if (first) { S.cam = goal(); S.fly = null; } else move(held ? 1000 : 900);
  if (S.wide) comeIn(held ? COME_IN_MS + 400 : COME_IN_MS);
  arrive();
}

/* ==========================================================================
   THE FOUR WAYS OF LOOKING
   ========================================================================= */
function setMode(mode) {
  var el = S.el;
  S.mode = mode;
  if (mode === 'yard' || mode === 'choose') S.grab = null;
  shaped();
  el.title.setAttribute('aria-expanded', mode === 'choose' ? 'true' : 'false');
  el.act.textContent = mode === 'yard' ? (S.paused || S.stuck ? 'Play' : 'Pause')
    : (S.scene && S.scene.view.kind === 'animal' ? 'All visits' : 'Everyone');
  tell();
}

function tell() {
  var t = S.mode === 'yard' && S.scene && !S.wide && !S.touched && !S.paused ? (byFinger() ? 'Touch somebody' : 'Click somebody') : '';
  if (t) S.el.hint.textContent = t;
  S.el.hint.classList.toggle('is-on', !!t);
}

function say(text, keep) {
  var me = S;
  if (text) S.el.say.textContent = text;
  S.el.say.classList.toggle('is-on', !!text);
  window.clearTimeout(S.saying);
  if (text && !keep) S.saying = window.setTimeout(function () { me.el.say.classList.remove('is-on'); }, 3200);
}

/* What stands in the yard's place when there is no yard. */
function note(title, text, actions) {
  var el = S.el.note;
  clear(el);
  el.hidden = !title;
  S.el.top.hidden = !!title || !S.scene;
  if (!title) return;
  el.appendChild(h('h2.yard__notetitle', { text: title }));
  el.appendChild(h('p.yard__notetext', { text: text }));
  el.appendChild(h('p.yard__acts', actions));
}

function button(label, fn) {
  return h('button.yard__act.yard__act--link', { type: 'button', text: label, onclick: fn });
}
function link(label, href) { return h('a.yard__act.yard__act--link', { href: href, text: label }); }

function play() {
  var me = S;
  var scene = S.scene;
  var p = scene.el.play();
  if (!p || !p.then) return;
  p.then(function () {
    if (me !== S || !S.stuck) return;
    S.stuck = false;
    setMode(S.mode);
  }, function (err) {
    /* A phone saving power plays nothing until it has been touched. */
    if (me !== S || scene !== S.scene || !err || err.name !== 'NotAllowedError') return;
    S.stuck = true;
    setMode(S.mode);
  });
}

function everyone() {
  if (S.whole) unload();
  S.sel = null;
  S.scene.items.forEach(function (i) { i.wanted = 1; });
  if (tall()) {
    var half = S.vw / 2 / (S.vh / S.scene.view.H);
    S.pan = clamp(S.cam.x, half, S.scene.view.W - half);
  }
  if (!S.paused) play();
  var hadFocus = S.el.one.contains(document.activeElement) || S.el.choose.contains(document.activeElement);
  setMode('yard');
  if (hadFocus) S.el.title.focus({ preventScroll: true });
  move(700);
}

function chooser() {
  if (S.whole) unload();
  S.sel = null;
  S.wide = false;
  S.scene.items.forEach(function (i) { i.wanted = 1; });
  if (!S.paused) play();
  setMode('choose');
  move(700);
  if (clock() - S.indexAt > STALE_MS) loadIndex();
}

/* --- one of them ---------------------------------------------------------- */
function pick(it) {
  var scene = S.scene;
  var v = it.v;
  var byKey = S.el.tags.contains(document.activeElement);
  if (S.whole) unload();
  S.wide = false;
  S.touched = true;
  S.sel = it;
  scene.items.forEach(function (i) { i.wanted = i === it ? 1 : 0; });
  if (scene.into(it) >= v.n - 3) scene.seek(v.off + 1);
  describePicked();
  tracksOf(v, false);
  play();
  setMode('one');
  move(850);
  if (byKey) S.el.name.focus({ preventScroll: true });
  clipOf(v);
}

/** The animal's own yard, when the server has one. */
function ownView(v) {
  return S.index.views.filter(function (x) { return x.kind === 'animal' && x.name === v.name; })[0] || null;
}

function describePicked() {
  var el = S.el;
  var v = S.sel.v;
  var alone = S.scene.view.kind === 'animal';
  var own = ownView(v);
  var many = own && own.count > 1;
  el.name.textContent = v.name;
  el.name.disabled = alone || !many;
  var when = dayInFull(v.date) + ', ' + clockTime(v.time);
  if (own && own.came === 1) {
    when += '. ' + (v.pet ? 'Its only visit' : 'The only ' + v.name.toLowerCase()) + ' in ' + inWords(S.index.days) + ' days.';
  }
  el.when.textContent = when;
  if (alone) {
    el.other.hidden = !S.views[v.date];
    el.other.textContent = 'See everyone ' + dayInText(v.date);
  } else {
    el.other.hidden = !many;
    if (many) el.other.textContent = allVisitsLabel(own);
  }
  el.clip.href = router.href('/clips/' + api.encodePath(v.clip));
  el.whole.disabled = false;
  el.whole.textContent = S.mode === 'whole' ? 'Back to the best part' : 'Watch the whole visit';
}

/* Everyone else from that day, or every other time this one came. The one in
   hand stays where it is while the others change around it. */
function others() {
  var v = S.sel.v;
  var own = ownView(v);
  var id = S.scene.view.kind === 'animal' ? v.date : (own && own.id);
  if (!id || !S.views[id]) return;
  S.hold = { id: v.id, into: S.scene.into(S.sel) };
  go(hrefOf({ show: id }));
}

/* --- its whole visit ------------------------------------------------------- */
function clipOf(v) {
  if (S.whole && S.whole.v === v) return S.whole;
  if (S.whole) unload();
  var me = S;
  var e = reel(S, 'metadata');
  var w = S.whole = { v: v, el: e, tex: S.P.texture(), on: false, open: 0, wanted: 0, t: 0, x: 0, y: 0,
    want: null, then: null, bad: false };
  var here = function () { return me === S && S.whole === w; };
  var take = w.take = function (t) {
    if (!here() || e.readyState < 2) return;
    S.P.put(w.tex, e);
    w.t = t;
  };
  e.addEventListener('seeked', function () {
    if (!here()) return;
    take(e.currentTime);
    if (w.want !== null) { var t = w.want; w.want = null; e.currentTime = t; }
    if (w.then) { var then = w.then; w.then = null; then(); }
  });
  e.addEventListener('error', function () {
    if (!here()) return;
    w.bad = true;
    if (w.then) { w.then = null; noClip(); }
  });
  if (e.requestVideoFrameCallback) {
    var next = function (now, info) {
      if (!here()) return;
      take(info.mediaTime);
      e.requestVideoFrameCallback(next);
    };
    e.requestVideoFrameCallback(next);
  } else {
    w.poll = true;
  }
  e.src = api.clipUrl(v.clip);
  return w;
}

function unload() {
  var w = S.whole;
  S.whole = null;
  putAway(w.el);
  S.P.free(w.tex);
}

function noClip() {
  toast.error('Could not play the whole visit', { detail: 'The clip did not load. The best part of it still plays here.', timeout: 6000 });
  waitNoMore();
  upTo(hrefOf({ visit: S.sel.v.id }));
}

function waitNoMore() {
  if (S.whole) S.whole.then = null;
  S.el.whole.disabled = false;
  S.el.whole.textContent = 'Watch the whole visit';
  if (!S.paused) play();
}

/* Its light spreads over the yard, and the clip goes on from this moment. */
function spread() {
  var v = S.sel.v;
  var scene = S.scene;
  if (S.whole && S.whole.bad) unload();       /* tried early and failed: once more */
  var w = clipOf(v);
  if (w.then) return;
  S.el.whole.disabled = true;
  S.el.whole.textContent = 'Getting the clip';
  w.then = function () {
    if (!S.sel || S.sel.v !== v) return;
    var p = position(v, scene.into(S.sel));
    w.x = p.x;
    w.y = p.y;
    w.on = true;
    w.open = 0;
    w.wanted = 1;
    var started = w.el.play();
    if (started && started.catch) started.catch(function () { /* a touch starts it */ });
    tracksOf(v, true);
    setMode('whole');
    describePicked();
    move(1300);
  };
  var start = function () {
    if (!S || S.whole !== w || !w.then) return;
    scene.el.pause();
    w.el.currentTime = v.a + (scene.into(S.sel) + 0.5) / scene.view.fps;
  };
  if (w.el.readyState >= 1) start();
  else w.el.addEventListener('loadedmetadata', start, { once: true });
}

/* Back to the best part, from where the clip was if that is in it. */
function shut() {
  var me = S;
  var w = S.whole;
  var it = S.sel;
  var v = it.v;
  if (w && w.on) {
    w.el.pause();
    var p = positionInClip(v, w.t);
    w.x = p.x;
    w.y = p.y;
    w.wanted = 0;
    var u = (w.t - v.a) * S.scene.view.fps;
    S.scene.seek(v.off + (u > 2 && u < v.n - 8 ? Math.round(u) : 2));
  }
  tracksOf(v, false);
  setMode('one');
  describePicked();
  move(900);
  if (!S.paused) window.setTimeout(function () { if (me === S && S.mode === 'one' && S.sel === it) play(); }, 250);
}

/* --- its tracks: two rows of prints along the way it went ------------------ */
function tracksOf(v, all) {
  if (S.prints) S.P.free(S.prints.tex);
  var z = v.whole;
  var way = all
    ? function (i) {
      var t = z.t0 + i * WAY_S;
      var there = z.runs.some(function (r) { return t > r[0] - 0.6 && t < r[1] + 0.6; });
      return there ? { x: z.x[i], y: z.y[i] + z.h[i] / 2 } : null;
    }
    : function (i) { return { x: v.x[i], y: v.y[i] + v.h[i] / 2 }; };
  S.prints = { tex: printed(way, all ? z.x.length : v.n, typical(v)), a: 0 };
}

/* Red says there is a print, green when it was made (yardgl.js, `prints`). */
function printed(way, n, size) {
  var view = S.scene.view;
  var c = document.createElement('canvas');
  c.width = view.W / 2;
  c.height = Math.round(view.H / 2);
  var x = c.getContext('2d');
  x.fillStyle = '#000';
  x.fillRect(0, 0, c.width, c.height);
  var gait = Math.max(17, size * 0.2);
  var r = clamp(size * 0.026, 2, 5.4);
  var last = null;
  var side = 1;
  for (var i = 0; i < n; i++) {
    var p = way(i);
    if (!p) continue;
    if (!last) { last = p; continue; }
    var dx = p.x - last.x;
    var dy = p.y - last.y;
    var d = Math.hypot(dx, dy * 1.3);
    if (d < gait) continue;
    if (d < gait * 9) {
      side = -side;
      var o = size * 0.05 * side;
      x.fillStyle = 'rgb(255,' + Math.round(1 + i / n * 250) + ',0)';
      x.beginPath();
      x.ellipse((p.x - dy / d * o) / 2, (p.y - 4 + dx / d * o * 0.6) / 2, r * 1.3, r * 0.8, Math.atan2(dy, dx), 0, 7);
      x.fill();
    }
    last = p;
  }
  return S.P.texture(c);
}

/* ==========================================================================
   DAYS AND ANIMALS — the same kind of thing: a yard full of visits
   ========================================================================= */
function fillChooser() {
  var el = S.el;
  var index = S.index;
  var view = S.scene ? S.scene.view : null;
  var current = view && view.camera === index.camera ? view.id : null;
  var entry = current ? S.views[current] : null;
  if (view) {
    if (view.kind === 'animal') {
      var shown = view.visits.length;
      var came = entry ? Math.max(entry.came, shown) : shown;
      el.sum.textContent = (came > shown ? shown + ' of ' + came + ' visits'
        : capital(inWords(shown)) + (shown === 1 ? ' visit' : ' visits')) + ' in the last ' + inWords(index.days) + ' days';
    } else {
      el.sum.textContent = whoCame(view.visits);
    }
  }
  fill(el.cameras, index.cameras.length > 1 ? index.cameras : [], function (c) {
    return { text: cameraLabel(c.id, index.cameras), small: '', on: c.id === index.camera,
      go: function () { go(router.href('/yard', { camera: c.id }), S.mode === 'choose'); } };
  });
  var entryRow = function (v) {
    var day = v.kind === 'day';
    return { text: labelOf(v), small: day ? nth(dateFromKey(v.date).getDate()) : String(v.came),
      label: day ? dayName(v.date) + ' the ' + nth(dateFromKey(v.date).getDate())
        : v.name + ', ' + v.came + (v.came === 1 ? ' visit' : ' visits'),
      on: v.id === current,
      go: function () {
        /* A film made anew since this one was loaded is another yard. */
        if (v.id === current) {
          upTo(hrefOf());
          if (v.film !== view.entryFilm) openAgain();
          return;
        }
        go(router.href('/yard', S.q.camera ? { camera: S.q.camera, show: v.id } : { show: v.id }), true);
      } };
  };
  fill(el.days, index.views.filter(function (v) { return v.kind === 'day'; }), entryRow);
  fill(el.animals, index.views.filter(function (v) { return v.kind === 'animal'; }), entryRow);
}

function fill(list, things, describe) {
  clear(list);
  list.hidden = !things.length;
  things.forEach(function (thing) {
    var d = describe(thing);
    var b = h('button.yard__pick', { type: 'button', 'aria-label': d.label || null }, h('span', { text: d.text }),
      d.small ? h('small', { text: d.small }) : null);
    if (d.on) b.setAttribute('aria-current', 'true');
    b.addEventListener('click', d.go);
    list.appendChild(h('li', b));
  });
}

function putTags(scene) {
  var animal = scene.view.kind === 'animal';
  scene.items.forEach(function (it) {
    var v = it.v;
    var time = clockTime(v.time);
    var b = it.tag = h('button.yard__tag.is-gone', { type: 'button',
      'aria-label': v.name + ', ' + dayInFull(v.date) + ' ' + time,
      text: (animal ? dayShort(v.date) + ' ' : '') + time });
    b.addEventListener('click', function () { if (S && !S.dragged) go(hrefOf({ visit: v.id })); });
    S.el.tags.appendChild(b);
  });
}

/* ==========================================================================
   WHERE THE CAMERA IS
   ========================================================================= */
function tall() { return S.vw < S.vh * 0.95; }

/* The two classes the stylesheet goes by. */
function shaped() {
  S.el.yard.className = 'yard yard--' + S.mode + (tall() ? '' : ' is-wide');
}

function measure() {
  var box = S.el.yard.getBoundingClientRect();
  var canvas = S.el.canvas;
  S.left = box.left || 0;
  S.top = box.top || 0;
  S.vw = Math.max(1, box.width || window.innerWidth || 1);
  S.vh = Math.max(1, box.height || window.innerHeight || 1);
  var dpr = Math.min(window.devicePixelRatio || 1, Math.min(S.vw, S.vh) < 600 ? 2.6 : 2);
  var w = Math.round(S.vw * dpr);
  var tall_ = Math.round(S.vh * dpr);
  if (canvas.width !== w || canvas.height !== tall_) { canvas.width = w; canvas.height = tall_; }
  shaped();
  if (S.scene) S.scene.items.forEach(function (i) { i.size = null; });
}

/** Where whoever is picked is now. */
function pickedNow() {
  if (S.mode === 'whole' && S.whole && S.whole.on) return positionInClip(S.sel.v, S.whole.t);
  return position(S.sel.v, S.scene.into(S.sel) + S.scene.since());
}

function goal() {
  var vw = S.vw;
  var vh = S.vh;
  var W = S.scene.view.W;
  var H = S.scene.view.H;
  var s;
  if (S.mode === 'choose') {
    if (tall()) {
      s = vw / W;
      var top = S.el.sum.getBoundingClientRect().bottom - S.top + 8;
      return { s: s, x: W / 2, y: (vh / 2 - top) / s };
    }
    s = Math.min(0.6 * vw / W, 0.88 * vh / H);
    return { s: s, x: W / 2 - 0.2 * vw / s, y: H / 2 };
  }
  if (S.sel && (S.mode === 'one' || S.mode === 'whole')) {
    var p = pickedNow();
    var least = tall() ? vh / H : Math.max(vw / W, vh / H * 0.9);
    var want = (tall() ? 0.40 * vw : 0.24 * Math.min(vw, vh * 1.7)) / typical(S.sel.v);
    want = clamp(want, least * 1.12, Math.max(least * 1.12, tall() ? 1.05 : 1.25));
    s = S.mode === 'whole' ? Math.max(least, want * 0.86) : want;
    var a = vw / 2 / s;
    var c = vh / 2 / s;
    return { s: s,
      x: a * 2 >= W ? W / 2 : clamp(p.x - (tall() ? 0 : 0.06 * vw) / s, a, W - a),
      y: clamp(p.y + (tall() ? 0.10 : 0.03) * vh / s, Math.min(c, H / 2),
        Math.max(H / 2, H - c + (tall() ? 0.26 : 0.16) * vh / s)) };
  }
  if (tall()) {
    if (S.wide) { s = vw / W; return { s: s, x: W / 2, y: H / 2 + 0.02 * vh / s }; }
    s = vh / H;
    S.pan = clamp(S.pan, vw / 2 / s, W - vw / 2 / s);
    return { s: s, x: S.pan, y: H / 2 };
  }
  s = Math.min(vw / W, 1.24 * vh / H);
  return { s: s, x: W / 2, y: H * s > vh ? H - vh / 2 / s : H / 2 };
}

/* Between two places the zoom goes evenly to the eye, and the point the two
   pictures share stands still. */
function between(a, b, p) {
  var s = Math.exp(mix(Math.log(a.s), Math.log(b.s), p));
  var f = Math.abs(1 / a.s - 1 / b.s) < 1e-4 ? p : (1 / a.s - 1 / s) / (1 / a.s - 1 / b.s);
  return { s: s, x: mix(a.x, b.x, f), y: mix(a.y, b.y, f) };
}

function move(ms) {
  S.glide = 0;
  S.fly = { from: Object.assign({}, S.cam), p: 0, ms: calm() ? 1 : ms };
}

/* The whole yard for a moment, then in among them. */
function comeIn(ms) {
  var me = S;
  window.clearTimeout(S.coming);
  S.coming = window.setTimeout(function () {
    if (me !== S || S.mode !== 'yard' || !S.wide || !S.scene) return;
    S.wide = false;
    S.pan = busiest(S.scene.view, S.scene.frame + 15, S.vw / 2 / (S.vh / S.scene.view.H));
    move(1700);
    window.setTimeout(function () { if (me === S) tell(); }, 1500);
  }, calm() ? 0 : ms);
}

function toX(x) { return (x - S.cam.x) * S.cam.s + S.vw / 2; }
function toY(y) { return (y - S.cam.y) * S.cam.s + S.vh / 2; }

/* ==========================================================================
   EVERY FRAME
   ========================================================================= */
function tick(now) {
  if (!S) return;
  S.raf = window.requestAnimationFrame(tick);
  if (S.P.lost()) return;
  if (!S.scene) {               /* an undrawn canvas is black, which is not the night's colour */
    S.P.begin(S.cam, S.vw, S.vh, 0);
    return;
  }
  var dt = Math.min((now - S.last) / 1000 || 0.016, 0.05);
  S.last = now;
  step(dt);
  if (!S || !S.scene) return;
  paint();
  placeTags(dt);
}

function step(dt) {
  var scene = S.scene;
  var w = S.whole;
  if (scene.poll && !scene.el.paused) {
    var g = Math.floor(scene.el.currentTime * scene.view.fps + 0.01);
    if (g !== scene.frame) scene.take(g);
  }
  if (w && w.poll && !w.el.paused) w.take(w.el.currentTime);

  /* The best part of one visit goes round by itself. */
  if (S.mode === 'one' && !S.grab && !scene.el.paused && !scene.el.seeking &&
      scene.into(S.sel) >= S.sel.v.n - 2) scene.seek(S.sel.v.off + 1);
  if (S.mode === 'whole' && w && w.on && !S.grab && !w.el.paused && !w.el.seeking) onwards(w);
  if (!S || S.scene !== scene) return;

  if (S.fly) {
    S.fly.p = Math.min(1, S.fly.p + dt * 1000 / S.fly.ms);
    S.cam = between(S.fly.from, goal(), ease(S.fly.p));
    if (S.fly.p >= 1) S.fly = null;
  } else if (S.mode === 'yard' && tall() && !S.wide) {
    if (Math.abs(S.glide) > 4 && !S.hand) {
      S.pan += S.glide * dt;
      S.glide *= Math.exp(-dt * 3.4);
    }
    S.cam = goal();
  } else if (!S.grab) {
    var to = goal();
    var k = 1 - Math.exp(-dt * (S.mode === 'choose' ? 9 : 3.4));
    S.cam = { s: mix(S.cam.s, to.s, k), x: mix(S.cam.x, to.x, k), y: mix(S.cam.y, to.y, k) };
  } else if (S.grab.moved) {
    /* Led to the edge of the screen: the yard moves along. */
    var x = toX(pickedNow().x);
    if (x < S.vw * 0.14 || x > S.vw * 0.86) {
      var half = S.vw / 2 / S.cam.s;
      var W = scene.view.W;
      S.cam.x = clamp(S.cam.x + (x < S.vw / 2 ? -1 : 1) * dt * 260 / S.cam.s,
        Math.min(W / 2, half), Math.max(W / 2, W - half));
    }
  }

  var fade = dt / FADE_S;
  scene.shown = clamp(scene.shown + fade, 0, 1);
  S.older = S.older.filter(function (o) {
    o.shown -= fade;
    if (o.shown > 0) return true;
    o.drop();
    return false;
  });
  if (w && w.on) {
    w.open = clamp(w.open + (w.wanted ? dt / 1.7 : -dt / 0.75), 0, 1);
    if (!w.wanted && w.open <= 0) w.on = false;
  }
  var picked = S.mode === 'one' || S.mode === 'whole';
  if (S.prints) S.prints.a = clamp(S.prints.a + (picked ? dt * 1.6 : -dt * 4), 0, 1);
  S.dim = mix(S.dim, picked ? 0.66 : 1, 1 - Math.exp(-dt * 5));
}

/* Minutes in which nobody is there are skipped, and the end is the end. */
function onwards(w) {
  var runs = w.v.whole.runs;
  for (var i = 1; i < runs.length; i++) {
    var left = runs[i - 1][1];
    var back = runs[i][0];
    if (back - left > 4 && w.t > left + 0.9 && w.t < back - 0.9) { w.el.currentTime = back - 0.6; return; }
  }
  if (w.t >= w.v.whole.t1 - 0.1 || w.el.ended) up();
}

function paint() {
  var P = S.P;
  var cam = S.cam;
  var scene = S.scene;
  var W = scene.view.W;
  var H = scene.view.H;
  var gap = Math.max(0, S.vw / 2 - cam.x * cam.s, S.vw / 2 - (W - cam.x) * cam.s,
    S.vh / 2 - cam.y * cam.s, S.vh / 2 - (H - cam.y) * cam.s);
  P.begin(cam, S.vw, S.vh, clamp(gap / 26, 0, 1));
  var scenes = S.older.concat(scene);
  var drawn = [];

  scenes.forEach(function (s) {
    sized(s);
    P.draw('ground', s.ground, [0, 0, s.view.W, s.view.H],
      { uA: s === scene && S.older.length ? clamp(s.shown, 0, 1) : 1, uDim: S.dim });
  });
  scenes.forEach(function (s) {
    sized(s);
    s.items.forEach(function (it) {
      var v = it.v;
      var u = s.into(it);
      it.there = clamp(it.there + (it.wanted > it.there ? 0.05 : -0.05), 0, 1);
      it.on = u < v.n;
      it.a = 0;
      if (!it.on) return;
      var part = s.since();
      var q = it.q = position(v, u + part);
      it.a = Math.max(0, Math.min(1, (u + part) / 7, (v.n - u - part) / 9)) * it.there * clamp(s.shown, 0, 1);
      if (it.a <= 0.004) return;
      var big = Math.max(q.w, q.h);
      var reach = (150 + 0.75 * big) * (it === S.sel ? 1.3 : 1);
      var look = { uA: it.a, uNight: v.night, uGain: v.gain, uSpot: [q.x, q.y, 150 + 1.5 * big, q.m], uEx: v.ex };
      var bx = q.w / 2 + 18 + reach;
      var by = q.h / 2 + 18 + reach;
      P.draw('pool', it.plate, [q.x - bx, q.y - by, bx * 2, by * 2],
        Object.assign({ uCrop: v.crop, uBox: [q.x, q.y, q.w / 2 + 18, q.h / 2 + 18], uR: reach }, look));
      drawn.push({ s: s, it: it, u: u, look: look, foot: q.y + q.h / 2 });
    });
  });

  var w = S.whole;
  var spreading = w && w.on && w.open > 0;
  if (S.prints && S.prints.a > 0 && !spreading) {
    P.draw('prints', S.prints.tex, [0, 0, W, H], { uA: S.prints.a, uNow: S.sel ? scene.into(S.sel) / S.sel.v.n : 1 });
  }
  /* Whoever stands lower in the picture is nearer, and goes in front. */
  drawn.sort(function (a, b) { return a.foot - b.foot; });
  drawn.forEach(function (d) {
    var view = d.s.view;
    var v = d.it.v;
    sized(d.s);
    P.draw('animal', d.s.tex, [v.ox[d.u], v.oy[d.u], v.pw, v.ph], Object.assign({
      uCell: [v.cell % view.cols / view.cols, Math.floor(v.cell / view.cols) / (view.rows * 2),
        1 / view.cols, 1 / (view.rows * 2)]
    }, d.look));
  });
  if (spreading) {
    var at = positionInClip(w.v, w.t);
    P.draw('whole', w.tex, [0, 0, W, H], { uA: 1, uNight: w.v.night, uGain: w.v.gain,
      uSpot: [at.x, at.y, 150 + 1.5 * Math.max(at.w, at.h), at.m * 0.7], uEx: w.v.exw,
      uRev: [w.x, w.y, (w.wanted ? Math.pow(w.open, 1.6) : w.open * w.open) * W * 1.3 + 120] });
    if (S.prints && S.prints.a > 0) {
      P.draw('prints', S.prints.tex, [0, 0, W, H], { uA: S.prints.a * 0.8 * clamp(w.open * 3 - 1, 0, 1),
        uNow: (w.t - w.v.whole.t0) / (w.v.whole.t1 - w.v.whole.t0) });
    }
  }
}

function sized(scene) {
  var view = scene.view;
  S.P.size(view.W, view.H, view.top / (view.H + view.top));
}

/* The times: over each head, out of each other's way, and waiting at the
   edge for whoever is out of sight. */
function placeTags(dt) {
  var showing = S.mode === 'yard' && !S.wide;
  var boxes = [];
  S.scene.items.forEach(function (it) {
    var tag = it.tag;
    var there = showing && it.on && it.a >= 0.05;
    if (there !== it.tagged) { it.tagged = there; tag.classList.toggle('is-gone', !there); }
    if (!there) { it.dy = null; return; }
    var x = toX(it.q.x);
    var off = x < -6 || x > S.vw + 6;
    if (off !== it.off) { it.off = off; tag.classList.toggle('is-off', off); it.size = null; }
    if (!it.size) it.size = [tag.offsetWidth, tag.offsetHeight];
    var w = it.size[0];
    var tall_ = it.size[1];
    var y = clamp(toY(it.q.y - it.q.h / 2) - tall_ + 2, S.vh < 480 ? 46 : 70, S.vh - tall_ - (tall() ? 64 : 8));
    boxes.push({ it: it, x: clamp(x - w / 2, 4, S.vw - w - 4), y: y, y0: y, w: w, h: tall_ });
  });
  boxes.sort(function (a, b) { return a.y - b.y; });
  for (var n = 0; n < 8; n++) {
    for (var i = 0; i < boxes.length; i++) {
      for (var j = i + 1; j < boxes.length; j++) {
        var a = boxes[i];
        var b = boxes[j];
        var over = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x) - 6;
        var deep = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) - 13;
        if (over > 0 && deep > 0) { a.y -= deep * 0.62; b.y += deep * 0.12; }
      }
    }
  }
  var fading = S.fly && S.mode === 'yard' ? clamp(S.fly.p * 2 - 1, 0, 1) : 1;
  boxes.forEach(function (b) {
    var it = b.it;
    var d = b.y - b.y0;
    it.dy = it.dy === null || S.fly ? d : mix(it.dy, d, 1 - Math.exp(-dt * 20));
    it.tag.style.transform = 'translate(' + b.x.toFixed(1) + 'px,' + (b.y0 + it.dy).toFixed(1) + 'px)';
    it.tag.style.opacity = (it.a * fading).toFixed(2);
  });
}

/* ==========================================================================
   HANDS
   ========================================================================= */
function playing() { return S.mode === 'whole' && S.whole ? S.whole.el : S.scene.el; }

/** Whoever is at a point of the screen, with room for a finger. */
function hit(x, y) {
  var best = null;
  var near = 1e9;
  S.scene.items.forEach(function (it) {
    if (!it.on || it.a < 0.2) return;
    var d = Math.hypot(toX(it.q.x) - x, toY(it.q.y) - y);
    if (d < near && d < Math.max(48, Math.max(it.q.w, it.q.h) * S.cam.s * 0.75)) { near = d; best = it; }
  });
  return best;
}

function apart() {
  var p = [];
  S.points.forEach(function (at) { p.push(at); });
  return Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]);
}

function pressed(ev) {
  if (!S || !S.scene || ev.button) return;
  var x = ev.clientX - S.left;
  var y = ev.clientY - S.top;
  S.points.set(ev.pointerId, [x, y]);
  S.dragged = false;
  if (S.points.size === 2) {
    S.pinch = apart();
    if (S.grab) letGo();
    S.hand = null;
    return;
  }
  if (S.points.size > 2) return;
  var hand = { x: x, y: y, tag: S.el.tags.contains(ev.target) && ev.target !== S.el.tags, moved: false };
  if (S.sel && (S.mode === 'one' || (S.mode === 'whole' && S.whole && S.whole.on))) {
    var q = pickedNow();
    hand.wx = q.x;
    hand.wy = q.y;
    S.grab = hand;
    return;
  }
  hand.pan = S.pan;
  hand.log = [[clock(), x]];
  S.hand = hand;
  S.glide = 0;
}

function moved(ev) {
  if (!S || !S.scene) return;
  var x = ev.clientX - S.left;
  var y = ev.clientY - S.top;
  if (!S.points.has(ev.pointerId)) {
    if (ev.pointerType === 'mouse' && ev.target === S.el.canvas) {
      S.el.canvas.style.cursor = S.mode === 'yard' ? (hit(x, y) ? 'pointer' : '')
        : (S.mode === 'choose' ? 'pointer' : 'grab');
    }
    return;
  }
  S.points.set(ev.pointerId, [x, y]);
  if (S.pinch) {
    if (S.points.size > 1) pinched(apart() / S.pinch);
    return;
  }
  if (S.grab) { if (S.sel) lead(x, y); return; }
  var hand = S.hand;
  if (!hand) return;
  if (!hand.moved) {
    if (Math.hypot(x - hand.x, y - hand.y) < 8) return;
    hand.moved = S.dragged = true;
  }
  if (S.mode === 'yard' && tall() && !S.wide && !S.fly) {
    S.pan = hand.pan - (x - hand.x) / S.cam.s;
    hand.log.push([clock(), x]);
    if (hand.log.length > 6) hand.log.shift();
  }
}

/* Two fingers together: a step back, to the days in the end. Apart: a step
   closer, to whoever is nearest the middle. */
function pinched(by) {
  if (by > 0.74 && by < 1.35) return;
  S.pinch = 0;
  S.dragged = true;
  if (by <= 0.74) {
    if (S.mode === 'yard') go(hrefOf({ choose: 1 }));
    else up();
    return;
  }
  if (S.mode === 'choose') { up(); return; }
  if (S.mode !== 'yard') return;
  var off = function (it) { return Math.hypot(toX(it.q.x) - S.vw / 2, toY(it.q.y) - S.vh / 2); };
  var near = S.scene.items.filter(function (it) { return it.on && it.a > 0.3; })
    .sort(function (a, b) { return off(a) - off(b); })[0];
  if (near) go(hrefOf({ visit: near.v.id }));
}

function lifted(ev) {
  if (!S || !S.points.delete(ev.pointerId)) return;
  if (S.scene && S.stuck) play();
  if (S.pinch || S.points.size || S.pinch === 0) {
    if (!S.points.size) S.pinch = null;
    S.hand = null;
    return;
  }
  var x = ev.clientX - S.left;
  var y = ev.clientY - S.top;
  var still = ev.type === 'pointerup';
  if (S.grab) {
    var grab = S.grab;
    letGo();
    if (still && !grab.moved && !grab.tag) tapped(x, y);
    return;
  }
  var hand = S.hand;
  S.hand = null;
  if (!hand) return;
  if (hand.moved) {
    var a = hand.log[0];
    var b = hand.log[hand.log.length - 1];
    if (b[0] - a[0] > 8 && clock() - b[0] < 80) {
      S.glide = clamp(-(b[1] - a[1]) / (b[0] - a[0]) * 1000 / S.cam.s, -5200, 5200);
    }
    return;
  }
  if (still && !hand.tag) tapped(x, y);
}

function tapped(x, y) {
  if (!S.scene) return;
  if (S.mode === 'yard') {
    var it = hit(x, y);
    if (it) go(hrefOf({ visit: it.v.id }));
    return;
  }
  if (S.mode === 'choose') { up(); return; }
  var p = pickedNow();
  var on_ = Math.hypot(toX(p.x) - x, toY(p.y) - y) < Math.max(56, Math.max(p.w, p.h) * S.cam.s * 0.8);
  if (S.mode === 'whole' || on_) { startOrStop(playing()); return; }
  up();
}

function startOrStop(video) {
  if (!video.paused) { video.pause(); return; }
  var p = video.play();
  if (p && p.catch) p.catch(function () { /* it stays as it is */ });
}

/* Led by the hand: the point of its way nearest the finger, without jumping
   far ahead in time where the way crosses itself. */
function lead(x, y) {
  var g = S.grab;
  var v = S.sel.v;
  if (!g.moved) {
    if (Math.hypot(x - g.x, y - g.y) < 7) return;
    g.moved = S.dragged = true;
    g.cx = S.cam.x;
    g.cy = S.cam.y;
    playing().pause();
    S.fly = null;
  }
  var tx = g.wx + (x - g.x) / S.cam.s + (S.cam.x - g.cx);
  var ty = g.wy + (y - g.y) / S.cam.s + (S.cam.y - g.cy);
  var far = function (px, py, steps) {
    return Math.pow(px - tx, 2) + Math.pow((py - ty) * 0.7, 2) + steps * steps;
  };
  var best = 0;
  var least = 1e15;
  var i;
  var d;
  if (S.mode === 'whole') {
    var z = v.whole;
    var w = S.whole;
    var here = (w.t - z.t0) / WAY_S;
    for (i = 0; i < z.x.length; i++) {
      var t = z.t0 + i * WAY_S;
      if (!z.runs.some(function (r) { return t >= r[0] - 0.3 && t <= r[1] + 0.3; })) continue;
      d = far(z.x[i], z.y[i], (i - here) * 7);
      if (d < least) { least = d; best = i; }
    }
    var to = z.t0 + best * WAY_S;
    if (w.el.seeking) w.want = to;
    else if (Math.abs(to - w.t) > 0.03) w.el.currentTime = to;
    return;
  }
  var at = S.scene.into(S.sel);
  for (i = 1; i < v.n - 1; i++) {
    d = far(v.x[i], v.y[i], (i - at) * 2);
    if (d < least) { least = d; best = i; }
  }
  if (best !== at) S.scene.seek(v.off + best);
}

function letGo() {
  var grab = S.grab;
  S.grab = null;
  if (grab.moved && S.scene) startOrStop(playing());
}

function keyed(ev) {
  if (!S || !S.scene || ev.defaultPrevented || ev.metaKey || ev.ctrlKey || ev.altKey || isOverlayOpen()) return;
  var on_ = ev.target && ev.target.closest ? ev.target.closest('input,textarea,select,button,a') : null;
  if (on_ && /^(INPUT|TEXTAREA|SELECT)$/.test(on_.tagName)) return;
  if (ev.key === 'Escape') {
    if (S.mode === 'yard') return;
    up();
  } else if ((ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') && S.mode !== 'choose') {
    var by = ev.key === 'ArrowRight' ? 1 : -1;
    var all = S.scene.items.slice().sort(function (a, b) { return +a.v.id - +b.v.id; });
    var i = S.sel ? all.indexOf(S.sel) : (by > 0 ? -1 : all.length);
    go(hrefOf({ visit: all[(i + by + all.length) % all.length].v.id }), S.mode !== 'yard');
  } else if (ev.key === ' ' && !on_) {
    if (S.mode === 'yard') pauseOrPlay();
    else if (S.sel) startOrStop(playing());
    else return;
  } else {
    return;
  }
  ev.preventDefault();
}

function pauseOrPlay() {
  S.paused = !(S.paused || S.stuck);
  if (S.paused) S.scene.el.pause();
  else play();
  setMode('yard');
}

/* ==========================================================================
   MOUNT
   ========================================================================= */
function build(root) {
  var el = {};
  el.canvas = h('canvas.yard__picture', { 'aria-hidden': 'true' });
  el.tags = h('div.yard__tags');
  el.titleText = h('span');
  el.title = h('button.yard__title', { type: 'button', 'aria-expanded': 'false' }, el.titleText);
  el.act = h('button.yard__act', { type: 'button', text: 'Pause' });
  el.top = h('div.yard__top', el.title, el.act);
  el.top.hidden = true;
  el.name = h('button.yard__name', { type: 'button' });
  el.when = h('p.yard__when');
  el.other = h('button.yard__act.yard__act--link.yard__act--other', { type: 'button' });
  el.whole = h('button.yard__act.yard__act--link', { type: 'button', text: 'Watch the whole visit' });
  el.clip = h('a.yard__act.yard__act--link.yard__act--clip', { href: router.href('/recordings'), text: 'Open the clip' });
  el.one = h('section.yard__one', { 'aria-live': 'polite', 'aria-label': 'The one you picked' },
    el.name, el.when, h('p.yard__acts', el.other, el.whole, el.clip));
  el.sum = h('p.yard__sum');
  el.cameras = h('ul.yard__cameras');
  el.days = h('ul', { 'aria-label': 'Days' });
  el.animals = h('ul', { 'aria-label': 'Animals' });
  el.choose = h('nav.yard__choose', { 'aria-label': 'Choose a day or an animal' },
    el.sum, el.cameras, el.days, el.animals);
  el.hint = h('p.yard__hint', { 'aria-hidden': 'true' });
  el.say = h('p.yard__say', { role: 'status' });
  el.note = h('div.yard__note', { role: 'status' });
  el.note.hidden = true;
  el.reels = h('div.yard__reels', { 'aria-hidden': 'true' });
  el.yard = h('div.yard.yard--yard', el.canvas, el.tags, el.top, el.one, el.choose, el.hint, el.say, el.note, el.reels);
  root.appendChild(h('h1.visually-hidden', { tabIndex: -1, text: 'The yard' }));
  root.appendChild(el.yard);
  return el;
}

function mount(root, ctx) {
  store.setChrome({ title: 'Yard', subtitle: '', actions: [], toolbar: null, rail: null, norail: true,
    selbar: null, mods: ['yard', 'no-blur'] });
  var el = build(root);
  S = {
    el: el, P: null, q: ctx.query, offs: [],
    vw: 1, vh: 1, left: 0, top: 0, cam: { x: 1344, y: 685, s: 0.3 }, fly: null, pan: 1344, glide: 0,
    mode: 'yard', scene: null, older: [], sel: null, whole: null, prints: null, dim: 1,
    wide: true, paused: false, stuck: false, touched: false, dragged: false,
    index: null, indexAt: 0, views: {}, indexing: null, asked: 0, opening: null, loading: null, hold: null,
    leaving: false, hand: null, grab: null, pinch: null, points: new Map(),
    raf: 0, last: 0, again: 0, coming: 0, saying: 0
  };
  var me = S;
  window.__atYard = S;          /* debugging handle only; nothing reads it */
  document.documentElement.classList.add('is-yard');
  S.themeColor = h('meta', { name: 'theme-color', content: NIGHT });
  if (document.head) document.head.appendChild(S.themeColor);

  try {
    S.P = painter(el.canvas);
  } catch (err) {
    if (window.console) console.error('[yard] the painter failed', err);
  }
  if (!S.P) {
    note('This browser cannot draw the yard', 'It needs WebGL 2, which is missing or switched off here. Every visit is in Recordings as well.',
      [link('Go to Recordings', router.href('/recordings'))]);
    return;
  }

  var track = function (off) { me.offs.push(off); };
  [el.canvas, el.tags].forEach(function (n) {
    track(on(n, 'pointerdown', pressed));
    /* The page must not scroll or zoom under a finger that leads a deer. */
    track(on(n, 'touchmove', function (ev) { ev.preventDefault(); }, { passive: false }));
    track(on(n, 'contextmenu', function (ev) { ev.preventDefault(); }));
  });
  track(on(el.yard, 'gesturestart', function (ev) { ev.preventDefault(); }));
  track(on(window, 'pointermove', moved));
  track(on(window, 'pointerup', lifted));
  track(on(window, 'pointercancel', lifted));
  track(on(document, 'keydown', keyed));
  track(on(el.canvas, 'wheel', function (ev) {
    ev.preventDefault();
    if (S && S.scene && S.mode === 'yard' && tall() && !ev.ctrlKey) {
      S.pan += (Math.abs(ev.deltaX) > Math.abs(ev.deltaY) ? ev.deltaX : ev.deltaY) / S.cam.s;
    }
  }, { passive: false }));
  track(on(window, 'resize', function () { if (S && S.scene) { measure(); move(300); } }));
  track(on(el.canvas, 'webglcontextlost', function (ev) { ev.preventDefault(); }));
  track(on(el.canvas, 'webglcontextrestored', restored));
  track(store.select('visible', seenAgain));
  track(store.select('deletingClips', function () {
    if (!S || !S.scene || S.mode !== 'yard') return;
    /* A clip whose delete is undone from here brings its visitor back. */
    if (S.scene.view.left.some(function (v) { return !beingDeleted(v); }) ||
        S.scene.view.visits.some(beingDeleted)) openAgain();
  }));

  track(on(el.yard, 'click', function () {
    if (!S.loading || !S.loading.asleep) return;
    var started = S.loading.el.play();
    if (started && started.catch) started.catch(function () { /* the next touch may do */ });
  }));
  track(on(el.title, 'click', function () {
    if (!S.scene) return;
    if (S.mode === 'choose') up();
    else go(hrefOf({ choose: 1 }), S.mode !== 'yard');
  }));
  track(on(el.act, 'click', function () {
    if (!S.scene) return;
    if (S.mode === 'yard') pauseOrPlay();
    else upTo(hrefOf());
  }));
  track(on(el.name, 'click', others));
  track(on(el.other, 'click', others));
  track(on(el.whole, 'click', function () {
    if (S.mode === 'whole') up();
    else go(hrefOf({ visit: S.sel.v.id, whole: 1 }));
  }));

  measure();
  S.raf = window.requestAnimationFrame(tick);
  loadIndex();
}

/* The same view once more: its film was made anew, or somebody left it. */
function openAgain() {
  if (!S.scene || S.opening) return;
  var id = S.scene.view.id;
  if (!S.views[id]) { follow(); return; }
  open(id);
}

/* Nothing on screen: the list ran empty, or the graphics card forgot it. */
function takeDown() {
  if (S.whole) unload();
  S.older.concat(S.scene || []).forEach(function (o) { o.drop(); });
  S.older = [];
  S.scene = S.sel = S.prints = S.opening = null;
  S.asked += 1;
  setMode('yard');
}

/* The graphics card was taken away and given back (iOS does, in the
   background): everything on it is gone. */
function restored() {
  if (!S || !S.P) return;
  S.P.rebuild();
  takeDown();
  follow();
}

function seenAgain(state) {
  if (!S || !S.P) return;
  if (!state.visible) {
    if (S.scene) S.scene.el.pause();
    if (S.whole) S.whole.el.pause();
    return;
  }
  if (S.scene) {
    if (S.mode === 'whole' && S.whole) startOrStop(S.whole.el);
    else if (!S.paused) play();
  }
  if (clock() - S.indexAt < STALE_MS) return;
  var me = S;
  var reading = loadIndex();
  /* Somebody came while the phone was in a pocket: today's yard has them. */
  if (reading) reading.then(function () {
    if (me !== S || !S.scene || S.mode !== 'yard' || S.opening) return;
    var entry = S.views[S.scene.view.id];
    if (entry && entry.film !== S.scene.view.entryFilm) openAgain();
  });
}

function update(ctx) {
  if (!S) return;
  S.leaving = false;
  S.q = ctx.query;
  follow();
}

function unmount() {
  if (!S) return;
  var me = S;
  S = null;
  window.cancelAnimationFrame(me.raf);
  [me.again, me.coming, me.saying].forEach(function (t) { window.clearTimeout(t); });
  if (me.indexing) me.indexing.abort();
  me.offs.forEach(function (off) { off(); });
  me.older.concat(me.scene || [], me.loading || []).forEach(function (s) { s.drop(); });
  if (me.whole) putAway(me.whole.el);
  if (me.P) me.P.destroy();
  if (me.themeColor.parentNode) me.themeColor.parentNode.removeChild(me.themeColor);
  document.documentElement.classList.remove('is-yard');
}

export var view = { mount: mount, update: update, unmount: unmount };
