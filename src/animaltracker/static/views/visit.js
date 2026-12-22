/* ============================================================================
   views/visit.js — one visit, /app/clips/<path of the clip>. The video fills
   the page and moves with the animal; under it who it was, when, where, and
   what is known of it. Everything the analysis noted is under "More"
   (views/visit_more.js).

   The words come from core/archive.js, so they are there at once; the clip's
   own data (GET /api/clip) brings the animal's path and starts the video. The
   query is the search the visit was found with: Earlier, Later and Back stay
   inside it.

   A clip is renamed when its analysis ends or somebody says who it is. The page
   goes along: `follow` compares its path with the archive's.

   S is null after unmount; anything that runs later has to look.
   ========================================================================= */

import { h, clear, on } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { api } from '../core/api.js';
import { router } from '../core/router.js';
import { store } from '../core/store.js';
import { archive } from '../core/archive.js';
import { choose } from '../core/choose.js';
import { deleteClips, nameClip } from '../core/clips.js';
import { isOverlayOpen } from '../core/overlay.js';
import { around, fromQuery, knownFor, today, visitOf } from '../core/ask.js';
import { capital, clockOf, dayOf, dayWord, inPlace, oneOf, titleOf, wall, wallNow } from '../core/words.js';
import { durationClock } from '../core/format.js';
import { placeOf, sightedIn } from '../core/follow.js';
import { moreAbout } from './visit_more.js';

var STEP_S = 5;                 /* the arrow keys */
var LOOK_MS = 3000;             /* while the clip is being analysed */
var SWIPE = 60;

var S = null;

function link(text, act) {
  return h('button.link', { type: 'button', onClick: act }, h('span', { text: text }));
}
function linkTo(href, text, props) {
  return h('a.link', Object.assign({ href: href }, props), h('span', { text: text }));
}
function hrefOf(path) { return router.href('/clips/' + api.encodePath(path), S.query); }
function calm() { return !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches); }

/* --------------------------------------------------------------------------
   THE PAGE
   ------------------------------------------------------------------------ */
function build(root) {
  var el = {};
  el.still = h('img.stage__still', { alt: '', decoding: 'async' });
  el.still.addEventListener('error', function () { el.still.hidden = true; });
  el.video = h('video.stage__video', { preload: 'auto', tabIndex: -1, 'aria-hidden': 'true' });
  el.video.muted = true;
  ['muted', 'playsinline', 'webkit-playsinline'].forEach(function (a) { el.video.setAttribute(a, ''); });
  /* A tap on the picture stops it and goes on; what says so stands beside the
     line, for a sign in the middle would lie on the animal. */
  el.play = h('button.visit__play', { type: 'button', 'aria-label': 'Play', onClick: turn }, icon('play'), icon('pause'));
  el.back = h('button', { type: 'button', onClick: back }, 'Back');
  el.whole = h('button', { type: 'button', hidden: true, onClick: function () { S.whole = !S.whole; frame(); } });
  el.note = h('p.stage__note', { role: 'status', hidden: true });
  el.stage = h('div.stage', el.still, el.video, h('div.stage__top', el.back, el.whole), el.note);

  el.name = h('h1.big', { tabIndex: -1 });
  el.when = h('p.visit__when');
  el.played = h('i.scrub__played');
  el.seen = h('span.scrub__seen');
  el.knob = h('i.scrub__knob');
  el.scrub = h('div.scrub', { role: 'slider', tabIndex: 0, 'aria-label': 'Place in the video', 'aria-valuemin': '0' },
    h('span.scrub__line', el.seen, el.played, el.knob));
  el.time = h('span.visit__time', { 'aria-hidden': 'true' });
  el.state = h('p.visit__state', { role: 'status', hidden: true });
  el.known = h('p.visit__known');
  el.clips = h('p.visit__clips', { hidden: true });
  el.acts = h('div.visit__acts');
  el.more = h('details.more', h('summary.link', h('span', 'More about this clip')));
  el.words = h('div.visit__words', el.name, el.when, h('div.visit__scrub', el.play, el.scrub, el.time),
    el.state, el.known, el.clips, el.acts, el.more);
  root.appendChild(h('div.visit', el.stage, el.words));
  return el;
}

/** The words, from the archive when it has the clip, or else from the clip. */
function draw() {
  var el = S.el;
  var world = archive.world;
  var clip = S.clip;
  var visit = S.visit = world ? visitOf(world, S.path) : null;
  var mine = visit && visit.clips.filter(function (c) { return c.path === S.path; })[0];
  if (!mine && !clip) return;
  var iso = (mine || clip).time;
  var at = wall(iso);
  var who = clip ? clip.who : visit.who;
  var analysis = clip ? (clip.reprocessing ? 'running' : clip.analysis) : mine.analysis;
  var title = titleOf({ who: who, best: { analysis: analysis } });
  var places = world ? world.places : store.get('cameras') || [];
  S.who = who;
  S.more.of(visit);
  if (el.name.textContent !== title) el.name.textContent = title;
  el.when.textContent = capital(dayWord(dayOf(at), world ? today(world) : dayOf(wallNow(iso)))) + ', ' + clockOf(at) + ', ' +
    inPlace((mine || clip).camera || visit.camera, places);
  store.setChrome({ title: title + ', ' + clockOf(at), mods: ['bare', 'visit'] });
  el.video.setAttribute('aria-label', title);

  var still = clip && clip.picture || mine && (mine.picture || mine.thumb) || clip && clip.thumbnail || '';
  if (still && !el.still.getAttribute('src')) el.still.src = still;
  el.still.hidden = !still;

  drawState(analysis);
  clear(el.known);
  if (visit && !analysis) el.known.appendChild(linkTo(router.href('/find', { who: visit.names.length > 1 ? visit.names[0] : visit.who }), knownFor(visit, world)));
  drawClips(visit);
  drawActs(visit, world, analysis);
}

var STATES = {
  running: 'It is being analyzed right now. Its name comes when that is done.',
  queued: 'Its analysis was interrupted. It will be done again by itself.',
  unfinished: 'It was never analyzed, so nobody has said who this is. You can reanalyze it under “More”.'
};

function drawState(analysis) {
  var text = STATES[analysis] || (S.gone ? '' : S.missing || '');
  S.el.state.hidden = !text;
  if (S.el.state.textContent !== text) S.el.state.textContent = text;
}

/* A visit of several clips: the others by their times. */
function drawClips(visit) {
  var el = S.el.clips;
  el.hidden = !visit || visit.clips.length < 2;
  if (el.hidden) return;
  clear(el);
  el.appendChild(document.createTextNode('One visit, ' + visit.clips.length + ' clips: '));
  visit.clips.slice().sort(function (a, b) { return a.time < b.time ? -1 : 1; }).forEach(function (c) {
    var say = clockOf(wall(c.time));
    el.appendChild(c.path === S.path ? h('b', { text: say, 'aria-current': 'true' })
      : h('a', { href: hrefOf(c.path), 'data-replace': '' }, say));
    el.appendChild(document.createTextNode(' '));
  });
}

function drawActs(visit, world, analysis) {
  var el = S.el.acts;
  var there = visit ? around(visit, Object.keys(S.query).length ? fromQuery(S.query, world) : null, world) : {};
  S.earlier = there.earlier;
  S.later = there.later;
  var say = [there.earlier && there.earlier.best.path, there.later && there.later.best.path, S.path, S.who, analysis, S.missing].join('|');
  if (S.said === say) return;
  S.said = say;
  clear(el);
  if (there.earlier || there.later) {
    el.appendChild(h('div', there.earlier ? linkTo(hrefOf(there.earlier.best.path), 'Earlier', { 'data-replace': '' }) : null,
      there.later ? linkTo(hrefOf(there.later.best.path), 'Later', { 'data-replace': '' }) : null));
  }
  el = el.appendChild(h('div'));
  if (S.missing) el.appendChild(link('Try again', load));
  el.appendChild(canShare() ? link('Share', share)
    : linkTo(api.clipUrl(S.path), 'Save the video', { download: S.path.split('/').pop() }));
  /* A clip that waits for its analysis gets its name from that, and one saved
     by hand carries none. */
  if (!analysis && S.who !== 'Manual clip') {
    var unknown = !S.who || S.who === 'Not identified';
    el.appendChild(link(unknown ? 'Who is it?' : 'Not ' + oneOf(S.who, visit && visit.pet) + '?', whoIsIt));
  }
}

/* The browser's own share sheet (Messages, AirDrop), which Safari offers only
   to a secure page; on the plain address at home the page saves the video. */
function canShare() { return !!(window.isSecureContext && navigator.share); }
function share() {
  navigator.share({ title: S.el.name.textContent, text: S.el.when.textContent, url: window.location.href }).catch(function () {});
}

function back() { router.back(router.href('/find', S.query)); }

/* --------------------------------------------------------------------------
   WHO IS IT?
   ------------------------------------------------------------------------ */
function whoIsIt() {
  var world = archive.world;
  if (!world) return;
  var path = S.path;
  var camera = S.clip ? S.clip.camera : S.visit.camera;
  var pets = (world.pets[camera] || []).filter(function (name) { return name !== S.who; });
  var there = {};
  world.visits.forEach(function (v) { if (v.camera === camera) there[v.who] = (there[v.who] || 0) + 1; });
  var names = world.names.filter(function (name) { return name !== S.who; }).map(function (name, i) {
    return { name: name, n: there[name] || 0, i: i };
  }).sort(function (a, b) { return b.n - a.n || i(a) - i(b); });
  function i(x) { return x.i; }
  var options = pets.map(function (name) { return { say: name, value: { pet: name } }; })
    .concat(names.map(function (x) { return { say: x.name, value: { animal: x.name } }; }));
  if (S.clip && S.clip.named) {
    options.unshift({ say: 'What the analysis said', value: { animal: null } });
  }
  var rest = S.visit ? S.visit.clips.map(function (c) { return c.path; }).filter(function (p) { return p !== path; }) : [];
  S.panel = choose({
    title: 'Who is it?',
    options: options,
    act: function (who) {
      var mine = S;
      nameClip(path, who, rest).then(function () { if (S === mine) { S.renew = true; load(); } });
    },
    extra: function () {
      return h('p.choose__else', 'Is nobody there? ', link('Delete this clip', function () { S.panel.close(); drop([path]); }));
    }
  });
}

/** Delete clips and go back to where they were found. */
function drop(paths) {
  var detail = paths.length === 1 ? S.el.name.textContent + ', ' + clockOf(wall((S.clip || S.visit.clips[0]).time)) : '';
  var whole = !S.visit || paths.length >= S.visit.clips.length;
  var next = whole ? null : S.visit.clips.filter(function (c) { return paths.indexOf(c.path) < 0; })[0];
  S.gone = true;
  if (next) router.navigate(hrefOf(next.path), { replace: true });
  else back();
  deleteClips(paths, detail);
}

/* --------------------------------------------------------------------------
   THE VIDEO
   ------------------------------------------------------------------------ */
/* `S.wants`: whether it should run, by itself at first and then as tapped.
   `S.goal`: where to go once the video has read its header; a phone that saves
   data loads nothing before it is told to play.
   The clip runs from just before the animal to just after it, over and over,
   until somebody goes anywhere else in it. */
function installVideo(el) {
  var v = el.video;
  S.offs.push(
    on(v, 'loadedmetadata', function () { if (S.goal !== null) go(S.goal); drawTime(); drawSeen(); frame(); }),
    on(v, 'seeked', ready),
    on(v, 'playing', function () { ready(); note(''); el.play.setAttribute('aria-label', 'Pause'); el.play.classList.add('is-on'); loop(); }),
    on(v, 'pause', function () { el.play.setAttribute('aria-label', 'Play'); el.play.classList.remove('is-on'); }),
    on(el.stage, 'click', function (ev) { if (!ev.target.closest('button')) turn(); }),
    on(v, 'waiting', function () { if (S.wants && S.shown) note('Loading…'); }),
    on(v, 'timeupdate', function () {
      if (!S.free && S.sighted.to !== null && v.currentTime > S.sighted.to) go(S.sighted.from);
      drawTime();
    }),
    on(v, 'ended', function () { go(S.free ? 0 : S.sighted.from); run(); }),
    on(v, 'error', function () {
      if (!v.getAttribute('src')) return;
      note(v.error && v.error.code === 4 ? 'This video cannot be played here. It can still be saved.'
        : 'The video stopped coming. Tap to try again.');
      S.broken = true;
      S.wants = false;
    }),
    on(window, 'resize', frame));
  installScrub(el.scrub);
}

function note(text) {
  S.el.note.hidden = !text;
  S.el.note.textContent = text;
}

/* Now its first picture is the right one. */
function ready() {
  var v = S.el.video;
  if (S.shown || S.goal !== null || v.readyState < 2) return;
  S.shown = true;
  frame();
  S.el.stage.classList.add('is-shown');
}

function turn() { S.wants = S.el.video.paused; run(); }

function run() {
  var v = S.el.video;
  if (S.broken && S.wants) { S.broken = false; S.goal = v.currentTime || S.goal; v.load(); }
  if (!S.wants) { v.pause(); return; }
  var going = v.play();
  if (going && going.catch) {
    going.catch(function (err) {
      /* Not allowed to start by itself (a phone saving power): it waits for a
         tap, its picture there. Paused or left meanwhile is no failure. */
      if (S && v === S.el.video && err && err.name === 'NotAllowedError') S.wants = false;
    });
  }
}

function go(t) {
  var v = S.el.video;
  S.goal = isFinite(v.duration) && v.duration ? null : t;
  if (S.goal === null) try { v.currentTime = t; } catch (e) { /* it plays from where it is */ }
  drawTime(t);
}

/** Somebody went there: from now on the clip is theirs, all of it. */
function seek(t) {
  var to = Math.max(0, Math.min(length() - 0.05, t));
  S.free = S.sighted.to === null || to < S.sighted.from - 0.5 || to > S.sighted.to;
  go(to);
  frame();
}

function length() {
  var v = S.el.video;
  if (isFinite(v.duration) && v.duration) return v.duration;
  return S.sighted.to || 0;
}
function time() { return S.goal === null ? S.el.video.currentTime || 0 : S.goal; }

/* While it plays the picture is laid anew for every frame. */
function loop() {
  if (S.turning) return;
  S.turning = true;
  var step = function () {
    if (!S || S.el.video.paused) { if (S) S.turning = false; return; }
    frame();
    window.requestAnimationFrame(step);
  };
  window.requestAnimationFrame(step);
}

function frame() {
  if (!S) return;
  var el = S.el;
  var path = S.clip && S.clip.follow;
  var whole = S.whole || !path;
  el.whole.hidden = !path;
  var say = S.whole ? 'Follow it' : 'Whole picture';
  if (el.whole.textContent !== say) el.whole.textContent = say;
  el.stage.classList.toggle('is-whole', whole);
  if (whole) { el.video.style.cssText = ''; return; }
  var p = placeOf(path, el.stage.clientWidth, el.stage.clientHeight, time());
  el.video.style.cssText = 'width:' + p.width.toFixed(1) + 'px;height:' + p.height.toFixed(1) +
    'px;transform:translate3d(' + (-p.x).toFixed(1) + 'px,' + (-p.y).toFixed(1) + 'px,0)';
}

/* --- where in the clip ------------------------------------------------------- */
function drawTime(at) {
  var t = typeof at === 'number' ? at : time();
  var all = length();
  var part = all ? Math.min(1, t / all) * 100 : 0;
  S.el.played.style.width = part + '%';
  S.el.knob.style.left = part + '%';
  var say = durationClock(t);
  if (S.el.time.textContent !== say) S.el.time.textContent = say;
  S.el.scrub.setAttribute('aria-valuemax', String(Math.round(all)));
  S.el.scrub.setAttribute('aria-valuenow', String(Math.round(t)));
  S.el.scrub.setAttribute('aria-valuetext', say + ' of ' + durationClock(all));
}

/** The line is brighter where somebody is in the picture. */
function drawSeen() {
  var all = length();
  clear(S.el.seen);
  if (!all || !S.clip) return;
  (S.clip.thumbnails || []).forEach(function (t) {
    if (typeof t.start_time !== 'number') return;
    var end = Math.max(t.start_time + 0.5, t.end_time || 0);
    S.el.seen.appendChild(h('i', { style: { left: t.start_time / all * 100 + '%', width: Math.min(1, (end - t.start_time) / all) * 100 + '%' } }));
  });
}

function installScrub(scrub) {
  var held = false;
  function to(ev) {
    var box = scrub.getBoundingClientRect();
    if (box.width) seek((ev.clientX - box.left) / box.width * length());
  }
  function end() { if (held) { held = false; run(); } }
  S.offs.push(
    on(scrub, 'pointerdown', function (ev) {
      if (ev.button) return;
      held = true;
      try { scrub.setPointerCapture(ev.pointerId); } catch (e) { /* a finger already up */ }
      S.el.video.pause();
      to(ev);
      ev.preventDefault();
    }),
    on(scrub, 'pointermove', function (ev) { if (held) to(ev); }),
    on(scrub, 'pointerup', end),
    on(scrub, 'pointercancel', end),
    on(scrub, 'keydown', function (ev) {
      var t = { Home: 0, End: length(), PageUp: time() + 30, PageDown: time() - 30, ArrowUp: time() + STEP_S, ArrowDown: time() - STEP_S }[ev.key];
      if (t === undefined) return;
      ev.preventDefault();
      seek(t);
    }));
}

/* --------------------------------------------------------------------------
   KEYS AND FINGERS
   ------------------------------------------------------------------------ */
function toVisit(v) { if (v) router.navigate(hrefOf(v.best.path), { replace: true }); }

function installKeys() {
  S.offs.push(on(document, 'keydown', function (ev) {
    if (ev.defaultPrevented || ev.metaKey || ev.ctrlKey || ev.altKey || isOverlayOpen()) return;
    var t = ev.target;
    if (t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) return;
    var onButton = t && /^(BUTTON|A|SUMMARY)$/.test(t.tagName);
    var step = ev.shiftKey ? 1 / (S.clip && S.clip.fps || 15) : STEP_S;
    if (ev.key === 'j') toVisit(S.earlier);
    else if (ev.key === 'k') toVisit(S.later);
    else if (ev.key === 'Escape') back();
    else if (ev.key === ' ' && !onButton) turn();
    else if (ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') {
      if (ev.shiftKey) { S.wants = false; run(); }
      seek(time() + (ev.key === 'ArrowRight' ? step : -step));
    } else return;
    ev.preventDefault();
  }));
}

/* A finger across the picture goes to the next one, as on the wall it came
   from: to the left is what came before. */
function installSwipe(stage) {
  var from = null;
  S.offs.push(
    on(stage, 'touchstart', function (ev) {
      from = ev.touches.length === 1 ? { x: ev.touches[0].clientX, y: ev.touches[0].clientY } : null;
      /* The screen's edge is Safari's own Back. */
      if (from && (from.x < 24 || from.x > window.innerWidth - 24)) from = null;
    }, { passive: true }),
    on(stage, 'touchend', function (ev) {
      if (!from) return;
      var dx = ev.changedTouches[0].clientX - from.x;
      var dy = ev.changedTouches[0].clientY - from.y;
      from = null;
      if (Math.abs(dx) < SWIPE || Math.abs(dx) < 2 * Math.abs(dy)) return;
      ev.preventDefault();                    /* it was no tap */
      toVisit(dx < 0 ? S.earlier : S.later);
    }));
}

/* --------------------------------------------------------------------------
   THE CLIP
   ------------------------------------------------------------------------ */
function busy(clip) { return !!clip && (clip.reprocessing || clip.analysis === 'running' || clip.analysis === 'queued'); }

/** Ask for the clip: at first, after a reanalysis, and every few seconds while
    an analysis is under way, whoever started it. */
function load() {
  if (S.timer) { window.clearTimeout(S.timer); S.timer = null; }
  if (S.loading) { S.stale = true; return; }
  var mine = S;
  S.loading = true;
  api.clip(S.path, { signal: S.abort && S.abort.signal }).then(function (clip) {
    if (S !== mine) return;
    S.loading = false;
    S.missing = '';
    var first = !S.clip;
    var was = busy(S.clip);
    /* The server knows of the analysis asked for here only in a moment, and
       waits for a second opinion before it begins. */
    if (S.job) clip.reprocessing = true;
    S.clip = clip;
    draw();
    if (first || S.renew || was && !busy(clip)) {
      S.renew = false;
      S.sighted = sightedIn(clip.thumbnails);
      if (first) { S.goal = S.sighted.from; run(); }
      S.more.update(clip);
      if (was || !S.listed && archive.world) archive.refresh();
    }
    drawSeen();
    drawTime();
    frame();
    if (S.stale) { S.stale = false; load(); } else if (busy(clip)) again();
  }, function (err) {
    if (S !== mine || api.isAbort(err)) return;
    S.loading = S.stale = false;
    var to = err && err.status === 404 && err.body && err.body.renamed_to;
    if (to && to !== S.path) { router.navigate(hrefOf(to), { replace: true }); return; }
    if (S.clip && err.status !== 404) { again(); return; }       /* the next look may get through */
    failed(err);
  });
}

function again() { S.timer = window.setTimeout(function () { if (!S) return; if (document.hidden) again(); else load(); }, LOOK_MS); }

function failed(err) {
  var el = S.el;
  S.missing = err.status === 404 ? 'This clip is no longer there. Somebody may have deleted it, or the cleanup did.'
    : 'Could not get this clip. ' + api.describe(err);
  if (!el.name.textContent) el.name.textContent = err.status === 404 ? 'Gone' : 'No answer';
  store.setChrome({ title: el.name.textContent, mods: ['bare', 'visit'] });
  el.state.hidden = false;
  el.state.textContent = S.missing;
  S.wants = false;
  el.video.pause();
  if (err.status === 404) {
    el.stage.classList.add('is-gone');
    el.acts.hidden = el.more.hidden = el.known.hidden = true;
  } else if (S.visit) draw();
  else {                                /* the list has not come either; `draw` takes over once it has */
    clear(el.acts).appendChild(link('Try again', load));
    S.said = '';
  }
}

/** The archive changed: perhaps this clip's name in it, perhaps its neighbours.
    A list from before the last renaming knows only the older name, so it has to
    have had this one first. */
function follow() {
  if (!S || S.gone) return;
  var name = archive.world && archive.nameNow(S.path);
  if (name === S.path) S.listed = true;
  else if (name && S.listed) { router.navigate(hrefOf(name), { replace: true }); return; }
  draw();
}

/* --------------------------------------------------------------------------
   THE VIEW
   ------------------------------------------------------------------------ */
export var view = {
  mount: function (root, ctx) {
    store.setChrome({ title: 'Visit', mods: ['bare', 'visit'] });
    S = {
      path: ctx.params.path, query: ctx.query, clip: null, visit: null, who: '', earlier: null, later: null, said: '',
      sighted: { from: 0, to: null }, goal: 0, wants: !calm(), free: false, shown: false, whole: calm(), broken: false, turning: false,
      loading: false, stale: false, job: false, missing: '', gone: false, listed: false, renew: false, timer: null, panel: null, offs: [], more: null, el: null,
      abort: typeof AbortController === 'function' ? new AbortController() : null
    };
    S.el = build(root);
    S.more = moreAbout(S.el.more, {
      path: S.path,
      seek: function (t) { seek(t); S.wants = true; run(); window.scrollTo(0, 0); },
      drop: drop,
      /* An analysis asked for here: until it is over (`job` ends) the page says so. */
      analysing: function (job) {
        var mine = S;
        S.job = true;
        load();
        job.then(function () { if (S === mine) { S.job = false; S.renew = true; load(); } });
      }
    });
    installVideo(S.el);
    installKeys();
    installSwipe(S.el.stage);
    S.offs.push(
      /* Going along the visits does not pile them up behind Back. */
      on(root, 'click', function (ev) {
        var a = ev.target.closest && ev.target.closest('a[data-replace]');
        if (!a || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
        ev.preventDefault();
        router.navigate(a.getAttribute('href'), { replace: true });
      }),
      on(document, 'visibilitychange', function () {
        if (document.hidden) S.el.video.pause();
        else if (S.wants) run();
      }));
    S.el.video.setAttribute('src', api.clipUrl(S.path));
    draw();
    load();
    S.offs.push(archive.watch(follow));
  },

  unmount: function () {
    var was = S;
    S = null;
    if (was.panel) was.panel.close();
    if (was.timer) window.clearTimeout(was.timer);
    was.offs.forEach(function (off) { off(); });
    was.more.close();
    if (was.abort) was.abort.abort();
    /* Taken off, or it keeps loading and holds one of the few connections. */
    was.el.video.pause();
    was.el.video.removeAttribute('src');
    was.el.video.load();
  }
};
