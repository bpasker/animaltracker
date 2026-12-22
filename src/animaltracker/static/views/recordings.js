/* ============================================================================
   views/recordings.js — the archive. Grid and Month are two modes of one view.

   WHAT LIVES IN THE URL (and nowhere else)
     view=grid|month   cameras=cam1,cam2   species=Deer,Raccoon
     location=Asker,Otteson                (every camera configured there)
     kind=Cat          unusual=1           hide=Dog,Squirrel
     from=YYYY-MM-DD   to=YYYY-MM-DD       date=YYYY-MM-DD
     year=2026         month=9             q=text   sort=newest
     density=compact
   The old UI's params are the only bookmarkable surface this rewrite inherits,
   so they round-trip exactly and every navigation goes through the router —
   Back and Forward walk months and filter sets, and nothing here reloads.

   WHAT SURVIVES A REFRESH
     scroll, sort, the selection, the open day panel and the collapsed days.
     Every list is reconciled by key (core/dom.js keyedList), never replaced.

   DELETE IS DEFERRED, NOT SOFT
     The server deletes for real. So bulk delete collapses the cards out of the
     model, shows a danger toast with a visible deadline, and only fires the
     request when that deadline expires. Undo puts every card back at its exact
     index because the model was never reordered — only masked.
   ========================================================================= */

import { h, clear, on, delegate, keyedList } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { api } from '../core/api.js';
import { router } from '../core/router.js';
import { store, readLocal, writeLocal } from '../core/store.js';
import { toast } from '../core/toast.js';
import { sheet, dialog, menu } from '../core/overlay.js';
import {
  clockTime, dayLabel, longDate, monthLabel, timeAgo, mb, plural, grouped,
  speciesClass, filmClass, joinMeta, dateFromKey, keyFromDate,
  confidenceSegments, isUnclassified, clipName, firstSighting, DAY_NAMES_SHORT
} from '../core/format.js';

/* --- constants ----------------------------------------------------------- */

var PAGE = 60;                 /* clips per append */
var MAX_PAGE = 500;            /* the server's hard cap */
var MONTH_PAGES = 4;           /* of MAX_PAGE, at most, to count a filtered month */
var SKEL_FIRST = 12;           /* skeleton cards on first paint */
var SKEL_TAIL = 4;             /* skeleton cards while appending */
var UNDO_MS = 6000;
var LONG_PRESS_MS = 500;
var REFRESH_MS = 60000;
var DESKTOP = '(min-width: 1024px)';
var UNUSUAL = '*unusual';      /* its tile among the animals; no kind is called that */

var SORTS = [
  { value: 'newest', label: 'Newest first', brief: 'Newest' },
  { value: 'oldest', label: 'Oldest first', brief: 'Oldest' },
  { value: 'species', label: 'Species A–Z', brief: 'Species' },
  { value: 'camera', label: 'Camera', brief: 'Camera' },
  { value: 'largest', label: 'Largest first', brief: 'Largest' }
];

var RANGES = [
  { value: '', label: 'All time' },
  { value: '1', label: 'Today' },
  { value: '7', label: '7 days' },
  { value: '30', label: '30 days' }
];

/* The single live instance. mount() builds it, unmount() tears every part of
   it down; nothing at module scope survives between mounts. */
var S = null;

/* --- small helpers ------------------------------------------------------- */

function isDesktop() {
  return window.matchMedia && window.matchMedia(DESKTOP).matches;
}

function splitList(value) {
  if (!value) return [];
  return String(value).split(',').map(function (s) { return s.trim(); })
    .filter(function (s) { return !!s; });
}

function sameList(a, b) {
  if (a.length !== b.length) return false;
  for (var i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/* The animals left out of Recordings are a standing choice, kept on this
   device: clearing the filters leaves it as it is, and a link that does not
   say opens the archive the way it was left. ?hide= in a URL wins. A device
   that had "Hide dogs" on (2026-12-21) still hides them. */
var HIDE_KEY = 'at:hideAnimals';
var DOGS_KEY = 'at:hideDogs';
function hidePref() {
  var list = readLocal(HIDE_KEY, null);
  if (Array.isArray(list)) return list.filter(function (k) { return typeof k === 'string' && !!k; });
  return readLocal(DOGS_KEY, false) === true ? ['Dog'] : [];
}

/* A filter set is always built through these two, so a new key cannot be
   left out of one of the many places that clear or narrow the filters. */
function emptyFilters(sort) {
  return { cameras: [], locations: [], species: [], kinds: [], unusual: false,
    from: '', to: '', q: '', sort: sort || 'newest', hide: hidePref() };
}

function withFilters(f, patch) {
  var next = { cameras: f.cameras, locations: f.locations, species: f.species,
    kinds: f.kinds || [], unusual: !!f.unusual,
    from: f.from, to: f.to, q: f.q, sort: f.sort, hide: f.hide || [] };
  for (var k in patch) if (Object.prototype.hasOwnProperty.call(patch, k)) next[k] = patch[k];
  return next;
}

function emptyFacets() {
  return { cameras: [], locations: [], species: [] };
}

/* --- camera identity ----------------------------------------------------- */

/** What the archive knows about a camera: the name and location it was
    configured with. Every camera facet entry carries both, which also covers
    a retired camera the shell no longer lists; the shell's health list covers
    a configured camera that has no clip yet. */
function camMeta(id) {
  var lists = S ? [S.universe.cameras, S.facets.cameras] : [];
  lists.push(store.get('cameras') || []);
  for (var i = 0; i < lists.length; i++) {
    var list = lists[i] || [];
    for (var j = 0; j < list.length; j++) {
      var e = list[j];
      if ((e.value !== undefined ? e.value : e.id) !== id) continue;
      return { name: e.name || id, location: e.location || '' };
    }
  }
  return { name: id, location: '' };
}

/** A camera by its name, and its place when another camera shares the name:
    "Back Yard", but "Front Door, Asker" beside "Front Door, Otteson". */
function camText(id) {
  var m = camMeta(id);
  var ids = {};
  (S ? [S.universe.cameras, S.facets.cameras] : []).concat([store.get('cameras') || []])
    .forEach(function (list) {
      (list || []).forEach(function (e) {
        if ((e.name || '') === m.name) ids[e.value !== undefined ? e.value : e.id] = true;
      });
    });
  return Object.keys(ids).length > 1 ? m.name + ', ' + (m.location || id) : m.name;
}

/** Where a camera scope points, as the species note says it: "at Otteson",
    "on Back yard", or "at the selected cameras" for more than one. */
function scopePlace(f) {
  if (f.locations.length === 1 && !f.cameras.length) return 'at ' + f.locations[0];
  if (f.cameras.length === 1 && !f.locations.length) return 'on ' + camMeta(f.cameras[0]).name;
  return 'at the selected cameras';
}

/** True when the camera scope — cameras picked singly plus whole locations —
    admits this camera. No scope at all admits every camera. */
function inScope(f, id, location) {
  if (!f.cameras.length && !f.locations.length) return true;
  if (f.cameras.indexOf(id) >= 0) return true;
  var loc = location !== undefined ? location : camMeta(id).location;
  return !!loc && f.locations.indexOf(loc) >= 0;
}

function todayKey() {
  return keyFromDate(new Date());
}

function shiftDays(days) {
  var d = new Date();
  d.setHours(0, 0, 0, 0);
  d.setDate(d.getDate() - (days - 1));
  return keyFromDate(d);
}

function monthBounds(year, month) {
  var first = new Date(year, month - 1, 1);
  var last = new Date(year, month, 0);
  return { from: keyFromDate(first), to: keyFromDate(last) };
}

function clipId(path) {
  return 'clip-' + String(path).replace(/[^A-Za-z0-9]+/g, '-');
}

/** Identity that survives the rename post-processing gives a clip: the
    camera and the event's start, not the path. A card keyed this way keeps
    its node — decoded image, focus, checkbox — when "Animal" becomes a
    species, and a refresh can tell a renamed clip from a new one. */
function clipKey(clip) {
  var when = (clip.epoch !== undefined && clip.epoch !== null) ? clip.epoch : clip.time;
  return (clip.camera || '') + '@' + when;
}

/** What the media box says when there is no key frame to show. The server
    reports `analysis` only while there is something to say about it. */
function frameNotice(clip) {
  var a = clip && clip.analysis;
  if (a === 'running') {
    return { text: 'Analyzing…', cls: 'frame--pending', busy: true,
      title: 'The post-processor is working on this clip.' };
  }
  if (a === 'queued') {
    return { text: 'Awaiting analysis', cls: 'frame--pending',
      title: 'Its analysis was interrupted; the recovery sweep will finish it.' };
  }
  if (a === 'unfinished') {
    return { text: 'Not analyzed', cls: 'frame--error',
      title: 'Post-processing never finished. Reanalyze it from the clip page.' };
  }
  return { text: 'No frame', cls: 'frame--error', title: 'The key frame could not be loaded.' };
}

/** Where the archive is right now, as the query a clip page carries along.
    The clip page hands it back on Back and walks previous/next inside it.
    Clip links used to carry nothing, so Back returned to the unfiltered
    archive and previous/next walked every clip, not the ones being reviewed.
    Same keys as applyFilters() writes. */
function archiveQuery() {
  if (!S || !S.filters) return {};
  var f = S.filters;
  var out = {};
  if (f.cameras.length) out.cameras = f.cameras.join(',');
  if (f.locations.length) out.location = f.locations.join(',');
  if (f.species.length) out.species = f.species.join(',');
  if (f.from) out.from = f.from;
  if (f.to) out.to = f.to;
  if (f.q) out.q = f.q;
  if (f.sort && f.sort !== 'newest') out.sort = f.sort;
  if (f.kinds.length) out.kind = f.kinds.join(',');
  if (f.unusual) out.unusual = '1';
  if (f.hide.length) out.hide = f.hide.join(',');
  if (S.view === 'month') {
    out.view = 'month';
    out.year = S.year;
    out.month = S.month;
    if (S.date) out.date = S.date;
  }
  return out;
}

function clipHref(path) {
  return router.href('/clips/' + api.encodePath(path), archiveQuery());
}

/** "White-tailed Deer, 6:42 PM, Back Yard" — the accessible name of a card. */
function clipLabel(clip) {
  return [clipName(clip), clockTime(clip.time), clip.camera ? camText(clip.camera) : '']
    .filter(function (part) { return !!part; }).join(', ') + (clip.unusual ? ', unusual' : '');
}

/** The frame that shows what the card says: the server's pick, else the first
    thumbnail whose track was classified as the clip's species, else the first. */
function thumbUrl(clip) {
  if (clip.thumbnail) return clip.thumbnail;
  var list = clip.thumbnails || [];
  var t = null;
  for (var i = 0; i < list.length; i++) {
    var c = list[i];
    if (c && c.species === clip.species && (c.url || c.path)) { t = c; break; }
  }
  if (!t) t = list[0];
  if (t && t.url) return t.url;
  if (t && t.path) return api.thumbUrl(t.path);
  return null;
}

/** The day-panel payload has a different shape; normalise it into a clip. */
function normaliseDayClip(raw, date) {
  return {
    path: raw.path,
    filename: raw.filename,
    camera: raw.camera,
    species: raw.species,
    pets: raw.pets || null,
    raw_species: raw.raw_species,
    species_group: raw.species_group || null,
    kind: raw.kind || null,
    unusual: !!raw.unusual,
    date: date,
    time: date + 'T' + (raw.time || '00:00:00'),
    size_mb: raw.size_mb,
    confidence: raw.confidence,
    thumbnails: raw.thumbnails || [],
    thumbnail: raw.thumbnail || null,
    analysis: raw.analysis || null
  };
}

/** Filters other than the hidden animals: the ones Clear clears. */
function chosenFilters(f) {
  return !!(f.cameras.length || f.locations.length || f.species.length || f.kinds.length ||
    f.unusual || f.from || f.to || f.q);
}

/** Anything that narrows the archive, the hidden animals included. */
function filtersActive(f) {
  return chosenFilters(f) || !!f.hide.length;
}

/** What an empty grid, month or day says about why: "You are filtered to
    Deer from Otteson. Dog and Squirrel clips are hidden." */
function filterSentence(f) {
  var said = describeFilters(f);
  var hidden = f.hide.length < 2 ? f.hide.join('')
    : f.hide.slice(0, -1).join(', ') + ' and ' + f.hide[f.hide.length - 1];
  return (said ? 'You are filtered to ' + said + '.' : '') +
    (hidden ? (said ? ' ' : '') + hidden + ' clips are hidden.' : '');
}

function describeFilters(f) {
  var parts = [];
  if (f.unusual) parts.push('unusual animals');
  if (f.kinds.length) parts.push(f.kinds.join(', '));
  if (f.q) parts.push('matching “' + f.q + '”');
  if (f.species.length) parts.push(f.species.join(', '));
  /* A location and a camera picked singly are one scope, hence "or". */
  var where = f.locations.slice();
  f.cameras.forEach(function (v) { where.push(camText(v)); });
  if (where.length) parts.push('from ' + where.join(' or '));
  if (f.from && f.to && f.from === f.to) parts.push('on ' + longDate(f.from));
  else if (f.from && f.to) parts.push('between ' + longDate(f.from) + ' and ' + longDate(f.to));
  else if (f.from) parts.push('since ' + longDate(f.from));
  else if (f.to) parts.push('up to ' + longDate(f.to));
  return parts.join(' ');
}

/* --- URL <-> state ------------------------------------------------------- */

function readState(ctx) {
  var q = (ctx && ctx.query) || {};
  var view = q.view === 'month' || q.view === 'calendar' ? 'month' : 'grid';
  var density = (q.density === 'compact' || q.view === 'list') ? 'compact' : 'comfortable';

  var from = q.from || '';
  var to = q.to || '';
  /* The old UI's ?date= means "this one day" in the grid and "the open day"
     in the month view. Both are honoured. */
  if (view === 'grid' && q.date) { from = q.date; to = q.date; }

  var sort = 'newest';
  for (var i = 0; i < SORTS.length; i++) if (SORTS[i].value === q.sort) sort = q.sort;

  var now = new Date();
  var year = parseInt(q.year, 10);
  var month = parseInt(q.month, 10);
  if (!(year >= 1970 && year <= 3000)) year = now.getFullYear();
  if (!(month >= 1 && month <= 12)) month = now.getMonth() + 1;

  return {
    view: view,
    density: density,
    year: year,
    month: month,
    date: q.date || '',
    filters: {
      cameras: splitList(q.cameras || q.camera),
      locations: splitList(q.location || q.locations),
      species: splitList(q.species),
      from: from,
      to: to,
      q: q.q || '',
      sort: sort,
      kinds: splitList(q.kind),
      unusual: q.unusual === '1' || q.unusual === 'true',
      hide: q.hide !== undefined ? splitList(q.hide) : (q.dogs === 'hide' ? ['Dog'] : hidePref())
    }
  };
}

function sameFilters(a, b) {
  return sameList(a.cameras, b.cameras) && sameList(a.locations, b.locations) &&
    sameList(a.species, b.species) && sameList(a.kinds, b.kinds) &&
    sameList(a.hide, b.hide) && a.unusual === b.unusual &&
    a.from === b.from && a.to === b.to && a.q === b.q && a.sort === b.sort;
}

function apiQuery(f, extra) {
  var query = { sort: f.sort };
  if (f.cameras.length) query.camera = f.cameras.join(',');
  if (f.locations.length) query.location = f.locations.join(',');
  if (f.species.length) query.species = f.species.join(',');
  if (f.from) query.from = f.from;
  if (f.to) query.to = f.to;
  if (f.q) query.q = f.q;
  if (f.kinds.length) query.kind = f.kinds.join(',');
  if (f.unusual) query.unusual = '1';
  if (f.hide.length) query.hide = f.hide.join(',');
  if (extra) for (var k in extra) if (Object.prototype.hasOwnProperty.call(extra, k)) query[k] = extra[k];
  return query;
}

/** Push a filter change into the URL — the router brings it back via update(). */
function applyFilters(next, opts) {
  var patch = {
    cameras: next.cameras.length ? next.cameras.join(',') : null,
    location: next.locations.length ? next.locations.join(',') : null,
    species: next.species.length ? next.species.join(',') : null,
    from: next.from || null,
    to: next.to || null,
    q: next.q || null,
    sort: next.sort === 'newest' ? null : next.sort,
    kind: next.kinds.length ? next.kinds.join(',') : null,
    unusual: next.unusual ? '1' : null,
    hide: next.hide.length ? next.hide.join(',') : null,
    dogs: null                    /* links made before `hide` */
  };
  /* In the grid the day lives in from/to, so ?date= would fight it. In the
     month view ?date= is the open day panel and survives a filter change. */
  if (!S || S.view !== 'month') patch.date = null;
  router.setQuery(patch, opts || {});
}

/* --- timers, listeners, requests: one place to release them -------------- */

/**
 * Is this screen still the one on show? `unmount` sets S to null, so anything
 * that can run after it must ask before touching the session: a request whose
 * response is already decoding when the route changes, a sheet whose close
 * animation is still running, a bulk reanalysis that takes minutes. Reading
 * S.anything in those callbacks throws instead of returning quietly.
 *
 * `unmounting` is the window inside unmount itself, where S still exists but
 * the screen is going: a deferred delete is flushed there on purpose, and
 * must still reach the server, but nothing should paint.
 */
function alive() { return !!S && !S.unmounting; }

function track(off) { if (off) S.cleanups.push(off); return off; }

function later(fn, ms) {
  if (!S) return null;            /* nothing left to schedule for */
  var id = window.setTimeout(function () {
    if (!S) return;
    var i = S.timers.indexOf(id);
    if (i >= 0) S.timers.splice(i, 1);
    fn();
  }, ms);
  S.timers.push(id);
  return id;
}

function abortRequest(name) {
  var c = S.aborts[name];
  if (c) { try { c.abort(); } catch (e) {} }
  var next = typeof AbortController === 'function' ? new AbortController() : null;
  S.aborts[name] = next;
  return next ? next.signal : undefined;
}

/* Its Retry reloads this screen's state, so the toast goes with the screen:
   left up, the Retry ran against a session that was gone and threw. */
function reportError(where, err, retry) {
  if (api.isAbort(err)) return;
  var t = toast.error(where, { detail: api.describe(err), retry: retry });
  if (S) track(function () { t.close(); });
  return t;
}

/** The archive answered: whatever said it did not comes down. */
function archiveAnswered() {
  S.error = null;
  if (S.errorToast) { S.errorToast.close(); S.errorToast = null; }
}

/* ============================================================================
   CARD
   ========================================================================= */

function buildSkeletonCard() {
  var li = h('li.cliptile', { 'aria-hidden': 'true' },
    h('article.clip',
      h('div.clip__media.frame.frame--skel'),
      h('div.clip__meta',
        h('span.clip__skelbar'),
        h('span.clip__skelbar.clip__skelbar--short'))));
  return li;
}

function buildCard(clip) {
  var li = h('li.cliptile', { 'class': speciesClass(clip.species) });
  var art = h('article.clip');
  var id = clipId(clip.path);

  var link = h('a.clip__open', {
    href: clipHref(clip.path),
    'data-path': clip.path,
    tabIndex: -1,
    text: clipLabel(clip)
  });

  var check = h('input.clip__check', {
    type: 'checkbox',
    id: 'sel-' + id,
    'data-path': clip.path,
    tabIndex: -1
  });
  var checkLabel = h('label.visually-hidden', { 'for': 'sel-' + id,
    text: 'Select ' + clipLabel(clip) });

  var media = h('div.clip__media.frame');
  media.appendChild(h('div.frame__film', { 'class': filmClass(clip.time) }));
  media.appendChild(h('div.frame__scrim'));

  var play = h('button.icon-btn.icon-btn--on-media', {
    type: 'button',
    'data-play': clip.path,
    tabIndex: -1,
    'aria-label': 'Play ' + clipLabel(clip) + ' without leaving the archive'
  }, icon('play', { size: 'sm' }));
  /* In the corner under the animal: the crops are centred on it, and the
     button used to sit on its head. */
  media.appendChild(h('span.frame__br.clip__play', play));
  media.appendChild(h('span.frame__bl', h('span.mpill', { text: clockTime(clip.time) })));
  var flag = h('span.frame__tl.clip__flag', h('span.mpill.mpill--accent', 'Unusual'));
  flag.hidden = !clip.unusual || S.filters.unusual;   /* there, every card would say it */
  media.appendChild(flag);

  var title = h('h3.clip__title', h('span.sp-dot'),
    h('span', { text: clipName(clip) }));
  if (isUnclassified(clip.species)) art.classList.add('clip--unclassified');

  var sub = h('div.clip__sub',
    h('span.clip__when', { text: clipNote(clip) }),
    h('span.clip__cam', { text: clip.camera ? camText(clip.camera) : 'Unknown camera' }));
  if (clip.confidence !== undefined && clip.confidence !== null) {
    sub.appendChild(h('span.meter.clip__conf', {
      'role': 'img',
      'aria-label': 'Confidence ' + Math.round(Number(clip.confidence) * 100) + '%',
      style: { '--n': String(confidenceSegments(clip.confidence)), '--of': '8' }
    }));
  }

  art.appendChild(link);
  art.appendChild(check);
  art.appendChild(checkLabel);
  art.appendChild(media);
  art.appendChild(h('div.clip__meta', title, sub));
  li.appendChild(art);

  li._parts = { link: link, check: check, checkLabel: checkLabel, art: art, play: play,
    media: media, img: null, pill: null, src: null, flag: flag,
    title: title.lastChild, dot: title.firstChild,
    when: sub.querySelector('.clip__when'), cam: sub.querySelector('.clip__cam') };
  paintFrame(li, clip);
  return li;
}

/** Beside the camera under the name: the date, where the heading does not
    say it, or how big the clip is when that is the order asked for. Under a
    day's heading nothing: the day is above and the time is on the picture. */
function clipNote(clip) {
  if (S.filters.sort === 'largest' && typeof clip.size_mb === 'number') return mb(clip.size_mb);
  var day = dateFromKey(clip.date);
  if (!day) return timeAgo(clip.time);
  if (grouping() === 'day') return '';
  return DAY_NAMES_SHORT[day.getDay()] + ' ' + day.getDate() + ' ' +
    monthLabel(day.getFullYear(), day.getMonth() + 1).slice(0, 3);
}

/** Put the key frame, or the reason there is none, into the media box.
    Runs on build and on every refresh, so a card that said "Analyzing…"
    shows its frame the moment the post-processor writes one. */
function paintFrame(li, clip) {
  var p = li._parts;
  var media = p.media;
  var src = thumbUrl(clip);

  function showNotice() {
    var notice = frameNotice(clip);
    media.classList.remove('frame--error', 'frame--pending');
    media.classList.add(notice.cls);
    if (!p.pill) {
      p.pill = h('span.frame__errpill', icon('image-off', { size: 'sm' }), h('span'));
      media.appendChild(p.pill);
    }
    p.pill.className = 'frame__errpill' + (notice.busy ? ' frame__errpill--busy' : '');
    p.pill.lastChild.textContent = notice.text;
    p.pill.title = notice.title || '';
  }

  if (!src) {
    if (p.img) { media.removeChild(p.img); p.img = null; p.src = null; }
    showNotice();
    return;
  }
  if (p.img && p.src === src) return;   /* unchanged: keep the decoded image */

  if (p.pill) { media.removeChild(p.pill); p.pill = null; }
  media.classList.remove('frame--error', 'frame--pending');
  if (p.img) { media.removeChild(p.img); p.img = null; }
  var img = h('img.frame__img', { src: src, alt: '', loading: 'lazy', decoding: 'async' });
  on(img, 'error', function () {
    if (p.img !== img) return;   /* superseded by a later paint */
    showNotice();
  });
  media.insertBefore(img, media.querySelector('.frame__scrim'));
  p.img = img;
  p.src = src;
}

function updateCard(li, clip) {
  var p = li._parts;
  if (!p) return;

  /* Post-processing renames a clip in place; the card follows without being
     rebuilt, so its decoded image and its focus survive. */
  var label = clipLabel(clip);
  if (p.title.textContent !== clipName(clip)) {
    p.title.textContent = clipName(clip);
    li.className = 'cliptile ' + speciesClass(clip.species);
    p.art.classList.toggle('clip--unclassified', isUnclassified(clip.species));
  }
  /* A tile outlives a filter change when its clip is in both result sets:
     its link must carry the filters of now, not of when it was built. */
  var href = clipHref(clip.path);
  if (p.link.getAttribute('href') !== href) p.link.setAttribute('href', href);
  if (p.link.getAttribute('data-path') !== clip.path) {
    /* Renamed by post-processing: every handle that carries the path moves. */
    var id = clipId(clip.path);
    p.link.setAttribute('data-path', clip.path);
    p.check.setAttribute('data-path', clip.path);
    p.check.id = 'sel-' + id;
    p.checkLabel.setAttribute('for', 'sel-' + id);
    p.play.setAttribute('data-play', clip.path);
  }
  p.play.setAttribute('aria-label', 'Play ' + label + ' without leaving the archive');
  p.checkLabel.textContent = 'Select ' + label;
  if (p.link.textContent !== label) p.link.textContent = label;
  paintFrame(li, clip);
  p.flag.hidden = !clip.unusual || S.filters.unusual;
  if (p.when) p.when.textContent = clipNote(clip);
  if (p.cam) p.cam.textContent = clip.camera ? camText(clip.camera) : 'Unknown camera';
  var selected = S.selected.has(clip.path);
  p.art.classList.toggle('clip--selected', selected);
  p.check.checked = selected;
  p.check.tabIndex = S.selectMode ? 0 : -1;
  p.link.tabIndex = (S.focusKey === clip.path) ? 0 : -1;
  p.play.tabIndex = (!S.selectMode && S.focusKey === clip.path) ? 0 : -1;
  p.art.classList.toggle('clip--deleting', S.pendingDelete.has(clip.path));
}

/* ============================================================================
   EMPTY STATES — diagnose, do not shrug
   ========================================================================= */

function emptyState(spec) {
  var box = h('div.empty', { 'class': spec.error ? 'empty--error' : null });
  box.appendChild(h('div.empty__art', icon(spec.icon || 'film', { size: 'lg' })));
  box.appendChild(h('h2.empty__title', { text: spec.title }));
  if (spec.body) box.appendChild(h('p.empty__body', { text: spec.body }));
  if (spec.cause) box.appendChild(h('p.empty__cause', { text: spec.cause }));
  if (spec.endpoint) box.appendChild(h('p.empty__endpoint', { text: spec.endpoint }));
  if (spec.actions && spec.actions.length) {
    var row = h('div.empty__actions');
    spec.actions.forEach(function (a) {
      var btn = h('button.btn', {
        type: 'button',
        'class': 'btn--' + (a.variant || 'secondary')
      }, h('span.btn__label', { text: a.label }));
      on(btn, 'click', a.onClick);
      row.appendChild(btn);
    });
    box.appendChild(row);
  }
  return box;
}

/** Name a camera the user filtered to that is not currently producing. */
function staleCause(f) {
  var cams = store.get('cameras') || [];
  for (var i = 0; i < cams.length; i++) {
    var c = cams[i];
    if (!inScope(f, c.id, c.location || '')) continue;
    if (c.state === 'offline') {
      return (c.name || c.id) + ' is offline, which may be why nothing new has landed.';
    }
    if (c.state === 'stale') {
      return (c.name || c.id) + ' has been stale, which may be why nothing new has landed.';
    }
  }
  return null;
}

function gridEmpty() {
  var f = S.filters;

  if (S.error) {
    return emptyState({
      error: true, icon: 'alert',
      title: 'The archive did not answer',
      body: api.describe(S.error),
      endpoint: '/api/recordings',
      actions: [{ label: 'Retry', variant: 'primary', onClick: function () { loadGrid(true); } }]
    });
  }

  if (!S.archiveTotal) {
    return emptyState({
      icon: 'film',
      title: 'No clips on disk yet',
      body: 'The detector writes a clip only when it sees something. Nothing has been ' +
            'recorded since this archive was created.',
      cause: staleCause(emptyFilters()) || undefined,
      actions: [
        { label: 'Open Live', variant: 'primary', onClick: function () { router.go('/live', {}); } },
        { label: 'Open Monitor', onClick: function () { router.go('/monitor', {}); } }
      ]
    });
  }

  var actions = [];
  if (f.hide.length) {
    actions.push({ label: 'Show hidden animals', variant: 'primary', onClick: function () { setHidden([]); } });
  }
  if (chosenFilters(f)) {
    actions.push({
      label: 'Clear filters', variant: f.hide.length ? 'secondary' : 'primary',
      onClick: function () { applyFilters(emptyFilters(f.sort)); }
    });
  }
  if (f.from || f.to) {
    actions.push({
      label: 'Widen to 30 days',
      onClick: function () { applyFilters(withFilters(f, { from: shiftDays(30), to: '' })); }
    });
  }
  if (f.cameras.length || f.locations.length) {
    actions.push({
      label: 'Every camera',
      onClick: function () { applyFilters(withFilters(f, { cameras: [], locations: [] })); }
    });
  }
  if (f.species.length) {
    actions.push({
      label: 'Any species',
      onClick: function () { applyFilters(withFilters(f, { species: [] })); }
    });
  }

  return emptyState({
    icon: 'filter',
    title: 'No clip matches these filters',
    body: filterSentence(f) + ' The archive holds ' + grouped(S.archiveTotal) + ' clips in total.',
    cause: staleCause(f) || undefined,
    actions: actions
  });
}

/* ============================================================================
   GRID
   ========================================================================= */

/** Deleted on its own page, where the Undo may still be up (core/store.js). */
function deletedElsewhere(path) {
  return !!store.get('deletingClips')[path];
}

/** Off the screen, though the model still holds it. */
function isMasked(path) {
  if (deletedElsewhere(path)) return true;
  /* A clip being deleted stays in the list for one animation frame set, so
     the collapse is seen; then the mask takes it out. */
  return S.pendingDelete.has(path) && !S.collapsing.has(path);
}

function unmasked(clips) {
  return clips.filter(function (c) { return !isMasked(c.path); });
}

function visibleClips() {
  return unmasked(S.clips);
}

/** What the clips are listed under. By day, as they were recorded; by the
    thing they are sorted on when that is not the time; and by month when the
    filters leave a clip here and a clip there. Fifty unusual animals over
    two months were forty headings with one card each, a screen apiece on a
    phone. */
function grouping() {
  var sort = S.filters.sort;
  if (sort === 'species' || sort === 'camera') return sort;
  if (sort === 'largest') return 'none';
  return S.byMonth ? 'month' : 'day';
}

/** Decided once for a set of filters, on its first page: a list that changed
    its headings while it was being scrolled would lose the reader's place. */
function isSparse(clips) {
  if (!chosenFilters(S.filters)) return false;
  var days = {};
  clips.forEach(function (c) { days[c.date] = true; });
  var n = Object.keys(days).length;
  return n > 3 && clips.length / n < 3;
}

function groupClips(clips) {
  var by = grouping();
  var groups = [];
  var index = {};
  for (var i = 0; i < clips.length; i++) {
    var c = clips[i];
    var key = c.date || 'undated';
    if (by === 'month' && /^\d{4}-\d{2}/.test(key)) key = key.slice(0, 7);
    else if (by === 'species') key = c.species || 'Unclassified';
    else if (by === 'camera') key = c.camera || 'unknown';
    else if (by === 'none') key = 'all';
    if (index[key] === undefined) {
      index[key] = groups.length;
      groups.push({ key: by === 'day' ? key : by + ':' + key, by: by, date: c.date, first: c, clips: [] });
    }
    groups[index[key]].clips.push(c);
  }
  return groups;
}

function groupHeading(g) {
  if (g.by === 'species') return { title: g.first.species || 'Unclassified', when: '' };
  if (g.by === 'camera') return { title: camText(g.first.camera), when: '' };
  if (g.by === 'month' && /^\d{4}-\d{2}/.test(g.date || '')) {
    return { title: monthLabel(Number(g.date.slice(0, 4)), Number(g.date.slice(5, 7))), when: '' };
  }
  var label = dayLabel(g.date);
  return { title: label.relative || label.full, when: label.relative ? label.full : '' };
}

function renderGrid() {
  var host = S.els.groups;
  var clips = visibleClips();
  var groups = groupClips(clips);

  if (S.loading && !clips.length) {
    groups = [{ key: '__skel__', skeleton: SKEL_FIRST, clips: [] }];
  } else if (S.loadingMore) {
    groups = groups.concat([{ key: '__skeltail__', skeleton: SKEL_TAIL, clips: [] }]);
  }

  S.els.emptyHost.hidden = !!clips.length || S.loading;
  if (!clips.length && !S.loading) {
    clear(S.els.emptyHost).appendChild(gridEmpty());
  } else if (!S.els.emptyHost.hidden) {
    clear(S.els.emptyHost);
  }

  keyedList(host, groups, {
    key: function (g) { return g.key; },
    create: function (g) {
      var section = h('section.daygroup');
      var head = h('div.dayhead');
      var toggle = h('button.dayhead__toggle', {
        type: 'button', 'data-day': g.key, 'aria-expanded': 'true'
      }, icon('chevron-down', { size: 'sm' }));
      var title = h('h2.dayhead__title');
      var when = h('span.dayhead__when');
      var count = h('span.dayhead__count');
      head.appendChild(toggle);
      /* One box for the day and its date, so on a phone the date wraps under
         "Yesterday" whole rather than splitting beside it. */
      head.appendChild(h('div.dayhead__label', title, when));
      head.appendChild(count);
      var list = h('ul.clipgrid', { role: 'list' });
      section.appendChild(head);
      section.appendChild(list);
      section._parts = { toggle: toggle, title: title, when: when, count: count, list: list, head: head };
      return section;
    },
    update: function (section, g) {
      var p = section._parts;
      if (g.skeleton) {
        p.head.hidden = true;
        var stubs = [];
        for (var i = 0; i < g.skeleton; i++) stubs.push({ key: g.key + '-' + i });
        keyedList(p.list, stubs, {
          key: function (s) { return s.key; },
          create: buildSkeletonCard
        });
        p.list.className = 'clipgrid' + (S.density === 'compact' ? ' clipgrid--compact' : '');
        p.list.setAttribute('aria-hidden', 'true');
        return;
      }
      p.head.hidden = g.by === 'none';
      p.list.removeAttribute('aria-hidden');
      var label = groupHeading(g);
      p.title.textContent = label.title;
      p.when.textContent = label.when;
      p.count.textContent = plural(g.clips.length, 'clip');
      var collapsed = S.collapsed.has(g.key);
      section.classList.toggle('daygroup--collapsed', collapsed);
      p.toggle.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
      p.toggle.setAttribute('aria-label', (collapsed ? 'Expand ' : 'Collapse ') + (label.when || label.title));
      p.list.className = 'clipgrid' +
        (S.density === 'compact' ? ' clipgrid--compact' : '') +
        (S.selectMode ? ' clipgrid--select' : '');
      keyedList(p.list, g.clips, {
        key: clipKey,
        create: buildCard,
        update: updateCard
      });
    }
  });

  /* Roving tabindex: exactly one card is in the tab order. */
  if (clips.length) {
    var still = false;
    for (var j = 0; j < clips.length; j++) if (clips[j].path === S.focusKey) still = true;
    if (!still) {
      S.focusKey = clips[0].path;
      var first = host.querySelector('.clip__open[data-path]');
      if (first) first.tabIndex = 0;
    }
  }

  S.els.more.hidden = !S.hasMore || !!S.loading;
  S.els.more.disabled = !!S.loadingMore;
  clear(S.els.more).appendChild(h('span.btn__label', {
    text: S.loadingMore ? 'Loading…'
      : 'Load ' + Math.min(PAGE, Math.max(0, S.total - clips.length)) + ' more'
  }));
  S.els.sentinel.hidden = !S.hasMore;

  renderCount();
  renderSelbar();
  /* The open day's cards carry the same selection and pending deletes. */
  if (S.view === 'month' && S.day.clips) renderDayPanel();
}

function renderCount() {
  var shown = visibleClips().length;
  /* The server still counts a clip whose delete, from its own page, is in
     its Undo window; this view's own deletes are taken off S.total already. */
  var going = S.clips.filter(function (c) { return deletedElsewhere(c.path); }).length;
  var total = S.total - going;
  var whole = S.archiveTotal - going;
  var some = filtersActive(S.filters) && total < whole;
  var text = S.loading && !shown ? 'Loading…'
    : grouped(total) + (some ? ' of ' + grouped(whole) : '') +
      ((some ? whole : total) === 1 ? ' clip' : ' clips');
  S.els.count.textContent = text;
  renderAnimals();

  store.setChrome({
    title: 'Recordings',
    subtitle: text,
    actions: S.chromeActions,
    toolbar: null,
    rail: S.els.rail,
    norail: false,
    selbar: S.selectMode ? S.els.selbar : null,
    mods: []
  });
}

/* --- fetching ------------------------------------------------------------ */

function loadGrid(force) {
  if (!alive()) return;
  var signal = abortRequest('grid');
  /* Both still carry the filters of before; landing after this answer they
     put other clips, and another total, under the filter now showing. */
  abortRequest('refresh');
  abortRequest('more');
  S.loading = true;
  S.loadingMore = false;
  S.error = null;
  if (force) { S.clips = []; S.offset = 0; }
  renderGrid();

  var q = apiQuery(S.filters, { limit: PAGE, offset: 0 });
  api.recordings(q, { signal: signal }).then(function (data) {
    if (!alive()) return;
    archiveAnswered();
    S.loading = false;
    S.clips = data.clips || [];
    S.total = data.total || 0;
    S.archiveTotal = data.archive_total || 0;
    takeAnimals(data);
    S.hasMore = !!data.has_more;
    S.offset = S.clips.length;
    S.byMonth = isSparse(S.clips);
    S.facets = data.facets || emptyFacets();
    renderGrid();
    renderFilterUI();
    loadUniverse();
  }).catch(function (err) {
    if (!alive() || api.isAbort(err)) return;
    S.loading = false;
    S.error = err;
    renderGrid();
    if (S.errorToast) S.errorToast.close();      /* one at a time */
    S.errorToast = reportError('Could not load the archive', err, function () { loadGrid(true); });
  });
}

function loadMore() {
  /* The sentinel observer is disconnected on unmount, but an entry already
     queued still arrives. */
  if (!alive()) return;
  if (S.loadingMore || S.loading || !S.hasMore) return;
  S.loadingMore = true;
  renderGrid();
  var signal = abortRequest('more');
  var q = apiQuery(S.filters, { limit: PAGE, offset: S.offset });
  api.recordings(q, { signal: signal }).then(function (data) {
    if (!alive()) return;
    S.loadingMore = false;
    var seen = {};
    for (var i = 0; i < S.clips.length; i++) seen[S.clips[i].path] = true;
    (data.clips || []).forEach(function (c) {
      if (!seen[c.path]) S.clips.push(c);
    });
    S.offset = S.clips.length;
    S.hasMore = !!data.has_more;
    S.total = typeof data.total === 'number' ? data.total : S.total;
    renderGrid();
  }).catch(function (err) {
    if (!alive() || api.isAbort(err)) return;
    S.loadingMore = false;
    renderGrid();
    reportError('Could not load more clips', err, loadMore);
  });
}

/** The request that counts the species chips: every filter but the species
    themselves. A location or camera picked narrows the chips to the animals
    recorded there, so a camera's chips read as what that camera has seen. */
function speciesFacetQuery(f) {
  return apiQuery(withFilters(f, { species: [], sort: 'newest' }), { limit: 1, offset: 0 });
}

/** True when the filters point at some cameras rather than all of them. */
function hasScope(f) { return !!(f.cameras.length || f.locations.length); }

/**
 * The facet universe: counts for every camera, location and species AVAILABLE
 * under the non-category filters. The main response's facets narrow to what is
 * selected, which would make a chip disappear the moment you picked it.
 *
 * Cameras are counted over every camera, or picking one would hide the rest.
 * Species are counted where the camera scope points (speciesFacetQuery): with
 * a location picked, the species chips are the animals seen there. That is a
 * second request, and only when there is a scope. `S.universeKey` names the
 * species query the universe answers, so the filter sheet can tell whether
 * its draft points at the same cameras or needs to ask for its own.
 */
function loadUniverse() {
  var signal = abortRequest('universe');
  var f = S.filters;
  var base = withFilters(f, { cameras: [], locations: [], species: [] });
  var speciesQ = speciesFacetQuery(f);
  var key = JSON.stringify(speciesQ);
  Promise.all([
    api.recordings(apiQuery(base, { limit: 1, offset: 0 }), { signal: signal }),
    hasScope(f) ? api.recordings(speciesQ, { signal: signal }) : null
  ]).then(function (answers) {
    if (!alive()) return;
    var all = answers[0].facets || emptyFacets();
    var here = answers[1] ? (answers[1].facets || emptyFacets()) : all;
    S.universe = { cameras: all.cameras || [], locations: all.locations || [],
                   species: here.species || [] };
    S.universeKey = key;
    renderFilterUI();
    renderCount();
  }).catch(function (err) {
    if (!alive() || api.isAbort(err)) return;
    /* Not fatal: the chips fall back to the narrowed facets, whose species
       are counted where the scope points too. */
    S.universe = S.facets;
    S.universeKey = key;
    renderFilterUI();
  });
}

/** Selection, focus and the delete queue are keyed by path; a renamed clip
    keeps its place in them. */
function followRename(oldPath, newPath) {
  if (S.selected.has(oldPath)) { S.selected.delete(oldPath); S.selected.add(newPath); }
  if (S.anchor === oldPath) S.anchor = newPath;
  if (S.focusKey === oldPath) S.focusKey = newPath;
  if (S.pendingDelete.has(oldPath)) { S.pendingDelete.delete(oldPath); S.pendingDelete.add(newPath); }
  /* The delete itself must follow too: it used to send the old name, the
     server answered "File not found" (counted as deleted), and the clip
     stayed on disk under its new name with its card hidden. */
  S.deleteBatches.forEach(function (batch) {
    var i = batch.paths.indexOf(oldPath);
    if (i >= 0) batch.paths[i] = newPath;
  });
}

/** Remember what the reader is looking at; the returned function puts it back
    where it was. Safari does not do this itself, so clips landing at the top
    pushed the list down under the finger. At the top of the list there is
    nothing to hold: new clips are meant to be seen arriving. */
function holdPlace() {
  var seen = [];
  if (S.els.groups.getBoundingClientRect().top < 0) {
    var tiles = S.els.groups.querySelectorAll('.cliptile');
    for (var i = 0; i < tiles.length; i++) {
      var box = tiles[i].getBoundingClientRect();
      if (box.bottom <= 0) continue;
      if (box.top > window.innerHeight) break;
      seen.push({ el: tiles[i], top: box.top });
    }
  }
  return function () {
    for (var j = 0; j < seen.length; j++) {
      if (!S.els.groups.contains(seen[j].el)) continue;   /* deleted meanwhile */
      var moved = seen[j].el.getBoundingClientRect().top - seen[j].top;
      if (Math.abs(moved) > 1) window.scrollBy(0, moved);
      return;
    }
  };
}

/** A silent refresh: new clips are merged in; scroll, selection and focus stay.
    `limit` is its own second try, with a longer page (see below). */
function refreshGrid(limit) {
  if (!alive()) return;
  if (S.loading || S.loadingMore || !store.get('visible')) return;
  var signal = abortRequest('refresh');
  api.recordings(apiQuery(S.filters, { limit: limit || PAGE, offset: 0 }), { signal: signal })
    .then(function (data) {
      if (!alive()) return;
      var incoming = data.clips || [];
      var known = {};
      for (var i = 0; i < S.clips.length; i++) known[clipKey(S.clips[i])] = S.clips[i];
      var fresh = [];
      var page = [];              /* this page, with the objects the cards hold */
      var seen = {};
      var oldest = Infinity;
      for (var j = 0; j < incoming.length; j++) {
        var inc = incoming[j];
        var key = clipKey(inc);
        seen[key] = true;
        if (typeof inc.epoch === 'number' && inc.epoch < oldest) oldest = inc.epoch;
        var cur = known[key];
        page.push(cur || inc);
        if (!cur) { fresh.push(inc); continue; }
        if (cur.path !== inc.path) followRename(cur.path, inc.path);
        /* The server sends `analysis` only while there is something to say
           (running, queued, unfinished) and omits it once the clip is done.
           Object.assign cannot remove a key, so a card that was
           "Analyzing…" stayed so until a reload; the rename that follows
           every finished analysis kept the same card (clips are keyed by
           camera and event time), which is exactly when it matters. */
        if (!('analysis' in inc)) cur.analysis = null;
        if (!('unusual' in inc)) cur.unusual = false;
        Object.assign(cur, inc);
      }
      var complete = !data.has_more;
      /* Nothing here is known: more clips arrived than the page holds (the
         tab was away for a day). Merged, the ones in between would never
         load, and paging would ask for an offset inside what is already
         here, get only known clips back, and never move again. So ask once
         more for a page that reaches the list; when even that cannot, the
         new page replaces it. The selection is by path and stays. */
      if (S.filters.sort === 'newest' && !complete && S.clips.length &&
          fresh.length && fresh.length === incoming.length) {
        var reach = Math.min(MAX_PAGE, Math.max(0, (data.total || 0) - S.total) + PAGE * 2);
        if (!limit) { refreshGrid(reach); return; }
        abortRequest('more');
        S.loadingMore = false;
        S.clips = [];
      }
      var newest = S.clips.reduce(function (top, c) {
        return typeof c.epoch === 'number' && c.epoch > top ? c.epoch : top;
      }, -Infinity);
      /* This page is the newest slice of the archive (or all of it when there
         is no more), so a known clip inside its window that the server no
         longer lists is gone: deleted, or a false positive the
         post-processor removed. Older pages were not refreshed and stay. */
      var before = S.clips.length;
      /* An empty page still answers: with no more to come it means nothing
         matches any more, and every card on screen is stale. Only an empty
         page that claims more behind it is uninformative — there is no
         window to prune within. */
      if (S.filters.sort === 'newest' && (incoming.length || complete)) {
        S.clips = S.clips.filter(function (c) {
          if (seen[clipKey(c)]) return true;
          if (complete) return false;
          return typeof c.epoch === 'number' && c.epoch < oldest;
        });
      }
      var pruned = before - S.clips.length;
      if (S.filters.sort === 'newest') {
        /* In the server's order, and what is left outside the page is older.
           "Not here yet" is not "new": a delete pulls the next older clip
           onto the page, and putting those first set an older day above
           Today. */
        S.clips = page.concat(S.clips.filter(function (c) { return !seen[clipKey(c)]; }));
      } else if (fresh.length) {
        S.clips = S.clips.concat(fresh);
      }
      if (fresh.length || pruned) {
        S.offset = S.clips.length;
        /* The chips are counted over the unfiltered archive, which only
           loadGrid refreshes: without this, a species whose last clip was
           just deleted kept its chip and its count, and a newly detected
           one had none until a reload. One limit=1 request, and only when
           the archive actually changed. */
        loadUniverse();
      }
      /* `|| S.total` would keep a stale count when the server reports zero:
         empty the archive and the footer still claimed the old number, and
         the empty state still offered to clear filters that were hiding
         nothing. */
      S.total = typeof data.total === 'number' ? data.total : S.total;
      takeAnimals(data);
      S.archiveTotal = typeof data.archive_total === 'number'
        ? data.archive_total : S.archiveTotal;
      S.facets = data.facets || S.facets;
      /* The first load may have failed, and this is the one that worked. */
      var recovered = !!S.error;
      archiveAnswered();
      S.hasMore = !complete && (S.hasMore || S.clips.length < S.total);
      var putBack = fresh.length || pruned ? holdPlace() : null;
      renderGrid();
      if (putBack) putBack();
      var arrived = recovered ? 0 : fresh.filter(function (c) { return c.epoch > newest; }).length;
      if (arrived) {
        S.els.live.textContent = plural(arrived, 'new clip') + ' added';
      }
    }).catch(function (err) {
      if (!alive() || api.isAbort(err)) return;
      /* A background refresh still has to be visible when it fails, unless
         the app-wide "Disconnected" toast already says why; it blocks
         nothing, so it drains rather than waiting to be dismissed. */
      if (api.isDisconnected(err)) return;
      toast.error('Could not refresh the archive', { detail: api.describe(err), timeout: 6000 });
    });
}

/* ============================================================================
   SELECTION
   ========================================================================= */

function setSelectMode(on_) {
  if (S.selectMode === on_) return;
  S.selectMode = on_;
  if (!on_) { S.selected.clear(); S.anchor = null; }
  S.els.live.textContent = on_ ? 'Selection mode on' : 'Selection mode off';
  renderGrid();
  renderChromeActions();
}

function toggleSelection(path, extend) {
  if (!S.selectMode) setSelectMode(true);
  if (extend && S.anchor) {
    var clips = visibleClips();
    var a = -1, b = -1;
    for (var i = 0; i < clips.length; i++) {
      if (clips[i].path === S.anchor) a = i;
      if (clips[i].path === path) b = i;
    }
    if (a >= 0 && b >= 0) {
      var lo = Math.min(a, b), hi = Math.max(a, b);
      for (var j = lo; j <= hi; j++) S.selected.add(clips[j].path);
      renderGrid();
      return;
    }
  }
  if (S.selected.has(path)) S.selected.delete(path);
  else { S.selected.add(path); S.anchor = path; }
  renderGrid();
}

function selectAllMatching() {
  var signal = abortRequest('selectall');
  var btn = S.els.selAll;
  btn.disabled = true;
  api.recordings(apiQuery(S.filters, { limit: MAX_PAGE, offset: 0 }), { signal: signal })
    .then(function (data) {
      if (!alive()) return;
      btn.disabled = false;
      (data.clips || []).forEach(function (c) { S.selected.add(c.path); });
      renderGrid();
      if (data.total > MAX_PAGE) {
        toast('Selected the first ' + MAX_PAGE + ' of ' + data.total, {
          kind: 'info',
          detail: 'The server returns at most ' + MAX_PAGE + ' clips per request. Narrow the filters to reach the rest.'
        });
      }
    }).catch(function (err) {
      if (!alive()) return;
      btn.disabled = false;
      if (api.isAbort(err)) return;
      reportError('Could not select every matching clip', err, selectAllMatching);
    });
}

function renderSelbar() {
  if (!S.els.selbar) return;
  var n = S.selected.size;
  S.els.selCount.textContent = plural(n, 'clip') + ' selected';
  S.els.selCountSub.textContent = 'of ' + plural(S.total, 'clip') + ' matching';
  S.els.selAll.hidden = n >= S.total;
  clear(S.els.selAll).appendChild(h('span.btn__label', { text: 'Select all ' + S.total }));
  var disabled = n === 0;
  S.els.selDelete.disabled = disabled;
  S.els.selReanalyze.disabled = disabled;
  S.els.selClear.disabled = disabled;
}

function buildSelbar() {
  var count = h('strong', { text: '0 clips selected' });
  var sub = h('span');
  var box = h('div.selbar__count', { 'aria-live': 'polite' }, count, sub);

  var selAll = h('button.btn.btn--secondary.btn--sm', { type: 'button' },
    h('span.btn__label', 'Select all'));
  var clearBtn = h('button.btn.btn--ghost.selbar__clear', { type: 'button' },
    h('span.btn__label', 'Deselect'));
  var reanalyze = h('button.btn.btn--secondary', { type: 'button' },
    icon('sparkle', { size: 'sm', 'class': 'btn__icon' }),
    h('span.btn__label', 'Reanalyze'));
  var del = h('button.btn.btn--danger', { type: 'button' },
    icon('trash', { size: 'sm', 'class': 'btn__icon' }),
    h('span.btn__label', 'Delete'));
  var done = h('button.btn.btn--ghost.selbar__done', { type: 'button' },
    h('span.btn__label', 'Done'));

  track(on(selAll, 'click', selectAllMatching));
  track(on(clearBtn, 'click', function () { S.selected.clear(); S.anchor = null; renderGrid(); }));
  track(on(reanalyze, 'click', reanalyzeSelection));
  track(on(del, 'click', deleteSelection));
  track(on(done, 'click', function () { setSelectMode(false); }));

  /* "Select all" rides with the count: on a phone the bar is two rows, the
     count and that offer above, the actions below. */
  var bar = h('div.selbar', { role: 'region', 'aria-label': 'Selection actions' },
    h('div.selbar__head', box, selAll),
    h('span.selbar__sep'),
    h('div.selbar__actions', clearBtn, reanalyze, del, done));

  S.els.selCount = count;
  S.els.selCountSub = sub;
  S.els.selAll = selAll;
  S.els.selClear = clearBtn;
  S.els.selDelete = del;
  S.els.selReanalyze = reanalyze;
  return bar;
}

/* --- optimistic bulk delete --------------------------------------------- */

function deleteSelection() {
  var paths = [];
  S.selected.forEach(function (p) { paths.push(p); });
  if (!paths.length) return;
  /* A clip can be renamed (its analysis finishing) before the undo window
     closes; followRename keeps `batch.paths` on the current names. */
  var batch = { paths: paths };
  S.deleteBatches.add(batch);

  /* Collapse first (the class animates), then mask from the model. */
  paths.forEach(function (p) {
    S.pendingDelete.add(p);
    S.collapsing.add(p);
  });
  S.selected.clear();
  S.anchor = null;
  var restoreTotal = S.total;
  S.total = Math.max(0, S.total - paths.length);
  setSelectMode(false);
  renderGrid();
  later(function () {
    batch.paths.forEach(function (p) { S.collapsing.delete(p); });
    renderGrid();
  }, 200);

  var deadline = Date.now() + UNDO_MS;
  var undone = false;
  /* One wording from the first frame to the last; it opened on "6 seconds"
     and turned into "6s" half a second later. */
  function countdown(secs) {
    return 'Undo within ' + secs + ' s — the files are removed when this closes.';
  }

  function restore() {
    undone = true;
    if (!S) return;
    S.deleteBatches.delete(batch);
    batch.paths.forEach(function (p) { S.pendingDelete.delete(p); S.collapsing.delete(p); });
    S.total = restoreTotal;
    renderGrid();
    S.els.live.textContent = plural(paths.length, 'clip') + ' restored';
  }

  var t = toast(plural(paths.length, 'clip') + ' deleted', {
    kind: 'danger',
    detail: countdown(Math.round(UNDO_MS / 1000)),
    timeout: UNDO_MS,
    undo: {
      label: 'Undo',
      onUndo: restore,
      onExpire: function () {
        if (undone) return;
        commitDelete(batch, restoreTotal);
      }
    }
  });

  /* A visible deadline, counted down in the toast's own detail line. */
  var tick = window.setInterval(function () {
    var left = Math.max(0, Math.ceil((deadline - Date.now()) / 1000));
    if (left <= 0 || undone) { window.clearInterval(tick); return; }
    t.update({ detail: countdown(left) });
  }, 500);
  S.intervals.push(tick);
}

function commitDelete(batch, restoreTotal) {
  var paths = batch.paths.slice();
  api.bulkDelete(paths, {}).then(function (res) {
    /* The server answers per clip, and may refuse some: one that is being
       analysed, one that is already gone. Only what it really deleted leaves
       the grid. Every requested card used to be dropped whatever it said. */
    var results = (res && res.results) || [];
    /* "File not found" is not a refusal: the clip is gone, which is what was
       asked for (the post-processor's own cleanup got there first). */
    var refused = results.filter(function (r) {
      return r && !r.success && r.message !== 'File not found';
    });
    var refusedPaths = refused.map(function (r) { return r.path; });
    var deleted = paths.filter(function (p) { return refusedPaths.indexOf(p) < 0; });
    if (deleted.length) toast.success(plural(deleted.length, 'clip') + ' removed from disk');
    if (refused.length) {
      toast.error('Could not delete ' + plural(refused.length, 'clip'), {
        detail: String(refused[0].message || 'The server refused').replace(/[.!?]?$/, '.') + ' They are back in the grid.'
      });
    }
    if (!S) return;
    S.deleteBatches.delete(batch);
    /* Success: drop them from the model for good. Refused ones come back. */
    S.clips = S.clips.filter(function (c) { return deleted.indexOf(c.path) < 0; });
    if (S.day.clips) {
      S.day.clips = S.day.clips.filter(function (c) { return deleted.indexOf(c.path) < 0; });
    }
    paths.forEach(function (p) { S.pendingDelete.delete(p); S.collapsing.delete(p); });
    if (refused.length && typeof restoreTotal === 'number') S.total = restoreTotal - deleted.length;
    S.offset = S.clips.length;
    renderGrid();
    if (S.view === 'month') refreshMonth();
  }).catch(function (err) {
    /* Failure returns every card to its exact position. */
    if (S) {
      S.deleteBatches.delete(batch);
      paths.forEach(function (p) { S.pendingDelete.delete(p); S.collapsing.delete(p); });
      S.total = restoreTotal;
      renderGrid();
    }
    /* Not "the server refused": with no answer at all it never saw them.
       Not reportError either: this Retry needs no screen, and the clips
       are still on disk after the screen has gone. */
    toast.error('Could not delete ' + plural(paths.length, 'clip'), {
      detail: api.describe(err),
      retry: function () { commitDelete(batch, restoreTotal); }
    });
  });
}

function reanalyzeSelection() {
  var paths = [];
  S.selected.forEach(function (p) { paths.push(p); });
  if (!paths.length) return;
  var done = 0, failed = 0, firstError = null;
  var t = toast.progress('Reanalyzing ' + plural(paths.length, 'clip'), {
    timeout: 0, detail: '0 of ' + paths.length + ' done'
  });
  setSelectMode(false);

  /* POST /recordings/reprocess answers once the analysis is finished, so
     every clip counted here has been reanalyzed, not queued: the toasts
     used to say "queued for SpeciesNet", and "the rest were queued" even
     when every clip had failed. */
  function step(i) {
    if (i >= paths.length) {
      t.close();
      if (failed) {
        toast.error('Could not reanalyze ' + plural(failed, 'clip'), {
          detail: api.describe(firstError) +
            (done ? ' The other ' + done + (done === 1 ? ' was' : ' were') + ' reanalyzed.' : '')
        });
      } else {
        toast.success(plural(done, 'clip') + ' reanalyzed');
      }
      /* The requests run to the end whether or not this screen is still
         up; only the refresh needs a grid. */
      if (alive()) later(function () { refreshGrid(); }, 1500);
      return;
    }
    api.reprocess(paths[i], null, {}).then(function () { done++; }, function (err) {
      failed++;
      if (!firstError) firstError = err;
    }).then(function () {
      t.update({ detail: (done + failed) + ' of ' + paths.length + ' done' });
      step(i + 1);
    });
  }
  step(0);
}

/* CSS.escape is not on the iOS 15 floor for every engine we care about. */
function cssEscape(value) {
  return String(value).replace(/["\\]/g, '\\$&');
}

/* ============================================================================
   QUICK PLAY
   ========================================================================= */

function quickPlay(path) {
  var clip = null;
  for (var i = 0; i < S.clips.length; i++) if (S.clips[i].path === path) clip = S.clips[i];
  if (!clip && S.day.clips) {
    for (var j = 0; j < S.day.clips.length; j++) if (S.day.clips[j].path === path) clip = S.day.clips[j];
  }
  if (!clip) return;

  var video = h('video.player__video', {
    src: api.clipUrl(clip.path),
    controls: true,
    autoplay: true,
    playsInline: true,
    preload: 'metadata',
    poster: thumbUrl(clip) || null,
    style: { width: '100%', borderRadius: '8px', background: '#000' }
  });
  var notice = h('p.player__notice', { hidden: true });
  on(video, 'error', function () {
    notice.hidden = false;
    notice.textContent = 'This clip would not play. The file may still be being written.';
  });

  /* On to the animal, once the server says when it comes: every clip opens
     with ten seconds from before it. Not if it is in view by then, or the
     viewer has moved the clip about already. */
  var moved = false;
  var start = 0;
  function skipLead() {
    if (moved || !isFinite(video.duration) || video.currentTime >= start) return;
    moved = true;
    video.currentTime = start;
  }
  on(video, 'loadedmetadata', skipLead);
  on(video, 'seeking', function () { moved = true; });
  api.clip(clip.path).then(function (detail) {
    start = firstSighting(detail.thumbnails);
    skipLead();
  }).catch(function () { /* it plays from the beginning */ });

  var title = joinMeta(clipName(clip), clockTime(clip.time),
    dayLabel(clip.date).full);

  var handle = dialog({
    role: 'dialog',
    title: title,
    width: 860,
    content: h('div.stack', video, notice),
    actions: [
      { label: 'Open clip detail', variant: 'primary', value: 'open', focus: true },
      { label: 'Close', variant: 'secondary', value: null }
    ]
  });
  S.dialogs.push(handle);
  handle.result.then(function (value) {
    try { video.pause(); video.removeAttribute('src'); video.load(); } catch (e) {}
    if (S) {
      var k = S.dialogs.indexOf(handle);
      if (k >= 0) S.dialogs.splice(k, 1);
    }
    if (value === 'open') router.go('/clips/' + api.encodePath(clip.path), archiveQuery());
  });
}

/* ============================================================================
   FILTER UI — the rail on desktop, a sheet on mobile. One builder.
   ========================================================================= */

function chipButton(spec) {
  var btn = h('button.chip', {
    type: 'button',
    'aria-pressed': spec.active ? 'true' : 'false',
    'data-value': spec.value
  });
  if (spec.dotClass) btn.appendChild(h('span.chip__dot', { 'class': spec.dotClass }));
  btn.appendChild(h('span', { text: spec.label }));
  if (spec.count !== undefined && spec.count !== null) {
    btn.appendChild(h('span.chip__count', { text: grouped(spec.count) }));
  }
  on(btn, 'click', spec.onClick);
  return btn;
}

function facetRows(list, selected) {
  var counts = {};
  (list || []).forEach(function (f) { counts[f.value] = f.count; });
  var rows = (list || []).map(function (f) {
    return { value: f.value, count: f.count, name: f.name, location: f.location };
  });
  /* A selected value the current universe no longer contains still needs its
     chip, or the user cannot switch it off. */
  (selected || []).forEach(function (v) {
    if (counts[v] === undefined) rows.push({ value: v, count: null });
  });
  return rows;
}

/** The species chips by kind of animal, the rarest kind first and each kind's
    own names together; what could not be told goes last. By count alone the
    one Blue Jay was the last of thirty chips. */
function rarestFirst(list) {
  var place = {};
  S.animals.forEach(function (a, i) { place[a.value] = i; });
  var size = {};
  (list || []).forEach(function (f) { size[f.kind] = Math.max(size[f.kind] || 0, f.count); });
  function rank(f) { return place[f.kind] === undefined ? S.animals.length : place[f.kind]; }
  return (list || []).slice().sort(function (a, b) {
    return rank(a) - rank(b) || (size[a.kind] || 0) - (size[b.kind] || 0) ||
      b.count - a.count || a.value.localeCompare(b.value);
  });
}

/**
 * mode.live === true  -> every change goes straight to the URL (desktop rail)
 * mode.live === false -> changes mutate a draft; the caller applies on Show
 */
function buildFilterFields(mode) {
  var draft = mode.live ? null : withFilters(S.filters, {
    cameras: S.filters.cameras.slice(),
    locations: S.filters.locations.slice(),
    species: S.filters.species.slice()
  });
  function current() { return mode.live ? S.filters : draft; }
  function commit(next, opts) {
    if (mode.live) applyFilters(next, opts || { replace: false });
    else {
      Object.assign(draft, next);
      if (mode.onDraft) mode.onDraft(draft);
      paint();
    }
  }
  function patch(part, opts) {
    var c = current();
    commit(withFilters({
      cameras: c.cameras.slice(), locations: c.locations.slice(), species: c.species.slice(),
      kinds: c.kinds.slice(), unusual: c.unusual, hide: c.hide.slice(),
      from: c.from, to: c.to, q: c.q, sort: c.sort
    }, part), opts);
  }

  var wrap = h('div.rail__fields');

  /* --- search: in the sheet only. On a desktop the top bar has the field,
     and the rail drew a second one beside it for the same thing. --- */
  var searchInput = h('input.search__input', {
    type: 'search', autocomplete: 'off', spellcheck: 'false',
    placeholder: 'Species, camera or location',
    value: current().q
  });
  searchInput.setAttribute('aria-label', 'Search this archive');
  var searchClear = h('button.search__clear', { type: 'button', 'aria-label': 'Clear the search' },
    icon('x', { size: 'sm' }));
  var searchField = h('div.search.search--rail',
    h('span.search__icon', icon('search', { size: 'sm' })),
    searchInput, searchClear);
  var searchTimer = null;
  on(searchInput, 'input', function () {
    searchField.classList.toggle('search--filled', !!searchInput.value);
    if (searchTimer) window.clearTimeout(searchTimer);
    searchTimer = window.setTimeout(function () {
      patch({ q: searchInput.value.trim() }, { replace: true });
    }, 280);
  });
  track(function () { if (searchTimer) window.clearTimeout(searchTimer); });
  on(searchClear, 'click', function () {
    searchInput.value = '';
    searchField.classList.remove('search--filled');
    patch({ q: '' });
    searchInput.focus();
  });
  if (!mode.live) wrap.appendChild(h('div.rail__section', h('div.rail__label', 'Search'), searchField));

  /* --- when --- */
  var rangeRow = h('div.chip-row.chip-row--wrap', { role: 'group', 'aria-label': 'Quick date ranges' });
  var fromInput = h('input.input', { type: 'date', value: current().from, 'aria-label': 'From date' });
  var toInput = h('input.input', { type: 'date', value: current().to, 'aria-label': 'To date' });
  /* iPhone Safari draws an empty date input as a blank box (desktop browsers
     draw mm/dd/yyyy), so each field says "Any date" itself and carries a
     calendar icon. Painted from the input's value wherever that changes. */
  function dateBox(input) {
    return h('span.datefield', input,
      h('span.datefield__hint', { 'aria-hidden': 'true' }, 'Any date'),
      h('span.datefield__icon', { 'aria-hidden': 'true' }, icon('calendar', { size: 'sm' })));
  }
  var fromBox = dateBox(fromInput);
  var toBox = dateBox(toInput);
  function paintDates() {
    fromBox.classList.toggle('datefield--empty', !fromInput.value);
    toBox.classList.toggle('datefield--empty', !toInput.value);
  }
  paintDates();
  on(fromInput, 'input', paintDates);
  on(toInput, 'input', paintDates);
  on(fromInput, 'change', function () { paintDates(); patch({ from: fromInput.value }); });
  on(toInput, 'change', function () { paintDates(); patch({ to: toInput.value }); });
  var whenSection = h('div.rail__section',
    h('div.rail__label', 'When'),
    rangeRow,
    h('div.row.row--dates',
      h('label.field', h('span.field__label', 'From'), fromBox),
      h('label.field', h('span.field__label', 'To'), toBox)));
  /* --- location: every camera, standing under the place it was configured
     with. The location chip is the parent of a tree: it is on when every
     camera there is on, and the URL then names the location itself, so a
     camera added there later joins the filter on its own. --- */
  var locLabel = h('div.rail__label', 'Location');
  var locHost = h('div.locgroups', { role: 'group', 'aria-label': 'Location and cameras' });
  wrap.appendChild(h('div.rail__section', locLabel, locHost));

  /** The universe's cameras grouped by location. A selected location that no
      camera in the universe carries keeps a chip, or it could not be switched
      off. Named places A-Z; cameras with no location last, so they never read
      as a place called nothing. */
  function locationGroups(c) {
    var groups = {};
    var order = [];
    facetRows(S.universe.cameras, c.cameras).forEach(function (r) {
      var meta = r.name !== undefined ? r : camMeta(r.value);
      var loc = meta.location || '';
      if (!groups[loc]) { groups[loc] = { key: 'g' + loc, location: loc, cameras: [], count: 0 }; order.push(loc); }
      groups[loc].cameras.push({ value: r.value, count: r.count, name: meta.name || r.value });
      if (r.count !== null) groups[loc].count += r.count;
    });
    c.locations.forEach(function (loc) {
      if (!groups[loc]) { groups[loc] = { key: 'g' + loc, location: loc, cameras: [], count: null }; order.push(loc); }
    });
    order.sort(function (a, b) {
      if (!a !== !b) return a ? -1 : 1;
      return a.localeCompare(b);
    });
    return order.map(function (loc) {
      groups[loc].cameras.sort(function (a, b) {
        return a.name.localeCompare(b.name) || a.value.localeCompare(b.value);
      });
      return groups[loc];
    });
  }

  function groupIds(g) { return g.cameras.map(function (x) { return x.value; }); }

  /** 'true' when the location is on, as itself or as every camera there;
      'mixed' when only some of its cameras are on. */
  function locState(g, c) {
    if (c.locations.indexOf(g.location) >= 0) return 'true';
    var ids = groupIds(g);
    var on = ids.filter(function (id) { return c.cameras.indexOf(id) >= 0; }).length;
    if (ids.length && on === ids.length) return 'true';
    return on ? 'mixed' : 'false';
  }

  function toggleLocation(g) {
    var c = current();
    var ids = groupIds(g);
    var locs = c.locations.filter(function (l) { return l !== g.location; });
    var cams = c.cameras.filter(function (id) { return ids.indexOf(id) < 0; });
    if (locState(g, c) !== 'true') locs.push(g.location);
    patch({ cameras: cams, locations: locs });
  }

  function toggleCamera(g, id) {
    var c = current();
    var ids = groupIds(g);
    var locs = c.locations.slice();
    var cams = c.cameras.slice();
    var at = g.location ? locs.indexOf(g.location) : -1;
    if (at >= 0) {
      /* On through its location: switching it off keeps the others there,
         now listed singly. */
      locs.splice(at, 1);
      ids.forEach(function (m) { if (m !== id && cams.indexOf(m) < 0) cams.push(m); });
    } else if (cams.indexOf(id) >= 0) {
      cams.splice(cams.indexOf(id), 1);
    } else {
      cams.push(id);
      /* Every camera at a place, on singly, is the place itself. */
      if (g.location && ids.every(function (m) { return cams.indexOf(m) >= 0; })) {
        cams = cams.filter(function (m) { return ids.indexOf(m) < 0; });
        locs.push(g.location);
      }
    }
    patch({ cameras: cams, locations: locs });
  }

  function paintLocations(c) {
    var groups = locationGroups(c);
    var named = 0;
    groups.forEach(function (g) { if (g.location) named++; });
    /* With no location configured anywhere this is the plain camera list. */
    locLabel.textContent = named ? 'Location' : 'Cameras';

    keyedList(locHost, groups, {
      key: function (g) { return g.key; },
      create: function (g) {
        var el = h('div.locgroup');
        var head;
        if (g.location) {
          head = chipButton({
            value: g.location, label: g.location, count: g.count, active: false,
            onClick: function () { toggleLocation(el._group); }
          });
          head.classList.add('chip--location');
        } else {
          head = h('span.locgroup__none', { text: 'No location' });
        }
        var cams = h('div.chip-row.chip-row--wrap.locgroup__cams', { role: 'group' });
        el.appendChild(head);
        el.appendChild(cams);
        el._parts = { head: head, cams: cams };
        return el;
      },
      update: function (el, g) {
        el._group = g;
        var p = el._parts;
        var cc = current();
        if (g.location) {
          p.head.setAttribute('aria-pressed', locState(g, cc));
          p.head.setAttribute('aria-label', g.location + ', every camera there');
          var cnt = p.head.querySelector('.chip__count');
          if (cnt) cnt.textContent = g.count === null ? '0' : grouped(g.count);
        } else {
          p.head.hidden = !named;
        }
        el.classList.toggle('locgroup--flat', !g.location && !named);
        p.cams.setAttribute('aria-label', g.location ? 'Cameras at ' + g.location : 'Cameras with no location');

        keyedList(p.cams, g.cameras, {
          key: function (f) { return 'c' + f.value; },
          create: function (f) {
            var chip = chipButton({
              value: f.value, label: f.name, count: f.count, active: false,
              onClick: function () { toggleCamera(el._group, f.value); }
            });
            chip._label = chip.querySelector('span:not(.chip__count)');
            chip._sub = h('span.chip__sub');
            chip.insertBefore(chip._sub, chip.querySelector('.chip__count'));
            return chip;
          },
          update: function (chip, f) {
            var on = cc.cameras.indexOf(f.value) >= 0 ||
              (!!g.location && cc.locations.indexOf(g.location) >= 0);
            chip.setAttribute('aria-pressed', on ? 'true' : 'false');
            chip.setAttribute('aria-label', f.name === f.value ? f.value : f.name + ', ' + f.value);
            if (chip._label) chip._label.textContent = f.name;
            /* The id only where the name does not settle it: cameras stand
               under their place, and the id cut "Jess Dahua Back Yard" to
               "J…" beside it. */
            var twins = g.cameras.filter(function (x) { return x.name === f.name; }).length > 1;
            chip._sub.textContent = twins ? f.value : '';
            chip._sub.hidden = !twins;
            var cnt = chip.querySelector('.chip__count');
            if (cnt) cnt.textContent = f.count === null ? '0' : grouped(f.count);
          }
        });
      }
    });
  }

  /* --- species: the animals recorded where the location points. The note
     under the label names the place, so a list that shrank says why. --- */
  var spNote = h('p.rail__note');
  spNote.hidden = true;
  var spRow = h('div.chip-row.chip-row--wrap', { role: 'group', 'aria-label': 'Species' });
  wrap.appendChild(h('div.rail__section', h('div.rail__label', 'Species'), spNote, spRow));

  /* The rail's species are the universe's, which loadUniverse counts for the
     applied filters. The sheet's draft can point at other cameras before
     Show is pressed, so the sheet asks for the species there itself.
     `here` is false only when that answer failed: the chips are then the
     applied filters' and the note must not name the draft's place. */
  var asked = { key: null, answered: null, species: null, ctl: null };
  var closed = false;
  function speciesFor(c) {
    var key = JSON.stringify(speciesFacetQuery(c));
    if (mode.live || key === S.universeKey) {
      return { list: S.universe.species, pending: key !== S.universeKey, here: true };
    }
    if (asked.answered === key) {
      return { list: asked.species || S.universe.species, pending: false, here: !!asked.species };
    }
    if (asked.key !== key) askSpecies(c, key);
    return { list: asked.species || S.universe.species, pending: true, here: true };
  }
  function askSpecies(c, key) {
    if (asked.ctl) { try { asked.ctl.abort(); } catch (e) {} }
    var ctl = typeof AbortController === 'function' ? new AbortController() : null;
    asked.key = key;
    asked.ctl = ctl;
    api.recordings(speciesFacetQuery(c), { signal: ctl ? ctl.signal : undefined })
      .then(function (data) {
        if (!alive() || closed || asked.key !== key) return;
        asked.answered = key;
        asked.species = (data.facets || emptyFacets()).species || [];
        paint();
      }).catch(function (err) {
        if (!alive() || closed || api.isAbort(err) || asked.key !== key) return;
        /* Not worth a toast: the chips stay as they were and still work. */
        asked.answered = key;
        asked.species = null;
        paint();
      });
  }

  wrap.appendChild(whenSection);

  function paint() {
    var c = current();

    if (document.activeElement !== searchInput) searchInput.value = c.q;
    searchField.classList.toggle('search--filled', !!c.q);
    if (document.activeElement !== fromInput) fromInput.value = c.from;
    if (document.activeElement !== toInput) toInput.value = c.to;
    paintDates();

    keyedList(rangeRow, RANGES, {
      key: function (r) { return 'r' + r.value; },
      create: function (r) {
        return chipButton({
          value: r.value, label: r.label, active: false,
          onClick: function () {
            if (!r.value) patch({ from: '', to: '' });
            else patch({ from: shiftDays(parseInt(r.value, 10)), to: todayKey() });
          }
        });
      },
      update: function (el, r) {
        var active = r.value
          ? (c.from === shiftDays(parseInt(r.value, 10)) && (c.to === todayKey() || !c.to))
          : (!c.from && !c.to);
        el.setAttribute('aria-pressed', active ? 'true' : 'false');
      }
    });

    paintLocations(c);

    /* Picked from the previous list and not seen here, a species keeps its
       chip at 0 (facetRows), or it could not be switched off. */
    var sp = speciesFor(c);
    var place = hasScope(c) && sp.here ? scopePlace(c) : '';
    var none = !sp.pending && !(sp.list || []).length;
    spNote.hidden = !place;
    spNote.textContent = !place ? '' : (none ? 'No animals recorded ' : 'Seen ') + place;
    spRow.setAttribute('aria-label', place ? 'Species seen ' + place : 'Species');
    spRow.setAttribute('aria-busy', sp.pending ? 'true' : 'false');

    var offered = (sp.list || []).filter(function (f) {
      return !f.same_as || c.species.indexOf(f.value) >= 0;
    });
    keyedList(spRow, facetRows(rarestFirst(offered), c.species), {
      key: function (f) { return 's' + f.value; },
      create: function (f) {
        return chipButton({
          value: f.value, label: f.value, count: f.count === null ? 0 : f.count,
          dotClass: speciesClass(f.value),
          active: current().species.indexOf(f.value) >= 0,
          onClick: function () {
            var list = current().species.slice();
            var i = list.indexOf(f.value);
            if (i >= 0) list.splice(i, 1); else list.push(f.value);
            patch({ species: list });
          }
        });
      },
      update: function (el, f) {
        el.setAttribute('aria-pressed', current().species.indexOf(f.value) >= 0 ? 'true' : 'false');
        var cnt = el.querySelector('.chip__count');
        if (cnt) cnt.textContent = f.count === null ? '0' : grouped(f.count);
        var dot = el.querySelector('.chip__dot');
        if (dot) dot.className = 'chip__dot ' + speciesClass(f.value);
      }
    });
  }

  paint();
  return {
    el: wrap, paint: paint, draft: draft,
    focus: function () { searchInput.focus(); },
    /* The sheet's own species request must not paint a closed sheet. */
    destroy: function () {
      closed = true;
      if (asked.ctl) { try { asked.ctl.abort(); } catch (e) {} }
    }
  };
}

function renderFilterUI() {
  if (S.railFields) S.railFields.paint();
  renderActiveChips();
}

function renderActiveChips() {
  var f = S.filters;
  var chips = [];
  f.locations.forEach(function (v) { chips.push({ key: 'l' + v, label: v, kind: 'location', value: v }); });
  f.cameras.forEach(function (v) { chips.push({ key: 'c' + v, label: camText(v), kind: 'camera', value: v }); });
  f.species.forEach(function (v) { chips.push({ key: 's' + v, label: v, kind: 'species', value: v, dot: speciesClass(v) }); });
  if (f.from || f.to) {
    chips.push({ key: 'date', kind: 'date',
      label: f.from && f.to && f.from === f.to ? longDate(f.from)
        : (f.from ? 'From ' + f.from : '') + (f.to ? (f.from ? ' to ' : 'Up to ') + f.to : '') });
  }
  if (f.q) chips.push({ key: 'q', kind: 'q', label: '“' + f.q + '”' });

  S.els.chipRow.hidden = !chips.length;
  var items = chips.slice();
  if (chips.length) items.push({ key: '__clear__', kind: 'clear', label: 'Clear all' });

  keyedList(S.els.chipRow, items, {
    key: function (c) { return c.key; },
    create: function (c) {
      if (c.kind === 'clear') {
        var clearChip = h('button.chip.chip--clear', { type: 'button' },
          h('span', { text: 'Clear all' }));
        on(clearChip, 'click', function () { applyFilters(emptyFilters(S.filters.sort)); });
        return clearChip;
      }
      var chip = h('button.chip.chip--tonal', { type: 'button' });
      if (c.dot) chip.appendChild(h('span.chip__dot', { 'class': c.dot }));
      chip.appendChild(h('span', { text: c.label }));
      chip.appendChild(h('span.chip__x', icon('x', { size: 'sm' })));
      chip.setAttribute('aria-label', 'Remove filter ' + c.label);
      on(chip, 'click', function () {
        var f2 = S.filters;
        function without(list) { return list.filter(function (v) { return v !== c.value; }); }
        if (c.kind === 'camera') applyFilters(withFilters(f2, { cameras: without(f2.cameras) }));
        else if (c.kind === 'location') applyFilters(withFilters(f2, { locations: without(f2.locations) }));
        else if (c.kind === 'species') applyFilters(withFilters(f2, { species: without(f2.species) }));
        else if (c.kind === 'date') applyFilters(withFilters(f2, { from: '', to: '' }));
        else if (c.kind === 'q') applyFilters(withFilters(f2, { q: '' }));
      });
      return chip;
    },
    update: function (el, c) {
      var label = el.querySelector('span:not(.chip__dot):not(.chip__x)');
      if (label) label.textContent = c.label;
    }
  });
}

function openFilterSheet() {
  var built = null;
  var handle = sheet({
    title: 'Filters',
    snap: 'full',
    content: function (body) {
      built = buildFilterFields({ live: false, onDraft: function () { updateFoot(); } });
      body.appendChild(built.el);
    },
    onClose: function () {
      if (built) built.destroy();
      stopCounting();
      /* unmount closes every sheet and the close animation outlives it. */
      if (!S) return;
      var i = S.sheets.indexOf(handle);
      if (i >= 0) S.sheets.splice(i, 1);
    }
  });
  S.sheets.push(handle);

  var showBtn = h('button.btn.btn--primary.btn--block.sheet__apply', { type: 'button' },
    h('span.btn__label', 'Show clips'));
  var resetBtn = h('button.btn.btn--ghost.sheet__reset', { type: 'button' },
    h('span.btn__label', 'Reset'));
  var foot = h('div.sheet__foot.sheet__foot--filter', resetBtn, showBtn);
  handle.el.appendChild(foot);

  /* What Show will show, counted for the draft as it stands. */
  var label = showBtn.querySelector('.btn__label');
  var asking = null, timer = null;
  function stopCounting() {
    if (timer) window.clearTimeout(timer);
    timer = null;
    if (asking) asking.abort();
    asking = null;
  }
  function say(total) {
    label.textContent = total ? 'Show ' + grouped(total) + (total === 1 ? ' clip' : ' clips')
      : 'No clips match';
  }
  function updateFoot() {
    stopCounting();
    if (!built) return;
    /* What is on screen already is counted already. */
    if (sameFilters(built.draft, S.filters) && !S.loading) { say(S.total); return; }
    timer = window.setTimeout(function () {
      if (!alive()) return;
      var mine = asking = new AbortController();
      api.recordings(apiQuery(built.draft, { limit: 1, offset: 0 }), { signal: mine.signal })
        .then(function (data) { if (asking === mine) say(data.total); },
          function () { if (asking === mine) label.textContent = 'Show clips'; });
    }, 150);
  }

  updateFoot();

  on(showBtn, 'click', function () {
    if (built) applyFilters(built.draft);
    handle.close(null);
  });
  on(resetBtn, 'click', function () {
    applyFilters(emptyFilters(S.filters.sort));
    handle.close(null);
  });
}

/* ============================================================================
   MONTH
   ========================================================================= */

function monthYearsFromCalendar() {
  /* KEYS ARE STRINGS IN DESCENDING INSERTION ORDER — never sorted numerically
     and never assumed ascending. Order is preserved exactly as delivered. */
  var out = [];
  var years = (S.calendar && S.calendar.years) || {};
  for (var y in years) {
    if (!Object.prototype.hasOwnProperty.call(years, y)) continue;
    var months = [];
    var mObj = years[y].months || {};
    for (var m in mObj) {
      if (!Object.prototype.hasOwnProperty.call(mObj, m)) continue;
      months.push({ key: m, month: parseInt(m, 10), total: mObj[m].total || 0, days: mObj[m].days || {} });
    }
    out.push({ key: y, year: parseInt(y, 10), total: years[y].total || 0, months: months });
  }
  return out;
}

function calendarMonthData(year, month) {
  var years = (S.calendar && S.calendar.years) || {};
  var y = years[String(year)];
  if (!y || !y.months) return null;
  var m = y.months[String(month)];
  return m || null;
}

function loadCalendar(force) {
  if (S.calendarLoading || (S.calendar && !force)) return;
  S.calendarLoading = true;
  var signal = abortRequest('calendar');
  api.calendar({ signal: signal }).then(function (data) {
    if (!alive()) return;
    S.calendarLoading = false;
    S.calendar = data;
    if (S.view === 'month') renderMonth();
  }).catch(function (err) {
    if (!alive()) return;
    S.calendarLoading = false;
    if (api.isAbort(err)) return;
    /* The figures it was meant to renew are still up, and the month request
       that goes with it reports the failure. */
    if (S.calendar) return;
    S.calendarError = err;
    if (S.view === 'month') renderMonth();
    reportError('Could not load the calendar', err, function () { S.calendarError = null; loadCalendar(); });
  });
}

/**
 * The calendar endpoint takes no filters, so filtered cell counts are derived
 * from the month's own clips. "18 clips" therefore always means 18 MATCHING
 * clips, which is what the month view promises.
 *
 * `quiet` renews a month already on screen without blanking it.
 */
function loadMonth(quiet) {
  if (!alive()) return;
  var b = monthBounds(S.year, S.month);
  var token = S.year + '-' + S.month + '|' + JSON.stringify(S.filters);
  /* Another month, or the same one under other filters: not to be shown. */
  if (S.monthToken !== token) { S.monthClips = null; S.monthTruncated = false; }
  quiet = !!(quiet && S.monthClips);
  S.monthToken = token;
  S.monthLoading = !quiet;
  S.monthError = null;
  renderMonth();

  var signal = abortRequest('month');
  var f = S.filters;
  var q = apiQuery(withFilters(f, {
    sort: 'oldest',
    from: f.from && f.from > b.from ? f.from : b.from,
    to: f.to && f.to < b.to ? f.to : b.to
  }), { limit: MAX_PAGE });

  /* Unfiltered, the calendar has every day's count and one page is enough
     for the pictures. Filtered, only the clips themselves can be counted, so
     a busy month takes more than one. */
  function page(got) {
    return api.recordings(Object.assign({}, q, { offset: got.length }), { signal: signal })
      .then(function (data) {
        if (!alive()) return null;
        var add = data.clips || [];
        var clips = got.concat(add);
        if (data.has_more && add.length && filtersActive(f) &&
            clips.length < MAX_PAGE * MONTH_PAGES) return page(clips);
        return { clips: clips, truncated: !!data.has_more };
      });
  }

  page([]).then(function (month) {
    if (!alive() || !month) return;
    S.monthLoading = false;
    S.monthClips = month.clips;
    S.monthTruncated = month.truncated;
    renderMonth();
  }).catch(function (err) {
    if (!alive() || api.isAbort(err)) return;
    if (quiet) {
      if (api.isDisconnected(err)) return;
      toast.error('Could not refresh this month', { detail: api.describe(err), timeout: 6000 });
      return;
    }
    S.monthLoading = false;
    S.monthError = err;
    renderMonth();
    reportError('Could not load this month', err, function () { loadMonth(); });
  });
}

/** The month, its calendar and the open day again, in place: on coming back
    to the view or the tab, and after a delete. */
function refreshMonth() {
  loadCalendar(true);
  loadMonth(true);
  if (S.day.clips) loadDay(S.day.date, true);
}

function monthDayIndex() {
  var index = {};
  unmasked(S.monthClips || []).forEach(function (c) {
    var key = c.date;
    if (!index[key]) index[key] = { count: 0, unusual: [], thumbs: [] };
    var slot = index[key];
    slot.count++;
    if (c.unusual && slot.unusual.indexOf(c.species) < 0) slot.unusual.push(c.species);
    /* The unusual ones first: a day's four pictures were its first four
       clips, which are dogs. */
    var t = thumbUrl(c);
    if (t && c.unusual) slot.thumbs.unshift(t);
    else if (t) slot.thumbs.push(t);
  });
  return index;
}

function ordinal(n) {
  var teen = n % 100 >= 11 && n % 100 <= 13;
  return n + (teen ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' })[n % 10] || 'th');
}

function renderMonth() {
  var host = S.els.monthHost;
  if (!S.els.calendar) return;

  var cal = S.els.calendar;
  var index = monthDayIndex();
  var unfiltered = calendarMonthData(S.year, S.month);
  var filtered = filtersActive(S.filters);
  /* Without every clip of the month in hand, a day counted from the clips is
     short; the calendar has them all, but knows nothing of filters. */
  var days = !filtered && unfiltered && unfiltered.days && (S.monthTruncated || !S.monthClips)
    ? unfiltered.days : null;

  /* --- head --- */
  S.els.monthBtn.textContent = monthLabel(S.year, S.month);

  /* --- summary --- */
  var total = 0, busiest = null, busiestCount = 0, unusualDays = 0;
  function tally(key, count, unusual) {
    total += count;
    if ((unusual || []).length) unusualDays++;
    if (count > busiestCount) { busiestCount = count; busiest = key; }
  }
  if (days) {
    for (var n in days) {
      if (!Object.prototype.hasOwnProperty.call(days, n)) continue;
      tally(keyFromDate(new Date(S.year, S.month - 1, parseInt(n, 10))),
        days[n].count || 0, days[n].unusual);
    }
  } else {
    for (var k in index) {
      if (!Object.prototype.hasOwnProperty.call(index, k)) continue;
      tally(k, index[k].count, index[k].unusual);
    }
  }
  S.els.monthStats.textContent = S.monthLoading ? 'Counting this month…'
    : grouped(total) + (total === 1 ? ' clip' : ' clips') + (filtered ? ' match' : '') +
      (unusualDays ? ', something unusual on ' + plural(unusualDays, 'day') : '') +
      (busiest ? '. Busiest: ' + longDate(busiest).replace(/,.*/, '') + ' the ' +
        ordinal(dateFromKey(busiest).getDate()) + ', ' + plural(busiestCount, 'clip') + '.' : '.') +
      (S.monthTruncated && !days ? ' Only the first ' + S.monthClips.length + ' are counted.' : '');

  /* --- grid --- */
  var first = new Date(S.year, S.month - 1, 1);
  var lead = first.getDay();
  var daysInMonth = new Date(S.year, S.month, 0).getDate();
  var today = todayKey();
  var cells = [];
  for (var b = 0; b < lead; b++) cells.push({ key: 'blank-' + b, blank: true });
  for (var d = 1; d <= daysInMonth; d++) {
    var key = keyFromDate(new Date(S.year, S.month - 1, d));
    var slot = index[key];
    var base = days ? days[String(d)] : null;
    cells.push({
      key: key, day: d, date: key,
      count: days ? (base ? base.count : 0) : (slot ? slot.count : 0),
      unusual: base ? (base.unusual || []) : (slot ? slot.unusual : []),
      thumbs: slot ? slot.thumbs.slice(0, 4) : [],
      future: key > today,
      loading: S.monthLoading
    });
  }

  keyedList(cal.grid, cells, {
    key: function (c) { return c.key; },
    create: function (c) {
      if (c.blank) return h('div.calendar__cell.calendar__cell--empty', { 'aria-hidden': 'true' });
      var cell = h('button.calendar__cell', {
        type: 'button', 'data-date': c.date, tabIndex: -1
      },
        h('span.calendar__num', { text: String(c.day) }),
        h('span.calendar__count'),
        h('span.calendar__unusual'),
        h('span.calendar__strip'));
      return cell;
    },
    update: function (cell, c) {
      if (c.blank) return;
      var num = cell.querySelector('.calendar__num');
      var count = cell.querySelector('.calendar__count');
      var seen = cell.querySelector('.calendar__unusual');
      var strip = cell.querySelector('.calendar__strip');
      num.textContent = String(c.day);
      cell.classList.toggle('calendar__cell--skel', !!c.loading);
      cell.classList.toggle('calendar__cell--empty', !c.count && !c.loading);
      count.textContent = c.loading ? '' : (c.count ? String(c.count) : '');
      cell.setAttribute('aria-disabled', c.future ? 'true' : 'false');
      if (c.date === today) cell.setAttribute('aria-current', 'date');
      else cell.removeAttribute('aria-current');
      cell.setAttribute('aria-pressed', S.day.date === c.date ? 'true' : 'false');
      cell.classList.toggle('calendar__cell--unusual', !!c.unusual.length && !c.loading);
      seen.textContent = c.loading || !c.unusual.length ? ''
        : c.unusual[0] + (c.unusual.length > 1 ? ' +' + (c.unusual.length - 1) : '');
      cell.setAttribute('aria-label', longDate(c.date) + ', ' +
        (c.count ? plural(c.count, 'clip') : 'no clips') +
        (c.unusual.length ? ', unusual: ' + c.unusual.join(', ') : ''));
      cell.tabIndex = (S.monthFocus === c.date) ? 0 : -1;

      keyedList(strip, c.thumbs.map(function (u, i) { return { u: u, i: i }; }), {
        key: function (x) { return 't' + x.i; },
        create: function (x) {
          return h('span.frame.frame--sm',
            h('img.frame__img', { src: x.u, alt: '', loading: 'lazy', decoding: 'async' }));
        },
        update: function (el, x) {
          var img = el.querySelector('img');
          if (img && img.getAttribute('src') !== x.u) img.setAttribute('src', x.u);
        }
      });
    }
  });

  /* Keep a focusable cell even after a month change, and carry the keyboard
     caret across the month boundary it just crossed. */
  var focusable = cal.grid.querySelector('.calendar__cell[tabindex="0"]');
  if (!focusable) {
    var candidate = cal.grid.querySelector('.calendar__cell');
    if (candidate) { candidate.tabIndex = 0; S.monthFocus = candidate.getAttribute('data-date'); }
  }
  if (S.pendingMonthFocus) {
    var want = cal.grid.querySelector('.calendar__cell[data-date="' + cssEscape(S.pendingMonthFocus) + '"]');
    S.pendingMonthFocus = null;
    if (want) { want.tabIndex = 0; want.focus(); }
  }

  /* --- empty month --- */
  var noCells = !S.monthLoading && (!total || (!!S.monthError && !S.monthClips));
  S.els.monthEmpty.hidden = !noCells;
  if (noCells) {
    clear(S.els.monthEmpty).appendChild(S.monthError
      ? emptyState({
        error: true, icon: 'alert',
        title: 'This month did not load',
        body: api.describe(S.monthError),
        endpoint: '/api/recordings',
        actions: [{ label: 'Retry', variant: 'primary', onClick: function () { loadMonth(); } }]
      })
      : emptyState({
        icon: 'calendar',
        title: 'No clips in ' + monthLabel(S.year, S.month),
        body: filtered
          ? filterSentence(S.filters) + ' Another month may still match.'
          : 'Nothing was recorded in this month.',
        cause: filtered ? staleCause(S.filters) || undefined : undefined,
        actions: filtered ? [
          chosenFilters(S.filters)
            ? { label: 'Clear filters', variant: 'primary',
                onClick: function () { applyFilters(emptyFilters(S.filters.sort)); } }
            : { label: 'Show hidden animals', variant: 'primary', onClick: function () { setHidden([]); } },
          { label: 'Previous month', onClick: function () { stepMonth(-1); } }
        ] : [
          { label: 'Previous month', variant: 'primary', onClick: function () { stepMonth(-1); } }
        ]
      }));
  } else {
    clear(S.els.monthEmpty);
  }

  renderDayPanel();
  renderCount();
  if (host) host.hidden = S.view !== 'month';
}

function stepMonth(delta) {
  var m = S.month + delta;
  var y = S.year;
  while (m < 1) { m += 12; y--; }
  while (m > 12) { m -= 12; y++; }
  router.setQuery({ year: String(y), month: String(m) });
}

function openMonthPicker(anchor) {
  var years = monthYearsFromCalendar();
  var items = [];
  if (!years.length) {
    items.push({ label: 'The calendar has not loaded yet', disabled: true });
  }
  years.forEach(function (y) {
    items.push({ group: y.key + ' · ' + plural(y.total, 'clip') });
    y.months.forEach(function (m) {
      items.push({
        label: monthLabel(y.year, m.month) + ' · ' + plural(m.total, 'clip'),
        checked: y.year === S.year && m.month === S.month,
        onSelect: function () {
          router.setQuery({ year: String(y.year), month: String(m.month) });
        }
      });
    });
  });
  menu(anchor, items, { label: 'Jump to a month' });
}

/* --- the day panel ------------------------------------------------------- */

function openDay(date) {
  router.setQuery({ date: date });
}

function closeDay() {
  if (!S || S.unmounting) return;
  router.setQuery({ date: null });
}

/** No day open, and no answer for one still on its way: it used to land
    after the sheet was dismissed and open it again. */
function resetDay() {
  abortRequest('day');
  S.day = { date: '', clips: null, loading: false, error: null };
}

/** `quiet` renews the day already open without blanking it. */
function loadDay(date, quiet) {
  if (!date) { resetDay(); return; }
  if (!quiet) {
    if (S.day.date === date && (S.day.clips || S.day.loading)) return;
    S.day = { date: date, clips: null, loading: true, error: null };
    renderDayPanel();
  }

  var signal = abortRequest('day');
  var f = S.filters;
  var q = {};
  /* The server matches one value per key and species as a substring, so a
     multi-select is narrowed here rather than half-applied there. A clip
     carries its family's name as species_group when its own is closer, and
     the family's chip finds it, as in /api/recordings. */
  if (f.cameras.length === 1 && !f.locations.length) q.camera = f.cameras[0];
  if (f.species.length === 1) q.species = f.species[0];
  if (f.kinds.length) q.kind = f.kinds.join(',');
  if (f.unusual) q.unusual = '1';
  if (f.hide.length) q.hide = f.hide.join(',');

  api.day(date, q, { signal: signal }).then(function (data) {
    if (!alive() || S.day.date !== date) return;
    var clips = (data.clips || []).map(function (c) { return normaliseDayClip(c, date); });
    /* THE FIX: the old UI ignored the active filters here, so filtering to
       Deer and opening a day showed everything. */
    clips = clips.filter(function (c) {
      if (!inScope(f, c.camera)) return false;
      if (f.species.length && f.species.indexOf(c.species) < 0 &&
          f.species.indexOf(c.species_group) < 0) return false;
      if (f.q) {
        var meta = camMeta(c.camera);
        var hay = [c.species, c.camera, c.filename, meta.name, meta.location, c.species_group]
          .join(' ').toLowerCase();
        if (hay.indexOf(f.q.toLowerCase()) < 0) return false;
      }
      return true;
    });
    S.day = { date: date, clips: clips, loading: false, error: null, summary: data.summary || null };
    renderDayPanel();
  }).catch(function (err) {
    if (!alive() || api.isAbort(err) || S.day.date !== date) return;
    if (quiet) return;             /* the month request with it reports this */
    S.day = { date: date, clips: null, loading: false, error: err };
    renderDayPanel();
    reportError('Could not load ' + longDate(date), err, function () {
      resetDay();
      loadDay(date);
    });
  });
}

function buildDayPanel() {
  var title = h('h2.daypanel__title');
  var count = h('span.daypanel__count', { 'aria-live': 'polite' });
  var closeBtn = h('button.icon-btn', { type: 'button', 'aria-label': 'Close the day panel' },
    icon('x', { size: 'sm' }));
  var body = h('div.daypanel__body');
  var openGrid = h('button.btn.btn--primary.btn--block', { type: 'button' },
    h('span.btn__label', 'Open this day in Grid'));
  var foot = h('div.daypanel__foot', openGrid);
  var panel = h('aside.daypanel', { role: 'region', 'aria-label': 'Clips for the selected day' },
    h('div.daypanel__head', title, count, closeBtn), body, foot);

  wireCards(panel);
  track(on(closeBtn, 'click', closeDay));
  track(on(openGrid, 'click', function () {
    var date = S.day.date;
    if (!date) return;
    router.setQuery({ view: null, date: null, from: date, to: date });
  }));

  panel._parts = { title: title, count: count, body: body, foot: foot };
  return panel;
}

function renderDayPanelInto(panel) {
  var p = panel._parts;
  var d = S.day;
  var clips = d.clips ? unmasked(d.clips) : null;
  p.title.textContent = d.date ? longDate(d.date) : 'No day selected';
  p.count.textContent = d.loading ? '…' : (clips ? plural(clips.length, 'clip') : '');
  p.foot.hidden = !d.date;

  if (d.loading) {
    var stubs = [];
    for (var i = 0; i < 4; i++) stubs.push({ key: 'ds' + i });
    var skelList = p.body.querySelector('.clipgrid');
    if (!skelList) { clear(p.body); skelList = h('ul.clipgrid.clipgrid--compact', { role: 'list' }); p.body.appendChild(skelList); }
    keyedList(skelList, stubs, { key: function (s) { return s.key; }, create: buildSkeletonCard });
    return;
  }

  if (d.error) {
    clear(p.body).appendChild(emptyState({
      error: true, icon: 'alert',
      title: 'That day did not load',
      body: api.describe(d.error),
      endpoint: '/api/recordings/day/' + d.date,
      actions: [{ label: 'Retry', variant: 'primary', onClick: function () {
        var date = d.date; resetDay(); loadDay(date);
      } }]
    }));
    return;
  }

  if (!clips || !clips.length) {
    clear(p.body).appendChild(emptyState({
      icon: 'filter',
      title: 'Nothing on this day matches',
      body: filtersActive(S.filters)
        ? filterSentence(S.filters) + ' The day itself may still hold clips.'
        : 'No clip was recorded on ' + (d.date ? longDate(d.date) : 'this day') + '.',
      actions: chosenFilters(S.filters) ? [{
        label: 'Clear filters', variant: 'primary',
        onClick: function () { applyFilters(emptyFilters(S.filters.sort)); }
      }] : S.filters.hide.length ? [{
        label: 'Show hidden animals', variant: 'primary', onClick: function () { setHidden([]); }
      }] : []
    }));
    return;
  }

  var list = p.body.querySelector('.clipgrid');
  if (!list) {
    clear(p.body);
    list = h('ul.clipgrid.clipgrid--compact', { role: 'list' });
    p.body.appendChild(list);
  }
  list.className = 'clipgrid clipgrid--compact' + (S.selectMode ? ' clipgrid--select' : '');
  keyedList(list, clips, {
    key: function (c) { return c.path; },
    create: buildCard,
    update: updateCard
  });
}

function renderDayPanel() {
  if (!S.day.date) {
    if (S.els.dayPanel && S.els.dayPanel.parentNode) S.els.dayPanel.parentNode.removeChild(S.els.dayPanel);
    if (S.daySheet) { var sh = S.daySheet; S.daySheet = null; S.sheetPanel = null; sh.close(null); }
    return;
  }

  if (isDesktop()) {
    /* The viewport grew past the breakpoint with the sheet open: retire the
       sheet and carry the same day over to the drawer. */
    if (S.daySheet) { var sh2 = S.daySheet; S.daySheet = null; S.sheetPanel = null; sh2.close(null); }
    if (!S.els.dayPanel) S.els.dayPanel = buildDayPanel();
    if (S.els.dayPanel.parentNode !== S.els.monthRow) S.els.monthRow.appendChild(S.els.dayPanel);
    renderDayPanelInto(S.els.dayPanel);
    return;
  }

  if (S.els.dayPanel && S.els.dayPanel.parentNode) {
    S.els.dayPanel.parentNode.removeChild(S.els.dayPanel);
  }
  if (!S.daySheet) {
    var panel = buildDayPanel();
    S.sheetPanel = panel;
    var handle = sheet({
      title: longDate(S.day.date),
      snap: 'half',
      content: function (body) { body.appendChild(panel); },
      onClose: function () {
        if (!S || S.unmounting) return;
        var i = S.sheets.indexOf(handle);
        if (i >= 0) S.sheets.splice(i, 1);
        /* Only a dismissal by the user (swipe, scrim, Escape) closes the day.
           When the view retired this sheet itself — the day moved to the
           desktop drawer — S.daySheet no longer points here, and the route
           must be left alone or the drawer would close on arrival. */
        if (S.daySheet !== handle) return;
        S.daySheet = null;
        S.sheetPanel = null;
        if (S.day.date) closeDay();
      }
    });
    S.daySheet = handle;
    S.sheets.push(handle);
  }
  if (S.sheetPanel) renderDayPanelInto(S.sheetPanel);
}

/* --- month keyboard grid ------------------------------------------------- */

function moveMonthFocus(delta, unit) {
  var current = S.monthFocus ? dateFromKey(S.monthFocus) : new Date(S.year, S.month - 1, 1);
  if (!current) current = new Date(S.year, S.month - 1, 1);
  var next = new Date(current.getTime());
  if (unit === 'day') next.setDate(next.getDate() + delta);
  else if (unit === 'week') next.setDate(next.getDate() + delta * 7);
  else if (unit === 'month') next.setMonth(next.getMonth() + delta);
  else if (unit === 'year') next.setFullYear(next.getFullYear() + delta);

  var key = keyFromDate(next);
  S.monthFocus = key;
  if (next.getFullYear() !== S.year || next.getMonth() + 1 !== S.month) {
    S.pendingMonthFocus = key;
    router.setQuery({ year: String(next.getFullYear()), month: String(next.getMonth() + 1) });
    return;
  }
  renderMonth();
  var cell = S.els.calendar.grid.querySelector('.calendar__cell[data-date="' + cssEscape(key) + '"]');
  if (cell) cell.focus();
}

function monthKeydown(ev) {
  var map = {
    ArrowLeft: [-1, 'day'], ArrowRight: [1, 'day'],
    ArrowUp: [-1, 'week'], ArrowDown: [1, 'week']
  };
  if (map[ev.key]) {
    ev.preventDefault();
    moveMonthFocus(map[ev.key][0], map[ev.key][1]);
    return;
  }
  if (ev.key === 'PageUp' || ev.key === 'PageDown') {
    ev.preventDefault();
    var dir = ev.key === 'PageUp' ? -1 : 1;
    moveMonthFocus(dir, ev.shiftKey ? 'year' : 'month');
    return;
  }
  if (ev.key === 'Home' || ev.key === 'End') {
    ev.preventDefault();
    var cur = S.monthFocus ? dateFromKey(S.monthFocus) : new Date(S.year, S.month - 1, 1);
    var dow = cur.getDay();
    moveMonthFocus(ev.key === 'Home' ? -dow : (6 - dow), 'day');
  }
}

/* ============================================================================
   GRID KEYBOARD
   ========================================================================= */

function gridColumns() {
  var list = S.els.groups.querySelector('.clipgrid');
  if (!list) return 1;
  var cols = window.getComputedStyle(list).getPropertyValue('grid-template-columns');
  var n = String(cols).trim().split(/\s+/).filter(function (x) { return !!x; }).length;
  return Math.max(1, n);
}

function focusCard(path) {
  S.focusKey = path;
  renderGrid();
  var link = S.els.groups.querySelector('.clip__open[data-path="' + cssEscape(path) + '"]');
  if (link) { link.tabIndex = 0; link.focus(); }
}

function gridKeydown(ev) {
  var clips = visibleClips();
  if (!clips.length) return;
  var idx = -1;
  for (var i = 0; i < clips.length; i++) if (clips[i].path === S.focusKey) idx = i;
  if (idx < 0) idx = 0;

  var cols = gridColumns();
  var next = null;

  if (ev.key === 'ArrowRight') next = idx + 1;
  else if (ev.key === 'ArrowLeft') next = idx - 1;
  else if (ev.key === 'ArrowDown') next = idx + cols;
  else if (ev.key === 'ArrowUp') next = idx - cols;
  else if (ev.key === 'PageDown') next = idx + cols * 3;
  else if (ev.key === 'PageUp') next = idx - cols * 3;
  else if (ev.key === 'Home') next = 0;
  else if (ev.key === 'End') next = clips.length - 1;
  else if (ev.key === ' ' || ev.key === 'Spacebar') {
    ev.preventDefault();
    toggleSelection(clips[idx].path, ev.shiftKey);
    return;
  } else if (ev.key === 'Escape' && S.selectMode) {
    ev.preventDefault();
    setSelectMode(false);
    return;
  } else if ((ev.metaKey || ev.ctrlKey) && (ev.key === 'a' || ev.key === 'A')) {
    ev.preventDefault();
    if (!S.selectMode) setSelectMode(true);
    clips.forEach(function (c) { S.selected.add(c.path); });
    renderGrid();
    return;
  } else {
    return;
  }

  ev.preventDefault();
  next = Math.max(0, Math.min(clips.length - 1, next));
  if (ev.shiftKey && (ev.key.indexOf('Arrow') === 0)) {
    if (!S.selectMode) setSelectMode(true);
    if (!S.anchor) S.anchor = clips[idx].path;
    S.selected.add(clips[idx].path);
    S.selected.add(clips[next].path);
  }
  focusCard(clips[next].path);
  if (next >= clips.length - cols && S.hasMore) loadMore();
}

/* ============================================================================
   CHROME ACTIONS
   ========================================================================= */

function renderChromeActions() {
  var filterBtn = S.els.filterBtn;
  var activeCount = S.filters.cameras.length + S.filters.locations.length +
    S.filters.species.length + (S.filters.from || S.filters.to ? 1 : 0) + (S.filters.q ? 1 : 0);
  var badge = filterBtn.querySelector('.btn__count');
  if (activeCount) {
    if (!badge) { badge = h('span.btn__count'); filterBtn.appendChild(badge); }
    badge.textContent = String(activeCount);
    filterBtn.setAttribute('aria-label', 'Filters, ' + activeCount + ' active');
  } else {
    if (badge) badge.remove();
    filterBtn.setAttribute('aria-label', 'Filters');
  }
  clear(S.els.selectBtn).appendChild(h('span.btn__label', {
    text: S.selectMode ? 'Cancel' : 'Select'
  }));
  S.els.selectBtn.setAttribute('aria-pressed', S.selectMode ? 'true' : 'false');
  renderCount();
}

/* ============================================================================
   THE ANIMALS — what has been here, rarest first
   A picture of every kind of animal among the clips, above the clips
   themselves. The archive is nine tenths dogs, squirrels, deer and rabbits:
   sorted by how many there are, the way every list here used to be, the one
   coyote came last, below the fold of the filter rail.
   ========================================================================= */

function takeAnimals(data) {
  if (Array.isArray(data.animals)) S.animals = data.animals;
  if (data.unusual) S.unusual = data.unusual;
}

/** Remembered on this device, then applied like any filter. */
function setHidden(kinds) {
  writeLocal(HIDE_KEY, kinds);
  applyFilters(withFilters(S.filters, {
    hide: kinds,
    kinds: S.filters.kinds.filter(function (k) { return kinds.indexOf(k) < 0; })
  }));
}

function openHideMenu(anchor) {
  var f = S.filters;
  var items = [{ group: 'Leave out of Recordings' }];
  var listed = {};
  /* The commonest first here: those are the ones anyone wants gone. */
  S.animals.slice().sort(function (a, b) { return b.count - a.count; }).forEach(function (a) {
    listed[a.value] = true;
    items.push(row(a.value, a.count));
  });
  f.hide.forEach(function (k) { if (!listed[k]) items.push(row(k, 0)); });
  if (items.length === 1) items.push({ label: 'Nothing recorded yet', disabled: true });
  function row(kind, count) {
    return { label: kind, hint: grouped(count), keep: true, checked: f.hide.indexOf(kind) >= 0,
      onSelect: function () {
        if (!alive()) return;
        var now = S.filters.hide.slice();
        var at = now.indexOf(kind);
        if (at >= 0) now.splice(at, 1); else now.push(kind);
        setHidden(now);
      } };
  }
  menu(anchor, items, { label: 'Animals to leave out', align: 'right' });
}

/** One animal at a time: a tap on another moves to it, a second tap on the
    same one goes back to everything. */
function pickAnimal(value) {
  var f = S.filters;
  if (value === UNUSUAL) {
    applyFilters(withFilters(f, { unusual: !f.unusual, kinds: [], species: [] }));
    return;
  }
  var only = f.kinds.length === 1 && f.kinds[0] === value;
  applyFilters(withFilters(f, { unusual: false, kinds: only ? [] : [value], species: [] }));
}

function renderAnimals() {
  var host = S.els.animals;
  if (!host) return;
  var f = S.filters;
  var tiles = [];
  if (S.unusual.count || f.unusual) {
    tiles.push({ value: UNUSUAL, name: 'Unusual', count: S.unusual.count,
      pictures: S.unusual.thumbnails || [], on: f.unusual });
  }
  var listed = {};
  S.animals.forEach(function (a) {
    listed[a.value] = true;
    if (f.hide.indexOf(a.value) >= 0 && f.kinds.indexOf(a.value) < 0) return;
    tiles.push({ value: a.value, name: a.value, count: a.count,
      pictures: a.thumbnail ? [a.thumbnail] : [], on: f.kinds.indexOf(a.value) >= 0 });
  });
  /* Picked, and not among these clips: its tile stays, or it could not be
     switched off. */
  f.kinds.forEach(function (k) {
    if (!listed[k]) tiles.push({ value: k, name: k, count: 0, pictures: [], on: true });
  });
  /* One kind of animal is nothing to choose between. */
  host.hidden = tiles.length < 2 && !f.kinds.length && !f.unusual;

  keyedList(host, tiles, {
    key: function (t) { return t.value; },
    create: function (t) {
      var btn = h('button.animal', { type: 'button', 'data-animal': t.value });
      btn._parts = { pic: h('span.animal__pic', { 'aria-hidden': 'true' }),
        name: h('span.animal__name', { text: t.name }), count: h('span.animal__count') };
      btn.appendChild(btn._parts.pic);
      btn.appendChild(btn._parts.name);
      btn.appendChild(btn._parts.count);
      var li = h('li.animals__item', { 'class': t.value === UNUSUAL ? 'animals__item--unusual' : null }, btn);
      li._btn = btn;
      return li;
    },
    update: function (li, t) {
      var btn = li._btn, p = btn._parts;
      btn.setAttribute('aria-pressed', t.on ? 'true' : 'false');
      btn.setAttribute('aria-label', t.name + ', ' + plural(t.count, 'clip'));
      p.count.textContent = grouped(t.count);
      p.pic.classList.toggle('animal__pic--four', t.pictures.length > 1);
      p.pic.classList.toggle('animal__pic--none', !t.pictures.length);
      keyedList(p.pic, t.pictures.slice(0, 4).map(function (u, i) { return { u: u, i: i }; }), {
        key: function (x) { return 'p' + x.i; },
        create: function (x) { return h('img', { src: x.u, alt: '', decoding: 'async' }); },
        update: function (img, x) { if (img.getAttribute('src') !== x.u) img.setAttribute('src', x.u); }
      });
    }
  });

  /* The picked tile is brought into view once per choice: a link to the dogs
     opens with their tile far off to the right. */
  var picked = f.unusual ? UNUSUAL : f.kinds[0] || '';
  if (picked !== S.animalShown && tiles.length) {
    S.animalShown = picked;
    var on_ = host.querySelector('.animal[aria-pressed="true"]');
    if (on_ && host.scrollWidth > host.clientWidth) {
      var li = on_.parentNode;
      host.scrollLeft = li.offsetLeft - (host.clientWidth - li.offsetWidth) / 2;
    }
  }

  var n = f.hide.length;
  clear(S.els.hideBtn).appendChild(h('span.btn__label', 'Hide'));
  if (n) S.els.hideBtn.appendChild(h('span.btn__count', { text: String(n) }));
  S.els.hideBtn.appendChild(icon('chevron-down', { size: 'sm', 'class': 'btn__icon' }));
  S.els.hideBtn.setAttribute('aria-label', n ? 'Hidden animals: ' + f.hide.join(', ') : 'Hide animals');
  S.els.hideBtn.classList.toggle('btn--on', !!n);
}

/* ============================================================================
   VIEW SWITCHING
   ========================================================================= */

function renderMode() {
  var isMonth = S.view === 'month';
  S.els.gridHost.hidden = isMonth;
  S.els.monthHost.hidden = !isMonth;
  S.els.segGrid.setAttribute('aria-pressed', isMonth ? 'false' : 'true');
  S.els.segMonth.setAttribute('aria-pressed', isMonth ? 'true' : 'false');
  S.els.sortBtn.hidden = isMonth;
  clear(S.els.sortBtn).appendChild(h('span.btn__label', { text: sortLabel(S.filters.sort) }));
  S.els.sortBtn.appendChild(icon('chevron-down', { size: 'sm', 'class': 'btn__icon' }));
  S.els.sortBtn.setAttribute('aria-label', 'Order: ' + sortLabel(S.filters.sort));
  S.els.count.hidden = isMonth;            /* the month has a count of its own */
}

function sortLabel(value) {
  for (var i = 0; i < SORTS.length; i++) if (SORTS[i].value === value) return SORTS[i].brief;
  return 'Newest';
}

function openSortMenu(anchor) {
  menu(anchor, SORTS.map(function (s) {
    return {
      label: s.label,
      checked: S.filters.sort === s.value,
      onSelect: function () { router.setQuery({ sort: s.value === 'newest' ? null : s.value }); }
    };
  }).concat([
    { separator: true },
    { label: 'Smaller cards', keep: true, checked: S.density === 'compact',
      onSelect: function () { router.setQuery({ density: S.density === 'compact' ? null : 'compact' }); } }
  ]), { label: 'Order and size' });
}

/* ============================================================================
   MOUNT
   ========================================================================= */

function buildShell(root) {
  var live = h('p.visually-hidden', { 'aria-live': 'polite', 'aria-atomic': 'true' });

  var segGrid = h('button.seg__btn', { type: 'button', 'aria-pressed': 'true' },
    icon('grid', { size: 'sm' }), h('span', 'Grid'));
  var segMonth = h('button.seg__btn', { type: 'button', 'aria-pressed': 'false' },
    icon('calendar', { size: 'sm' }), h('span', 'Month'));
  var seg = h('div.seg', { role: 'group', 'aria-label': 'Archive layout' }, segGrid, segMonth);

  var sortBtn = h('button.btn.btn--secondary.btn--sm', { type: 'button', 'aria-haspopup': 'menu' },
    h('span.btn__label', 'Newest'));
  var hideBtn = h('button.btn.btn--secondary.btn--sm', { type: 'button', 'aria-haspopup': 'menu' },
    h('span.btn__label', 'Hide'));
  var count = h('span.count', { 'aria-live': 'polite' });
  var toolbar = h('div.row.rec-toolbar', seg, count, h('span.spacer'), sortBtn, hideBtn);

  var animals = h('ul.animals', { role: 'list', 'aria-label': 'Animals, rarest first' });
  animals.hidden = true;

  var chipRow = h('div.chip-row.chip-row--wrap', { role: 'group', 'aria-label': 'Active filters' });
  chipRow.hidden = true;

  var groups = h('div', { id: 'at-rec-groups' });
  var emptyHost = h('div');
  var more = h('button.btn.btn--secondary.btn--block', { type: 'button' },
    h('span.btn__label', 'Load more'));
  var sentinel = h('div', { 'aria-hidden': 'true', style: { height: '1px' } });
  var gridHost = h('div.stack', groups, emptyHost, sentinel, more);

  var monthPrev = h('button.calendar__nav', { type: 'button', 'aria-label': 'Previous month' },
    icon('chevron-left', { size: 'sm' }));
  var monthNext = h('button.calendar__nav', { type: 'button', 'aria-label': 'Next month' },
    icon('chevron-right', { size: 'sm' }));
  var monthBtn = h('button.calendar__month', { type: 'button', 'aria-haspopup': 'menu' }, 'Month');
  var dow = h('div.calendar__dow', { 'aria-hidden': 'true' });
  DAY_NAMES_SHORT.forEach(function (d) { dow.appendChild(h('span', { text: d })); });
  var grid = h('div.calendar__grid', { role: 'group', 'aria-label': 'Days of the month' });
  var monthStats = h('p.t-sm.t-3', { 'aria-live': 'polite' });
  var monthEmpty = h('div');
  monthEmpty.hidden = true;
  var calendar = h('div.calendar',
    h('div.calendar__head', monthPrev, monthBtn, monthNext),
    monthStats, dow, grid, monthEmpty);
  var monthRow = h('div', { style: { display: 'flex', gap: '16px', alignItems: 'stretch' } },
    h('div', { style: { flex: '1 1 auto', minWidth: '0' } }, calendar));
  var monthHost = h('div.stack', monthRow);
  monthHost.hidden = true;

  root.appendChild(h('h1.visually-hidden', { tabIndex: -1 }, 'Recordings'));
  root.appendChild(live);
  root.appendChild(h('div.stack', toolbar, animals, chipRow, gridHost, monthHost));

  S.els.live = live;
  S.els.seg = seg;
  S.els.segGrid = segGrid;
  S.els.segMonth = segMonth;
  S.els.sortBtn = sortBtn;
  S.els.hideBtn = hideBtn;
  S.els.animals = animals;
  S.els.count = count;
  S.els.chipRow = chipRow;
  S.els.groups = groups;
  S.els.emptyHost = emptyHost;
  S.els.more = more;
  S.els.sentinel = sentinel;
  S.els.gridHost = gridHost;
  S.els.monthHost = monthHost;
  S.els.monthRow = monthRow;
  S.els.monthStats = monthStats;
  S.els.monthEmpty = monthEmpty;
  S.els.monthBtn = monthBtn;
  S.els.calendar = { grid: grid, prev: monthPrev, next: monthNext, btn: monthBtn };
}

function wireShell() {
  var els = S.els;

  track(on(els.segGrid, 'click', function () { router.setQuery({ view: null, date: null }); }));
  track(on(els.segMonth, 'click', function () { router.setQuery({ view: 'month' }); }));
  track(on(els.sortBtn, 'click', function () { openSortMenu(els.sortBtn); }));
  track(on(els.hideBtn, 'click', function () { openHideMenu(els.hideBtn); }));
  track(delegate(els.animals, 'click', '.animal', function (ev, btn) {
    pickAnimal(btn.getAttribute('data-animal'));
  }));
  track(on(els.more, 'click', loadMore));

  track(on(els.calendar.prev, 'click', function () { stepMonth(-1); }));
  track(on(els.calendar.next, 'click', function () { stepMonth(1); }));
  track(on(els.monthBtn, 'click', function () { openMonthPicker(els.monthBtn); }));
  track(delegate(els.calendar.grid, 'click', '.calendar__cell', function (ev, cell) {
    var date = cell.getAttribute('data-date');
    if (!date) return;
    S.monthFocus = date;
    openDay(date);
  }));
  track(on(els.calendar.grid, 'keydown', monthKeydown));
  track(delegate(els.calendar.grid, 'focusin', '.calendar__cell', function (ev, cell) {
    var d = cell.getAttribute('data-date');
    if (d) S.monthFocus = d;
  }));

  wireCards(els.groups);

  track(delegate(els.groups, 'click', '.dayhead__toggle', function (ev, btn) {
    var key = btn.getAttribute('data-day');
    if (S.collapsed.has(key)) S.collapsed.delete(key);
    else S.collapsed.add(key);
    renderGrid();
  }));

  track(delegate(els.groups, 'focusin', '.clip__open', function (ev, link) {
    var p = link.getAttribute('data-path');
    if (p) S.focusKey = p;
  }));

  track(on(els.groups, 'keydown', gridKeydown));

  /* Long-press: 500 ms enters selection mode and takes the pressed card. */
  track(delegate(els.groups, 'pointerdown', '.clip', function (ev, card) {
    if (ev.button !== undefined && ev.button !== 0) return;
    var link = card.querySelector('.clip__open');
    if (!link) return;
    var path = link.getAttribute('data-path');
    S.pressX = ev.clientX; S.pressY = ev.clientY;
    if (S.pressTimer) window.clearTimeout(S.pressTimer);
    S.pressTimer = window.setTimeout(function () {
      S.pressTimer = null;
      S.suppressClick = true;
      if (navigator.vibrate) { try { navigator.vibrate(10); } catch (e) {} }
      if (!S.selectMode) setSelectMode(true);
      toggleSelection(path, false);
    }, LONG_PRESS_MS);
  }));
  function cancelPress(ev) {
    if (!S.pressTimer) return;
    if (ev && ev.clientX !== undefined &&
        Math.abs(ev.clientX - S.pressX) < 10 && Math.abs(ev.clientY - S.pressY) < 10 &&
        ev.type === 'pointermove') return;
    window.clearTimeout(S.pressTimer);
    S.pressTimer = null;
  }
  track(on(els.groups, 'pointerup', cancelPress));
  track(on(els.groups, 'pointercancel', cancelPress));
  track(on(els.groups, 'pointermove', cancelPress));
  track(on(window, 'scroll', function () { cancelPress(null); }, { passive: true }));

  /* The cards name their cameras from this list, which may land after them. */
  var named = '';
  track(store.select('cameras', function (state) {
    if (!alive()) return;
    var names = JSON.stringify((state.cameras || []).map(function (c) { return [c.id, c.name, c.location]; }));
    if (names === named) return;
    named = names;
    renderGrid();
    renderActiveChips();
  }));

  /* A clip deleted from its own page leaves the list now, comes back on
     Undo, and once it is off the disk the counts are fetched again. */
  track(store.select('deletingClips', function (state) {
    if (!alive()) return;
    var gone = S.clips.some(function (c) { return state.deletingClips[c.path] === 'gone'; });
    renderGrid();
    if (gone) refreshGrid();
    if (S.view === 'month') { if (gone) refreshMonth(); else renderMonth(); }
  }));
}

/** What a card does, in the grid or in the day panel: one delegated handler
    per event, on the list itself. On <body> they ran after the app's own
    link handler, which had already opened the clip being selected. */
function wireCards(root) {
  /* The click to swallow is the long press's own. iOS never sends one, so
     without this the next tap on a card was the one that went missing. */
  track(on(root, 'pointerdown', function () { S.suppressClick = false; }));

  track(delegate(root, 'click', '.clip__open', function (ev, link) {
    var path = link.getAttribute('data-path');
    if (S.suppressClick) { ev.preventDefault(); S.suppressClick = false; return; }
    if (S.selectMode) { ev.preventDefault(); toggleSelection(path, ev.shiftKey); return; }
    if (ev.shiftKey) { ev.preventDefault(); toggleSelection(path, false); return; }
    S.focusKey = path;   /* cmd-click and middle-click fall through to the browser */
  }));

  track(delegate(root, 'change', '.clip__check', function (ev, box) {
    var path = box.getAttribute('data-path');
    if (box.checked) { S.selected.add(path); S.anchor = path; }
    else S.selected.delete(path);
    renderGrid();
  }));

  track(delegate(root, 'click', '[data-play]', function (ev, btn) {
    ev.preventDefault();
    ev.stopPropagation();
    quickPlay(btn.getAttribute('data-play'));
  }));
}

function installObserver() {
  if (typeof IntersectionObserver !== 'function') return;
  S.io = new IntersectionObserver(function (entries) {
    for (var i = 0; i < entries.length; i++) {
      if (entries[i].isIntersecting) { loadMore(); return; }
    }
  }, { rootMargin: '800px 0px' });
  S.io.observe(S.els.sentinel);
}

function installVisibility() {
  track(on(document, 'visibilitychange', function () {
    var visible = document.visibilityState !== 'hidden';
    store.set({ visible: visible });
    if (visible) {
      startRefresh();
      refreshGrid();
      if (S.view === 'month') refreshMonth();
    } else {
      stopRefresh();
      /* No MJPEG lives in this view, but any <video> a quick-play opened is
         paused so a hidden tab is not decoding frames. */
      var vids = document.querySelectorAll('.dialog video');
      for (var i = 0; i < vids.length; i++) { try { vids[i].pause(); } catch (e) {} }
    }
  }));
}

function startRefresh() {
  stopRefresh();
  S.refreshTimer = window.setInterval(function () {
    if (S.view === 'grid') refreshGrid();
  }, REFRESH_MS);
  S.intervals.push(S.refreshTimer);
}

function stopRefresh() {
  if (S.refreshTimer) { window.clearInterval(S.refreshTimer); S.refreshTimer = null; }
}

function applyCtx(ctx, first) {
  var next = readState(ctx);
  var filtersChanged = first || !sameFilters(next.filters, S.filters);
  var viewChanged = first || next.view !== S.view;
  var monthChanged = first || next.year !== S.year || next.month !== S.month;
  var dateChanged = first || next.date !== S.date;

  S.ctx = ctx;
  S.filters = next.filters;
  S.view = next.view;
  S.density = next.density;
  S.year = next.year;
  S.month = next.month;
  S.date = next.date;

  if (filtersChanged) {
    S.selected.clear();
    S.anchor = null;
    /* The day panel is filtered too, so its payload is no longer valid. */
    resetDay();
  }

  renderMode();
  renderChromeActions();
  renderActiveChips();
  if (S.railFields) S.railFields.paint();

  if (S.view === 'grid') {
    if (filtersChanged) loadGrid(true);
    else if (viewChanged && !S.clips.length && !S.loading) loadGrid(true);
    else renderGrid();
  } else {
    loadCalendar();
    if (filtersChanged || monthChanged) loadMonth();
    /* Coming from the grid, where this month was never fetched, or was some
       time ago. The grid's own month and year say nothing changed. */
    else if (viewChanged) refreshMonth();
    else renderMonth();
    /* The grid model still backs the counts and the selection bar. */
    if (filtersChanged) loadGrid(true);
  }

  if (S.view !== 'month' || !S.date) {
    /* Leaving the month view (or the day) closes the panel and its sheet. */
    if (S.day.date) resetDay();
    renderDayPanel();
  } else if (dateChanged || filtersChanged) {
    loadDay(S.date);
  }
}

export const view = {
  mount: function (root, ctx) {
    S = {
      root: root,
      ctx: ctx,
      els: {},
      cleanups: [],
      timers: [],
      intervals: [],
      aborts: {},
      dialogs: [],
      sheets: [],
      daySheet: null,
      sheetPanel: null,
      io: null,
      refreshTimer: null,
      pressTimer: null,
      suppressClick: false,
      unmounting: false,
      pendingMonthFocus: null,

      filters: emptyFilters(),
      view: 'grid',
      density: 'comfortable',
      year: new Date().getFullYear(),
      month: new Date().getMonth() + 1,
      date: '',

      clips: [],
      total: 0,
      archiveTotal: 0,
      byMonth: false,     /* the matches are thin on the ground: a heading a month */
      animals: [],        /* every kind among the matches, rarest first (API animals) */
      unusual: { count: 0, thumbnails: [] },
      offset: 0,
      hasMore: false,
      loading: true,
      loadingMore: false,
      error: null,
      errorToast: null,           /* …the toast that says so */
      facets: emptyFacets(),
      universe: emptyFacets(),
      universeKey: null,          /* the species query the universe answers */

      collapsed: new Set(),
      collapsing: new Set(),
      selected: new Set(),
      pendingDelete: new Set(),
      deleteBatches: new Set(),   /* { paths } of each delete still in its undo window or in flight */
      selectMode: false,
      anchor: null,
      focusKey: null,

      calendar: null,
      calendarLoading: false,
      calendarError: null,
      monthClips: null,
      monthLoading: false,
      monthError: null,
      monthToken: '',
      monthTruncated: false,
      monthFocus: null,
      day: { date: '', clips: null, loading: false, error: null }
    };

    buildShell(root);

    /* Chrome: the mobile actions, the desktop rail, the selection bar. */
    var filterBtn = h('button.btn.btn--secondary.btn--sm', { type: 'button' },
      icon('filter', { size: 'sm', 'class': 'btn__icon' }),
      h('span.btn__label', 'Filters'));
    var selectBtn = h('button.btn.btn--ghost.btn--sm', { type: 'button', 'aria-pressed': 'false' },
      h('span.btn__label', 'Select'));
    S.els.filterBtn = filterBtn;
    S.els.selectBtn = selectBtn;
    S.chromeActions = [filterBtn, selectBtn];
    track(on(filterBtn, 'click', openFilterSheet));
    track(on(selectBtn, 'click', function () { setSelectMode(!S.selectMode); }));

    S.railFields = buildFilterFields({ live: true });
    S.els.rail = S.railFields.el;
    S.els.selbar = buildSelbar();

    wireShell();
    installObserver();
    installVisibility();
    startRefresh();

    /* The day panel is a right-hand drawer above 1024px and a bottom sheet
       below it, chosen when it renders. A viewport that crosses the line with
       a day open (an iPad rotating, a window widened, a pane sized after the
       page loaded) must render again, or the old surface lingers: a hidden
       sheet would keep its scrim and scroll lock and freeze the page. */
    if (window.matchMedia) {
      var mq = window.matchMedia(DESKTOP);
      var onMq = function () { if (S && !S.unmounting && S.day.date) renderDayPanel(); };
      if (mq.addEventListener) {
        mq.addEventListener('change', onMq);
        track(function () { mq.removeEventListener('change', onMq); });
      } else if (mq.addListener) {
        mq.addListener(onMq);
        track(function () { mq.removeListener(onMq); });
      }
    }

    applyCtx(ctx, true);
  },

  /** Same route, new query: re-read and diff. Scroll and focus survive. */
  update: function (ctx) {
    if (!S) return;
    applyCtx(ctx, false);
  },

  unmount: function () {
    if (!S) return;
    S.unmounting = true;

    /* An undo bar cannot outlive the screen that offered it: every pending
       deadline fires now, which commits the deferred deletes. */
    toast.flush();

    S.cleanups.forEach(function (off) { try { off(); } catch (e) {} });
    S.timers.forEach(function (id) { window.clearTimeout(id); });
    S.intervals.forEach(function (id) { if (id) window.clearInterval(id); });
    if (S.refreshTimer) window.clearInterval(S.refreshTimer);
    if (S.pressTimer) window.clearTimeout(S.pressTimer);
    if (S.io) { try { S.io.disconnect(); } catch (e) {} }

    for (var name in S.aborts) {
      if (!Object.prototype.hasOwnProperty.call(S.aborts, name)) continue;
      var c = S.aborts[name];
      if (c) { try { c.abort(); } catch (e2) {} }
    }

    S.dialogs.forEach(function (d) { try { d.close(null); } catch (e3) {} });
    S.sheets.forEach(function (s) { try { s.close(null); } catch (e4) {} });

    var vids = document.querySelectorAll('.dialog video, .sheet video');
    for (var i = 0; i < vids.length; i++) {
      try { vids[i].pause(); vids[i].removeAttribute('src'); vids[i].load(); } catch (e5) {}
    }

    if (S.root) clear(S.root);
    S = null;
  }
};
