/* ============================================================================
   views/find.js — Find: who was here. The headline is the filter ("Raccoons /
   last week / in the back", each part a choice), one sentence answers, and the
   pictures below are larger the rarer the visitor is.

   Everything shown comes from the URL and core/archive.js: `?q=` is a sentence
   as somebody typed it, `?who=&when=&hours=&where=` what was chosen by hand
   (core/ask.js). A tap changes the URL and `draw` makes the page match it, so
   Back, a reload and a shared link all take one path.

   S is null after unmount; anything that runs later has to look.
   ========================================================================= */

import { h, clear, on, delegate, keyedList } from '../core/dom.js';
import { icon } from '../core/icons.js';
import { router, buildQuery } from '../core/router.js';
import { store, clipKey } from '../core/store.js';
import { api } from '../core/api.js';
import { archive } from '../core/archive.js';
import { choose } from '../core/choose.js';
import { deleteClips, reanalyzeClips } from '../core/clips.js';
import {
  answer, arrange, dayChoices, fromQuery, headline, ideas, today, toQuery, whenChoices, whereChoices, whoChoices
} from '../core/ask.js';
import { capital, clockOf, count, dayShort, dayWord, inPlace, titleOf } from '../core/words.js';
import { DAY_NAMES_SHORT, MONTH_NAMES_SHORT } from '../core/format.js';

var FIRST = 49;                 /* one large picture and sixteen rows of three */
var MORE = 48;
var PRESS_MS = 500;

var S = null;
/* How far down the pictures went on the last page, so that Back from a visit
   finds as many again and Safari can scroll to where it was. */
var last = { url: '', shown: FIRST };

function link(text, act) {
  return h('button.link', { type: 'button', onClick: act }, h('span', { text: text }));
}

/* --------------------------------------------------------------------------
   THE PAGE
   ------------------------------------------------------------------------ */
function build(root) {
  var el = {};
  el.say = h('h1.big.find__say', { tabIndex: -1 });
  el.answer = h('p.answer', { 'aria-live': 'polite' });
  el.bandLight = h('i');
  el.band = h('div.band', { hidden: true, role: 'img' }, el.bandLight,
    h('p', { 'aria-hidden': 'true' }, ['noon', '6 PM', 'midnight', '6 AM', 'noon'].map(function (t) { return h('span', t); })));
  el.wall = h('div.wall');
  el.more = link('', function () { S.shown += MORE; drawWall(); });
  el.dogs = h('p');
  el.select = link('Select', function () { pick(true); });
  el.after = h('div.find__after', el.more, el.dogs, el.select);

  el.field = h('input#at-find', {
    type: 'search', enterkeyhint: 'search', autocomplete: 'off', autocapitalize: 'off', autocorrect: 'off',
    spellcheck: 'false', placeholder: 'Who are you looking for?', 'aria-label': 'Who are you looking for?'
  });
  el.clear = h('button', { type: 'button', hidden: true, onClick: function () { el.field.value = ''; typed(); el.field.focus(); } }, 'Clear');
  el.ideas = h('div.ask__ideas');
  el.label = h('label.ask__field', icon('search'), el.field, el.clear);
  el.ask = h('form.ask', { role: 'search' }, el.ideas, el.label);

  el.picked = h('p', { 'aria-live': 'polite' });
  el.drop = h('button.btn.btn--danger', { type: 'button', onClick: dropPicked }, 'Delete');
  el.again = h('button.btn.btn--secondary', { type: 'button', onClick: againPicked }, 'Reanalyze');
  el.pickbar = h('div.pickbar', { hidden: true, role: 'region', 'aria-label': 'Selected visits' }, el.picked,
    h('div.pickbar__acts', el.drop, el.again,
      h('button.btn.btn--secondary', { type: 'button', onClick: pickAll }, 'Select all'),
      h('button.btn.btn--secondary', { type: 'button', onClick: function () { pick(false); } }, 'Done')));

  root.appendChild(h('div.find', el.say, el.answer, el.band, el.wall, el.after, el.ask, el.pickbar));
  return el;
}

function part(p, act) {
  return h('button', { type: 'button', 'class': p.any ? 'is-any' : null, onClick: act, 'aria-haspopup': 'dialog' },
    h('span', { text: p.say }), h('i', { 'aria-hidden': 'true' }));
}

function draw() {
  var world = archive.world;
  var el = S.el;
  el.ask.hidden = !world || !!S.picked;
  el.pickbar.hidden = !S.picked;
  if (!world) {
    clear(el.say).appendChild(document.createTextNode('Find'));
    clear(el.answer);
    if (archive.error) {
      el.answer.appendChild(document.createTextNode('Could not get the visits. ' + api.describe(archive.error) + ' '));
      el.answer.appendChild(link('Try again', function () { archive.refresh(); }));
    } else el.answer.textContent = 'Getting the visits…';
    el.after.hidden = true;
    return;
  }
  var q = S.query.q || '';
  S.ask = fromQuery(S.query, world, S.typing);
  S.result = answer(S.ask, world);
  var wall = arrange(S.result, world);
  S.visits = wall.visits;
  S.sizes = wall.sizes;

  var head = headline(S.ask, world);
  var words = head.who.say + '|' + head.when.say + '|' + head.where.say;
  if (S.words !== words) {
    S.words = words;
    /* Where the focus was, it stays: a tap on a part comes back to it. */
    var at = Array.prototype.indexOf.call(el.say.children, document.activeElement);
    clear(el.say);
    [part(head.who, chooseWho), part(head.when, chooseWhen), world.places.length > 1 ? part(head.where, chooseWhere) : null]
      .forEach(function (b) {
        if (!b) return;
        if (el.say.firstChild) el.say.appendChild(document.createTextNode(' '));   /* or it is read aloud as one word */
        el.say.appendChild(b);
      });
    if (at >= 0 && el.say.children[at]) el.say.children[at].focus({ preventScroll: true });
    store.setChrome({ title: head.who.say + ' ' + head.when.say });
  }
  if (el.answer.textContent !== S.result.text) el.answer.textContent = S.result.text;
  if (document.activeElement !== el.field) el.field.value = q;
  el.clear.hidden = !el.field.value;
  drawIdeas(world);
  drawBand();
  drawWall();
}

function drawIdeas(world) {
  if (S.el.ideas.firstChild) return;
  ideas(world).forEach(function (text) {
    S.el.ideas.appendChild(link(capital(text), function () {
      S.el.field.value = text;
      typed();
      S.el.field.blur();
    }));
  });
}

/** When it comes: light where it is often seen, from noon to noon. */
function drawBand() {
  var band = S.result.band;
  S.el.band.hidden = !band;
  if (!band) return;
  S.el.band.setAttribute('aria-label', 'When it comes: ' + S.result.text);
  S.el.bandLight.style.background = 'linear-gradient(90deg,' + band.map(function (b, i) {
    return 'rgba(243,244,246,' + (0.05 + 0.95 * Math.pow(b, 1.25)).toFixed(3) + ') ' + ((i + 0.5) / 24 * 100).toFixed(1) + '%';
  }).join() + ')';
}

/* --------------------------------------------------------------------------
   THE PICTURES
   ------------------------------------------------------------------------ */
function keyOf(v) { return clipKey(v.clips[0].path); }

/** The page of a visit, knowing the search it was found with. */
export function visitHref(v, query) {
  return router.href('/clips/' + v.best.path) + buildQuery(query || {});
}

/** A visit's picture: the large one there is, or else the key frame. `share`
    is how much of the screen's width it takes. */
export function showPicture(img, clip, share) {
  var from = clip.picture || clip.thumb || '';
  img.hidden = !from;
  if (img.getAttribute('data-from') === from) return;
  img.setAttribute('data-from', from);
  if (clip.picture) {
    img.sizes = share;
    img.srcset = clip.picture.replace('.jpg', '-s.jpg') + ' 640w, ' + clip.picture + ' 1200w';
  } else img.removeAttribute('srcset');
  img.src = from;
}

function makeTile(v, key, i) {
  var img = h('img', { alt: '', decoding: 'async' });
  img.loading = i < 7 ? 'eager' : 'lazy';
  img.addEventListener('error', function () {
    /* The large picture is made again now and then; the key frame stands in. */
    var clip = img.__clip;
    if (clip && clip.thumb && img.getAttribute('data-from') !== clip.thumb) showPicture(img, { thumb: clip.thumb }, '');
    else img.hidden = true;
  });
  return h('a.tile', img, h('span.tile__words'), h('span.tile__mark', { 'aria-hidden': 'true' }, icon('check', { size: 'sm' })));
}

function fillTile(tile, v, key, i) {
  var world = archive.world;
  var size = S.sizes[i];
  var now = today(world);
  var who = titleOf(v);
  var img = tile.firstChild;
  tile.className = 'tile' + (size ? ' tile--' + size : '');
  img.__clip = v.best;
  showPicture(img, v.best, size === 'full' ? '(min-width:700px) 50vw, 100vw' : size === 'half' ? '(min-width:700px) 25vw, 50vw' : '(min-width:700px) 17vw, 34vw');
  var when = size ? capital(dayWord(v.day, now)) + ', ' + clockOf(v.at) : dayShort(v.day, now) + ' ' + clockOf(v.at);
  var words = tile.children[1];
  var named = !S.result.one || S.result.several || v.best.analysis;
  var text = (named ? who : '') + '|' + when;
  if (words.getAttribute('data-text') !== text) {
    words.setAttribute('data-text', text);
    clear(words);
    if (named) words.appendChild(h(size ? 'b' : 'span', { text: who }));
    words.appendChild(document.createTextNode(when));
  }
  tile.href = visitHref(v, S.query);
  tile.setAttribute('aria-label', who + ', ' + dayWord(v.day, now) + ' ' + clockOf(v.at) + ', ' + inPlace(v.camera, world.places) +
    (v.clips.length > 1 ? ', ' + v.clips.length + ' clips' : ''));
  if (S.picked) {
    tile.setAttribute('role', 'checkbox');
    tile.setAttribute('aria-checked', S.picked.has(key) ? 'true' : 'false');
  } else {
    tile.removeAttribute('role');
    tile.removeAttribute('aria-checked');
  }
}

function drawWall() {
  var el = S.el;
  var n = Math.min(S.visits.length, S.shown);
  /* A row of small pictures is not broken off in the middle. */
  while (n > FIRST && n < S.visits.length && S.sizes.slice(0, n).filter(function (s) { return !s; }).length % 3) n--;
  last = { url: S.url, shown: S.shown };
  keyedList(el.wall, S.visits.slice(0, n), { key: keyOf, create: makeTile, update: fillTile });

  var rest = S.visits.length - n;
  el.after.hidden = false;
  el.more.hidden = !rest;
  el.more.firstChild.textContent = rest > MORE ? 'Show ' + MORE + ' more' : 'Show the last ' + rest;
  el.dogs.hidden = !S.result.hidden.length;
  clear(el.dogs);
  if (S.result.hidden.length) {
    el.dogs.appendChild(document.createTextNode('Not shown: '));
    S.result.hidden.forEach(function (d, i, all) {
      if (i) el.dogs.appendChild(document.createTextNode(i === all.length - 1 ? ' and ' : ', '));
      el.dogs.appendChild(link(d.say, function () { go(Object.assign({}, S.ask, { who: d.name })); }));
      el.dogs.appendChild(document.createTextNode(' ' + d.times));
    });
    el.dogs.appendChild(document.createTextNode('.'));
  }
  el.select.hidden = !S.visits.length || !!S.picked;
  drawPicked();
}

/* --------------------------------------------------------------------------
   ASKING
   ------------------------------------------------------------------------ */
/** Show another ask: a new page in the history, from its top. */
function go(ask) {
  router.go('/find', toQuery(ask));
  window.scrollTo(0, 0);
}

function typed() {
  var q = S.el.field.value;
  S.el.clear.hidden = !q;
  router.navigate(router.href('/find', { q: q.trim() ? q : null }), { replace: true });
  window.scrollTo(0, 0);
}

function options(choices) {
  return choices.map(function (c) { return { say: c.say, n: c.n, current: c.current, value: c.to }; });
}

function chooseWho() {
  S.panel = choose({ title: 'Who?', options: options(whoChoices(S.ask, archive.world)), act: go });
}
function chooseWhere() {
  S.panel = choose({ title: 'Where?', options: options(whereChoices(S.ask, archive.world)), act: go });
}
function chooseWhen() {
  S.panel = choose({ title: 'When?', options: options(whenChoices(S.ask, archive.world)), act: go, extra: days });
}

/** Every day there is, to tap one: brighter the more visits it has. */
function days(take) {
  var world = archive.world;
  var weeks = Math.min(27, Math.ceil((world.days + 6) / 7) + 1);
  var list = dayChoices(S.ask, world, weeks);
  while (list.length && !list.slice(0, 7).some(function (d) { return d.to; })) list = list.slice(7);
  var most = Math.max.apply(null, list.map(function (d) { return d.n; }).concat(1));
  return h('div.days', h('h3', 'Or one day'),
    h('div.days__grid',
      DAY_NAMES_SHORT.map(function (d) { return h('span', { 'aria-hidden': 'true', text: d }); }),
      list.map(function (d, i) {
        var first = d.number === 1 || i === 0 || !list[i - 1].to;
        return h('button', {
          type: 'button', disabled: !d.to, 'aria-current': d.current ? 'date' : null,
          'aria-label': d.say + ', ' + count(d.n, 'visit'),
          style: { opacity: d.to ? (d.n ? 0.62 + 0.38 * Math.sqrt(d.n / most) : 0.5) : 0.22 },
          onClick: function () { take(d.to); }
        }, first && d.to ? h('small', { text: MONTH_NAMES_SHORT[new Date(d.day * 864e5).getUTCMonth()] }) : null,
        h('span', { text: String(d.number) }));
      })));
}

/* On a phone the field moves to the top of the screen before it takes the
   focus, so that Safari has no reason to scroll the page to it. */
function installField(el) {
  var room = function () {
    var up = S.typing && window.getComputedStyle(el.ask).top === '0px' && window.innerWidth < 1024;
    S.root.style.paddingTop = up ? el.ask.offsetHeight - 12 + 'px' : '';
  };
  function typing(yes) {
    if (S.typing === yes) return;
    S.typing = yes;
    document.body.classList.toggle('is-asking', yes);
    room();
    if (!yes) draw();
  }
  S.stopTyping = function () { typing(false); };
  S.offs.push(
    on(el.label, 'touchend', function (ev) {
      if (S.typing || el.clear.contains(ev.target)) return;
      ev.preventDefault();
      typing(true);
      window.scrollTo(0, 0);
      el.field.focus({ preventScroll: true });
    }),
    on(el.field, 'focus', function () { typing(true); }),
    on(el.field, 'blur', function () {
      /* A tap on a suggestion takes the focus first and must still land. */
      window.setTimeout(function () { if (S && document.activeElement !== el.field) typing(false); }, 180);
    }),
    on(el.field, 'input', function () { typed(); room(); }),
    on(el.field, 'keydown', function (ev) { if (ev.key === 'Escape') { el.field.value = ''; typed(); el.field.blur(); } }),
    on(el.ask, 'submit', function (ev) { ev.preventDefault(); el.field.blur(); }));
}

/* --------------------------------------------------------------------------
   SELECTING
   ------------------------------------------------------------------------ */
function pick(yes) {
  S.picked = yes ? new Set() : null;
  draw();
}

function pickAll() {
  S.visits.forEach(function (v) { S.picked.add(keyOf(v)); });
  S.shown = Math.max(S.shown, S.visits.length);
  drawWall();
}

function pickedVisits() {
  return S.visits.filter(function (v) { return S.picked.has(keyOf(v)); });
}

function pathsOf(visits) {
  return visits.reduce(function (all, v) { return all.concat(v.clips.map(function (c) { return c.path; })); }, []);
}

function drawPicked() {
  if (!S.picked) return;
  var visits = pickedVisits();
  var clips = pathsOf(visits).length;
  S.el.picked.textContent = visits.length ? count(visits.length, 'visit') + ' selected' +
    (clips > visits.length ? ', ' + clips + ' clips' : '') : 'Tap the visits to select';
  S.el.drop.disabled = S.el.again.disabled = !visits.length;
}

function dropPicked() {
  var visits = pickedVisits();
  var paths = pathsOf(visits);
  pick(false);
  deleteClips(paths, visits.length === 1 ? titleOf(visits[0]) + ', ' + clockOf(visits[0].at) : '');
}

function againPicked() {
  var paths = pathsOf(pickedVisits());
  pick(false);
  reanalyzeClips(paths);
}

function toggle(tile, extend) {
  var key = tile.getAttribute('data-key');
  if (!S.picked) S.picked = new Set();
  if (extend && S.anchor) {
    var keys = S.visits.map(keyOf);
    var a = keys.indexOf(S.anchor);
    var b = keys.indexOf(key);
    if (a >= 0 && b >= 0) keys.slice(Math.min(a, b), Math.max(a, b) + 1).forEach(function (k) { S.picked.add(k); });
  } else if (S.picked.has(key)) S.picked.delete(key);
  else S.picked.add(key);
  S.anchor = key;
  draw();
}

function installWall(el) {
  var timer = null;
  var pressed = false;
  var at = null;
  function release() { if (timer) { window.clearTimeout(timer); timer = null; } }
  S.offs.push(
    release,
    delegate(el.wall, 'click', '.tile', function (ev, tile) {
      if (pressed) { pressed = false; ev.preventDefault(); return; }
      if (!S.picked || ev.metaKey || ev.ctrlKey) return;
      ev.preventDefault();
      toggle(tile, ev.shiftKey);
    }),
    /* A long press starts selecting, with the picture under the finger. */
    delegate(el.wall, 'pointerdown', '.tile', function (ev, tile) {
      pressed = false;
      if (ev.button || S.picked) return;
      at = { x: ev.clientX, y: ev.clientY };
      release();
      timer = window.setTimeout(function () {
        timer = null;
        pressed = true;
        if (S) toggle(tile, false);
      }, PRESS_MS);
    }),
    on(el.wall, 'pointermove', function (ev) {
      if (timer && Math.abs(ev.clientX - at.x) + Math.abs(ev.clientY - at.y) > 10) release();
    }),
    on(el.wall, 'pointerup', release),
    on(el.wall, 'pointercancel', release),
    on(el.wall, 'dragstart', release),
    on(el.wall, 'contextmenu', function (ev) { if (pressed) ev.preventDefault(); }),
    on(window, 'scroll', release, { passive: true }),
    on(document, 'keydown', keys));
}

/* Arrows walk the pictures the way they lie. */
function keys(ev) {
  if (ev.defaultPrevented || ev.metaKey || ev.ctrlKey || ev.altKey) return;
  if (ev.key === 'Escape' && S.picked) { pick(false); return; }
  var tile = document.activeElement;
  if (!tile || !tile.classList || !tile.classList.contains('tile')) return;
  if (ev.key === ' ' && S.picked) { ev.preventDefault(); toggle(tile, ev.shiftKey); return; }
  var to = null;
  if (ev.key === 'ArrowRight') to = tile.nextElementSibling;
  else if (ev.key === 'ArrowLeft') to = tile.previousElementSibling;
  else if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') to = beyond(tile, ev.key === 'ArrowDown');
  else return;
  ev.preventDefault();
  if (to) to.focus();
}

function beyond(tile, down) {
  var from = tile.getBoundingClientRect();
  var x = (from.left + from.right) / 2;
  var best = null;
  var least = Infinity;
  Array.prototype.forEach.call(S.el.wall.children, function (t) {
    var r = t.getBoundingClientRect();
    var gap = down ? r.top - from.bottom : from.top - r.bottom;
    if (gap < -4) return;
    var d = gap * 3 + Math.max(0, r.left - x, x - r.right);
    if (d < least) { least = d; best = t; }
  });
  return best;
}

/* --------------------------------------------------------------------------
   THE VIEW
   ------------------------------------------------------------------------ */
export var view = {
  mount: function (root, ctx) {
    store.setChrome({ title: 'Find', mods: ['bare', 'find'] });
    S = {
      root: root, el: build(root), query: ctx.query, url: ctx.url, shown: last.url === ctx.url ? last.shown : FIRST,
      ask: null, result: null, visits: [], sizes: [], words: '', typing: false, picked: null, anchor: null,
      panel: null, offs: [], stopTyping: null
    };
    installField(S.el);
    installWall(S.el);
    draw();
    S.offs.push(archive.watch(function () { if (S) draw(); }));
  },
  update: function (ctx) {
    if (ctx.url !== S.url) S.shown = last.url === ctx.url ? last.shown : FIRST;
    S.query = ctx.query;
    S.url = ctx.url;
    draw();
  },
  unmount: function () {
    if (S.panel) S.panel.close();
    S.offs.forEach(function (off) { off(); });
    document.body.classList.remove('is-asking');
    S.root.style.paddingTop = '';
    S = null;
  }
};

