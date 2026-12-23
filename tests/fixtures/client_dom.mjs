// A small browser for running the real client modules under Node.
//
// Enough DOM, events, history, timers and fetch for a whole view to mount:
// import this first, then the modules under test. What a test needs to steer
// is exported: `serve` answers the requests, `tick` moves the clock, `click`
// and `fire` act on elements, `place` gives an element a position.

const later = globalThis.setImmediate;            // real, for letting promises settle

/* --- events --------------------------------------------------------------- */

class Target {
  constructor() { this._on = []; }
  addEventListener(type, fn, opts) {
    const capture = !!(opts === true || (opts && opts.capture));
    if (!this._on.some(l => l.type === type && l.fn === fn && l.capture === capture)) {
      this._on.push({ type, fn, capture });
    }
  }
  removeEventListener(type, fn, opts) {
    const capture = !!(opts === true || (opts && opts.capture));
    this._on = this._on.filter(l => !(l.type === type && l.fn === fn && l.capture === capture));
  }
  dispatchEvent(ev) {
    ev.target = this;
    const path = [];
    for (let n = this; n; n = n === win ? null : (n.parentNode || (n === document ? win : null))) path.push(n);
    const run = (node, capture) => {
      for (const l of node._on.slice()) {
        if (l.type !== ev.type || ev._now) continue;
        if (node !== this && l.capture !== capture) continue;
        if (node === this && !capture) continue;          // at the target: once, in order
        l.fn.call(node, ev);
      }
    };
    for (let i = path.length - 1; i > 0 && !ev._stop; i--) run(path[i], true);
    if (!ev._stop) run(this, true);
    if (ev.bubbles) for (let i = 1; i < path.length && !ev._stop; i++) run(path[i], false);
    return !ev.defaultPrevented;
  }
}

class Ev {
  constructor(type, props) {
    Object.assign(this, { type, bubbles: true, defaultPrevented: false, button: 0 }, props || {});
  }
  preventDefault() { this.defaultPrevented = true; }
  stopPropagation() { this._stop = true; }
  stopImmediatePropagation() { this._stop = this._now = true; }
}

/* --- nodes ---------------------------------------------------------------- */

class Node extends Target {
  constructor(type) { super(); this.nodeType = type; this.childNodes = []; this.parentNode = null; }
  get parentElement() { return this.parentNode && this.parentNode.nodeType === 1 ? this.parentNode : null; }
  get children() { return this.childNodes.filter(n => n.nodeType === 1); }
  get firstChild() { return this.childNodes[0] || null; }
  get lastChild() { return this.childNodes[this.childNodes.length - 1] || null; }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  _sibling(list, step) {
    if (!this.parentNode) return null;
    const all = this.parentNode[list];
    return all[all.indexOf(this) + step] || null;
  }
  get nextSibling() { return this._sibling('childNodes', 1); }
  get previousSibling() { return this._sibling('childNodes', -1); }
  get nextElementSibling() { return this._sibling('children', 1); }
  get previousElementSibling() { return this._sibling('children', -1); }
  get isConnected() { return document.contains(this); }
  contains(other) { for (let n = other; n; n = n.parentNode) if (n === this) return true; return false; }
  appendChild(n) { return this.insertBefore(n, null); }
  insertBefore(n, ref) {
    if (n.nodeType === 11) { n.childNodes.slice().forEach(c => this.insertBefore(c, ref)); return n; }
    if (n.parentNode) n.parentNode.removeChild(n);
    const at = ref ? this.childNodes.indexOf(ref) : this.childNodes.length;
    if (at < 0) throw new Error('NotFoundError: the reference node is not a child');
    this.childNodes.splice(at, 0, n);
    n.parentNode = this;
    return n;
  }
  removeChild(n) {
    const at = this.childNodes.indexOf(n);
    if (at < 0) throw new Error('NotFoundError: not a child');
    this.childNodes.splice(at, 1);
    n.parentNode = null;
    return n;
  }
  replaceChild(n, old) { this.insertBefore(n, old); return this.removeChild(old); }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  get textContent() { return this.nodeType === 3 ? this.data : this.childNodes.map(c => c.textContent).join(''); }
  set textContent(v) {
    if (this.nodeType === 3) { this.data = String(v); return; }
    this.childNodes.slice().forEach(c => this.removeChild(c));
    if (v !== '' && v !== null && v !== undefined) this.appendChild(text(v));
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = n => n.children.forEach(c => { if (c.matches(sel)) out.push(c); walk(c); });
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

function text(v) { const n = new Node(3); n.data = String(v); return n; }

const camel = k => k.replace(/-([a-z])/g, (m, c) => c.toUpperCase());
const dashed = k => k.replace(/[A-Z]/g, c => '-' + c.toLowerCase());

class Element extends Node {
  constructor(tag) {
    super(1);
    this.tagName = tag.toUpperCase();
    this._attrs = {};
    const style = { setProperty(k, v) { style[k] = v; }, removeProperty(k) { delete style[k]; },
                    getPropertyValue(k) { return style[k] || ''; } };
    this.style = style;
    const el = this;
    this.dataset = new Proxy({}, {
      get: (t, k) => typeof k === 'string' && el.hasAttribute('data-' + dashed(k)) ? el.getAttribute('data-' + dashed(k)) : undefined,
      set: (t, k, v) => { el.setAttribute('data-' + dashed(k), v); return true; },
      deleteProperty: (t, k) => { el.removeAttribute('data-' + dashed(k)); return true; }
    });
    const names = () => (el.className ? el.className.split(/\s+/).filter(Boolean) : []);
    this.classList = {
      add(...c) { el.className = [...new Set(names().concat(c))].join(' '); },
      remove(...c) { el.className = names().filter(x => c.indexOf(x) < 0).join(' '); },
      contains(c) { return names().indexOf(c) >= 0; },
      toggle(c, on) {
        const want = on === undefined ? !this.contains(c) : !!on;
        if (want) this.add(c); else this.remove(c);
        return want;
      }
    };
    if (tag === 'a') Object.defineProperty(this, 'href', { get: () => el.getAttribute('href') || '', set: v => el.setAttribute('href', v) });
    /* A picture out of the page's own memory is there at once. */
    if (tag === 'img') Object.defineProperty(this, 'src', {
      get: () => el.getAttribute('src') || '',
      set: v => { el.setAttribute('src', v); if (/^blob:/.test(v)) Promise.resolve().then(() => { if (el.onload) el.onload(); }); }
    });
    if (tag === 'video') Object.assign(this, {
      paused: true, currentTime: 0, duration: NaN, buffered: { length: 0 }, plays: [],
      play() {
        this.paused = false;
        return new Promise((resolve, reject) => { this.plays.push({ resolve, reject }); });
      },
      pause() { this.paused = true; }, load() {}
    });
  }
  get className() { return this._attrs['class'] || ''; }
  set className(v) { this._attrs['class'] = String(v); }
  get id() { return this._attrs.id || ''; }
  set id(v) { this._attrs.id = String(v); }
  get hidden() { return this.hasAttribute('hidden'); }
  set hidden(v) { if (v) this._attrs.hidden = ''; else delete this._attrs.hidden; }
  get tabIndex() { return Number(this._attrs.tabindex === undefined ? -1 : this._attrs.tabindex); }
  set tabIndex(v) { this._attrs.tabindex = String(v); }
  setAttribute(k, v) { this._attrs[k] = String(v); }
  setAttributeNS(ns, k, v) { this._attrs[k] = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this._attrs, k) ? this._attrs[k] : null; }
  hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this._attrs, k); }
  removeAttribute(k) { delete this._attrs[k]; }
  matches(sel) { return sel.split(',').some(s => matchChain(this, s.trim())); }
  closest(sel) { for (let n = this; n && n.nodeType === 1; n = n.parentNode) if (n.matches(sel)) return n; return null; }
  getBoundingClientRect() {
    const top = this.offsetTopOf ? this.offsetTopOf() - win.pageYOffset : 0;
    const height = this.boxHeight || 0;
    return { top, bottom: top + height, left: 0, right: 100, width: 100, height };
  }
  get offsetWidth() { return 100; }
  get offsetHeight() { return this.boxHeight || 0; }
  focus() { document.activeElement = this; this.dispatchEvent(new Ev('focusin')); }
  blur() { if (document.activeElement === this) document.activeElement = document.body; }
  click() { return this.dispatchEvent(new Ev('click')); }
  scrollIntoView() {}
  setPointerCapture() {}
  releasePointerCapture() {}
  hasPointerCapture() { return false; }
}

/* "a.b#c[d="e"]:not(.f)", chained by spaces or >. */
function matchChain(el, sel) {
  const steps = sel.replace(/\s*>\s*/g, ' > ').match(/(?:\[[^\]]*\]|[^\s\[])+/g) || [];
  const last = steps.pop();
  if (!matchOne(el, last)) return false;
  if (!steps.length) return true;
  const direct = steps[steps.length - 1] === '>';
  if (direct) steps.pop();
  for (let n = el.parentElement; n; n = direct ? null : n.parentElement) {
    if (matchChain(n, steps.join(' '))) return true;
  }
  return false;
}
function matchOne(el, sel) {
  const parts = sel.match(/:not\([^)]*\)|\[[^\]]*\]|[.#:]?[^.#:\[]+/g) || [];
  return parts.every(p => {
    if (p === '*') return true;
    if (p.indexOf(':not(') === 0) return !matchOne(el, p.slice(5, -1));
    if (p === ':checked') return !!el.checked;
    if (p === ':disabled') return !!el.disabled;
    if (p.charAt(0) === ':') return false;
    if (p.charAt(0) === '.') return el.classList.contains(p.slice(1));
    if (p.charAt(0) === '#') return el.id === p.slice(1);
    if (p.charAt(0) === '[') {
      const m = /^\[([\w-]+)(?:=["']?([^"'\]]*)["']?)?\]$/.exec(p);
      return m[2] === undefined ? el.hasAttribute(m[1]) || !!el[camel(m[1])]
        : el.getAttribute(m[1]) === m[2].replace(/\\(.)/g, '$1') || String(el[camel(m[1])]) === m[2];
    }
    return el.tagName === p.toUpperCase();
  });
}

/* --- document and window -------------------------------------------------- */

const win = globalThis;
Object.assign(win, { _on: [] });
['addEventListener', 'removeEventListener', 'dispatchEvent'].forEach(k => {
  win[k] = Target.prototype[k].bind(win);
});

const document = new Node(9);
win.document = document;
Object.assign(document, {
  hidden: false, visibilityState: 'visible', title: '', fullscreenElement: null,
  createElement: tag => new Element(tag),
  createElementNS: (ns, tag) => new Element(tag),
  createTextNode: text,
  createDocumentFragment: () => new Node(11),
  getElementById: id => document.querySelector('#' + id),
  hasFocus: () => true
});
document.documentElement = document.appendChild(new Element('html'));
document.body = document.documentElement.appendChild(new Element('body'));
document.activeElement = document.body;

const loc = new URL('http://app.test/app/find');
function go(url) { const u = new URL(url, loc.href); loc.pathname = u.pathname; loc.search = u.search; }
const entries = [{ url: '/app/find', state: null }];
let here = 0;
/** How many pages Back can go. */
export const depth = () => here;
export const at = () => loc.pathname + loc.search;
const storage = {};
const media = [];

function define(name, value) {
  Object.defineProperty(win, name, { value, configurable: true, writable: true });
}
define('window', win);
define('location', { get pathname() { return loc.pathname; }, get search() { return loc.search; },
                     get href() { return loc.href; }, get origin() { return loc.origin; }, hash: '' });
define('history', {
  get state() { return entries[here].state; },
  get length() { return entries.length; },
  pushState(state, t, url) { entries.splice(++here, entries.length, { url, state }); go(url); },
  replaceState(state, t, url) { entries[here] = { url: url || entries[here].url, state }; go(entries[here].url); },
  go(n) {
    const to = here + n;
    if (to < 0 || to >= entries.length) return;
    win.setTimeout(() => { here = to; go(entries[here].url); fire(win, 'popstate', { state: entries[here].state }); }, 5);
  },
  back() { this.go(-1); },
  forward() { this.go(1); }
});
define('Image', function () { return document.createElement('img'); });
URL.createObjectURL = () => 'blob:' + (++urls);
URL.revokeObjectURL = () => { urls_gone += 1; };
let urls = 0, urls_gone = 0;
/** Pictures made of an answer and not let go of again. */
export const kept = () => urls - urls_gone;
define('navigator', { userAgent: 'test' });
define('localStorage', { getItem: k => (k in storage ? storage[k] : null),
                         setItem: (k, v) => { storage[k] = String(v); }, removeItem: k => { delete storage[k]; } });
define('matchMedia', query => {
  const mq = new Target();
  mq.media = query;
  mq.matches = screen.wide && /min-width/.test(query);
  media.push(mq);
  return mq;
});
define('IntersectionObserver', class { constructor(fn) { this.fn = fn; } observe() {} unobserve() {} disconnect() {} });
define('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} });
define('getComputedStyle', () => ({ getPropertyValue: () => '', gridTemplateColumns: '1fr' }));
win.innerWidth = 1280;
win.innerHeight = 800;
win.pageYOffset = 0;
win.scrollTo = (x, y) => { win.pageYOffset = y; };
win.scrollBy = (x, y) => { win.pageYOffset += y; };
win.requestAnimationFrame = fn => setTimeout(fn, 16);
win.cancelAnimationFrame = id => clearTimeout(id);

export const screen = { wide: true };            // wide: the desktop layout

/* --- the clock ------------------------------------------------------------ */

let now = Date.parse('2026-12-11T12:00:00Z');
let ids = 0;
const timers = new Map();
const RealDate = Date;
win.Date = class extends RealDate {
  constructor(...args) { if (args.length) super(...args); else super(now); }
  static now() { return now; }
};
win.setTimeout = (fn, ms, ...args) => { timers.set(++ids, { at: now + (ms || 0), fn: () => fn(...args) }); return ids; };
win.setInterval = (fn, ms) => { timers.set(++ids, { at: now + ms, every: ms, fn }); return ids; };
win.clearTimeout = win.clearInterval = id => { timers.delete(id); };

/** Let every promise that can settle do so. */
export function settle() {
  let turns = 12;
  return new Promise(function step(resolve) { if (turns-- > 0) later(() => step(resolve)); else resolve(); });
}

/** Move the clock on, running what falls due in order. */
export async function tick(ms) {
  const until = now + ms;
  for (;;) {
    let due = null;
    for (const [id, t] of timers) if (t.at <= until && (!due || t.at < due[1].at)) due = [id, t];
    if (!due) break;
    const [id, t] = due;
    now = Math.max(now, t.at);
    if (t.every) t.at = now + t.every; else timers.delete(id);
    t.fn();
    await settle();
  }
  now = until;
  await settle();
}

/* --- the server ----------------------------------------------------------- */

export const requests = [];                      // { method, path, query, body, aborted }
let answer = () => undefined;

/** `fn(req)` returns the JSON body, `status(code, body)`, or a promise of
    either; undefined is a 404 and a thrown error a network failure. */
export function serve(fn) { answer = fn; }
export function status(code, body) { return { __status: code, body }; }
/** A camera's picture; `down` as the server marks an old or missing one. */
export function snapshot(down) { return { __picture: true, down: !!down }; }
export function asked(path, method) {
  return requests.filter(r => r.path === path && (!method || r.method === method));
}

/** A promise to answer with later: hold.give(body). */
export function hold() {
  let give;
  const p = new Promise(resolve => { give = resolve; });
  p.give = give;
  return p;
}

function abortError() { const e = new Error('The operation was aborted.'); e.name = 'AbortError'; return e; }

win.fetch = (url, init) => {
  const u = new URL(url, loc.href);
  const req = { method: (init && init.method) || 'GET', path: decodeURIComponent(u.pathname),
                query: Object.fromEntries(u.searchParams),
                body: init && init.body ? JSON.parse(init.body) : null, aborted: false };
  requests.push(req);
  return new Promise((resolve, reject) => {
    const signal = init && init.signal;
    const cancel = () => { req.aborted = true; reject(abortError()); };
    if (signal && signal.aborted) { cancel(); return; }
    if (signal) signal.addEventListener('abort', cancel);
    Promise.resolve().then(() => answer(req)).then(a => {
      if (a && a.__picture) {
        resolve({ ok: true, status: 200, headers: { get: k => (k === 'X-Stream-Status' ? (a.down ? 'down' : 'live') : 'image/jpeg') },
                  blob: async () => ({}) });
        return;
      }
      const code = a === undefined ? 404 : (a && a.__status) || 200;
      const tag = (a && a.tag) || null;                 // goes into the headers, as the server's does
      const body = JSON.stringify(a === undefined ? { error: 'not found' } : (a && a.__status ? a.body : tag ? { ...a, tag: undefined } : a));
      resolve({ ok: code < 300, status: code, headers: { get: k => (/^etag$/i.test(k) ? tag : 'application/json') },
                text: async () => body, json: async () => JSON.parse(body) });
    }).catch(reject);
  });
};

/* --- acting on the page --------------------------------------------------- */

export function fire(target, type, props) {
  const ev = new Ev(type, props);
  target.dispatchEvent(ev);
  return ev;
}

/** What a mouse does: the press, the release, the click. */
export async function click(el, props) {
  fire(el, 'pointerdown', props);
  fire(el, 'pointerup', props);
  const ev = fire(el, 'click', props);
  await settle();
  return ev;
}

export async function show(visible) {
  document.hidden = !visible;
  document.visibilityState = visible ? 'visible' : 'hidden';
  fire(document, 'visibilitychange');
  await settle();
}

export const $ = sel => document.querySelector(sel);
export const $$ = sel => document.querySelectorAll(sel);

/** The toasts up now, as "title | detail". */
export function toasts() {
  return $$('.toast').filter(t => !t.classList.contains('is-closing')).map(t => {
    const d = t.querySelector('.toast__detail');
    return t.querySelector('.toast__title').textContent + (d && d.textContent ? ' | ' + d.textContent : '');
  });
}

/** The button, link or menu item whose text or label is exactly `label`. */
export function button(label, root) {
  return (root || document).querySelectorAll('button, a').filter(b =>
    b.textContent.trim() === label || b.getAttribute('aria-label') === label)[0] || null;
}

/** Start the app at a URL with the given views on their real routes. */
export async function boot(base, url, views) {
  win.history.replaceState(null, '', url);
  const { router } = await import(base + 'core/router.js');
  const { store } = await import(base + 'core/store.js');
  /* The shell's part: whatever the view puts in its chrome is on the page. */
  const shell = document.body.appendChild(document.createElement('header'));
  store.select('chrome', state => {
    const c = state.chrome || {};
    shell.childNodes.slice().forEach(n => shell.removeChild(n));
    (c.actions || []).concat(c.rail, c.selbar).forEach(n => { if (n && n.nodeType) shell.appendChild(n); });
  });
  const main = document.body.appendChild(document.createElement('main'));
  const routes = { now: '/now', find: '/find', visit: '/clips/:path*', live: '/live', yard: '/yard', monitor: '/monitor' };
  for (const name of views) {
    const mod = await import(base + 'views/' + name + '.js');
    router.register(routes[name], mod.view);
  }
  router.interceptLinks(document.body);
  router.start(main);
  await settle();
  return { router, store, main };
}
