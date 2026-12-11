/* Just enough browser to run the client's real modules under Node.

   No layout, no CSS, no HTML parser: elements, events that bubble, focus,
   the selectors the app uses, a clock the test moves, and a fetch() the test
   answers. Importing this installs the globals, so import it first.

     import { tick, server, setHidden, ... } from './minidom.mjs';
     server.get['/api/config'] = () => ({ json: {...}, delay: 50 });
     await import('.../views/settings.js');
     await tick(100);          // run every timer due in the next 100 ms
*/

/* --- clock ---------------------------------------------------------------- */

const realImmediate = globalThis.setImmediate;
const RealDate = Date;
let now = RealDate.parse('2026-12-11T12:00:00Z');
let timerId = 0;
const timers = new Map();

globalThis.setTimeout = (fn, ms, ...args) => {
  timerId += 1;
  timers.set(timerId, { at: now + Math.max(0, Number(ms) || 0), fn, args, seq: timerId });
  return timerId;
};
globalThis.setInterval = (fn, ms, ...args) => {
  timerId += 1;
  const every = Math.max(1, Number(ms) || 1);
  timers.set(timerId, { at: now + every, fn, args, every, seq: timerId });
  return timerId;
};
globalThis.clearTimeout = id => { timers.delete(id); };
globalThis.clearInterval = globalThis.clearTimeout;

globalThis.Date = class extends RealDate {
  constructor(...args) { if (args.length) super(...args); else super(now); }
  static now() { return now; }
};

/** Let every promise already settled run its callbacks. */
export const settle = () => new Promise(resolve => realImmediate(() => realImmediate(resolve)));

/** Move the clock by `ms`, firing the timers that come due, in order. */
export async function tick(ms = 0) {
  const until = now + ms;
  await settle();
  for (;;) {
    let next = null;
    let id = null;
    for (const [key, t] of timers) {
      if (t.at <= until && (!next || t.at < next.at || (t.at === next.at && t.seq < next.seq))) { next = t; id = key; }
    }
    if (!next) break;
    now = Math.max(now, next.at);
    if (next.every) next.at = now + next.every;
    else timers.delete(id);
    next.fn(...next.args);
    await settle();
  }
  now = until;
  await settle();
}

/** The clock moves and nothing runs: a phone with its screen off. */
export function sleep(ms) { now += ms; }

/* --- events --------------------------------------------------------------- */

class Event {
  constructor(type, init = {}) {
    Object.assign(this, { bubbles: true, button: 0, key: '', target: null }, init);
    this.type = type;
    this.defaultPrevented = false;
    this.stopped = false;
  }
  preventDefault() { this.defaultPrevented = true; }
  stopPropagation() { this.stopped = true; }
  stopImmediatePropagation() { this.stopped = true; }
}

class Target {
  constructor() { Object.defineProperty(this, 'handlers', { value: [], enumerable: false }); }
  addEventListener(type, fn, opts) {
    const capture = opts === true || !!(opts && opts.capture);
    if (!this.handlers.some(l => l.type === type && l.fn === fn && l.capture === capture)) this.handlers.push({ type, fn, capture });
  }
  removeEventListener(type, fn, opts) {
    const capture = opts === true || !!(opts && opts.capture);
    const at = this.handlers.findIndex(l => l.type === type && l.fn === fn && l.capture === capture);
    if (at >= 0) this.handlers.splice(at, 1);
  }
  dispatchEvent(ev) {
    if (!ev.target) ev.target = this;
    const path = [this];
    if (ev.bubbles) {
      for (let n = this.parentNode; n; n = n.parentNode) path.push(n);
      if (path[path.length - 1] === document) path.push(globalThis);
    }
    const run = (node, capture) => {
      for (const l of (node === globalThis ? windowTarget : node).handlers.slice()) {
        if (l.type === ev.type && l.capture === capture && !ev.stopped) l.fn.call(node, ev);
      }
    };
    for (let i = path.length - 1; i >= 0; i--) run(path[i], true);
    for (const node of path) run(node, false);
    return !ev.defaultPrevented;
  }
}

/* --- nodes ---------------------------------------------------------------- */

class Node extends Target {
  constructor(type) {
    super();
    this.nodeType = type;
    this.parentNode = null;
    this.childNodes = [];
  }
  get firstChild() { return this.childNodes[0] || null; }
  get lastChild() { return this.childNodes[this.childNodes.length - 1] || null; }
  get children() { return this.childNodes.filter(n => n.nodeType === 1); }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { const c = this.children; return c[c.length - 1] || null; }
  get childElementCount() { return this.children.length; }
  get parentElement() { return this.parentNode && this.parentNode.nodeType === 1 ? this.parentNode : null; }
  sibling(step, elementsOnly) {
    if (!this.parentNode) return null;
    const all = elementsOnly ? this.parentNode.children : this.parentNode.childNodes;
    return all[all.indexOf(this) + step] || null;
  }
  get nextSibling() { return this.sibling(1, false); }
  get nextElementSibling() { return this.sibling(1, true); }
  get previousElementSibling() { return this.sibling(-1, true); }
  get isConnected() { let n = this; while (n.parentNode) n = n.parentNode; return n === document; }
  contains(other) { for (let n = other; n; n = n.parentNode) if (n === this) return true; return false; }
  insertBefore(node, ref) {
    if (node.nodeType === 11) { for (const c of node.childNodes.slice()) this.insertBefore(c, ref); return node; }
    if (node.parentNode) node.parentNode.detach(node);
    const at = ref ? this.childNodes.indexOf(ref) : this.childNodes.length;
    if (at < 0) throw new Error('insertBefore: the reference is not a child');
    this.childNodes.splice(at, 0, node);
    node.parentNode = this;
    return node;
  }
  appendChild(node) { return this.insertBefore(node, null); }
  append(...nodes) { nodes.forEach(n => this.appendChild(n && n.nodeType ? n : document.createTextNode(String(n)))); }
  detach(node) { this.childNodes.splice(this.childNodes.indexOf(node), 1); node.parentNode = null; }
  removeChild(node) {
    if (node.parentNode !== this) throw new Error('removeChild: not a child');
    /* As in a browser, focus falls to <body> and no blur event is sent. */
    if (document.focused && node.contains(document.focused)) document.focused = null;
    this.detach(node);
    return node;
  }
  replaceChild(fresh, old) { this.insertBefore(fresh, old); this.removeChild(old); return old; }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  get textContent() { return this.childNodes.map(n => n.textContent).join(''); }
  set textContent(v) {
    while (this.firstChild) this.removeChild(this.firstChild);
    if (v !== '' && v !== null && v !== undefined) this.appendChild(document.createTextNode(String(v)));
  }
}

class Text extends Node {
  constructor(text) { super(3); this.nodeValue = text; }
  get textContent() { return this.nodeValue; }
  set textContent(v) { this.nodeValue = String(v); }
}

const reflect = (name, attr = name) => ({
  get() { return this.getAttribute(attr) || ''; },
  set(v) { this.setAttribute(attr, v); },
});

class Element extends Node {
  constructor(tag, html = true) {
    super(1);
    this.tagName = html ? tag.toUpperCase() : tag;
    this.localName = tag;
    this.attrs = new Map();
    this.own = { value: null, checked: false, selected: false };
    this.offsetParent = {};
    this.scrollTop = 0; this.scrollLeft = 0; this.scrollHeight = 0;
    this.clientHeight = 0; this.clientWidth = 0; this.offsetHeight = 0; this.offsetWidth = 0;
    const el = this;
    this.style = { setProperty(k, v) { this[k] = v; }, removeProperty(k) { delete this[k]; }, getPropertyValue(k) { return this[k] || ''; } };
    this.dataset = new Proxy({}, {
      get: (_, k) => { const v = el.getAttribute('data-' + dashed(k)); return v === null ? undefined : v; },
      set: (_, k, v) => { el.setAttribute('data-' + dashed(k), v); return true; },
      deleteProperty: (_, k) => { el.removeAttribute('data-' + dashed(k)); return true; },
      has: (_, k) => el.hasAttribute('data-' + dashed(k)),
    });
    this.classList = {
      list: () => (el.getAttribute('class') || '').split(/\s+/).filter(Boolean),
      contains(c) { return this.list().includes(c); },
      add(...cs) { const l = this.list(); cs.forEach(c => { if (!l.includes(c)) l.push(c); }); el.setAttribute('class', l.join(' ')); },
      remove(...cs) { el.setAttribute('class', this.list().filter(c => !cs.includes(c)).join(' ')); },
      toggle(c, force) {
        const want = force === undefined ? !this.contains(c) : !!force;
        if (want) this.add(c); else this.remove(c);
        return want;
      },
    };
  }
  getAttribute(n) { return this.attrs.has(n) ? this.attrs.get(n) : null; }
  setAttribute(n, v) { this.attrs.set(n, String(v)); }
  setAttributeNS(_, n, v) { this.setAttribute(n, v); }
  removeAttribute(n) { this.attrs.delete(n); }
  hasAttribute(n) { return this.attrs.has(n); }
  get tabIndex() { const t = this.getAttribute('tabindex'); return t === null ? (focusable(this) ? 0 : -1) : Number(t); }
  set tabIndex(v) { this.setAttribute('tabindex', v); }
  get hidden() { return this.hasAttribute('hidden'); }
  set hidden(v) { if (v) this.setAttribute('hidden', ''); else this.removeAttribute('hidden'); }
  get disabled() { return this.hasAttribute('disabled'); }
  set disabled(v) { if (v) this.setAttribute('disabled', ''); else this.removeAttribute('disabled'); }
  get open() { return this.hasAttribute('open'); }
  set open(v) { if (v) this.setAttribute('open', ''); else this.removeAttribute('open'); }
  get checked() { return this.own.checked; }
  set checked(v) {
    this.own.checked = !!v;
    if (v && this.getAttribute('type') === 'radio') {
      const name = this.getAttribute('name');
      let top = this; while (top.parentNode) top = top.parentNode;
      walk(top, n => { if (n !== this && n.localName === 'input' && n.getAttribute('name') === name) n.own.checked = false; });
    }
  }
  get value() {
    if (this.localName === 'select') {
      const opts = this.querySelectorAll('option');
      const hit = opts.find(o => o.own.selected) || opts[0];
      return hit ? hit.value : '';
    }
    if (this.localName === 'option' && this.own.value === null) return this.getAttribute('value') === null ? this.textContent : this.getAttribute('value');
    return this.own.value === null ? (this.getAttribute('value') || '') : this.own.value;
  }
  set value(v) {
    if (this.localName === 'select') {
      for (const o of this.querySelectorAll('option')) o.own.selected = o.value === String(v);
      return;
    }
    this.own.value = v === null || v === undefined ? '' : String(v);
  }
  get options() { return this.querySelectorAll('option'); }
  focus() {
    if (!this.isConnected || document.focused === this) return;
    if (!focusable(this) && !this.hasAttribute('tabindex')) return;
    if (this.disabled) return;
    const was = document.focused;
    document.focused = this;
    if (was) { was.dispatchEvent(new Event('blur', { bubbles: false })); was.dispatchEvent(new Event('focusout')); }
    this.dispatchEvent(new Event('focus', { bubbles: false }));
    this.dispatchEvent(new Event('focusin'));
  }
  blur() {
    if (document.focused !== this) return;
    document.focused = null;
    this.dispatchEvent(new Event('blur', { bubbles: false }));
    this.dispatchEvent(new Event('focusout'));
  }
  click() { if (!this.disabled) this.dispatchEvent(new Event('click')); }
  scrollIntoView() {}
  scrollTo() {}
  select() {}
  setSelectionRange() {}
  setPointerCapture() {}
  animate() { return { cancel() {}, finished: Promise.resolve() }; }
  load() {}
  pause() {}
  play() { return Promise.resolve(); }
  getClientRects() { return [{}]; }
  getBoundingClientRect() { return { top: 0, left: 0, right: 0, bottom: 0, width: 0, height: 0, x: 0, y: 0 }; }
  matches(sel) { return matches(this, sel, this); }
  closest(sel) { for (let n = this; n && n.nodeType === 1; n = n.parentNode) if (matches(n, sel)) return n; return null; }
  querySelectorAll(sel) { return select(this, sel); }
  querySelector(sel) { return select(this, sel)[0] || null; }
}
for (const [prop, attr] of [['id'], ['className', 'class'], ['type'], ['name'], ['href'], ['title'], ['src'], ['alt'], ['placeholder'], ['role'], ['target']]) {
  Object.defineProperty(Element.prototype, prop, reflect(prop, attr || prop));
}

const dashed = k => String(k).replace(/[A-Z]/g, c => '-' + c.toLowerCase());
const focusable = el => ['input', 'button', 'select', 'textarea', 'summary'].includes(el.localName) ||
  (el.localName === 'a' && el.hasAttribute('href'));
function walk(node, fn) { for (const c of node.childNodes) { if (c.nodeType === 1) { fn(c); walk(c, fn); } } }

/* --- selectors: tag #id .class [attr] [attr="v"] :not() :scope :disabled,
       joined by descendant or > combinators, in comma lists --------------- */

function matchCompound(el, compound, scope) {
  const re = /([a-zA-Z][\w-]*|\*)|#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:([~^*$|]?=)"?([^"\]]*)"?)?\]|:([\w-]+)(?:\(([^)]*)\))?/gy;
  let m;
  let at = 0;
  while (at < compound.length && (re.lastIndex = at, m = re.exec(compound))) {
    at = re.lastIndex;
    if (m[1]) { if (m[1] !== '*' && el.localName !== m[1].toLowerCase()) return false; }
    else if (m[2]) { if (el.id !== m[2]) return false; }
    else if (m[3]) { if (!el.classList.contains(m[3])) return false; }
    else if (m[4]) {
      const v = el.getAttribute(m[4]);
      if (v === null) return false;
      if (m[5] === '=' && v !== m[6]) return false;
      if (m[5] === '^=' && !v.startsWith(m[6])) return false;
      if (m[5] === '*=' && !v.includes(m[6])) return false;
    } else if (m[7] === 'scope') { if (el !== scope) return false; }
    else if (m[7] === 'disabled') { if (!el.disabled) return false; }
    else if (m[7] === 'checked') { if (!el.checked) return false; }
    else if (m[7] === 'not') { if (matches(el, m[8], scope)) return false; }
    else throw new Error('minidom: no support for the selector ' + compound);
  }
  if (at < compound.length) throw new Error('minidom: no support for the selector ' + compound);
  return true;
}
function matchChain(el, parts, scope) {
  if (!matchCompound(el, parts[parts.length - 1], scope)) return false;
  if (parts.length === 1) return true;
  const op = parts[parts.length - 2];
  const rest = parts.slice(0, -2);
  if (op === '>') return !!el.parentElement && matchChain(el.parentElement, rest, scope);
  for (let n = el.parentElement; n; n = n.parentElement) if (matchChain(n, rest, scope)) return true;
  return false;
}
function matches(el, sel, scope) {
  return sel.split(',').some(one => {
    const parts = [];
    for (const tok of one.trim().replace(/\s*>\s*/g, ' > ').split(/\s+/)) {
      if (tok === '>') parts[parts.length - 1] = '>';
      else parts.push(tok, ' ');
    }
    parts.pop();
    return matchChain(el, parts, scope);
  });
}
function select(root, sel) {
  const out = [];
  walk(root, n => { if (matches(n, sel, root)) out.push(n); });
  return out;
}

/* --- document, window ------------------------------------------------------ */

class Document extends Node {
  constructor() {
    super(9);
    this.focused = null;
    this.hidden = false;
    this.title = '';
    this.readyState = 'complete';
  }
  get visibilityState() { return this.hidden ? 'hidden' : 'visible'; }
  get activeElement() { return this.focused || this.body; }
  createElement(tag) { return new Element(tag); }
  createElementNS(ns, tag) { return new Element(tag, false); }
  createTextNode(text) { return new Text(text); }
  createDocumentFragment() { return new Node(11); }
  getElementById(id) { let hit = null; walk(this, n => { if (!hit && n.id === id) hit = n; }); return hit; }
  querySelectorAll(sel) { return select(this, sel); }
  querySelector(sel) { return select(this, sel)[0] || null; }
  execCommand() { return true; }
}

const windowTarget = new Target();
const document = new Document();
globalThis.document = document;
globalThis.window = globalThis;
globalThis.addEventListener = (...a) => windowTarget.addEventListener(...a);
globalThis.removeEventListener = (...a) => windowTarget.removeEventListener(...a);
globalThis.Element = Element;
globalThis.HTMLElement = Element;
globalThis.Node = Node;
document.documentElement = document.appendChild(new Element('html'));
document.head = document.documentElement.appendChild(new Element('head'));
document.body = document.documentElement.appendChild(new Element('body'));

const loc = new URL('http://app.test/app/settings');
const entries = [];
globalThis.location = {
  get pathname() { return loc.pathname; }, get search() { return loc.search; },
  get hash() { return loc.hash; }, get href() { return loc.href; }, get origin() { return loc.origin; },
  get host() { return loc.host; }, get hostname() { return loc.hostname; }, get protocol() { return loc.protocol; },
  reload() {},
};
const goTo = url => { loc.href = new URL(url, loc.href).href; };
globalThis.history = {
  state: null,
  pushState(_s, _t, url) { entries.push(loc.href); goTo(url); },
  replaceState(_s, _t, url) { goTo(url); },
  back() { if (entries.length) { goTo(entries.pop()); windowTarget.dispatchEvent(new Event('popstate')); } },
};
const stored = new Map();
globalThis.localStorage = {
  getItem: k => (stored.has(k) ? stored.get(k) : null),
  setItem: (k, v) => { stored.set(k, String(v)); },
  removeItem: k => { stored.delete(k); },
};
globalThis.innerWidth = 1280;
globalThis.innerHeight = 800;
globalThis.devicePixelRatio = 1;
globalThis.pageYOffset = 0;
globalThis.scrollTo = () => {};
globalThis.matchMedia = q => {
  const m = /min-width:\s*(\d+)px/.exec(q);
  return { matches: m ? globalThis.innerWidth >= Number(m[1]) : false, media: q, addEventListener() {}, removeEventListener() {} };
};
globalThis.getComputedStyle = el => el.style;
globalThis.requestAnimationFrame = fn => setTimeout(() => fn(now), 16);
globalThis.cancelAnimationFrame = id => clearTimeout(id);
Object.defineProperty(globalThis, 'navigator', { value: { userAgent: 'minidom', platform: '' }, configurable: true });

/* --- the server ------------------------------------------------------------ */

/** Answers: server.get['/api/config'] = (url, body) => ({ status, json, delay,
    down }). `down` is a network failure. Every request is in server.log, and
    how it ended in its `end`: 'ok', 'down', 'aborted', or null while it is out. */
export const server = { get: {}, post: {}, log: [] };

globalThis.fetch = (endpoint, init = {}) => new Promise((resolve, reject) => {
  const url = new URL(endpoint, loc.href);
  const method = (init.method || 'GET').toUpperCase();
  const body = init.body ? JSON.parse(init.body) : undefined;
  const entry = { method, path: url.pathname, query: Object.fromEntries(url.searchParams), body, at: now, end: null };
  server.log.push(entry);
  const route = (method === 'GET' ? server.get : server.post)[url.pathname];
  const a = (route && route(url, body)) || { status: 404, json: { error: 'no such route' } };
  const abort = () => {
    if (entry.end) return;
    entry.end = 'aborted';
    reject(new DOMException('aborted', 'AbortError'));
  };
  if (init.signal) {
    if (init.signal.aborted) { abort(); return; }
    init.signal.addEventListener('abort', abort);
  }
  setTimeout(() => {
    if (entry.end) return;
    entry.end = a.down ? 'down' : 'ok';
    if (a.down) { reject(new TypeError('Failed to fetch')); return; }
    const status = a.status || 200;
    const text = JSON.stringify(a.json === undefined ? {} : a.json);
    resolve({
      ok: status < 400, status,
      headers: { get: () => 'application/json' },
      text: () => Promise.resolve(text),
      json: () => Promise.resolve(JSON.parse(text)),
    });
  }, a.delay || 0);
});

/** Requests for one path, newest last. */
export const asked = path => server.log.filter(e => e.path === path);

/* --- what a person does ----------------------------------------------------- */

export function openAt(url) { goTo(url); }
export function setHidden(hidden) { document.hidden = hidden; document.dispatchEvent(new Event('visibilitychange')); }
export function type(el, text) {
  el.focus();
  el.value = text;
  el.dispatchEvent(new Event('input'));
}
export function press(el, key, held = {}) { el.dispatchEvent(new Event('keydown', { key, ...held })); }
export function choose(el, value) { el.value = value; el.dispatchEvent(new Event('change')); }
export function tickBox(el, on = true) { el.checked = on; el.dispatchEvent(new Event('change')); }

/** The first element whose own label (text or aria-label) is, or contains, `words`. */
export function byText(sel, words, root = document) {
  const all = root.querySelectorAll(sel);
  const name = n => (n.textContent || '').trim();
  return all.find(n => name(n) === words || n.getAttribute('aria-label') === words) ||
    all.find(n => name(n).includes(words)) || null;
}
/** What the toasts say now: [{ kind, title, detail }]. */
export function toasts() {
  return document.querySelectorAll('.toast').filter(t => !t.classList.contains('is-closing')).map(t => ({
    kind: (/toast--(\w+)/.exec(t.className) || [])[1],
    title: t.querySelector('.toast__title').textContent,
    detail: t.querySelector('.toast__detail').textContent,
  }));
}

/** The last line the Python side reads. */
export function report(value) { console.log(JSON.stringify(value)); process.exit(0); }
