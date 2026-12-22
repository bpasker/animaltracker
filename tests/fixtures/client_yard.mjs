// What the yard page needs on top of client_dom.mjs: a canvas that takes
// drawing orders, films that play on the test's clock, pictures that load,
// and a history that goes back. Import it before the page's modules.
import { $, $$, boot, fire, serve, settle, status, tick } from './client_dom.mjs';

const win = globalThis;
const define = (name, value) => Object.defineProperty(win, name, { value, configurable: true, writable: true });
define('performance', { now: () => Date.now() });

export const phone = { w: 390, h: 700 };
export const films = [];                          // every video there is or was
export const drawn = [];                          // names of the shaders, latest frame last
export const broken = new Set();                  // URLs that do not load
export const world = { webgl: true, plays: true, textures: 0 };

/* --- the graphics card: answers everything, remembers little --------------- */
function graphics() {
  let lost = false;
  const answers = {
    isContextLost: () => lost,
    getShaderParameter: () => true,
    getProgramParameter: () => 0,
    getExtension: () => ({ loseContext() { lost = true; } }),
    createTexture: () => { world.textures += 1; return { texture: true }; },
    deleteTexture: () => { world.textures -= 1; },
    drawArrays: () => { drawn.push(1); }
  };
  return new Proxy({}, { get: (t, k) => answers[k] || (/^[A-Z0-9_]+$/.test(String(k)) ? k : () => ({})) });
}
const flat = () => new Proxy({}, { get: () => () => {}, set: () => true });

/* --- films ----------------------------------------------------------------- */
function film(e) {
  let at = 0;
  const later = (fn, ms) => setTimeout(() => { if (e.isConnected) fn(); }, ms);
  const tell = type => { if (typeof e['on' + type] === 'function') e['on' + type](); fire(e, type, { bubbles: false }); };
  Object.assign(e, { readyState: 0, seeking: false, duration: 60, ended: false });
  Object.defineProperty(e, 'currentTime', { get: () => at, set: t => {
    at = t;
    e.seeking = true;
    later(() => { e.seeking = false; tell('seeked'); }, 30);
  } });
  Object.defineProperty(e, 'src', { get: () => e.getAttribute('src') || '', set: v => { e.setAttribute('src', v); arrive(); } });
  const arrive = () => later(() => {
    if (!e.src) return;
    if (broken.has(e.src)) { tell('error'); return; }
    e.readyState = 4;
    tell('loadedmetadata');
    tell('loadeddata');
  }, 40);
  e.load = () => {};
  e.play = () => {
    if (!world.plays) return Promise.reject(Object.assign(new Error('Not now'), { name: 'NotAllowedError' }));
    e.paused = false;
    return Promise.resolve();
  };
  e.step = dt => { if (!e.paused && !e.seeking && e.src) at = e.loop ? (at + dt) % e.duration : at + dt; };
  films.push(e);
}
setInterval(() => films.forEach(e => e.step(0.05)), 50);

const make = document.createElement;
document.createElement = tag => {
  const e = make(tag);
  if (tag === 'canvas') e.getContext = kind => (kind === '2d' ? flat() : (world.webgl ? graphics() : null));
  if (tag === 'video') film(e);
  return e;
};
define('Image', class {
  set src(url) { setTimeout(() => { if (broken.has(url)) this.onerror(); else this.onload(); }, 20); }
});

Object.getPrototypeOf(document.body).getBoundingClientRect = function () {
  const tag = this.classList.contains('yard__tag');
  const w = tag ? 90 : phone.w;
  const h = tag ? 26 : phone.h;
  return { left: 0, top: 0, width: w, height: h, right: w, bottom: h };
};

/* --- a history that goes back ---------------------------------------------- */
const put = win.history.replaceState;             // the stub's: moves its location
const entries = [{ url: '/app/recordings', state: null }];
let here = 0;
define('history', {
  get state() { return entries[here].state; },
  get length() { return entries.length; },
  pushState(state, t, url) { entries.splice(++here, entries.length, { url, state }); put(null, '', url); },
  replaceState(state, t, url) { entries[here] = { url: url || entries[here].url, state }; put(null, '', entries[here].url); },
  go(n) {
    const to = here + n;
    if (to < 0 || to >= entries.length) return;
    setTimeout(() => { here = to; put(null, '', entries[here].url); fire(win, 'popstate', { state: entries[here].state }); }, 5);
  },
  back() { this.go(-1); },
  forward() { this.go(1); }
});
export const back = async () => { win.history.back(); await tick(900); };
export const depth = () => here;
export const at = () => win.location.pathname + win.location.search;

/* --- a yard ----------------------------------------------------------------- */
const line = (n, a, b) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));

/** A visit from x0 to x1 that is in the loop from `off` on. */
export function visit(id, name, off, x0, x1, more) {
  const n = 150;
  const whole = 80;
  return Object.assign({
    id, name, pet: false, species: name, off, cell: 0, n, a: 10, night: 1, gain: [1, 1, 1], ex: 1, exw: 1,
    crop: [0, 0, 1, 1], pw: 480, ph: 320, date: '2026-12-10', time: '2026-12-10T18:06:00',
    clip: 'back/2026/12/10/' + id + '_x.mp4', plate: '/yard/back/visits/' + id + '.plate.jpg',
    x: line(n, x0, x1), y: line(n, 700, 700), w: line(n, 200, 200), h: line(n, 150, 150),
    m: line(n, 1, 1), ox: line(n, x0, x1), oy: line(n, 500, 500),
    whole: { t0: 5, t1: 24.75, runs: [[5, 24.75]], x: line(whole, x0, x1), y: line(whole, 700, 700),
             w: line(whole, 200, 200), h: line(whole, 150, 150) }
  }, more);
}

const DAY = [visit('1796990001', 'Deer', 0, 500, 2000), visit('1796990002', 'Deer', 40, 2200, 600),
  visit('1796990003', 'Spotted dog', 80, 1300, 1500, { pet: true, clip: 'back/2026/12/10/1796990003_dog.mp4' })];
const EVE = [visit('1796900001', 'Raccoon', 0, 900, 1200, { date: '2026-12-09', time: '2026-12-09T05:20:00' })];
const DEER = DAY.slice(0, 2);

export const server = {
  index: {
    enabled: true, preparing: false, days: 7, camera: 'back',
    cameras: [{ id: 'back', name: 'Back Yard', location: 'Jess' }],
    views: [{ id: '2026-12-10', kind: 'day', date: '2026-12-10', count: 3, film: 'day-1.mp4' },
      { id: '2026-12-09', kind: 'day', date: '2026-12-09', count: 1, film: 'eve-1.mp4' },
      { id: 'spotted-dog', kind: 'animal', name: 'Spotted dog', count: 1, came: 9, film: 'dog-1.mp4' },
      { id: 'deer', kind: 'animal', name: 'Deer', count: 2, came: 2, film: 'deer-1.mp4' },
      { id: 'raccoon', kind: 'animal', name: 'Raccoon', count: 1, came: 1, film: 'raccoon-1.mp4' }]
  },
  visits: { '2026-12-10': DAY, '2026-12-09': EVE, deer: DEER, raccoon: EVE, 'spotted-dog': DAY.slice(2) },
  answer: null                                    // a test's own, tried first
};

serve(req => {
  const own = server.answer && server.answer(req);
  if (own !== undefined && own !== null) return own;
  if (req.path === '/api/yard') return server.index;
  const m = /^\/api\/yard\/([^/]+)\/(.+)$/.exec(req.path);
  if (!m || !server.visits[m[2]]) return m ? status(404, { error: 'Nobody is there any more' }) : undefined;
  const entry = server.index.views.find(v => v.id === m[2]);
  return { id: m[2], kind: entry.kind, date: entry.date || null, name: entry.name || null, camera: m[1],
    W: 2688, H: 1370, top: 150, fps: 15, loop: 300, cols: 4, rows: 1,
    film: '/yard/back/films/' + entry.film, ground: '/yard/back/grounds/g.jpg', visits: server.visits[m[2]] };
});

/** The page at a URL, with its yard up and gone into. */
export async function yard(base, url, wait) {
  const { router } = await import(base + 'core/router.js');
  router.register('/yard', (await import(base + 'views/yard.js')).view);
  win.history.replaceState(null, '', url);
  const app = await boot(base, url, ['recordings']);
  await tick(wait === undefined ? 4500 : wait);
  return app;
}

/** What a finger does at a point of the picture. */
export async function touch(x, y, to) {
  const c = $('.yard__picture');
  const p = (type, cx, cy) => fire(c, type, { pointerId: 1, pointerType: 'touch', clientX: cx, clientY: cy });
  p('pointerdown', x, y);
  for (const [cx, cy] of to || []) { p('pointermove', cx, cy); await tick(60); }
  const end = to && to.length ? to[to.length - 1] : [x, y];
  p('pointerup', end[0], end[1]);
  await tick(900);
}

export const Y = () => win.__atYard;
export const mode = () => Y().mode;
export const words = sel => { const e = $(sel); return e && !e.hidden ? e.textContent : null; };
export const choices = () => $$('.yard__choose .yard__pick').map(b => b.textContent);
/** Where on the screen somebody is. */
export const placeOf = id => {
  const s = Y();
  const it = s.scene.items.find(i => i.v.id === id);
  const u = Math.min(it.v.n - 1, s.scene.into(it));
  return [(it.v.x[u] - s.cam.x) * s.cam.s + s.vw / 2, (it.v.y[u] - s.cam.y) * s.cam.s + s.vh / 2];
};
await settle();
