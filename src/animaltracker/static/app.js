/* ============================================================================
   app.js — boot, the frame around the pages, and the route table.

   THREE PLACES: Now (what the cameras see), the Yard (who came on a day), Find
   (every visit there is). Monitor and Settings belong to Now and are links on
   it. On a phone the places are a bar at the bottom, on a desktop at the top.

   WHAT THIS FILE OWNS (so a view never has to)
     · the places bar, and the head of a page that has no headline of its own
     · polling the cameras, paused while the document is hidden
     · the keyboard: "/" finds, "g" then n/y/f/m/s goes, "?" lists them,
       Escape closes what is on top
     · --page-pad, the content gutter of the pages with a head

   THE CHROME CONTRACT is in core/store.js. A view never reaches into the
   frame; it calls store.setChrome() and this file renders the result. The
   slice is reset before a view is mounted, so a view never cleans up.
   ========================================================================= */

import { h, clear, on } from './core/dom.js';
import { icon, installSprite } from './core/icons.js';
import { store } from './core/store.js';
import { router } from './core/router.js';
import { api } from './core/api.js';
import { archive } from './core/archive.js';
import { fromOldQuery } from './core/ask.js';
import { toast } from './core/toast.js';
import { dialog, closeTop, isOverlayOpen } from './core/overlay.js';
import { view as nowView } from './views/now.js';
import { view as cameraView } from './views/live.js';
import { view as yardView } from './views/yard.js';
import { view as findView } from './views/find.js';
import { view as visitView } from './views/visit.js';
import { view as monitorView } from './views/monitor.js';
import { view as settingsView } from './views/settings.js';

var CAMERA_POLL_MS = 5000;

/* `also`: the pages that belong to a place without being it. */
var PLACES = [
  { path: '/now', label: 'Now', icon: 'live', also: ['/live', '/monitor', '/settings'] },
  { path: '/yard', label: 'Yard', icon: 'paw', also: [] },
  { path: '/find', label: 'Find', icon: 'search', also: ['/clips'] }
];

var EMPTY_CHROME = { title: '', subtitle: '', actions: [], selbar: null, mods: [] };

/* ==========================================================================
   THE FRAME
   ========================================================================= */
function buildShell(root) {
  var shell = {};

  shell.places = h('nav.places', { 'aria-label': 'Places' }, PLACES.map(function (p) {
    return h('a.places__item', { href: router.href(p.path), dataset: { path: p.path } },
      icon(p.icon), h('span', { text: p.label }));
  }));

  /* The head of Monitor, Settings and one camera: the way back to Now, the
     headline, a line under it and the page's own buttons. */
  shell.title = h('h1.big', { tabIndex: -1 });
  shell.subtitle = h('p');
  shell.actions = h('div.head__actions');
  shell.head = h('header.head',
    h('a.link', { href: router.href('/now') }, h('span', 'Now')),
    h('div.head__row', shell.title, shell.actions), shell.subtitle);

  shell.main = h('main.main#main', { tabIndex: -1 });

  clear(root);
  root.appendChild(shell.places);
  root.appendChild(shell.head);
  root.appendChild(shell.main);
  root.removeAttribute('aria-busy');

  /* Polite announcements for route changes and counts. */
  shell.live = h('div.visually-hidden', { role: 'status', 'aria-live': 'polite' });
  document.body.appendChild(shell.live);
  return shell;
}

/* ==========================================================================
   POLLING — paused whenever the document is hidden
   ========================================================================= */
function createPoller(fn, intervalMs) {
  var timer = null;
  var running = false;
  /* Which start() a chain of ticks belongs to. A request that outlives a
     stop() and the start() after it must not schedule the next tick as well:
     every hide and show during a poll used to add a chain for good. */
  var run = 0;
  function tick(mine) {
    timer = null;
    var next = function () {
      if (!running || mine !== run) return;
      timer = window.setTimeout(function () { tick(mine); }, intervalMs);
    };
    fn().then(next, next);
  }
  return {
    start: function () {
      if (running) return;
      running = true;
      run += 1;
      tick(run);
    },
    stop: function () {
      running = false;
      if (timer) { clearTimeout(timer); timer = null; }
    }
  };
}

/* ==========================================================================
   BOOT
   ========================================================================= */
function boot() {
  installSprite();

  var root = document.getElementById('app');
  var shell = buildShell(root);
  store.setChrome(EMPTY_CHROME);

  /* --- the content gutter ------------------------------------------------ */
  /* On the root element, not the shell: the toast host is a child of <body>
     beside the shell and lines its toasts up on the same gutter. */
  document.documentElement.style.setProperty('--page-pad', 'var(--side)');

  /* --- chrome rendering -------------------------------------------------- */
  function renderChrome() {
    var c = store.get('chrome');
    var mods = c.mods || [];
    var bare = mods.indexOf('bare') >= 0;
    document.title = (c.title ? c.title + ', ' : '') + 'Animal Tracker';
    shell.head.hidden = bare;
    shell.title.textContent = c.title || 'Animal Tracker';
    shell.subtitle.textContent = c.subtitle || '';
    shell.subtitle.hidden = !c.subtitle;

    /* Re-appending the same nodes would drop focus mid-interaction, and a
       view calls setChrome() every time a count changes. Only rebuild when
       the set of nodes actually differs. */
    var acts = c.actions || [];
    var same = shell.actions.children.length === acts.length && acts.every(function (el, i) {
      return shell.actions.children[i] === el;
    });
    if (!same) {
      clear(shell.actions);
      acts.forEach(function (el) { shell.actions.appendChild(el); });
    }

    /* The selection bar is chrome, not a modal: a child of .shell. */
    var existing = root.querySelector(':scope > .selbar');
    if (existing && existing !== c.selbar) existing.remove();
    if (c.selbar && existing !== c.selbar) root.appendChild(c.selbar);

    root.className = ['shell'].concat(c.selbar ? 'shell--selbar' : [],
      mods.map(function (m) { return 'shell--' + m; })).join(' ');
  }
  store.select(['chrome'], renderChrome);

  /* --- connection banner ------------------------------------------------- */
  /* Not while Settings restarts the service: that outage is the point, and
     its own progress toast says so. */
  var offlineToast = null;
  store.select(['connected', 'restarting'], function (s) {
    var down = !s.connected && !s.restarting;
    if (down && !offlineToast) {
      offlineToast = toast.error('Disconnected from the Animal Tracker server', {
        detail: 'What is on screen stays readable; anything that needs the server fails until it answers again.'
      });
    } else if (!down && offlineToast) {
      offlineToast.close();
      offlineToast = null;
    }
  });

  /* --- routes ------------------------------------------------------------ */
  router.register('/', moved(function () { return router.href('/now'); }));
  router.register('/now', fresh(nowView));
  router.register('/live', moved(function (ctx) {
    /* One camera has a page; all of them are Now. */
    return ctx.query.camera ? null : router.href('/now');
  }, cameraView));
  router.register('/yard', fresh(yardView));
  router.register('/find', fresh(findView));
  router.register('/recordings', moved(function (ctx) { return router.href('/find', fromOldQuery(ctx.query)); }));
  router.register('/clips/:path*', fresh(visitView));
  router.register('/monitor', fresh(monitorView));
  router.register('/settings', fresh(settingsView));
  router.setFallback(fresh(notFoundView));

  var popped = false;
  on(window, 'popstate', function () {
    popped = true;
    window.setTimeout(function () { popped = false; }, 0);
  });

  router.subscribe(function (ctx) {
    Array.prototype.forEach.call(shell.places.children, function (a, i) {
      var here = [PLACES[i].path].concat(PLACES[i].also).some(function (p) {
        return ctx.path === p || ctx.path.indexOf(p + '/') === 0;
      });
      if (here) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    });

    /* A new page starts at its top; Back returns to where it was, which the
       browser does itself. */
    if (ctx.first !== false && !popped) window.scrollTo(0, 0);

    /* Focus lands on a new page's headline; the shell announces the page. A
       query the page took in place (a search, a settings section) leaves the
       focus on the control that set it. A control that went with what it
       changed has left the focus on <body>, which is nowhere. */
    var arrived = ctx.first !== false;
    window.setTimeout(function () {
      var target = shell.main.querySelector('h1') || (shell.head.hidden ? shell.main : shell.title);
      var lost = !document.activeElement || document.activeElement === document.body;
      if ((arrived || lost) && !isOverlayOpen()) target.focus({ preventScroll: true });
      if (arrived) shell.live.textContent = store.get('chrome').title;
    }, 0);
  });

  router.interceptLinks(document.body);
  router.start(shell.main);

  /* --- polling ----------------------------------------------------------- */
  var camPoll = createPoller(function () {
    return api.cameras().then(function (res) {
      store.set({
        cameras: res.cameras || [],
        timezone: res.timezone || '',
        camerasError: null,
        camerasLoaded: true
      });
    }, function (err) {
      if (api.isAbort(err)) return;
      store.set({ camerasError: err, camerasLoaded: true });
    });
  }, CAMERA_POLL_MS);

  function syncVisibility() {
    var visible = document.visibilityState !== 'hidden';
    store.set({ visible: visible });
    if (visible) camPoll.start(); else camPoll.stop();
  }
  on(document, 'visibilitychange', syncVisibility);
  syncVisibility();

  /* The visits, so that Find opens at once whenever it is opened. */
  archive.warm();

  /* A pending undo deadline must not be lost when the tab goes away. */
  on(window, 'pagehide', function () { toast.flush(); });

  installKeyboard();
}

/** A view that starts from an empty frame. */
function fresh(view) {
  var out = {
    mount: function (root, ctx) {
      store.setChrome(EMPTY_CHROME);
      view.mount(root, ctx);
    },
    unmount: function () { view.unmount(); }
  };
  if (view.update) out.update = function (ctx) { view.update(ctx); };
  return out;
}

/** An address that is now another one, or `view` where `to` says null. */
function moved(to, view) {
  var on_ = false;
  function go(ctx) {
    var url = to(ctx);
    /* Not from inside the navigation that is under way. */
    if (url) window.setTimeout(function () { router.navigate(url, { replace: true }); }, 0);
    return !!url;
  }
  return {
    mount: function (root, ctx) {
      on_ = false;
      if (go(ctx)) return;
      on_ = true;
      store.setChrome(EMPTY_CHROME);
      view.mount(root, ctx);
    },
    update: view && view.update ? function (ctx) { if (!go(ctx)) view.update(ctx); } : null,
    unmount: function () { if (on_) view.unmount(); }
  };
}

/* ==========================================================================
   THE KEYBOARD
   ========================================================================= */
function isTypingTarget(el) {
  if (!el) return false;
  var tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable;
}

function find() {
  if (router.current.path !== '/find') router.go('/find', {});
  /* After the frame has put the focus on the new page's headline. */
  window.setTimeout(function () {
    var field = document.getElementById('at-find');
    if (field) field.focus();
  }, 0);
}

function installKeyboard() {
  var chord = null;

  on(document, 'keydown', function (ev) {
    if (ev.defaultPrevented) return;

    if ((ev.metaKey || ev.ctrlKey) && (ev.key === 'k' || ev.key === 'K')) {
      ev.preventDefault();
      if (!isOverlayOpen()) find();
      return;
    }
    if (ev.key === 'Escape') {
      if (closeTop()) ev.preventDefault();
      return;
    }
    if (isTypingTarget(ev.target) || isOverlayOpen()) return;
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;

    if (chord) {
      window.clearTimeout(chord);
      chord = null;
      var dest = { n: '/now', y: '/yard', f: '/find', m: '/monitor', s: '/settings' }[ev.key.toLowerCase()];
      if (dest) { ev.preventDefault(); router.go(dest, {}); }
      return;
    }
    if (ev.key === '/') {
      ev.preventDefault();
      find();
    } else if (ev.key === 'g') {
      chord = window.setTimeout(function () { chord = null; }, 1200);
    } else if (ev.key === '?') {
      ev.preventDefault();
      openShortcuts();
    }
  });
}

function openShortcuts() {
  var rows = [
    ['/', 'Find somebody'],
    ['g, then n y f m s', 'Go to Now, Yard, Find, Monitor or Settings'],
    ['Arrows', 'In Find: from picture to picture. In the yard: the visitor before or after'],
    ['j and k', 'On a visit: the one before, the one after'],
    ['Space', 'On a visit: stop and go on'],
    ['Left and right', 'On a visit: 5 seconds back or on, one frame with Shift'],
    ['Shift and click', 'While selecting: everything in between'],
    ['Escape', 'Close what is on top, or stop selecting']
  ];
  dialog({
    role: 'dialog', title: 'On the keyboard', width: 560,
    content: h('dl.keys', rows.map(function (r) { return [h('dt', { text: r[0] }), h('dd', { text: r[1] })]; })),
    actions: [{ label: 'Close', variant: 'secondary', value: null, focus: true }]
  });
}

var notFoundView = {
  mount: function (root, ctx) {
    store.setChrome({ title: 'Nothing here', subtitle: 'No page answers to ' + ctx.url + '.' });
    root.appendChild(h('p', h('a.link', { href: router.href('/find') }, h('span', 'Find somebody'))));
  },
  unmount: function () {}
};

/* Modules are deferred, so the DOM is already parsed; the guard is for the
   case where this file is ever loaded with `async` from the head. */
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
else boot();
