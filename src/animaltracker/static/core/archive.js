/* ============================================================================
   core/archive.js — the archive as visits, kept up to date for whoever shows it.

   The whole list is small (60 kB on the wire), so there is one copy of it in
   the page and every search, neighbour and count is read from that. While
   somebody watches and the page is visible it is asked for again every minute;
   the server answers in a few bytes when nothing changed.

   A clip that is being deleted (store.deletingClips) is not in it, so a list
   never shows what a tap would open on nothing.

     archive.world                 the world of core/ask.js, or null before the
                                   first answer
     archive.error                 why there is none, or why it may be old
     archive.watch(fn)             fn() now, if there is a world or an error,
                                   and after every change -> stop()
     archive.refresh()             ask now; after anything that changed a clip
     archive.warm()                have it ready for a page that opens later
     archive.nameNow(path)         what a clip is called by now, its analysis
                                   may have renamed it; null once it is gone
     archive.whoIs(path)           "a raccoon", "the golden dog"; '' when unknown
   ========================================================================= */

import { api } from './api.js';
import { store, clipKey, isClipDeleting } from './store.js';
import { makeWorld } from './ask.js';
import { oneOf } from './words.js';

var EVERY_MS = 60000;

var watchers = [];
var payload = null;
var asking = null;              /* the request under way */
var again = false;              /* another was wanted meanwhile */
var askedAt = 0;
var timer = null;
var day = null;

function tell() {
  watchers.slice().forEach(function (fn) {
    try { fn(); } catch (err) { if (window.console) console.error('[archive] a watcher failed', err); }
  });
}

function rebuild() {
  if (!payload) return;
  day = new Date().getDate();
  archive.world = makeWorld(payload, isClipDeleting);
}

function ask() {
  if (asking) { again = true; return asking; }
  askedAt = Date.now();
  asking = api.visits().then(function (answer) {
    var same = payload && answer.tag && payload.tag === answer.tag && !archive.error && day === new Date().getDate();
    payload = answer;
    archive.error = null;
    if (!same) { rebuild(); tell(); }
  }, function (err) {
    archive.error = err;
    tell();
  }).then(function () {
    asking = null;
    if (again) { again = false; return ask(); }
    plan();
  });
  return asking;
}

/* The next look, while there is somebody to look for. */
function plan() {
  if (timer) { window.clearTimeout(timer); timer = null; }
  if (!watchers.length || document.hidden) return;
  timer = window.setTimeout(ask, Math.max(0, askedAt + EVERY_MS - Date.now()));
}

export var archive = {
  world: null,
  error: null,

  watch: function (fn) {
    watchers.push(fn);
    if (archive.world || archive.error) fn();
    if (!asking) { if (payload) plan(); else ask(); }
    return function () {
      var i = watchers.indexOf(fn);
      if (i >= 0) watchers.splice(i, 1);
    };
  },

  refresh: function () { return ask(); },

  warm: function () { return payload || asking ? asking || Promise.resolve() : ask(); },

  nameNow: function (path) { return (seek(path) || {}).path || null; },
  whoIs: function (path) { var it = seek(path); return it && it.who ? oneOf(it.who, it.pet) : ''; }
};

/* From the payload, not the world: a clip whose deletion waits is in it. */
function seek(path) {
  var key = clipKey(path);
  var found = null;
  ((payload && payload.visits) || []).forEach(function (v) {
    v.clips.forEach(function (c) { if (clipKey(c.path) === key) found = { path: c.path, who: v.who, pet: !!v.pet }; });
  });
  return found;
}

document.addEventListener('visibilitychange', function () { if (!asking) plan(); });
store.select('deletingClips', function () { if (payload) { rebuild(); tell(); } });
