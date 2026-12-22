/* ============================================================================
   core/store.js — the app's shared state, and the factory views use for their
   own local state.

   The store is deliberately dumb: a plain object, a shallow merge, and a
   synchronous notify carrying the list of keys that actually changed. There is
   no reactivity magic and no proxy — a view subscribes to the keys it cares
   about and patches its own DOM.

   THE CHROME SLICE
   A view never reaches into the frame around it. It DECLARES what it needs and
   app.js renders it:

     store.setChrome({
       title:    'Monitor',        // the window's title; on a page with a head
                                   // of its own (no 'bare') also its headline
       subtitle: 'Three cameras',  // a line under the headline
       actions:  [buttonEl, ...],  // beside the headline
       selbar:   selbarElement,    // a bar that floats over the page, or null
       mods:     ['bare']          // shell modifiers, without the 'shell--':
                                   // 'bare' has no head, the page draws it
     })

   app.js resets the whole slice between views, so a view only declares what
   it needs.

   PUBLIC API
     store.state                  the live state object (read, never mutate)
     store.get(key)
     store.set(patch)             shallow merge + notify
     store.setChrome(patch)       merge into state.chrome + notify ['chrome']
     store.subscribe(fn)          fn(state, changedKeys) -> unsubscribe()
     store.select(keys, fn)       notified only when one of `keys` changed
     createStore(initial)         same API, for a view's local state
   ========================================================================= */

function shallowEqual(a, b) {
  if (a === b) return true;
  if (a instanceof Set && b instanceof Set) {
    if (a.size !== b.size) return false;
    var same = true;
    a.forEach(function (v) { if (!b.has(v)) same = false; });
    return same;
  }
  return false;
}

export function createStore(initial) {
  var state = Object.assign({}, initial || {});
  var subs = [];

  function notify(keys) {
    if (!keys.length) return;
    /* Copy first: a subscriber may unsubscribe during the walk. */
    var list = subs.slice();
    for (var i = 0; i < list.length; i++) {
      try {
        list[i](state, keys);
      } catch (err) {
        /* One broken subscriber must not stop the rest of the app. */
        if (window.console) console.error('[store] subscriber failed', err);
      }
    }
  }

  var api = {
    state: state,

    get: function (key) { return state[key]; },

    set: function (patch) {
      var changed = [];
      for (var k in patch) {
        if (!Object.prototype.hasOwnProperty.call(patch, k)) continue;
        if (!shallowEqual(state[k], patch[k])) {
          state[k] = patch[k];
          changed.push(k);
        }
      }
      notify(changed);
      return api;
    },

    /** Force a notify even when the reference did not change (mutated array). */
    touch: function () {
      notify(Array.prototype.slice.call(arguments));
      return api;
    },

    setChrome: function (patch) {
      var next = Object.assign({}, state.chrome || {}, patch);
      state.chrome = next;
      notify(['chrome']);
      return api;
    },

    subscribe: function (fn) {
      subs.push(fn);
      var live = true;
      return function unsubscribe() {
        if (!live) return;
        live = false;
        var i = subs.indexOf(fn);
        if (i >= 0) subs.splice(i, 1);
      };
    },

    select: function (keys, fn) {
      var want = Array.isArray(keys) ? keys : [keys];
      return api.subscribe(function (s, changed) {
        for (var i = 0; i < changed.length; i++) {
          if (want.indexOf(changed[i]) >= 0) { fn(s, changed); return; }
        }
      });
    }
  };

  return api;
}

/* --- The application store -------------------------------------------------
   Keys owned here:
     cameras      [] from /api/cameras
     timezone     server timezone label
     camerasError Error | null
     camerasLoaded true once /api/cameras has answered (or failed) at least once
     connected    false once a fetch has failed; a toast says so
     restarting   true while Settings restarts the service on purpose, so the
                  outage that follows is not reported as a disconnection
     chrome       see above
     deletingClips { key: 'pending' | 'gone' } — see markClipsDeleting below
     visible      document visibility, so pollers can consult it
   ------------------------------------------------------------------------- */
export var store = createStore({
  cameras: [],
  timezone: '',
  camerasError: null,
  camerasLoaded: false,
  connected: true,
  restarting: false,
  visible: true,
  deletingClips: {},
  chrome: {}
});

/** What stays the same about a clip when its analysis renames it: camera, day
    and the number its file begins with. A clip saved by hand begins with
    "manual", as all of them do, and is never renamed: its whole name. */
export function clipKey(path) {
  return String(path).replace(/([^/]*)$/, function (name) { return (/^\d{9,10}(?=[_.])/.exec(name) || [name])[0]; });
}

/**
 * Clips somebody has deleted: 'pending' while the Undo is still up, 'gone' once
 * the server has removed them, null when they were put back. The page that
 * deletes is not the page that lists, so the mark lives here. 'gone' stays: a
 * list fetched before the delete may still arrive, and a clip never comes back.
 */
export function markClipsDeleting(paths, state) {
  var next = Object.assign({}, store.get('deletingClips'));
  paths.forEach(function (path) {
    if (state) next[clipKey(path)] = state;
    else delete next[clipKey(path)];
  });
  store.set({ deletingClips: next });
}

export function isClipDeleting(path) {
  return !!store.get('deletingClips')[clipKey(path)];
}
