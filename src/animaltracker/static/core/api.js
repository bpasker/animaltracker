/* ============================================================================
   core/api.js — every call to the aiohttp server.

   No view calls fetch() directly. This module owns:
     · URL building (query strings, path encoding that survives '+' and spaces)
     · timeouts and cancellation (every call takes an AbortSignal)
     · one error type, ApiError, carrying status, endpoint and the server's
       own words — the diagnostic empty states and error toasts quote them
     · the connection flag: the first failure that looks like "server gone"
       flips store.connected, and the first success flips it back.

   NOTHING here shows UI. A caller that swallows an ApiError without showing
   something is a bug (constraint 10).

   PUBLIC API
     api.cameras(opts)                       -> { cameras, timezone }
     api.recordings(query, opts)             -> { clips, total, archive_total,
                                                  offset, limit, has_more, facets }
     api.clip(path, opts)                    -> clip detail
     api.calendar(opts)                      -> { years, filters }
     api.day(date, query, opts)              -> { date, clips, summary }
     api.monitor(opts)                       -> monitor payload
     api.logs(query, opts)                   -> logs payload
     api.config(opts) / api.saveConfig(body, opts)
     api.probeCamera(body, opts)             -> { rtsp?, onvif?, env? }
     api.restart(opts)                       -> { status:'restarting', unit }
     api.setSecret({ name, value }, opts)    -> { status:'ok', name, set, live, backup }
     api.deleteClip(path, opts)              -> true
     api.bulkDelete(paths, opts)             -> { deleted_count, ... }
     api.reprocess(path, settings, opts)     -> server payload
     api.processingLog(path, opts)           -> { exists, ... }
     api.saveClip(cameraId, opts)            -> server payload
     api.ptz.*                               -> PTZ control surface
     api.clipUrl(path) / api.thumbUrl(path)  -> media URLs (never fetched here)

     ApiError                                 { status, endpoint, detail }
     api.describe(err)                        -> one sentence a human can act on
     api.isDisconnected(err)                  -> the server is gone and the
                                                 app-wide toast already says so

   Every `opts` accepts { signal, timeout } — timeout defaults to 15s, or 0 to
   wait forever (used by nothing today; reprocess passes its own).
   ========================================================================= */

import { store } from './store.js';

var DEFAULT_TIMEOUT = 15000;

export function ApiError(message, info) {
  this.name = 'ApiError';
  this.message = message;
  this.status = (info && info.status) || 0;
  this.endpoint = (info && info.endpoint) || '';
  this.detail = (info && info.detail) || '';
  /* The decoded JSON error body when the server sent one ({ error, problems }). */
  this.body = (info && info.body) || null;
  this.cause = info && info.cause;
  /* Not a subclass of Error on purpose: Safari 15 loses the prototype chain
     through some transpiled paths, and every consumer checks .name. */
  this.stack = (info && info.cause && info.cause.stack) || new Error(message).stack;
}
ApiError.prototype.toString = function () { return this.name + ': ' + this.message; };

export function isAbort(err) {
  return !!err && (err.name === 'AbortError' || err.code === 20);
}

/* --- URLs ---------------------------------------------------------------- */

/** Encode a clip path ("cam1/2026/09/07/x.mp4") for a path segment position. */
export function encodePath(path) {
  return String(path || '').split('/').map(encodeURIComponent).join('/');
}

function qs(params) {
  if (!params) return '';
  var parts = [];
  for (var k in params) {
    if (!Object.prototype.hasOwnProperty.call(params, k)) continue;
    var v = params[k];
    if (v === null || v === undefined || v === '') continue;
    if (Array.isArray(v)) {
      if (!v.length) continue;
      v = v.join(',');
    }
    parts.push(encodeURIComponent(k) + '=' + encodeURIComponent(String(v)));
  }
  return parts.length ? '?' + parts.join('&') : '';
}
export { qs };

/* --- The one fetch ------------------------------------------------------- */

function request(method, endpoint, opts) {
  var o = opts || {};
  var timeout = o.timeout === undefined ? DEFAULT_TIMEOUT : o.timeout;
  var ctrl = null;
  var signal = o.signal;
  var timer = null;
  var timedOut = false;

  /* Compose the caller's signal with our timeout. AbortSignal.any() is far
     newer than the iOS 15 floor, so it is done by hand, and `timedOut`
     separates "we gave up" from "the caller cancelled". */
  if (timeout > 0 && typeof AbortController === 'function') {
    ctrl = new AbortController();
    timer = setTimeout(function () { timedOut = true; ctrl.abort(); }, timeout);
    if (signal) {
      if (signal.aborted) ctrl.abort();
      else signal.addEventListener('abort', function () { ctrl.abort(); });
    }
    signal = ctrl.signal;
  }

  var init = { method: method, signal: signal, credentials: 'same-origin' };
  init.headers = { 'Accept': 'application/json' };
  if (o.body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(o.body);
  }
  if (o.keepalive) init.keepalive = true;

  function timeoutError(err) {
    return new ApiError('The request timed out after ' + Math.round(timeout / 1000) + 's.',
      { status: 0, endpoint: endpoint, cause: err });
  }

  /* A body that stops arriving is cut off by the same timeout as the
     headers; one cancelled by the caller stays a cancel. */
  function bodyFailed(err) {
    if (timedOut) throw timeoutError(err);
    if (isAbort(err)) throw err;
    return null;
  }

  return fetch(endpoint, init).then(function (res) {
    store.set({ connected: true });
    if (!res.ok) {
      return res.text().then(function (text) {
        if (timer) clearTimeout(timer);
        var body = null;
        if (text && text.charAt(0) === '{') {
          try { body = JSON.parse(text); } catch (e) { body = null; }
        }
        var detail = body && typeof body.error === 'string' ? body.error : (text || '').slice(0, 400);
        throw new ApiError(
          httpMessage(res.status, endpoint),
          { status: res.status, endpoint: endpoint, detail: detail, body: body }
        );
      }, function (err) {
        if (timer) clearTimeout(timer);
        bodyFailed(err);
        throw new ApiError(httpMessage(res.status, endpoint),
          { status: res.status, endpoint: endpoint });
      });
    }
    if (o.raw) {
      /* The caller reads the body itself, past the reach of this timeout. */
      if (timer) clearTimeout(timer);
      return res;
    }
    var type = res.headers.get('Content-Type') || '';
    var body = type.indexOf('application/json') < 0 ? res.text() : res.json();
    return body.then(function (value) {
      if (timer) clearTimeout(timer);
      return value;
    }, function (err) {
      if (timer) clearTimeout(timer);
      /* Cancelled while the body was still arriving (a newer reload took
         over): the caller's abort, not a bad response. */
      bodyFailed(err);
      throw new ApiError('The server sent a malformed response.',
        { status: res.status, endpoint: endpoint, cause: err });
    });
  }, function (err) {
    if (timer) clearTimeout(timer);
    if (isAbort(err) && !timedOut) throw err;         /* caller cancelled */
    if (timedOut) throw timeoutError(err);
    /* A network-level failure is the "server gone" case. */
    store.set({ connected: false });
    throw new ApiError('Could not reach the Animal Tracker server.',
      { status: 0, endpoint: endpoint, cause: err });
  });
}

function httpMessage(status, endpoint) {
  if (status === 403) return 'The server refused that path.';
  if (status === 404) return 'Not found on the server.';
  if (status === 409) return 'That job is already running.';
  if (status >= 500) return 'The server failed while handling ' + endpoint + '.';
  return 'The server rejected the request (HTTP ' + status + ').';
}

/**
 * One sentence naming the cause and, where there is one, the remedy.
 * Used by every toast and every .empty--error.
 */
function describe(err) {
  if (!err) return 'Something failed, and the failure carried no detail.';
  if (isAbort(err)) return 'The request was cancelled.';
  if (err.name === 'ApiError') {
    var text = err.message;
    if (err.detail) text += ' ' + err.detail;
    return sentence(text);
  }
  return sentence(String(err.message || err));
}

/* The server's own words rarely end in a full stop, and callers append a
   sentence of their own: "CUDA out of memory It is still on disk." */
function sentence(text) {
  var t = String(text).trim();
  return !t || /[.!?…]$/.test(t) ? t : t + '.';
}

/**
 * True when the request got no answer while store.connected is false: the
 * app-wide "Disconnected" toast (app.js) is already up, so a background poll
 * adds nothing by reporting its own failure. What the user asked for still
 * reports it, with its Retry.
 */
function isDisconnected(err) {
  return !!err && err.name === 'ApiError' && err.status === 0 && store.get('connected') === false;
}

/* --- The typed surface --------------------------------------------------- */

export var api = {
  ApiError: ApiError,
  describe: describe,
  isDisconnected: isDisconnected,
  isAbort: isAbort,
  encodePath: encodePath,

  /** Media URLs. Never fetched here — they go into <img src> / <video src>. */
  clipUrl: function (path) { return '/clips/' + encodePath(path); },
  thumbUrl: function (pathOrUrl) {
    var s = String(pathOrUrl || '');
    if (s.indexOf('/') === 0 || s.indexOf('http') === 0) return s;
    return '/clips/' + encodePath(s);
  },

  cameras: function (opts) {
    return request('GET', '/api/cameras', opts);
  },

  /**
   * query: { camera, species, from, to, q, sort, limit, offset }
   * camera/species may be arrays; they are joined with commas (OR within a
   * category, AND across categories — the server's semantics).
   */
  recordings: function (query, opts) {
    return request('GET', '/api/recordings' + qs(query), opts);
  },

  clip: function (path, opts) {
    return request('GET', '/api/clip/' + encodePath(path), opts);
  },

  /** The clips before and after this one in the list `query` describes (the
      filters and sort of /api/recordings): { prev, next, index, total }.
      All null but the total when the clip is not in that list. */
  neighbors: function (path, query, opts) {
    return request('GET', '/api/recordings/neighbors' +
      qs(Object.assign({ path: path }, query || {})), opts);
  },

  calendar: function (opts) {
    return request('GET', '/api/recordings/calendar', opts);
  },

  /** query: { camera, species } — single values; the server matches species
      as a case-insensitive substring, so multi-select is refined client-side. */
  day: function (date, query, opts) {
    return request('GET', '/api/recordings/day/' + encodeURIComponent(date) + qs(query), opts);
  },

  /** Whose yard there is and what it can show: { enabled, preparing, days,
      cameras, camera, views: [{ id, kind:'day'|'animal', count, … }] }.
      query: { camera } — absent = the first that has one. */
  yard: function (query, opts) {
    return request('GET', '/api/yard' + qs(query), opts);
  },

  /** One day or one animal of it: its film, and where everybody is when. */
  yardView: function (camera, id, opts) {
    return request('GET', '/api/yard/' + encodeURIComponent(camera) + '/' + encodeURIComponent(id), opts);
  },

  monitor: function (opts) {
    return request('GET', '/api/monitor', opts);
  },

  logs: function (query, opts) {
    return request('GET', '/api/logs' + qs(query), opts);
  },

  /** The validated cameras.yml plus runtime annotations (configstore.py). */
  config: function (opts) {
    return request('GET', '/api/config', opts);
  },

  /** body: { general: {...}, cameras: [{ id, ... }, ...] } — cameras missing
      from the list are removed, unknown ids are added. The server validates,
      backs up and writes the file, then applies what it can live. */
  saveConfig: function (body, opts) {
    return request('POST', '/api/config', Object.assign({ body: body }, opts || {}));
  },

  /** body: any of { rtsp: { uri, transport }, onvif: { host, port,
      username_env, password_env }, env: [names] }. Probes run server-side;
      credentials are looked up by env name and never travel. */
  probeCamera: function (body, opts) {
    return request('POST', '/api/config/probe',
      Object.assign({ body: body, timeout: 30000 }, opts || {}));
  },

  /** Restart the service through systemd. 501 when not running under it. */
  restart: function (opts) {
    return request('POST', '/api/system/restart', Object.assign({ timeout: 10000 }, opts || {}));
  },

  /** body: { name, value } — written to config/secrets.env and into the
      running process; an empty value removes the variable. Only names the
      saved configuration references are accepted, and nothing ever returns
      the value. */
  setSecret: function (body, opts) {
    return request('POST', '/api/secrets', Object.assign({ body: body }, opts || {}));
  },

  /* The server deletes for real — there is no soft-delete window on disk.
     The undo affordance in the UI is therefore a DEFERRED delete: the view
     holds the request until the toast's deadline expires. */
  deleteClip: function (path, opts) {
    return request('DELETE', '/recordings?path=' + encodeURIComponent(path), opts)
      .then(function () { return true; });
  },

  /* No timeout: the server removes hundreds of clips one at a time, and
     giving up on the answer reported a failure while it carried on. */
  bulkDelete: function (paths, opts) {
    return request('POST', '/recordings/bulk_delete',
      Object.assign({ body: { paths: paths }, timeout: 0 }, opts || {}));
  },

  reprocess: function (path, settings, opts) {
    var body = Object.assign({ path: path }, settings || {});
    return request('POST', '/recordings/reprocess',
      Object.assign({ body: body, timeout: 0 }, opts || {}));
  },

  processingLog: function (path, opts) {
    return request('GET', '/recordings/log/' + encodePath(path), opts);
  },

  saveClip: function (cameraId, opts) {
    return request('POST', '/save_clip/' + encodeURIComponent(cameraId),
      Object.assign({ timeout: 30000 }, opts || {}));
  },

  ptz: {
    move: function (id, vec, opts) {
      return request('POST', '/ptz/' + encodeURIComponent(id),
        Object.assign({ body: Object.assign({ action: 'move' }, vec) }, opts || {}));
    },
    stop: function (id, opts) {
      return request('POST', '/ptz/' + encodeURIComponent(id),
        Object.assign({ body: { action: 'stop' } }, opts || {}));
    },
    position: function (id, opts) {
      return request('GET', '/ptz/' + encodeURIComponent(id) + '/position', opts);
    },
    mode: function (id, opts) {
      return request('GET', '/ptz/' + encodeURIComponent(id) + '/mode', opts);
    },
    presets: function (id, opts) {
      return request('GET', '/ptz/' + encodeURIComponent(id) + '/presets', opts);
    },
    setPatrolPresets: function (id, tokens, opts) {
      return request('POST', '/ptz/' + encodeURIComponent(id) + '/presets',
        Object.assign({ body: { presets: tokens } }, opts || {}));
    },
    gotoPreset: function (id, token, opts) {
      /* The server reads `preset_token`; this sent `token`, so every recall was a 400. */
      return request('POST', '/ptz/' + encodeURIComponent(id) + '/goto_preset',
        Object.assign({ body: { preset_token: token } }, opts || {}));
    },
    savePreset: function (id, name, opts) {
      return request('POST', '/ptz/' + encodeURIComponent(id) + '/save_preset',
        Object.assign({ body: { name: name } }, opts || {}));
    },
    patrol: function (id, enabled, opts) {
      return request('POST', '/ptz/' + encodeURIComponent(id) + '/patrol',
        Object.assign({ body: { enabled: !!enabled } }, opts || {}));
    },
    track: function (id, enabled, opts) {
      return request('POST', '/ptz/' + encodeURIComponent(id) + '/track',
        Object.assign({ body: { enabled: !!enabled } }, opts || {}));
    },
    returnDelay: function (id, seconds, opts) {
      return request('POST', '/ptz/' + encodeURIComponent(id) + '/return_delay',
        Object.assign({ body: { delay: seconds } }, opts || {}));
    },
    debug: function (opts) { return request('GET', '/ptz/debug', opts); },
    setDebug: function (enabled, opts) {
      return request('POST', '/ptz/debug',
        Object.assign({ body: { enabled: !!enabled } }, opts || {}));
    }
  },

  /** Escape hatch for anything not yet wrapped. Same error contract. */
  request: request
};
