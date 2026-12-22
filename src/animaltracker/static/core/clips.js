/* ============================================================================
   core/clips.js — what can be done to clips, the same from every page: delete
   with an Undo, analyse again, say who it is.

   All of it goes on after the page that asked has gone: the toasts belong to
   the app, and every list reads core/archive.js, which is told.
   ========================================================================= */

import { api } from './api.js';
import { archive } from './archive.js';
import { markClipsDeleting } from './store.js';
import { toast } from './toast.js';
import { plural } from './format.js';

/**
 * Delete clips: they leave every list at once and the disk when the Undo is
 * over. `detail` says which one, for a single clip.
 */
export function deleteClips(paths, detail) {
  var many = plural(paths.length, 'clip');
  markClipsDeleting(paths, 'pending');
  toast(many + ' deleted', {
    kind: 'danger',
    detail: detail || '',
    undo: {
      label: 'Undo',
      onUndo: function () { markClipsDeleting(paths, null); },
      onExpire: function () { send(paths, false); }
    }
  });
}

/* The analysis may rename a clip while its Undo is up. The server then knows no
   file of the old name, so what it did not find is looked up once more. */
function send(paths, again) {
  api.bulkDelete(paths, {}).then(function (res) {
    var results = (res && res.results) || [];
    var missing = results.filter(function (r) { return !r.success && r.message === 'File not found'; })
      .map(function (r) { return r.path; });
    var refused = results.filter(function (r) { return !r.success && r.message !== 'File not found'; });
    var gone = paths.filter(function (p) { return !results.some(function (r) { return r.path === p && !r.success; }); });
    markClipsDeleting(gone, 'gone');
    if (refused.length) {
      markClipsDeleting(refused.map(function (r) { return r.path; }), null);
      toast.error('Could not delete ' + plural(refused.length, 'clip'), {
        detail: String(refused[0].message || 'The server refused').replace(/[.!?]?$/, '.')
      });
    }
    return archive.refresh().then(function () {
      var renamed = missing.map(archive.nameNow).filter(Boolean);
      if (renamed.length && !again) send(renamed, true);
    });
  }).catch(function (err) {
    markClipsDeleting(paths, null);
    toast.error('Could not delete ' + plural(paths.length, 'clip'), {
      detail: api.describe(err),
      retry: function () { markClipsDeleting(paths, 'pending'); send(paths, again); }
    });
  });
}

/* The server answers a reanalysis once it is finished. Until then somebody
   else's may be running on the clip (409), or the connection may go while the
   server carries on (a phone that locks). Both end when the server is no longer
   working on the clip, so that is what is waited for. */
var LOOK_MS = 2000;

function analyse(path, settings) {
  return api.reprocess(path, settings ? { settings: settings } : null, {}).catch(function (err) {
    if (err && err.status === 409 && !settings) return whenDone(path, err, true);
    if (err && err.status === 0) return whenDone(path, err, false);
    throw err;
  });
}

function whenDone(path, err, seen) {
  return new Promise(function (resolve, reject) {
    function look() {
      if (document.hidden) { again(); return; }
      api.clip(path, { timeout: 10000 }).then(function (clip) {
        if (clip.reprocessing) { seen = true; again(); }
        else if (seen) resolve({ who: clip.who, path: path });
        else reject(err);                 /* it never reached the server, or was too quick to tell */
      }, function (e) {
        var to = e && e.status === 404 && e.body && e.body.renamed_to;
        if (to) resolve({ path: to });
        else if (e && e.status === 0) again();
        else reject(e);
      });
    }
    function again() { window.setTimeout(look, LOOK_MS); }
    look();
  });
}

/**
 * Run the analysis again over clips, one after the other; `settings` replaces
 * the pipeline's for this once. Resolves when all have been through it,
 * whichever page is up by then: progress and outcome are toasts.
 */
export function reanalyzeClips(paths, settings) {
  var done = 0;
  var failed = 0;
  var firstError = null;
  var t = toast.progress('Reanalyzing ' + plural(paths.length, 'clip'), {
    timeout: 0, detail: paths.length > 1 ? '0 of ' + paths.length + ' done' : 'You can leave this page.'
  });
  function step(i) {
    if (i >= paths.length) return Promise.resolve();
    return analyse(archive.nameNow(paths[i]) || paths[i], settings).then(function () { done++; }, function (err) {
      failed++;
      if (!firstError) firstError = err;
    }).then(function () {
      if (paths.length > 1) t.update({ detail: (done + failed) + ' of ' + paths.length + ' done' });
      return step(i + 1);
    });
  }
  return step(0).then(function () { return archive.refresh(); }).then(function () {
    t.close();
    if (!failed) {
      var name = paths.length === 1 ? archive.whoIs(paths[0]) : '';
      toast.success(plural(done, 'clip') + ' reanalyzed', { detail: name ? 'It says ' + name + '.' : '' });
      return;
    }
    toast.error('Could not reanalyze ' + plural(failed, 'clip'), {
      detail: api.describe(firstError) +
        (done ? ' The other ' + done + (done === 1 ? ' was' : ' were') + ' reanalyzed.' : ''),
      retry: paths.length === 1 ? function () { reanalyzeClips(paths, settings); } : null
    });
  });
}

/**
 * Say who a clip is of. `who` is { animal: 'Raccoon' }, { pet: 'Golden dog' } or
 * { animal: null } for what the analysis had said. `others` are the visit's
 * other clips, offered the same name in one more tap. Resolves to the clip's
 * path, which has the new name in it, or to null when it could not be done.
 */
export function nameClip(path, who, others) {
  return api.nameClip(path, who).then(function (res) {
    return archive.refresh().then(function () {
      var name = archive.whoIs(res.path);
      var rest = (others || []).length;
      toast.success(name ? 'Now ' + name : 'Name changed', rest ? {
        timeout: 8000,
        detail: 'The visit has ' + plural(rest, 'more clip') + '.',
        action: { label: rest === 1 ? 'Name it too' : 'Name them too', onClick: function () { nameRest(others, who); } }
      } : null);
      return res.path;
    });
  }, function (err) {
    toast.error('Could not change the name', {
      detail: (err && err.body && err.body.error) || api.describe(err),
      retry: err && err.status >= 400 && err.status < 500 ? null : function () { nameClip(path, who, others); }
    });
    return null;
  });
}

function nameRest(paths, who) {
  var failed = [];
  paths.reduce(function (before, path) {
    return before.then(function () { return api.nameClip(archive.nameNow(path) || path, who); })
      .catch(function (err) { failed.push(err); });
  }, Promise.resolve()).then(function () { return archive.refresh(); }).then(function () {
    if (failed.length) {
      toast.error('Could not change the name of ' + plural(failed.length, 'clip'), { detail: api.describe(failed[0]) });
    } else toast.success(plural(paths.length, 'more clip') + ' renamed');
  });
}
