/* ============================================================================
   core/overlay.js — every surface that sits above the page: dialog,
   full-screen panel, and the focus machinery they share.

   THE RULES, ENFORCED HERE SO NO CALLER HAS TO REMEMBER THEM
     · document.activeElement is stored on open and restored on close.
     · Focus moves INTO the surface (the least destructive control in a
       destructive dialog; the first field otherwise).
     · Tab is trapped. Escape closes. Outside click closes a dialog
       that is not an alert.
     · Everything outside the surface gets `inert` + aria-hidden, and the body
       scroll is locked with position:fixed/top:-Npx and restored exactly.
     · Overlays are appended to <body> as siblings of .shell, so no
       transformed ancestor can trap them in a stacking context.
     · The exit animation runs on .is-closing for one duration, then the node
       is removed.

   PUBLIC API
     focusTrap(el, opts)          -> { release() }
     lockScroll() / unlockScroll()
     dialog(opts)                 -> handle { el, body, close(v), result }
     panel(opts)                  -> handle { el, close() }   the whole screen, for a
                                     choice: { label, content, initialFocus, onClose }
     isOverlayOpen()              -> boolean
     requiredField(field, input, message) -> { show() }  inline "needs a value"

   dialog(opts)
     { title, body, stakes, tone:'danger'|'plain', icon:'alert',
       content: Node | function(host),         // custom body
       width: 720,                             // px cap, default 440 via CSS
       actions: [{ label, value, variant, focus:true, disabled,
                   onSelect, keepOpen }],        // keepOpen: onSelect closes
       role: 'alertdialog' | 'dialog',
       dismissible: true,                      // Escape / outside click
       onClose: function (value) {} }
     -> handle.result is a Promise of the chosen action's `value` (null when
        dismissed).
   ========================================================================= */

import { h, on } from './dom.js';
import { icon } from './icons.js';

var FOCUSABLE = 'a[href],area[href],button:not([disabled]),input:not([disabled])' +
  ':not([type="hidden"]),select:not([disabled]),textarea:not([disabled]),' +
  'iframe,object,embed,summary,video[controls],audio[controls],[tabindex]';

var openCount = 0;
var scrollY = 0;
var stack = [];

function focusables(root) {
  var out = [];
  var nodes = root.querySelectorAll(FOCUSABLE);
  for (var i = 0; i < nodes.length; i++) {
    var el = nodes[i];
    if (el.disabled) continue;
    if (el.getAttribute('tabindex') === '-1') continue;
    if (el.offsetParent === null && el.getClientRects().length === 0) continue;
    out.push(el);
  }
  return out;
}

export function isOverlayOpen() { return stack.length > 0; }

export function lockScroll() {
  openCount += 1;
  if (openCount > 1) return;
  scrollY = window.pageYOffset || document.documentElement.scrollTop || 0;
  document.body.style.top = (-scrollY) + 'px';
  document.body.classList.add('is-locked');
}

export function unlockScroll() {
  openCount = Math.max(0, openCount - 1);
  if (openCount > 0) return;
  document.body.classList.remove('is-locked');
  document.body.style.top = '';
  window.scrollTo(0, scrollY);
}

/* The shell is the only thing outside an overlay; making it inert is both the
   ARIA story and the pointer story. Nested overlays share one count. */
function setOutsideInert(flag) {
  var shell = document.getElementById('app');
  if (!shell) return;
  if (flag) {
    shell.setAttribute('inert', '');
    shell.setAttribute('aria-hidden', 'true');
  } else {
    shell.removeAttribute('inert');
    shell.removeAttribute('aria-hidden');
  }
}

/**
 * Trap Tab inside `el` and restore focus on release.
 * opts: { onEscape, initial: Element|selector, returnTo: Element }
 */
export function focusTrap(el, opts) {
  var o = opts || {};
  var previous = o.returnTo || document.activeElement;

  function onKeyDown(ev) {
    if (ev.key === 'Escape' || ev.key === 'Esc') {
      if (o.onEscape) { ev.stopPropagation(); ev.preventDefault(); o.onEscape(); }
      return;
    }
    if (ev.key !== 'Tab') return;
    var list = focusables(el);
    if (!list.length) { ev.preventDefault(); el.focus(); return; }
    var first = list[0];
    var last = list[list.length - 1];
    var active = document.activeElement;
    if (ev.shiftKey && (active === first || !el.contains(active))) {
      ev.preventDefault(); last.focus();
    } else if (!ev.shiftKey && (active === last || !el.contains(active))) {
      ev.preventDefault(); first.focus();
    }
  }

  var offKey = on(document, 'keydown', onKeyDown, true);

  var target = null;
  if (o.initial) {
    target = typeof o.initial === 'string' ? el.querySelector(o.initial) : o.initial;
  }
  if (!target) target = focusables(el)[0] || el;
  /* rAF: an element inside an entering animation can measure as unfocusable. */
  window.requestAnimationFrame(function () {
    try { target.focus({ preventScroll: true }); } catch (e) { try { target.focus(); } catch (e2) {} }
  });

  return {
    release: function () {
      offKey();
      if (previous && previous.isConnected && typeof previous.focus === 'function') {
        try { previous.focus({ preventScroll: true }); } catch (e) { previous.focus(); }
      }
    }
  };
}

/* --- shared open/close plumbing ------------------------------------------ */

function openSurface(spec) {
  /* spec: { host, surface, scrim, dismissible, onDismiss, initial, modal } */
  var entry = { host: spec.host, closing: false };
  stack.push(entry);
  document.body.appendChild(spec.host);
  if (spec.modal !== false) {
    lockScroll();
    setOutsideInert(true);
  }
  entry.modal = spec.modal !== false;

  entry.trap = focusTrap(spec.surface, {
    onEscape: spec.dismissible === false ? null : spec.onDismiss,
    initial: spec.initial
  });

  entry.close = function (after) {
    if (entry.closing) return;
    entry.closing = true;
    var i = stack.indexOf(entry);
    if (i >= 0) stack.splice(i, 1);
    spec.surface.classList.add('is-closing');
    if (spec.scrim) spec.scrim.classList.add('is-closing');
    entry.trap.release();
    if (entry.modal) {
      setOutsideInert(stack.length > 0);
      unlockScroll();
    }
    window.setTimeout(function () {
      if (spec.host.parentNode) spec.host.parentNode.removeChild(spec.host);
      if (spec.scrim && spec.scrim.parentNode) spec.scrim.parentNode.removeChild(spec.scrim);
      if (after) after();
    }, spec.exit === undefined ? 220 : spec.exit);
  };

  return entry;
}

function makeScrim(onClick) {
  var scrim = h('div.scrim');
  if (onClick) scrim.addEventListener('click', onClick);
  document.body.appendChild(scrim);
  return scrim;
}

/* --- PANEL ---------------------------------------------------------------- */

export function panel(opts) {
  var el = h('div.panel', { role: 'dialog', 'aria-modal': 'true', 'aria-label': opts.label }, opts.content);
  var entry = openSurface({
    host: el, surface: el, scrim: null, exit: 0,
    onDismiss: function () { handle.close(); },
    initial: opts.initialFocus || null
  });
  var handle = {
    el: el,
    close: function () { entry.close(opts.onClose); }
  };
  return handle;
}

/* --- DIALOG -------------------------------------------------------------- */

export function dialog(opts) {
  var o = opts || {};
  var resolveResult;
  var result = new Promise(function (res) { resolveResult = res; });

  var host = h('div.dialog-host');
  var el = h('div.dialog', {
    role: o.role || 'alertdialog',
    'aria-modal': 'true'
  });
  if (o.width) el.style.width = 'min(' + o.width + 'px, 100%)';

  var titleId = 'at-dlg-title-' + Math.random().toString(36).slice(2, 8);
  var bodyId = titleId + '-body';

  if (o.tone === 'danger' || o.icon) {
    el.appendChild(h('div.dialog__icon', icon(o.icon || 'alert', { size: 'lg' })));
  }
  if (o.title) {
    el.appendChild(h('h2.dialog__title#' + titleId, { text: o.title }));
    el.setAttribute('aria-labelledby', titleId);
  }
  if (o.body) {
    el.appendChild(h('p.dialog__body#' + bodyId, { text: o.body }));
    el.setAttribute('aria-describedby', bodyId);
  }
  if (o.stakes) el.appendChild(h('span.dialog__stakes', { text: o.stakes }));

  var content = null;
  if (o.content) {
    content = h('div.stack');
    if (typeof o.content === 'function') o.content(content);
    else content.appendChild(o.content);
    el.appendChild(content);
  }

  var handle = null;
  function finish(value) {
    if (!handle) return;
    handle.closed = true;
    entry.close(function () {
      if (o.onClose) o.onClose(value);
      resolveResult(value);
    });
  }

  var initial = null;
  if (o.actions && o.actions.length) {
    var row = h('div.dialog__actions');
    for (var i = 0; i < o.actions.length; i++) {
      (function (action) {
        var btn = h('button.btn', {
          type: 'button',
          'class': 'btn--' + (action.variant || 'secondary'),
          disabled: !!action.disabled
        }, h('span.btn__label', { text: action.label }));
        btn.addEventListener('click', function () {
          if (action.onSelect) action.onSelect();
          if (action.keepOpen) return;
          finish(action.value === undefined ? action.label : action.value);
        });
        if (action.focus) initial = btn;
        row.appendChild(btn);
      }(o.actions[i]));
    }
    el.appendChild(row);
  }

  host.appendChild(el);
  var dismissible = o.dismissible !== false;
  var scrim = makeScrim(dismissible ? function () { finish(null); } : null);

  var entry = openSurface({
    host: host, surface: el, scrim: scrim,
    dismissible: dismissible,
    onDismiss: function () { finish(null); },
    initial: initial || (o.initialFocus || null)
  });

  handle = {
    el: el,
    body: content,
    closed: false,
    result: result,
    close: function (value) { finish(value === undefined ? null : value); }
  };
  return handle;
}

/**
 * A dialog's "this needs a value" line, shown on the field instead of
 * closing the dialog over a toast. Pair it with an action that has
 * keepOpen: true and closes the dialog itself once the value is there.
 *   var err = requiredField(fieldEl, input, 'A preset needs a name.');
 *   if (!input.value.trim()) { err.show(); return; }
 */
export function requiredField(field, input, message) {
  var line = h('p.field__error', { role: 'alert' }, icon('alert', { size: 'sm' }),
    h('span', { text: message }));
  line.hidden = true;
  field.appendChild(line);
  input.addEventListener('input', function () {
    line.hidden = true;
    input.removeAttribute('aria-invalid');
  });
  return {
    show: function () {
      line.hidden = false;
      input.setAttribute('aria-invalid', 'true');
      input.focus();
    }
  };
}

/** Close the topmost overlay, if any. Used by the global Escape handler. */
export function closeTop() {
  if (!stack.length) return false;
  var top = stack[stack.length - 1];
  if (top.close) top.close();
  return true;
}
