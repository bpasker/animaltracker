/* ============================================================================
   core/choose.js — picking one of a list on the whole screen: "Who?", "When?",
   "Where?", "Who is it?". Large words, one tap, gone.

     choose({
       title:   'Who?',
       options: [{ say: 'Raccoons', n: 102, current: true, value: any }],
       extra:   node,                   // under the list (the days)
       act:     function (value) {}     // after the panel has closed
     })                                 -> { el, close() }

   `n` is how many visits that choice would show; none is written quieter and
   can still be chosen, since every question gets an answer.
   ========================================================================= */

import { h } from './dom.js';
import { panel } from './overlay.js';

export function choose(o) {
  var current = null;
  function take(value) {
    surface.close();
    o.act(value);
  }
  var list = h('ul.choose__list', o.options.map(function (opt) {
    var btn = h('button.choose__pick', {
      type: 'button',
      'class': opt.n === 0 ? 'is-none' : null,
      'aria-current': opt.current ? 'true' : null,
      onClick: function () { take(opt.value); }
    }, h('span', { text: opt.say }), opt.n === undefined ? null
      : h('small', { text: String(opt.n), 'aria-label': opt.n + (opt.n === 1 ? ' visit' : ' visits') }));
    if (opt.current) current = btn;
    return h('li', btn);
  }));
  var close = h('button.link', { type: 'button', onClick: function () { surface.close(); } }, h('span', 'Close'));
  var surface = panel({
    label: o.title,
    initialFocus: current || list.querySelector('button'),
    content: h('div.choose', { 'class': o.wide ? 'choose--wide' : null },
      h('div.choose__top', h('h2.big', { text: o.title }), close),
      list, o.extra ? o.extra(take) : null)
  });
  return surface;
}
