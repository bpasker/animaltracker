/* ============================================================================
   core/ask.js — finding visits by a plain sentence: "deer in the back last
   night", "golden dog this week", "anything rare".

   Nothing here touches the page or the server. A WORLD is the archive as
   visits (GET /api/visits, made ready by `makeWorld`), an ASK is what is
   wanted of it:

     { who, not, named, when, hours, where, unknown, unseen, clip }

     who     ''  everyone;  'rare';  'dogs';  a kind ("Raccoon") or one of the
             household's dogs ("Spotted dog"); several with commas between them
     not     the same, for whoever is left out
     named   a closer name within the kind: 'robin', 'gray squirrel'
     when    'any', 'today', 'yesterday', 'night', 'tonight', 'week',
             'lastweek', 'weekend', '3d' (days), '2026-12' (a month),
             '2026-12-08' (a day), '2026-12-01..2026-12-08'
     hours   '', 'day', 'dark', 'morning', 'afternoon', 'evening', or 'h3' for
             around three in the morning ('h15' in the afternoon)
     where   '' or camera ids with commas between them
     unknown a word nobody here understands; unseen, an animal that has never
             come. Both are said in the answer rather than swallowed.
     clip    the number a clip's file name begins with

   In the URL it is either `?q=` with the sentence as it was typed, which is
   understood again whenever it is opened, or the parts chosen by hand.

   Every question gets an answer: where there is nothing, `answer` says so and
   gives the nearest thing there is.
   ========================================================================= */

import { DAY_NAMES, MONTH_NAMES } from './format.js';
import {
  HOUR, DAY, manyOf, oneOf, severalOf, capital, count, wall, wallNow, dayOf, hourOf, weekdayOf,
  keyOf, dayFromKey, clockOf, hourWord, dayWord, onDay, monthWord, dateWord, inPlace
} from './words.js';

/* So few visits in the whole archive make a visitor rare, once there are
   enough visits of others to tell. */
var RARE = 5;
var ENOUGH = 100;
/* Up to this part of the wild visits is out of the ordinary, and up to the
   second is worth a larger picture. */
var SELDOM = 0.08;
var LESS_USUAL = 0.13;

/* --------------------------------------------------------------------------
   THE WORLD
   ------------------------------------------------------------------------ */
function isWild(v) {
  return !v.pet && ['Dog', 'Person', 'Manual clip', 'Not identified'].indexOf(v.who) < 0;
}
/* Whoever is not a visitor: listed by name below the answer, and one tap away. */
function isHousehold(v) { return !!v.pet || v.who === 'Dog' || v.who === 'Person'; }

/**
 * The archive, ready to be asked. `without` is a function that says whether a
 * clip's path is to be left out (it is being deleted).
 */
export function makeWorld(payload, without) {
  var visits = [];
  ((payload && payload.visits) || []).forEach(function (v) {
    var clips = without ? v.clips.filter(function (c) { return !without(c.path); }) : v.clips;
    if (!clips.length) return;
    var best = clips.indexOf(v.clips[v.best]);
    var at = wall(clips[0].time);
    visits.push({
      who: v.who, names: v.pet ? v.who.split(' and ') : [v.who], pet: !!v.pet, species: v.species || [],
      camera: v.camera, clips: clips, best: clips[Math.max(0, best)], at: at, day: dayOf(at), hour: hourOf(at)
    });
  });
  var world = {
    visits: visits, cameras: (payload && payload.cameras) || [], names: (payload && payload.names) || [],
    pets: (payload && payload.pets) || {}, total: {}, household: {}, wild: 0,
    newest: visits.length ? visits[0].clips[0].time : ''
  };
  visits.forEach(function (v) {
    v.names.forEach(function (name) {
      world.total[name] = (world.total[name] || 0) + 1;
      if (v.pet) world.household[name] = true;
    });
    if (isWild(v)) world.wild += 1;
  });
  /* The cameras that have recorded anybody; one that only watches is no place
     to choose. */
  world.places = world.cameras.filter(function (c) {
    return visits.some(function (v) { return v.camera === c.id; });
  });
  world.days = visits.length ? today(world) - visits[visits.length - 1].day + 1 : 0;
  return world;
}

export function now(world) { return wallNow(world.newest); }
export function today(world) { return dayOf(now(world)); }

/** The visit a clip belongs to, or null. */
export function visitOf(world, path) {
  for (var i = 0; i < world.visits.length; i++) {
    var clips = world.visits[i].clips;
    for (var k = 0; k < clips.length; k++) if (clips[k].path === path) return world.visits[i];
  }
  return null;
}

/* "Dog or coyote" is what the analysis could not tell apart, and mostly the
   dog: shown among the wild visitors, but never as a rare one. */
function isSure(v) { return isWild(v) && v.who !== 'Dog or coyote'; }

/** How large a visitor is shown: 0 rare, 1 less usual, 2 one of many. */
export function rarity(world, v) {
  if (!isSure(v)) return 2;
  var n = world.total[v.who];
  if (n <= RARE && world.wild >= ENOUGH) return 0;
  return n <= world.wild * LESS_USUAL ? 1 : 2;
}

function seldom(world, v) {
  return isSure(v) && world.total[v.who] <= Math.max(1, world.wild * SELDOM);
}

/** "71 days" */
function sofar(world) { return count(world.days, 'day'); }

/* --------------------------------------------------------------------------
   THE PARTS
   ------------------------------------------------------------------------ */
var HOURS = {
  day: ['by day', function (h) { return h >= 8 && h < 17; }],
  dark: ['at night', function (h) { return h >= 17 || h < 8; }],
  morning: ['in the morning', function (h) { return h >= 5 && h < 12; }],
  afternoon: ['in the afternoon', function (h) { return h >= 12 && h < 17; }],
  evening: ['in the evening', function (h) { return h >= 17 && h < 23; }]
};
function hoursOf(token) {
  var m = /^h(\d{1,2})$/.exec(token || '');
  if (!m) return HOURS[token] || null;
  return +m[1] > 23 ? null : ['around ' + hourWord(+m[1]), function (h) { return Math.min((h - m[1] + 24) % 24, (m[1] - h + 24) % 24) <= 1; }];
}

/** `{ say, from, to }` of a time, in wall-clock milliseconds, `to` not in it. */
export function spanOf(when, world) {
  var t = today(world);
  function days(say, first, last) { return { say: say, from: first * DAY, to: (last + 1) * DAY }; }
  switch (when) {
    case 'any': return { say: 'at any time', from: -Infinity, to: Infinity };
    case 'today': return days('today', t, t);
    case 'yesterday': return days('yesterday', t - 1, t - 1);
    case 'night': return { say: 'last night', from: (t - 1) * DAY + 17 * HOUR, to: t * DAY + 8 * HOUR };
    case 'tonight': return { say: 'tonight', from: t * DAY + 17 * HOUR, to: (t + 1) * DAY + 8 * HOUR };
    case 'week': return days('this week', t - 6, t);
    case 'lastweek': return days('last week', t - 13, t - 7);
    case 'weekend':
      var saturday = t - (weekdayOf(t) + 1) % 7;
      return days('at the weekend', saturday, saturday + 1);
  }
  var m;
  if ((m = /^(\d{1,3})d$/.exec(when))) return days('in the last ' + count(+m[1], 'day'), t - m[1] + 1, t);
  if (/^\d{4}-\d{2}$/.test(when)) {
    var first = dayFromKey(when + '-01');
    if (first === null) return null;
    var next = new Date(first * DAY);
    next.setUTCMonth(next.getUTCMonth() + 1);
    var far = t - first > 330 ? ' ' + when.slice(0, 4) : '';
    return { say: 'in ' + monthWord(when) + far, from: first * DAY, to: next.getTime() };
  }
  if ((m = /^(\S+)\.\.(\S+)$/.exec(when))) {
    var a = dayFromKey(m[1]);
    var b = dayFromKey(m[2]);
    if (a === null || b === null || b < a) return null;
    return days('from ' + dateWord(a) + ' to ' + dateWord(b), a, b);
  }
  var day = dayFromKey(when);
  return day === null ? null : days(onDay(day, t), day, day);
}

/* A night belongs to the day it began on: "Friday night" ends on Saturday. */
function timeOf(ask, world) {
  var span = spanOf(ask.when, world) || spanOf('any', world);
  var hours = hoursOf(ask.hours);
  var oneDay = span.to - span.from === DAY;
  var part = ask.hours === 'dark' ? 'night' : ask.hours;
  var say = span.say + (hours ? ' ' + hours[0] : '');
  if (oneDay && /^(night|morning|afternoon|evening)$/.test(part)) {
    if (span.say === 'today') say = part === 'night' ? 'tonight' : 'this ' + part;
    else if (/day$/.test(span.say)) say = span.say + ' ' + part;
  } else if (ask.when === 'any' && hours) say = hours[0];
  return { say: say, oneDay: oneDay, to: span.to,
    has: oneDay && ask.hours === 'dark'
      ? function (v) { return v.at >= span.from + 17 * HOUR && v.at < span.to + 8 * HOUR; }
      : function (v) { return v.at >= span.from && v.at < span.to && (!hours || hours[1](v.hour)); } };
}

/* `low` is the name inside a sentence. */
function oneWho(who, world) {
  if (who === 'rare') return { say: 'Rare visitors', low: 'rare visitors', has: function (v) { return seldom(world, v); } };
  if (who === 'dogs') return { say: 'All dogs', low: 'dogs', has: function (v) { return !!v.pet || v.who === 'Dog'; } };
  var pet = !!world.household[who];
  var low = who === 'Dog' && Object.keys(world.household).length ? 'other dogs' : severalOf(who, pet);
  return { say: capital(low), low: low, one: true, pet: pet, has: function (v) { return v.names.indexOf(who) >= 0; } };
}

function whoOf(ask, world) {
  var who;
  var each = String(ask.who || '').split(',').filter(Boolean).map(function (w) { return oneWho(w, world); });
  if (ask.named) {
    who = { say: capital(manyOf(ask.named)), low: manyOf(ask.named), one: true, has: function (v) {
      return v.species.some(function (s) { return plain(s).indexOf(ask.named) >= 0; });
    } };
  } else if (!each.length) who = { say: 'Everyone', low: 'everyone', has: function () { return true; } };
  else if (each.length === 1) who = each[0];
  else {
    var names = listed(each);
    who = { say: capital(names), low: names, one: true, several: true, has: anyOf(each) };
  }
  if (!ask.not) return who;
  var without = ask.not.split(',').map(function (w) { return oneWho(w, world); });
  var out = anyOf(without);
  return Object.assign({}, who, { say: who.say + ' but ' + listed(without), has: function (v) { return who.has(v) && !out(v); } });
}
function listed(each) {
  var names = each.map(function (w) { return w.low; });
  var last = names.pop();
  return names.length ? names.join(', ') + ' and ' + last : last;
}
function anyOf(each) { return function (v) { return each.some(function (w) { return w.has(v); }); }; }

function whereOf(ask, world) {
  var ids = ask.where ? ask.where.split(',') : [];
  if (!ids.length) {
    var said = world.places.map(function (c) { return inPlace(c.id, world.places); });
    return { say: said.sort().join() === 'in front,in the back' ? 'front and back'
      : said.length === 1 ? said[0] : 'everywhere', any: true, has: function () { return true; } };
  }
  return { say: ids.map(function (id) { return inPlace(id, isPlace(id, world) ? world.places : world.cameras); }).join(' and '),
    silent: !ids.some(function (id) { return isPlace(id, world); }),
    has: function (v) { return ids.indexOf(v.camera) >= 0; } };
}
function isPlace(id, world) { return world.places.some(function (c) { return c.id === id; }); }

/** The headline: what is asked for, in three parts that are each a choice.
    `any` marks one that leaves nothing out. */
export function headline(ask, world) {
  var time = timeOf(ask, world);
  var place = whereOf(ask, world);
  return {
    who: { say: whoOf(ask, world).say },
    when: { say: time.say, any: ask.when === 'any' && !ask.hours },
    where: { say: place.say, any: !!place.any }
  };
}

/* --------------------------------------------------------------------------
   THE URL
   ------------------------------------------------------------------------ */
function blank() {
  return { who: '', not: '', named: '', when: '', hours: '', where: '', unknown: '', unseen: '', clip: '' };
}

/* Everyone who ever came is no answer to anything; one animal's every visit is. */
function settled(ask) {
  if (!ask.when) ask.when = ask.who || ask.named || ask.unknown || ask.unseen || ask.clip ? 'any' : 'week';
  return ask;
}

export function fromQuery(query, world, unfinished) {
  var q = query || {};
  var ask = q.q ? understand(q.q, world, unfinished) : blank();
  if (ask.clip) return ask;
  var free = settled({ who: ask.who, named: ask.named }).when;
  /* What is typed goes before what the address says beside it. */
  if (!ask.who && !ask.named) {
    ask.who = knownIn(q.who, world);
    if (q.named) ask.named = plain(q.named);
    if ((ask.who || ask.named) && ask.when === free) ask.when = '';
  }
  if (!ask.not) ask.not = knownIn(q.not, world);
  if (q.when && (!q.q || ask.when === free) && spanOf(q.when, world)) ask.when = q.when;
  if (!ask.hours && hoursOf(q.hours)) ask.hours = q.hours;
  if (!ask.where) ask.where = String(q.where || '').split(',').filter(function (id) {
    return world.cameras.some(function (c) { return c.id === id; });
  }).join(',');
  return settled(ask);
}

function knownIn(names, world) {
  return String(names || '').split(',').filter(function (w, i, all) {
    return (w === 'rare' || w === 'dogs' || world.total[w] || world.names.indexOf(w) >= 0) && all.indexOf(w) === i;
  }).join(',');
}

/** The parts as they go into the URL; what is usual is left out. */
export function toQuery(ask) {
  var usual = settled({ who: ask.who, named: ask.named }).when;
  return { who: ask.who || null, not: ask.not || null, named: ask.named || null, when: ask.when === usual ? null : ask.when,
    hours: ask.hours || null, where: ask.where || null, q: null };
}

/** The Recordings page this one replaced had its own URLs; bookmarks and saved
    views still hold them. */
export function fromOldQuery(q) {
  var out = {};
  var first = function (v) { return String(v || '').split(',')[0]; };
  if (q.cameras || q.camera) out.where = q.cameras || q.camera;
  if (first(q.kind)) out.who = q.kind;
  else if (first(q.species)) out.q = first(q.species);
  else if (q.unusual) out.who = 'rare';
  if (q.q || q.location && !out.where) out.q = [q.q, out.where ? '' : q.location].filter(Boolean).join(' ');
  var from = q.from || q.date;
  var to = q.to || q.date;
  if (from || to) {
    out.when = from === to ? from : (from || '2000-01-01') + '..' + (to || keyOf(dayOf(wallNow(''))));
  } else if (q.view === 'month' && q.year && q.month) {
    out.when = q.year + '-' + ('0' + q.month).slice(-2);
  }
  return out;
}

/* --------------------------------------------------------------------------
   UNDERSTANDING A SENTENCE
   ------------------------------------------------------------------------ */
function set(words) {
  var out = {};
  words.split(' ').forEach(function (w) { out[w] = true; });
  return out;
}
var FILLER = set('a about again all am around an and animal any anybody anything are at been baby big black blue brown but by came cat\'s clip clips '
  + 'come did do does ever find first for from gray green grey had has have here large little house how i in is it last latest list look looking many me nothing nobody none '
  + 'month months most much my new newest not of often on one ones only or our out picture pictures please pm recent red '
  + 'recently saw see seen show small some something that the their them there these they this those time times to us video '
  + 'videos visit visited visits was we week weeks were what when where which white who with yard young you your days day hour hours');
/* Whoever is named after one of these is left out, and what may stand between. */
var NOT = set('no not without except hide minus excluding besides but');
var NONE = set('nothing nobody none');
var BETWEEN = set('a all an any baby big black blue brown for gray green grey large little more my of our red small the their these those young your');

/* Everyday words for the kinds; a kind's own name is always understood. */
var CALLED = {
  Raccoon: 'raccoon coon', Opossum: 'opossum possum', Deer: 'deer doe buck fawn stag', Rabbit: 'rabbit bunny hare',
  Squirrel: 'squirrel', Cat: 'cat kitty kitten', Bird: 'bird', Groundhog: 'groundhog woodchuck', Bobcat: 'bobcat lynx',
  Person: 'person people human somebody someone man woman kid', 'Not identified': 'unidentified unnamed nameless',
  'Manual clip': 'saved manual', 'Gray Wolf': 'wolf', 'American Badger': 'badger', 'American Mink': 'mink'
};
/* Birds are one kind; asked for by these, it is the birds of that name. */
var BIRDS = 'owl hawk eagle turkey goose duck woodpecker cardinal crow jay robin finch sparrow dove pigeon heron '
  + 'hummingbird chickadee falcon raven blackbird grackle swan pheasant nuthatch wren starling junco vulture';
var UNEVEN = { geese: 'goose', mice: 'mouse', wolves: 'wolf', bunnies: 'bunny', kitties: 'kitty', puppies: 'puppy',
  people: 'person', men: 'man', women: 'woman', deers: 'deer', foxes: 'fox', finches: 'finch' };

function plain(text) {
  return String(text || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
}

/* word -> what it changes about the ask. Archive first, so "rac" is the
   raccoon that comes here. */
function vocabulary(world) {
  if (world.words) return world.words;
  var words = new Map();
  function add(word, means) { if (word && !words.has(word)) words.set(word, means); }
  Object.keys(world.household).forEach(function (pet) {
    plain(pet).split(' ').forEach(function (w) { if (!/^(dog|cat|the|and)$/.test(w)) add(w, { who: pet }); });
  });
  Object.keys(world.total).concat(world.names).forEach(function (kind) {
    if (world.household[kind]) return;
    (CALLED[kind] || '').split(' ').forEach(function (w) { add(w, { who: kind }); });
    if (kind === 'Not identified' || kind === 'Manual clip' || kind === 'Dog or coyote' || kind === 'Dog') return;
    kind.split('/').forEach(function (part) { add(plain(part).split(' ').pop(), { who: kind }); });
  });
  ['dog', 'puppy', 'pup'].forEach(function (w) { add(w, { dog: true }); });
  BIRDS.split(' ').forEach(function (w) { add(w, { who: 'Bird', named: w }); });
  world.visits.forEach(function (v) {
    v.species.forEach(function (s) { add(plain(s).split(' ').pop(), { who: v.who, named: plain(s).split(' ').pop() }); });
  });
  DAY_NAMES.forEach(function (name, i) { add(name.toLowerCase(), { weekday: i }); });
  MONTH_NAMES.forEach(function (name, i) { add(name.toLowerCase(), { month: i }); add(name.slice(0, 3).toLowerCase(), { month: i }); });
  add('sept', { month: 8 });
  [['today', { when: 'today' }], ['tonight', { when: 'tonight' }], ['overnight', { when: 'night' }],
    ['yesterday', { when: 'yesterday' }], ['weekend', { when: 'weekend' }], ['always', { when: 'any' }], ['ever', { when: 'any' }],
    ['night', { hours: 'dark' }], ['nights', { hours: 'dark' }], ['dark', { hours: 'dark' }], ['midnight', { hours: 'dark' }],
    ['daytime', { hours: 'day' }], ['daylight', { hours: 'day' }], ['morning', { hours: 'morning' }], ['dawn', { hours: 'morning' }],
    ['afternoon', { hours: 'afternoon' }], ['noon', { hours: 'day' }], ['evening', { hours: 'evening' }], ['dusk', { hours: 'evening' }],
    ['everyone', { everyone: true }], ['everybody', { everyone: true }], ['everything', { everyone: true }], ['animals', { everyone: true }],
    ['rare', { who: 'rare' }], ['rarest', { who: 'rare' }], ['unusual', { who: 'rare' }], ['strange', { who: 'rare' }], ['special', { who: 'rare' }],
    ['interesting', { who: 'rare' }], ['weird', { who: 'rare' }], ['odd', { who: 'rare' }], ['wild', { everyone: true }], ['wildlife', { everyone: true }]
  ].forEach(function (pair) { add(pair[0], pair[1]); });
  world.places.concat(world.cameras).forEach(function (c) {
    plain((c.name || '') + ' ' + (c.location || '') + ' ' + c.id).split(' ').forEach(function (w) {
      if (FILLER[w] || w.length < 3) return;
      var known = words.get(w);
      /* "Front" is the front door that sees somebody, not also the one that only watches. */
      if (known && known.where) { if (isPlace(c.id, world)) known.where.push(c.id); } else add(w, { where: [c.id] });
    });
  });
  if (words.has('back')) add('backyard', words.get('back'));
  if (words.has('front')) add('porch', words.get('front'));
  world.words = words;
  return words;
}

/** How many letters have to change to make one word the other. */
function apart(a, b) {
  if (Math.abs(a.length - b.length) > 2) return 9;
  var row = [];
  for (var k = 0; k <= b.length; k++) row.push(k);
  for (var i = 1; i <= a.length; i++) {
    var next = [i];
    for (var j = 1; j <= b.length; j++) {
      next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    row = next;
  }
  return row[b.length];
}

/** What a word says: itself, one of several, its beginning, or a slip of the finger. */
function meaning(word, words) {
  var single = UNEVEN[word] || (word.length > 3 ? word.replace(/s$/, '') : word);
  if (words.has(word)) return words.get(word);
  if (words.has(single)) return words.get(single);
  if (FILLER[word] || word.length < 3) return null;
  var found = null;
  words.forEach(function (means, w) { if (!found && w.length > word.length && w.indexOf(word) === 0) found = means; });
  if (found || word.length < 5) return found;
  var least = word.length >= 7 ? 3 : 2;
  words.forEach(function (means, w) {
    var d = w.length >= 5 ? apart(single, w) : 9;
    if (d < least) { least = d; found = means; }
  });
  return found;
}

function dated(text, year, month, day) {
  var key = year + '-' + ('0' + month).slice(-2) + '-' + ('0' + day).slice(-2);
  return dayFromKey(key) === null ? text : ' @' + key + ' ';
}

/**
 * What a sentence asks for. `unfinished` is one that is still being typed:
 * its last word may be anything yet, so nobody is told it is unknown.
 */
export function understand(text, world, unfinished) {
  var ask = blank();
  var t = today(world);
  var year = new Date(t * DAY).getUTCFullYear();
  var words = vocabulary(world);
  /* The newest day of that month and number that is not still to come. */
  function past(month, number) {
    var key = function (y) { return y + '-' + ('0' + (month + 1)).slice(-2) + (number ? '-' + ('0' + number).slice(-2) : ''); };
    var day = dayFromKey(key(year) + (number ? '' : '-01'));
    return day !== null && day > t ? key(year - 1) : key(year);
  }
  var said = String(text || '').toLowerCase()
    .replace(/(\d{4})-(\d{1,2})-(\d{1,2})/g, dated)
    .replace(/\b(\d{1,2})\/(\d{1,2})\b/g, function (all, m, d) {
      return m >= 1 && m <= 12 && d >= 1 && d <= 31 ? ' @' + past(m - 1, +d) + ' ' : all;
    })
    .replace(/\b(\d{1,2})(?::\d\d)? ?([ap])\.?m\b\.?/g, '$1 $2m')
    .replace(/[^a-z0-9@-]+/g, ' ').replace(/(^| )-+| -/g, ' ');
  said = said.split(' ').map(function (w) { return w.charAt(0) === '@' ? w : w.replace(/-/g, ' '); }).join(' ');

  /* A name of several words goes first: a fox squirrel is no fox. */
  var full = {};
  world.visits.forEach(function (v) {
    v.species.forEach(function (s) {
      var name = plain(s).split(' ');
      while (name.length > 1) { full[name.join(' ')] = full[name.join(' ')] || v.who; name.shift(); }
    });
  });
  var phrases = [];
  Object.keys(full).sort(function (a, b) { return b.length - a.length; }).forEach(function (name) {
    if ((' ' + said + ' ').indexOf(' ' + name) < 0) return;
    said = (' ' + said + ' ').replace(new RegExp(' ' + name + '(s|es)? ', 'g'), ' #' + phrases.length + ' ');
    phrases.push({ who: full[name], named: name });
  });

  var list = said.split(' ').filter(Boolean);
  var dates = [];
  var month = null;
  var number = null;
  var stranger = false;
  var where = [];
  /* Who is wanted, and who is not: `out` from a "no" to the end of its list. */
  var yes = [];
  var no = [];
  var out = false;
  var named = false;
  function animal(means) { (out ? no : yes).push(means); named = true; }
  list.forEach(function (w, i) {
    var before = list[i - 1];
    if (NOT[w]) {
      /* "Not deer but raccoons", "nothing but deer": those are wanted. */
      out = !(NONE[before] || w === 'but' && no.length && !yes.length);
      named = false;
      return;
    }
    if (/^(and|or|nor)$/.test(w)) { named = false; return; }
    if (out && !named && BETWEEN[w]) return;
    if (w === 'other' || w === 'stray') { stranger = true; return; }
    if (w.charAt(0) === '#') { if (named) out = false; animal(phrases[+w.slice(1)]); return; }
    if (w.charAt(0) === '@') { dates.push(w.slice(1)); return; }
    if (/^\d{9,10}$/.test(w)) { ask.clip = w; return; }
    var n = /^(\d{1,2})(st|nd|rd|th)?$/.exec(w);
    if (/^(am|pm)$/.test(w) && number && number < 13) { ask.hours = 'h' + (number % 12 + (w === 'pm' ? 12 : 0)); number = null; return; }
    if (n) {
      number = +n[1];
      if (/^days?$/.test(list[i + 1] || '') && number) { ask.when = number + 'd'; number = null; }
      return;
    }
    if (w === 'week' || w === 'weeks') { if (!ask.when) ask.when = before === 'last' ? 'lastweek' : 'week'; return; }
    if (w === 'month' || w === 'months') {
      var m0 = new Date(t * DAY).getUTCMonth();
      month = before === 'last' ? (m0 + 11) % 12 : m0;
      return;
    }
    var means = meaning(w, words);
    if (means && (means.dog || means.who && means.who !== 'rare')) {
      /* "The golden dog" is one animal of two words, "without dogs raccoons" two. */
      if (named && !means.dog) out = false;
      animal(means);
      return;
    }
    var left = out;
    out = false;
    if (!means) {
      if (!FILLER[w] && w.length > 1 && !(unfinished && i === list.length - 1)) ask.unknown = w;
      return;
    }
    if (means.who && !left) {
      if (/^(strange|odd|weird)$/.test(w)) stranger = true;
      yes.push(means);
    }
    if (means.where) where = where.concat(means.where);
    if (means.when) ask.when = means.when;
    if (means.hours) {
      if (means.hours === 'dark' && before === 'last') ask.when = 'night';
      else ask.hours = means.hours;
      if (before === 'this') ask.when = means.hours === 'dark' ? 'tonight' : 'today';
    }
    if (means.weekday !== undefined) dates.push(keyOf(t - ((weekdayOf(t) - means.weekday + 7) % 7 || (before === 'last' ? 7 : 0))));
    if (means.month !== undefined) {
      if (month !== null && number) { dates.push(past(month, number)); number = null; }
      month = means.month;
      /* "8 December" as well as "December 8". */
    }
  });
  if (month !== null) dates.push(past(month, number));
  dates = dates.filter(function (key, i) { return dates.indexOf(key) === i; });
  if (dates.length === 1) ask.when = dates[0];
  if (dates.length > 1) {
    dates = dates.filter(function (key) { return key.length === 10; }).sort();
    if (dates.length) ask.when = dates[0] + (dates.length > 1 ? '..' + dates[dates.length - 1] : '');
  }
  /* A night is of one evening and the morning after it, and goes on until
     that morning. */
  if (ask.hours === 'dark' && ask.when === 'today') { ask.when = 'tonight'; ask.hours = ''; }
  if (ask.when === 'tonight' && hourOf(now(world)) < 8) ask.when = 'night';
  if (ask.hours === 'dark' && ask.when === 'yesterday') { ask.when = 'night'; ask.hours = ''; }

  yes = different(yes, stranger, world);
  no = different(no, stranger, world).map(function (a) { return a.who; });
  /* An animal that has a name here but has never come. */
  var came = yes.filter(function (a) {
    var there = a.named ? world.visits.some(whoOf(a, world).has)
      : a.who === 'rare' || a.who === 'dogs' || world.total[a.who] || world.household[a.who];
    if (!there && !ask.unseen) ask.unseen = a.named || oneOf(a.who).replace(/^an? /, '');
    return there;
  });
  if (yes.length && !came.length) {
    came = yes.filter(function (a) { return a.named && world.total[a.who]; }).slice(0, 1).map(function (a) { return { who: a.who }; });
    if (!came.length) came = [{ who: 'rare' }];
  }
  ask.who = came.map(function (a) { return a.who; }).join(',');
  ask.named = came.length === 1 && came[0].named || '';
  /* Left out of everyone, or a dog out of the dogs; raccoons are without deer anyway. */
  ask.not = no.filter(function (w) {
    return !ask.who || ask.who === 'rare' || /(^|,)dogs(,|$)/.test(ask.who) && (w === 'Dog' || world.household[w]);
  }).join(',');
  if (ask.unknown && !ask.who && !ask.named && !ask.not && !ask.when && !ask.hours && !where.length) ask.who = 'rare';
  where = where.filter(function (id, i) { return where.indexOf(id) === i; });
  ask.where = world.places.every(function (c) { return where.indexOf(c.id) >= 0; }) ? '' : where.join(',');
  if (ask.when && !spanOf(ask.when, world)) ask.when = '';
  return settled(ask);
}

/* The animals of a sentence, each once: `{ who, named }`. "Golden dog" says two
   words for one; rare is said of nobody in particular. */
function different(said, stranger, world) {
  var out = [];
  var dog = false;
  said.forEach(function (means) {
    if (means.dog) { dog = true; return; }
    var known = out.filter(function (a) { return a.who === means.who; })[0];
    if (!known) out.push({ who: means.who, named: means.named || '' });
    else if (!known.named) known.named = means.named || '';
    else if (means.named && known.named.indexOf(means.named) < 0) known.named = '';      /* owls and hawks: the birds */
  });
  if (dog && stranger) out.push({ who: 'Dog' });
  else if (dog && !out.some(function (a) { return world.household[a.who]; })) out.push({ who: 'dogs' });
  return out.length > 1 ? out.filter(function (a) { return a.who !== 'rare'; }) : out;
}

/* --------------------------------------------------------------------------
   THE ANSWER
   ------------------------------------------------------------------------ */

/** The shortest stretch of the day that holds seven of ten visits:
    "mostly between 9 PM and 5 AM". */
export function habit(list) {
  var bins = new Array(24).fill(0);
  list.forEach(function (v) { bins[v.hour] += 1; });
  for (var len = 2; len <= 11; len++) {
    var most = 0;
    var start = 0;
    for (var h = 0; h < 24; h++) {
      var n = 0;
      for (var i = 0; i < len; i++) n += bins[(h + i) % 24];
      if (n > most) { most = n; start = h; }
    }
    if (most >= 0.7 * list.length) return 'mostly between ' + hourWord(start) + ' and ' + hourWord(start + len);
  }
  return 'at any hour';
}

/** How often it comes at each hour from noon to noon, 0 to 1; null while there
    are too few visits to say. */
export function bandOf(list) {
  if (list.length < 12) return null;
  var bins = new Array(24).fill(0);
  list.forEach(function (v) { bins[(v.hour + 12) % 24] += 1; });
  var soft = bins.map(function (b, i) { return (bins[(i + 23) % 24] + 2 * b + bins[(i + 1) % 24]) / 4; });
  var top = Math.max.apply(null, soft);
  return soft.map(function (b) { return b / top; });
}

function whenSeen(v, world) { return onDay(v.day, today(world)) + ' at ' + clockOf(v.at); }

/**
 * `{ text, visits, hidden, band, one }`: the sentence under the headline, the
 * visits to show (newest first), who of the household was there and is not
 * shown (`[{ name, pet, n }]`), and the hours of the day it comes at.
 */
export function answer(ask, world) {
  if (ask.clip) {
    var hit = world.visits.filter(function (v) {
      return v.clips.some(function (c) { return c.path.split('/').pop().indexOf(ask.clip) === 0; });
    });
    return { text: hit.length ? 'The visit with clip ' + ask.clip + '.' : 'No clip begins with ' + ask.clip + '.',
      visits: hit, hidden: [], band: null, one: true };
  }
  var who = whoOf(ask, world);
  var time = timeOf(ask, world);
  var place = whereOf(ask, world);
  var fits = function (v) { return who.has(v) && place.has(v); };
  var list = world.visits.filter(function (v) { return fits(v) && time.has(v); });
  var hidden = [];
  var text;

  if (!world.visits.length) {
    return { text: 'Nobody has come yet. The first visit shows here by itself.', visits: [], hidden: [], band: null };
  }
  if (!list.length) {
    var others = world.visits.filter(function (v) { return ask.who || !isHousehold(v); });
    var before = others.filter(fits);
    var whole = timeOf({ when: ask.when }, world);
    var otherwise = !ask.hours ? [] : world.visits.filter(function (v) { return fits(v) && whole.has(v) && (ask.who || !isHousehold(v)); });
    if (place.silent) text = 'Nothing has been recorded ' + place.say + '. These are all the visits.';
    else if (otherwise.length) {
      text = 'None ' + time.say + '. These are the visits ' + (ask.when === 'any' ? '' : whole.say + ' ') + 'at other hours.';
      before = otherwise;
    }
    else if (before.length && before[0].at >= time.to) {
      var near = before.reduce(function (a, b) { return Math.abs(b.at - time.to) < Math.abs(a.at - time.to) ? b : a; });
      text = 'None ' + time.say + '. The nearest was here ' + whenSeen(near, world) + '. These are all the visits.';
    } else if (before.length) {
      text = 'None ' + time.say + '. ' + (who.one && !who.several && !ask.named ? capital(oneOf(ask.who, who.pet)) : 'The last one') + ' was here ' +
        whenSeen(before[0], world) + '. These are the visits before.';
    } else text = 'Never ' + (place.any ? '' : place.say + ' ') + 'in ' + sofar(world) + '. These are all the visits.';
    list = before.length ? before : others.filter(who.has);
  } else if (who.one || ask.who === 'dogs') {
    text = count(list.length, 'visit');
    if (ask.when === 'any' && !ask.hours) {
      text = list.length === 1 && world.wild >= ENOUGH ? 'The only one in ' + sofar(world) + '.'
        : text + (list.length >= 8 ? ', ' + habit(list) : '') + '. Last seen ' + whenSeen(list[0], world) + '.';
    } else if (list.length < 5) {
      /* The day once, when it is the same for all. */
      var one = time.oneDay || list.length > 1 && list.every(function (v) { return v.day === list[0].day; });
      var times = list.slice().reverse().map(function (v) { return one ? clockOf(v.at) : whenSeen(v, world); });
      var last = times.pop();
      text += ', ' + (time.oneDay ? 'at ' : one ? (list.length === 2 ? 'both ' : 'all ') + onDay(list[0].day, today(world)) + ' at ' : '') + (times.length ? times.join(', ') + ' and ' : '') + last + '.';
    } else text += (list.length >= 8 && !ask.hours ? ', ' + habit(list) : '') + '.';
  } else {
    var wild = list.filter(isWild);
    var rare = wild.filter(function (v) { return rarity(world, v) === 0; });
    text = wild.length ? count(wild.length, 'wild visit') + '. ' : 'No wild visitors. ';
    if (rare.length) {
      var n = world.total[rare[0].who];
      text += capital(oneOf(rare[0].who)) + ' came ' + whenSeen(rare[0], world) +
        (n === 1 ? ', the only one in ' : ', one of ' + n + ' in ') + sofar(world) + '.';
    } else if (wild.length && ask.who !== 'rare') text += 'Nothing out of the ordinary.';
    if (!ask.who) {
      hidden = household(list, world);
      var guests = list.filter(function (v) { return !isHousehold(v); });
      if (guests.length) list = guests;
      else hidden = [];
    }
  }

  if (ask.unseen) {
    text = capital(oneOf(ask.unseen)) + ' has not been here in ' + sofar(world) + '. These are ' +
      (ask.who === 'rare' ? 'the rarest visitors so far' : 'the ' + who.low.replace(/^the /, '')) + '.';
  } else if (ask.unknown) {
    text = '“' + ask.unknown + '” means nothing to me. ' + (ask.who === 'rare' ? 'These are the rarest visitors so far.' : text);
  }
  return {
    text: text.trim(), visits: list, hidden: hidden, one: !!who.one, several: !!who.several || ask.who === 'dogs',
    band: who.one && ask.when === 'any' && !ask.hours ? bandOf(world.visits.filter(fits)) : null
  };
}

function household(list, world) {
  var by = {};
  list.filter(isHousehold).forEach(function (v) { by[v.who] = by[v.who] || { name: v.who, pet: v.pet, n: 0 }; by[v.who].n += 1; });
  return Object.keys(by).map(function (name) {
    var one = by[name];
    one.say = name === 'Dog' && Object.keys(world.household).length ? 'other dogs' : severalOf(name, one.pet);
    one.times = one.n === 1 ? 'once' : one.n === 2 ? 'twice' : one.n + ' times';
    return one;
  }).sort(function (a, b) { return b.n - a.n; });
}

/**
 * The wall: `{ visits, sizes }`. The rarer the visitor, the larger its picture
 * ('full', 'half', ''), and every row is full: two halves or three small ones,
 * with one more large picture where neither adds up.
 */
export function arrange(result, world) {
  var tier = function (v) { return result.one ? 2 : rarity(world, v); };
  var list = result.visits.map(function (v, i) { return { v: v, i: i, t: tier(v) }; });
  if (!result.one) list.sort(function (a, b) { return a.t - b.t || a.i - b.i; });
  var sizes = list.map(function (x) { return ['full', 'half', ''][x.t]; });
  if (list.length) sizes[0] = 'full';
  for (var start = 1; ; start++) {
    while (sizes[start] === 'full') start++;
    var rest = sizes.length - start;
    if (rest <= 0) break;
    var want = sizes.filter(function (x) { return x === 'half'; }).length;
    var halves = want + (want % 2);
    while (halves <= rest && (rest - halves) % 3) halves += 2;
    if (halves <= rest) {
      for (var k = start; k < sizes.length; k++) sizes[k] = k - start < halves ? 'half' : '';
      break;
    }
    sizes[start] = 'full';
  }
  return { visits: list.map(function (x) { return x.v; }), sizes: sizes };
}

/* --------------------------------------------------------------------------
   CHOOSING BY HAND — each choice with how many visits it would show
   ------------------------------------------------------------------------ */
function change(ask, patch) {
  return settled(Object.assign({}, ask, { unknown: '', unseen: '', clip: '' }, patch));
}

/** How many visits the page then shows: with nobody named, the household's dogs
    are left out as long as anybody else came (answer()). */
function shown(ask, list) {
  var guests = ask.who || ask.named ? 0 : list.filter(function (v) { return !isHousehold(v); }).length;
  return guests || list.length;
}

export function whoChoices(ask, world) {
  var time = timeOf(ask, world);
  var place = whereOf(ask, world);
  var there = world.visits.filter(function (v) { return time.has(v) && place.has(v); });
  var kinds = Object.keys(world.total).filter(function (n) { return n !== 'Not identified' && n !== 'Manual clip'; })
    .sort(function (a, b) { return world.total[a] - world.total[b]; });
  if (world.total['Manual clip']) kinds.push('Manual clip');
  if (world.total['Not identified']) kinds.push('Not identified');
  var dogs = kinds.filter(function (n) { return n === 'Dog' || world.household[n]; }).length;
  return [''].concat(dogs > 1 ? ['dogs'] : [], kinds).map(function (who) {
    var to = change(ask, { who: who, not: '', named: '', when: ask.when });
    var part = whoOf(to, world);
    return { say: capital(part.say.replace(/^The /, '')), n: shown(to, there.filter(part.has)), to: to,
      current: ask.who === who && !ask.named && !ask.not };
  });
}

export function whenChoices(ask, world) {
  var who = whoOf(ask, world);
  var place = whereOf(ask, world);
  var there = world.visits.filter(function (v) { return who.has(v) && place.has(v); });
  var t = today(world);
  var month = keyOf(t).slice(0, 7);
  var tokens = (hourOf(now(world)) >= 17 ? ['tonight'] : []).concat(['night', 'today', 'yesterday']);
  for (var n = 2; n < 7; n++) tokens.push(keyOf(t - n));
  tokens.push('week', 'lastweek', month);
  var oldest = world.visits.length ? keyOf(world.visits[world.visits.length - 1].day).slice(0, 7) : month;
  for (var i = 0; i < 11 && month > oldest; i++) {
    month = keyOf(dayFromKey(month + '-01') - 1).slice(0, 7);
    tokens.push(month);
  }
  tokens.push('any');
  return tokens.map(function (when) {
    var to = change(ask, { when: when, hours: '' });
    var time = timeOf(to, world);
    return { say: capital(time.say.replace(/^(on|in|at) /, '')), n: shown(to, there.filter(time.has)), to: to,
      current: ask.when === when && !ask.hours };
  });
}

/** Seven weeks of days to pick one from, oldest first, Sunday to Saturday; a
    day before the archive began or still to come has no `to`. */
export function dayChoices(ask, world, weeks) {
  var who = whoOf(ask, world);
  var place = whereOf(ask, world);
  var by = {};
  world.visits.forEach(function (v) { if (who.has(v) && place.has(v)) (by[v.day] = by[v.day] || []).push(v); });
  var t = today(world);
  var last = t - weekdayOf(t) + 6;
  var first = t - world.days + 1;
  var out = [];
  for (var day = last - 7 * weeks + 1; day <= last; day++) {
    var key = keyOf(day);
    var known = day <= t && day >= first;
    out.push({ day: day, number: new Date(day * DAY).getUTCDate(), n: shown(ask, by[day] || []), say: capital(dayWord(day, t)),
      to: known ? change(ask, { when: key, hours: '' }) : null, current: ask.when === key });
  }
  return out;
}

export function whereChoices(ask, world) {
  var who = whoOf(ask, world);
  var time = timeOf(ask, world);
  var there = world.visits.filter(function (v) { return who.has(v) && time.has(v); });
  return [''].concat(world.places.map(function (c) { return c.id; })).map(function (where) {
    var to = change(ask, { where: where });
    var place = whereOf(to, world);
    return { say: capital(place.say), n: shown(to, there.filter(place.has)), to: to, current: ask.where === where };
  });
}

/** The visits before and after one: among those it was found with, or else
    among the same animal's. `{ earlier, later }`, null at either end. */
export function around(visit, ask, world) {
  var list = [];
  if (ask) list = answer(ask, world).visits;
  if (list.indexOf(visit) < 0) {
    list = world.visits.filter(function (v) { return v.who === visit.who; });
  }
  var i = list.indexOf(visit);
  return { earlier: list[i + 1] || null, later: list[i - 1] || null };
}

/** What is known of a visitor: "148 visits in 71 days, mostly between 9 PM
    and 4 AM", "The only one in 71 days". */
export function knownFor(visit, world) {
  var same = world.visits.filter(function (v) { return v.who === visit.who; });
  if (same.length === 1) return 'The only one in ' + sofar(world);
  return count(same.length, 'visit') + ' in ' + sofar(world) + (same.length < 8 ? '' : ', ' + habit(same));
}

/** The one line on the Yard, of its camera: "Last night: a raccoon at 9:04 PM
    and 2:10 AM." */
export function lastNight(world, camera) {
  var night = spanOf('night', world);
  var came = world.visits.filter(function (v) { return isWild(v) && v.camera === camera && v.at >= night.from && v.at < night.to; });
  if (!came.length) return 'A quiet night. No wild visitor came.';
  var by = {};
  came.slice().reverse().forEach(function (v) { (by[v.who] = by[v.who] || []).push(clockOf(v.at)); });
  var said = Object.keys(by).map(function (who) {
    var times = by[who];
    return times.length > 3 ? count(times.length, oneOf(who).replace(/^an? /, ''), manyOf(who))
      : oneOf(who) + ' at ' + (times.length > 1 ? times.slice(0, -1).join(', ') + ' and ' : '') + times[times.length - 1];
  });
  var rare = came.some(function (v) { return rarity(world, v) === 0; });
  return 'Last night: ' + said.join(', ') + '.' + (rare ? '' : ' Nothing out of the ordinary.');
}

/** Four things worth typing, from who comes here. */
export function ideas(world) {
  var wild = Object.keys(world.total).filter(function (n) {
    return world.visits.some(function (v) { return v.who === n && isWild(v); });
  }).sort(function (a, b) { return world.total[b] - world.total[a]; });
  var pet = Object.keys(world.household)[0];
  return [wild[1] ? manyOf(wild[1]) : '', pet ? pet.toLowerCase() + ' this week' : '',
    wild[0] ? manyOf(wild[0]) + ' last night' : '', world.wild ? 'anything rare' : ''].filter(Boolean);
}

/** The newest visit that is no dog's and nobody's, or null. */
export function lastWild(world) { return world.visits.filter(isWild)[0] || null; }
export { isWild };
