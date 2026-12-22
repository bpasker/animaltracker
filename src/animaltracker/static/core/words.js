/* ============================================================================
   core/words.js — what animals, days and places are called in a sentence.

   One name for one animal everywhere: its kind ("Raccoon"), or a household
   dog's own ("Spotted dog"). A place is called what somebody standing in the
   yard would call it.

   MOMENTS ARE WALL-CLOCK TIME. `wall('2026-12-20T21:04:00-06:00')` is the
   camera's clock as milliseconds, with no time zone left in it, so days and
   hours are whole divisions and a phone in another zone reads the same times.
   ========================================================================= */

import { DAY_NAMES, DAY_NAMES_SHORT, MONTH_NAMES, MONTH_NAMES_SHORT, parseServerTime } from './format.js';

export var HOUR = 36e5;
export var DAY = 24 * HOUR;

/* --- animals ---------------------------------------------------------------- */
var MANY = { deer: 'deer', moose: 'moose', elk: 'elk', sheep: 'sheep', mouse: 'mice', goose: 'geese', wolf: 'wolves' };

/** An animal's name for several of them: "squirrels", "foxes", "deer". */
export function manyOf(name) {
  var words = String(name).toLowerCase().split(' ');
  var last = words.pop();
  words.push(MANY[last] || (/(s|x|z|ch|sh)$/.test(last) ? last + 'es'
    : (/[^aeiou]y$/.test(last) ? last.slice(0, -1) + 'ies' : last + 's')));
  return words.join(' ');
}

/* The names that are no animal's: how each is said of one visit and of several. */
var OTHERWISE = {
  'Person': ['somebody', 'people'],
  'Not identified': ['an animal without a name', 'animals without a name'],
  'Dog or coyote': ['a dog or a coyote', 'dogs or coyotes'],
  'Manual clip': ['a clip you saved', 'clips you saved']
};

/** "a raccoon", "an opossum", "the golden dog", "Rex", "somebody". */
export function oneOf(name, pet) {
  if (OTHERWISE[name]) return OTHERWISE[name][0];
  if (pet) return petName(name);
  return (/^[aeiou]/i.test(name) ? 'an ' : 'a ') + String(name).toLowerCase();
}

/** "raccoons", "the golden dog", "people". */
export function severalOf(name, pet) {
  if (OTHERWISE[name]) return OTHERWISE[name][1];
  return pet ? petName(name) : manyOf(name);
}

/* "Spotted dog" is a description and takes an article; "Rex" is a name. Two
   dogs in one clip are "Golden dog and Spotted dog". */
function petName(name) {
  return String(name).split(' and ').map(function (one) {
    return / (dog|cat|puppy|hound)$/i.test(one) ? 'the ' + one.toLowerCase() : one;
  }).join(' and ');
}

var NOT_YET = { running: 'Analyzing…', queued: 'Awaiting analysis', unfinished: 'Not analyzed' };

/** What stands on a picture or over a visit. */
export function titleOf(visit) {
  return NOT_YET[visit.best.analysis] || (visit.who === 'Manual clip' ? 'Saved by hand' : visit.who);
}

export function capital(t) { return t ? t.charAt(0).toUpperCase() + t.slice(1) : t; }

/** "1 visit", "1,404 visits". */
export function count(n, one, many) {
  return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',') + ' ' + (n === 1 ? one : many || one + 's');
}

/* --- moments ---------------------------------------------------------------- */
export function wall(iso) {
  var t = parseServerTime(iso);
  return t ? Date.UTC(t.y, t.mo - 1, t.d, t.h, t.mi, t.s) : NaN;
}

/** The camera's clock now, given any time it has sent. */
export function wallNow(iso) {
  var t = parseServerTime(iso);
  var ahead = t && t.at ? wall(iso) - t.at.getTime() : -new Date().getTimezoneOffset() * 6e4;
  return Date.now() + ahead;
}

export function dayOf(w) { return Math.floor(w / DAY); }
export function hourOf(w) { return Math.floor((w % DAY) / HOUR); }
export function weekdayOf(day) { return (day + 4) % 7; }        /* 1 January 1970 was a Thursday */

/** "2026-12-20", and back to a day's number. */
export function keyOf(day) { return new Date(day * DAY).toISOString().slice(0, 10); }
export function dayFromKey(key) {
  var w = /^\d{4}-\d{2}-\d{2}$/.test(key || '') ? Date.parse(key + 'T00:00:00Z') : NaN;
  return isNaN(w) ? null : w / DAY;
}

/** "9:04 PM" */
export function clockOf(w) {
  var h = hourOf(w);
  var m = Math.floor((w % HOUR) / 6e4);
  return (h % 12 || 12) + ':' + (m < 10 ? '0' : '') + m + (h < 12 ? ' AM' : ' PM');
}

/** "noon", "6 PM" */
export function hourWord(h) {
  var x = ((h % 24) + 24) % 24;
  return x === 0 ? 'midnight' : x === 12 ? 'noon' : (x % 12) + (x < 12 ? ' AM' : ' PM');
}

export function dateWord(day) {
  var d = new Date(day * DAY);
  return MONTH_NAMES_SHORT[d.getUTCMonth()] + ' ' + d.getUTCDate();
}

/** "today", "yesterday", "Saturday", "Dec 8": a weekday only while it can be
    no other one. */
export function dayWord(day, today) {
  var back = today - day;
  if (back === 0) return 'today';
  if (back === 1) return 'yesterday';
  if (back > 1 && back < 7) return DAY_NAMES[weekdayOf(day)];
  var d = new Date(day * DAY);
  var year = d.getUTCFullYear();
  return dateWord(day) + (year === new Date(today * DAY).getUTCFullYear() || back < 300 ? '' : ', ' + year);
}

/** "20 seconds", "4 minutes", "2 hours", "3 days" */
export function howLong(seconds) {
  var s = Math.max(1, Math.floor(seconds));
  if (s < 60) return count(s, 'second');
  if (s < 3600) return count(Math.floor(s / 60), 'minute');
  return s < 86400 ? count(Math.floor(s / 3600), 'hour') : count(Math.floor(s / 86400), 'day');
}

/** The same inside a sentence: "today", "on Saturday". */
export function onDay(day, today) {
  var word = dayWord(day, today);
  return /^[A-Z]/.test(word) ? 'on ' + word : word;
}

/** On a small picture: "Today", "Sat", "Dec 8". */
export function dayShort(day, today) {
  var back = today - day;
  if (back === 0) return 'Today';
  return back > 0 && back < 7 ? DAY_NAMES_SHORT[weekdayOf(day)] : dateWord(day);
}

export function monthWord(key) { return MONTH_NAMES[Number(String(key).slice(5, 7)) - 1] || ''; }

/* --- places ------------------------------------------------------------------ */
var PLAIN = /\b(front|back|side|door|yard|gate|drive|driveway|garage|porch|garden|deck|patio|pond|feeder|barn|shed|roof)\b/gi;

/** A camera by its place: "Front door", "Back yard". A name that ends in its
    location ("Jess Dahua Back Yard") goes by the location alone, and cameras
    that share a name are told apart by where they are ("Front door, Otteson"),
    or else by their id. */
export function placeName(id, cameras) {
  var list = cameras || [];
  var mine = null;
  function own(c) {
    var name = c.name || c.id;
    var at = c.location || '';
    return at && name.toLowerCase().slice(-at.length) === at.toLowerCase() ? at : name;
  }
  list.forEach(function (c) { if (c.id === id) mine = c; });
  if (!mine) return String(id || 'Unknown camera');
  var name = own(mine);
  var twins = list.filter(function (c) { return c !== mine && own(c) === name; });
  name = capital(name.replace(PLAIN, function (word) { return word.toLowerCase(); }));
  if (!twins.length) return name;
  var apart = mine.location && mine.location !== own(mine) && !twins.some(function (c) { return c.location === mine.location; });
  return name + ', ' + (apart ? mine.location : mine.id);
}

/** The same inside a sentence: "in the back", "in front", "at the garage". */
export function inPlace(id, cameras) {
  var name = placeName(id, cameras);
  var at = name.indexOf(', ');
  var place = at < 0 ? name : name.slice(0, at);
  var said = /\bback\b/i.test(place) ? 'in the back' : /\bfront\b/i.test(place) ? 'in front'
    : place.toLowerCase() === place.charAt(0).toLowerCase() + place.slice(1) ? 'at the ' + place.toLowerCase() : 'at ' + place;
  var twins = (cameras || []).filter(function (c) { return c.id !== id && inFew(placeName(c.id, cameras)) === inFew(name); });
  return twins.length ? said + (at < 0 ? ' (' + place + ')' : name.slice(at)) : said;
}

function inFew(name) {
  return /\bback\b/i.test(name) ? 'back' : /\bfront\b/i.test(name) ? 'front' : name;
}
