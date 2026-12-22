/* ============================================================================
   core/format.js — every string the user reads that is derived from a number
   or a timestamp.

   TIMEZONE POLICY (load-bearing)
   The server formats clip timestamps in ITS configured timezone and ships them
   as ISO-8601 WITH an offset: "2026-09-07T03:49:30-05:00". A phone in another
   timezone must still see the camera's wall clock, so wall-clock formatting
   reads the fields out of the string and ignores the browser's zone. Only
   elapsed time ("4 minutes ago") uses the absolute instant, because elapsed
   time is zone-independent.

   PUBLIC API
     parseServerTime(iso)    -> { at: Date, y, mo, d, h, mi, s, offset }
     clockTime(iso, opts?)   -> "3:49 AM"
     dayKey(iso)             -> "2026-09-07"
     longDate(dateStr)       -> "Monday, September 7, 2026"
     dayLabel(dateStr, now?) -> { relative: "Today", full: "Monday, September 7" }
     shortAgo(seconds)       -> "42s" | "4m 12s" | "2h 06m" | "1d 13h"
     fileSize(bytes)         -> "79.7 KB"
     durationClock(seconds)  -> "0:18"
     plural(n, one, many?)   -> "3 recordings"
     pct(x)                  -> "94%"
     joinMeta(...parts)      -> "3 cameras, 11.4 GB"

   How an animal, a day or a camera is said in a sentence is core/words.js.
   ========================================================================= */

var MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July',
  'August', 'September', 'October', 'November', 'December'];
var MONTHS_SHORT = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul',
  'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
var DAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
var DAYS_SHORT = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];

export var MONTH_NAMES = MONTHS;
export var MONTH_NAMES_SHORT = MONTHS_SHORT;
export var DAY_NAMES = DAYS;
export var DAY_NAMES_SHORT = DAYS_SHORT;

var ISO_RE = /^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})/;

/**
 * Split a server timestamp into its wall-clock fields plus the absolute
 * instant. Returns null for anything unparseable — every caller checks.
 */
export function parseServerTime(iso) {
  if (!iso) return null;
  if (typeof iso === 'number') {
    var d = new Date(iso * 1000);
    return {
      at: d, y: d.getFullYear(), mo: d.getMonth() + 1, d: d.getDate(),
      h: d.getHours(), mi: d.getMinutes(), s: d.getSeconds(), offset: null
    };
  }
  var m = ISO_RE.exec(String(iso));
  if (!m) return null;
  var at = new Date(Date.parse(iso));
  if (isNaN(at.getTime())) at = null;
  return {
    at: at,
    y: +m[1], mo: +m[2], d: +m[3],
    h: +m[4], mi: +m[5], s: +m[6],
    offset: (/([+-]\d{2}:?\d{2}|Z)$/.exec(String(iso)) || [null])[0]
  };
}

function pad2(n) { return n < 10 ? '0' + n : String(n); }

/** "3:49 AM" in the CAMERA's timezone. Pass {seconds:true} for "3:49:30 AM". */
export function clockTime(iso, opts) {
  var t = parseServerTime(iso);
  if (!t) return '--:--';
  var h = t.h % 12;
  if (h === 0) h = 12;
  var suffix = t.h < 12 ? 'AM' : 'PM';
  var out = h + ':' + pad2(t.mi);
  if (opts && opts.seconds) out += ':' + pad2(t.s);
  return out + ' ' + suffix;
}

/** "2026-09-07" from a server timestamp, in the camera's timezone. */
export function dayKey(iso) {
  var t = parseServerTime(iso);
  if (!t) return '';
  return t.y + '-' + pad2(t.mo) + '-' + pad2(t.d);
}

/* A YYYY-MM-DD string is a calendar date, not an instant: build it as a LOCAL
   Date so no timezone can shift it onto the neighbouring day. */
function dateFromKey(dateStr) {
  var p = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(dateStr || ''));
  if (!p) return null;
  return new Date(+p[1], +p[2] - 1, +p[3]);
}
export { dateFromKey };

/** "Monday, September 7, 2026" */
export function longDate(dateStr) {
  var d = dateFromKey(dateStr);
  if (!d) return String(dateStr || '');
  return DAYS[d.getDay()] + ', ' + MONTHS[d.getMonth()] + ' ' + d.getDate() + ', ' + d.getFullYear();
}

/**
 * { relative: "Today", full: "Monday, September 7" }.
 * `relative` is null on any day older than yesterday.
 */
export function dayLabel(dateStr, now) {
  var d = dateFromKey(dateStr);
  if (!d) return { relative: null, full: String(dateStr || 'Undated') };
  var today = now ? new Date(now.getTime()) : new Date();
  today.setHours(0, 0, 0, 0);
  var diff = Math.round((today.getTime() - d.getTime()) / 86400000);
  var relative = null;
  if (diff === 0) relative = 'Today';
  else if (diff === 1) relative = 'Yesterday';
  var full = DAYS[d.getDay()] + ', ' + MONTHS[d.getMonth()] + ' ' + d.getDate();
  if (d.getFullYear() !== today.getFullYear()) full += ', ' + d.getFullYear();
  return { relative: relative, full: full };
}

/** Compact machine age for a readout: "42s", "4m 12s", "2h 06m". */
export function shortAgo(seconds) {
  if (seconds === null || seconds === undefined || isNaN(seconds)) return '--';
  var s = Math.max(0, Math.floor(seconds));
  if (s < 60) return s + 's';
  if (s < 3600) return Math.floor(s / 60) + 'm ' + pad2(s % 60) + 's';
  if (s < 86400) return Math.floor(s / 3600) + 'h ' + pad2(Math.floor((s % 3600) / 60)) + 'm';
  /* The hours still count past a day: "1d" alone read the same for a camera
     down 25 hours as for one down 47. */
  var d = Math.floor(s / 86400), hr = Math.floor((s % 86400) / 3600);
  return d < 7 ? d + 'd ' + pad2(hr) + 'h' : d + 'd';
}

export function fileSize(bytes) {
  var b = Number(bytes);
  if (!isFinite(b) || b < 0) return '--';
  if (b < 1024) return b + ' B';
  if (b < 1024 * 1024) return (b / 1024).toFixed(1) + ' KB';
  if (b < 1024 * 1024 * 1024) return (b / 1048576).toFixed(1) + ' MB';
  return (b / 1073741824).toFixed(2) + ' GB';
}

export function durationClock(seconds) {
  var s = Number(seconds);
  if (!isFinite(s) || s < 0) return '0:00';
  var m = Math.floor(s / 60);
  var r = Math.floor(s % 60);
  return m + ':' + pad2(r);
}

export function plural(n, one, many) {
  var word = n === 1 ? one : (many || one + 's');
  return n + ' ' + word;
}

export function pct(x) {
  var v = Number(x);
  if (!isFinite(v)) return '--';
  if (v <= 1) v = v * 100;
  return Math.round(v) + '%';
}

/** "3 cameras, 11.4 GB": joins what there is, leaves out what is empty. */
export function joinMeta() {
  var out = [];
  for (var i = 0; i < arguments.length; i++) {
    if (arguments[i] !== null && arguments[i] !== undefined && arguments[i] !== '') {
      out.push(String(arguments[i]));
    }
  }
  return out.join(', ');
}
