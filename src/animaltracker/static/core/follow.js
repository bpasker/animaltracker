/* ============================================================================
   core/follow.js — keeping the animal in the picture.

   The server says where the animal is, about four times a second (sightings.py,
   `follow` of GET /api/clip): { width, height, size, points: [[t, x, y], …] },
   in pixels of the video. `placeOf` turns that into where the whole video has
   to lie so that the screen shows the animal, large.
   ========================================================================= */

/* The animal fills about this much of the picture, which counts as no wider
   than WIDE: on a large screen it would otherwise be a blurred giant... */
var FILL = 0.34;
var WIDE = 620;
/* ...and the video is never enlarged further than this many screen pixels for
   430 of its own. */
var LEAST = 430;
/* A little above the middle: the words stand on the foot of the picture. */
var ANCHOR = 0.46;

/** Where the animal is at `t`: [x, y], between the two looks around it. */
export function animalAt(points, t) {
  var n = points.length;
  if (t <= points[0][0]) return [points[0][1], points[0][2]];
  if (t >= points[n - 1][0]) return [points[n - 1][1], points[n - 1][2]];
  var lo = 0;
  var hi = n - 1;
  while (hi - lo > 1) {
    var mid = (lo + hi) >> 1;
    if (points[mid][0] <= t) lo = mid; else hi = mid;
  }
  var a = points[lo];
  var b = points[hi];
  var k = b[0] > a[0] ? (t - a[0]) / (b[0] - a[0]) : 0;
  return [a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
}

function within(v, least, most) { return Math.max(least, Math.min(most, v)); }

/**
 * The video's box in a picture of W by H at time `t`: { width, height, x, y },
 * x and y being how far it is pushed left and up. The frame always covers the
 * picture; no edge of the video comes into view.
 */
export function placeOf(follow, W, H, t) {
  var cover = Math.max(W / follow.width, H / follow.height);
  var scale = Math.min(
    Math.max(cover, FILL * Math.min(W, WIDE) / Math.max(1, follow.size)),
    Math.max(cover, W / LEAST));
  var at = animalAt(follow.points, t);
  var width = follow.width * scale;
  var height = follow.height * scale;
  return {
    width: width, height: height,
    x: within(at[0] * scale - W / 2, 0, width - W),
    y: within(at[1] * scale - H * ANCHOR, 0, height - H)
  };
}

/* Shown before the animal: it is in the picture a little before the analysis,
   which looks a few times a second, first sees it. And a little after. */
var LEAD_S = 1.5;
var TAIL_S = 2;

/**
 * The part of a clip with somebody in it, from the clip's key frames:
 * { from, to }, `to` null when it is not known. A recording opens with ten
 * seconds of empty yard and ends with more.
 */
export function sightedIn(thumbnails) {
  var from = null;
  var to = null;
  (thumbnails || []).forEach(function (t) {
    if (typeof t.start_time !== 'number') return;
    var end = typeof t.end_time === 'number' ? t.end_time : t.start_time;
    from = from === null ? t.start_time : Math.min(from, t.start_time);
    to = to === null ? end : Math.max(to, end);
  });
  return from === null ? { from: 0, to: null } : { from: Math.max(0, from - LEAD_S), to: to + TAIL_S };
}
