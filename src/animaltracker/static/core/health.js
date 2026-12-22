/* ============================================================================
   core/health.js — what is wrong, in sentences. An empty list means all is
   well, and then nobody has to read a number. Now shows it as one line, the
   Monitor above its figures.

     troubles(monitor, cameras) -> ['Front door has sent no picture for
                                     4 minutes.', …]
       monitor   the answer of GET /api/monitor
       cameras   the cameras' names and places, for core/words.js
     allWell(monitor) -> the sentence for when there is none of that

   null is a figure the server could not read: that is said, never taken for
   an empty disk or for a good one.
   ========================================================================= */

import { placeName, count, howLong } from './words.js';

/* From here on a disk or the memory is about to stop the recording. */
var FULL_AT = 92;

function num(v) { return typeof v === 'number' && isFinite(v) ? v : null; }

export function troubles(monitor, cameras) {
  var out = [];
  var sys = (monitor && monitor.system) || {};
  ((monitor && monitor.cameras) || []).forEach(function (cam) {
    if (cam.status === 'connected') return;
    var age = num(cam.frame_age);
    out.push(placeName(cam.id, cameras) + ' has sent no picture' + (age === null ? '.' : ' for ' + howLong(age) + '.'));
  });
  if (num(sys.disk_percent) === null && num(sys.memory_percent) !== null) {
    out.push('How full the archive is could not be read.');
  }
  if (num(sys.disk_percent) !== null && sys.disk_percent >= FULL_AT) {
    out.push('The archive is ' + Math.floor(sys.disk_percent) + '% full. When it is full, nothing more is kept.');
  }
  var disk = sys.recording_disk;
  if (disk && num(disk.percent) !== null && disk.percent >= FULL_AT) {
    out.push('The computer’s own disk is ' + Math.floor(disk.percent) + '% full. When it is full, clips stop short.');
  }
  if (num(sys.memory_percent) !== null && sys.memory_percent >= FULL_AT) {
    out.push('The computer’s memory is ' + Math.floor(sys.memory_percent) + '% full.');
  }
  var kept = sys.unsaved_recordings;
  if (kept && kept.count) {
    out.push(count(kept.count, 'recording') + ' could not be moved to the archive yet. ' + (kept.count === 1 ? 'It is' : 'They are') + ' tried again every few minutes.');
  }
  return out;
}

export function allWell(monitor) {
  return num(((monitor && monitor.system) || {}).disk_percent) === null ? 'All cameras are well.' : 'All cameras and disks are well.';
}
