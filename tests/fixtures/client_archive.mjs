// The server half of a client test: an archive of visits behind the JSON API.
import { status } from './client_dom.mjs';

const pad = n => (n < 10 ? '0' : '') + n;

export const PLACES = [{ id: 'cam1', name: 'Front Door', location: 'Asker' },
  { id: 'back', name: 'Jess Dahua Back Yard', location: 'Back Yard' }];

/** A clip as GET /api/visits lists it, plus who is in it. Run under TZ=UTC.
    `more`: visit (clips with the same one are one visit), pet, species, analysis. */
export function clip(epoch, who, camera, more) {
  const d = new Date(epoch * 1000);
  const cam = camera || 'back';
  const name = epoch + '_' + String(who || 'Deer').toLowerCase().replace(/ /g, '_') + '.mp4';
  const it = Object.assign({ who: who || 'Deer', camera: cam, visit: null, pet: false, species: [] }, more);
  return Object.assign(it, {
    epoch, size: 1000000, thumb: '/clips/' + cam + '/' + epoch + '_t0.jpg', time: d.toISOString().slice(0, 19) + 'Z',
    path: [cam, d.getUTCFullYear(), pad(d.getUTCMonth() + 1), pad(d.getUTCDate()), name].join('/')
  });
}

/** `n` clips, newest first, `step` seconds apart, each a visit of its own. */
export function clips(n, newest, step, who) {
  return Array.from({ length: n }, (x, i) => clip(newest - i * (step || 3600), who));
}

export class Archive {
  constructor(list, more) {
    this.clips = list;
    this.cameras = PLACES;
    this.names = [...new Set(list.map(c => c.who))].concat('Bobcat');
    this.busy = {};                              // path -> being analysed
    this.renamed = {};                           // old path -> new path
    this.tag = 1;
    this.detail = {};                            // more for GET /api/clip, by path
    Object.assign(this, more);
  }

  find(path) { return this.clips.find(c => c.path === path) || null; }

  visits() {
    const by = new Map();
    this.clips.slice().sort((a, b) => a.epoch - b.epoch).forEach(c => {
      const key = c.visit || c.path;
      if (!by.has(key)) by.set(key, []);
      by.get(key).push(c);
    });
    const list = [...by.values()].map(all => ({
      who: all[0].who, camera: all[0].camera, pet: all[0].pet || undefined, species: all[0].species, best: 0,
      clips: all.map(c => ({ path: c.path, time: c.time, size: c.size, thumb: c.thumb, analysis: c.analysis }))
    }));
    list.sort((a, b) => (a.clips[0].time < b.clips[0].time ? 1 : -1));
    return { visits: list, cameras: this.cameras, names: this.names, pets: { back: ['Golden dog'] },
             timezone: 'UTC', tag: String(this.tag) };
  }

  /** Takes a clip off the list; says whether it was there. */
  drop(path) {
    const at = this.clips.findIndex(c => c.path === path);
    if (at < 0) return false;
    this.clips = this.clips.filter((c, i) => i !== at);
    this.tag += 1;
    return true;
  }

  /** What an analysis or a hand does: another name, and so another file. */
  rename(path, who, pet) {
    const c = this.find(path);
    c.who = who;
    c.pet = !!pet;
    c.path = path.replace(/_[^/]*$/, '_' + who.toLowerCase().replace(/ /g, '_') + '.mp4');
    if (c.path !== path) this.renamed[path] = c.path;
    this.tag += 1;
    return c;
  }

  clip(path) {
    const c = this.find(path);
    if (!c) return status(404, { error: 'File not found', renamed_to: this.renamed[path] || undefined });
    return Object.assign({
      path, camera: c.camera, time: c.time, size: c.size, who: c.who, pet: c.pet, species: c.species[0] || c.who,
      video: { fps: 15, frames: 900 }, tracks: [], thumbnails: [{ start_time: 12, end_time: 20, species: c.who }],
      follow: null, named: null, pets: ['Golden dog'], reprocessing: !!this.busy[path], analysis: c.analysis
    }, this.detail[path]);
  }

  /** The default answer to a request; a test wraps it to hold or break one. */
  answer(req) {
    if (req.path === '/api/visits') return this.visits();
    if (req.path.indexOf('/api/clip/') === 0) return this.clip(req.path.slice('/api/clip/'.length));
    if (req.path === '/recordings/bulk_delete') {
      return { results: req.body.paths.map(path => (this.drop(path) ? { path, success: true }
        : { path, success: false, message: 'File not found' })) };
    }
    if (req.path === '/recordings/name') {
      const c = this.find(req.body.path);
      if (!c) return status(404, { error: 'File not found' });
      return { path: this.rename(c.path, req.body.pet || req.body.animal || 'Raccoon', !!req.body.pet).path };
    }
    if (req.path === '/recordings/reprocess') return { status: 'success' };
    if (req.path === '/api/monitor') return this.monitor || { system: { disk_percent: 40, memory_percent: 30 }, cameras: [] };
    if (req.path.indexOf('/recordings/log/') === 0) return { exists: false };
    return undefined;
  }
}
