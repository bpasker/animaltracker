// The server half of a client test: a list of clips behind the JSON API.
import { status } from './client_dom.mjs';

const pad = n => (n < 10 ? '0' : '') + n;

/** A clip as /api/recordings lists it. Run under TZ=UTC. */
export function clip(epoch, species, camera) {
  const d = new Date(epoch * 1000);
  const date = d.getUTCFullYear() + '-' + pad(d.getUTCMonth() + 1) + '-' + pad(d.getUTCDate());
  const cam = camera || 'cam1';
  const name = epoch + '_' + (species || 'deer') + '.mp4';
  return { path: cam + '/' + date.replace(/-/g, '/') + '/' + name, filename: name, camera: cam,
           epoch, date, time: d.toISOString().slice(0, 19) + 'Z', species: species || 'deer',
           size: 1000000, size_mb: 1, thumbnail: null };
}

/** `n` clips, newest first, `step` seconds apart. */
export function clips(n, newest, step, species) {
  return Array.from({ length: n }, (x, i) => clip(newest - i * (step || 60), species));
}

export class Archive {
  constructor(list) { this.clips = list; }

  matching(q) {
    const among = (v, list) => !list || list.split(',').indexOf(v) >= 0;
    const out = this.clips.filter(c => among(c.camera, q.camera) && among(c.species, q.species) &&
      (!q.from || c.date >= q.from) && (!q.to || c.date <= q.to));
    out.sort((a, b) => (q.sort === 'oldest' ? a.epoch - b.epoch : b.epoch - a.epoch));
    return out;
  }

  list(q) {
    const all = this.matching(q);
    const limit = Math.min(500, Number(q.limit) || 60), at = Number(q.offset) || 0;
    const count = {};
    all.forEach(c => { count[c.species] = (count[c.species] || 0) + 1; });
    return { clips: all.slice(at, at + limit).map(c => Object.assign({}, c)), total: all.length,
             archive_total: this.clips.length, has_more: at + limit < all.length,
             facets: { cameras: [], locations: [],
                       species: Object.keys(count).map(value => ({ value, count: count[value] })) } };
  }

  calendar() {
    const years = {};
    this.clips.forEach(c => {
      const [y, m, d] = c.date.split('-').map(Number);
      const year = years[y] = years[y] || { total: 0, months: {} };
      const month = year.months[m] = year.months[m] || { total: 0, days: {} };
      const day = month.days[d] = month.days[d] || { count: 0, species: [] };
      year.total++; month.total++; day.count++;
      if (day.species.indexOf(c.species) < 0) day.species.push(c.species);
    });
    return { years };
  }

  day(date) {
    return { clips: this.clips.filter(c => c.date === date).map(c => Object.assign({}, c)) };
  }

  remove(path) { this.clips = this.clips.filter(c => c.path !== path); }

  /** The default answer to a request; a test wraps it to hold or break one. */
  answer(req) {
    if (req.path === '/api/recordings') return this.list(req.query);
    if (req.path === '/api/recordings/calendar') return this.calendar();
    if (req.path.indexOf('/api/recordings/day/') === 0) return this.day(req.path.split('/').pop());
    if (req.path === '/api/recordings/neighbors') {
      const all = this.matching(req.query);
      const i = all.findIndex(c => c.path === req.query.path);
      return { prev: (i > 0 && all[i - 1]) || null, next: (i >= 0 && all[i + 1]) || null,
               index: i < 0 ? null : i, total: all.length };
    }
    if (req.path === '/recordings/bulk_delete') {
      req.body.paths.forEach(p => this.remove(p));
      return { results: req.body.paths.map(path => ({ path, success: true })) };
    }
    if (req.path === '/recordings' && req.method === 'DELETE') {
      this.remove(req.query.path);
      return { success: true };
    }
    if (req.path.indexOf('/api/clip/') === 0) {
      const c = this.clips.find(x => '/api/clip/' + x.path === req.path);
      return c ? Object.assign({ fps: 15, duration: 10, thumbnails: [], reprocessing: false }, c)
        : status(404, { error: 'File not found' });
    }
    if (req.path.indexOf('/recordings/log/') === 0) return { exists: false };
    return undefined;
  }
}
