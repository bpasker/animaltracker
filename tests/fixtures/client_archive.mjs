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
  /** `cameras`, if given: id -> { name, location }, as the server's camera
      identity. Then `location=` selects the cameras there, as `camera=` does
      (the two are one scope), and the camera and location facets are counted. */
  constructor(list, cameras) { this.clips = list; this.cameras = cameras || null; }

  matching(q) {
    const among = (v, list) => !list || list.split(',').indexOf(v) >= 0;
    const ids = this.cameras || {};
    const places = q.location ? q.location.split(',') : [];
    const scoped = !!(q.camera || places.length);
    const inScope = c => !scoped || among(c.camera, q.camera || '-') ||
      places.indexOf((ids[c.camera] || {}).location) >= 0;
    const kind = c => c.kind || c.species;
    const hidden = c => q.hide && among(kind(c), q.hide) && !among(kind(c), q.kind || '-');
    const out = this.clips.filter(c => inScope(c) && among(c.species, q.species) &&
      among(kind(c), q.kind) && !hidden(c) && (!q.unusual || c.unusual) &&
      (!q.from || c.date >= q.from) && (!q.to || c.date <= q.to));
    out.sort((a, b) => (q.sort === 'oldest' ? a.epoch - b.epoch : b.epoch - a.epoch));
    return out;
  }

  /** The row of animals: every kind the place and dates hold, rarest first. */
  animals(q) {
    const asked = Object.assign({}, q, { kind: '', unusual: '', species: '', hide: '' });
    const kinds = {};
    this.matching(asked).forEach(c => {
      const k = c.kind || c.species;
      (kinds[k] = kinds[k] || { value: k, count: 0, thumbnail: c.thumbnail }).count++;
    });
    return { animals: Object.values(kinds).sort((a, b) => a.count - b.count),
             unusual: { count: this.matching(Object.assign(asked, { unusual: '1', hide: q.hide })).length,
                        thumbnails: [] } };
  }

  list(q) {
    const all = this.matching(q);
    const limit = Math.min(500, Number(q.limit) || 60), at = Number(q.offset) || 0;
    const count = {}, cams = {}, places = {};
    all.forEach(c => {
      count[c.species] = (count[c.species] || 0) + 1;
      cams[c.camera] = (cams[c.camera] || 0) + 1;
      const where = this.cameras && (this.cameras[c.camera] || {}).location;
      if (where) places[where] = (places[where] || 0) + 1;
    });
    const ids = this.cameras;
    return { ...this.animals(q),
             clips: all.slice(at, at + limit).map(c => Object.assign({}, c)), total: all.length,
             archive_total: this.clips.length, has_more: at + limit < all.length,
             facets: {
               cameras: !ids ? [] : Object.keys(cams).sort().map(value => ({
                 value, count: cams[value], name: (ids[value] || {}).name || value,
                 location: (ids[value] || {}).location || '' })),
               locations: Object.keys(places).sort().map(value => ({ value, count: places[value] })),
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
