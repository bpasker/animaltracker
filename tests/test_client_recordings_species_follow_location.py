"""The species chips list what was recorded where the location filter points.

Asked for on 2026-12-21: "when I filter for a location the species filter
should update to only show what is at that camera or location, so I can see
what animals have been on that camera". The chips were counted over every
camera (``loadUniverse`` dropped the camera scope along with the species), so
picking Otteson still offered the fox only Asker's camera had seen.

Now the species chips are counted with the scope kept and the species
dropped, and a note under the label names the place. The camera chips are
still counted over every camera, or picking one would hide the others. On a
phone the filter sheet edits a draft that is not applied until Show: the
sheet asks for the draft place's species itself.
"""
from __future__ import annotations

from client_page import page

SETUP = r"""
const ids = { cam1: { name: 'Back yard', location: 'Asker' },
              cam2: { name: 'Patio', location: 'Otteson' },
              cam3: { name: 'Shed', location: 'Otteson' } };
const t0 = at('2026-12-11T10:00:00Z');
const archive = new Archive([
  clip(t0, 'Deer', 'cam1'), clip(t0 - 60, 'Red Fox', 'cam1'), clip(t0 - 120, 'Red Fox', 'cam1'),
  clip(t0 - 180, 'Deer', 'cam2'), clip(t0 - 240, 'Squirrel', 'cam2'), clip(t0 - 300, 'Squirrel', 'cam3'),
], ids);
serve(req => archive.answer(req));
/* The chips in a filter section, as "value count", and the note under it. */
const section = (root, label) => (root || document).querySelectorAll('.rail__label')
  .filter(l => l.textContent === label)[0].parentNode;
const chips = (root, label) => section(root, label).querySelectorAll('.chip-row .chip')
  .map(c => c.dataset.value + ' ' + (c.querySelector('.chip__count') || {}).textContent
    + (c.getAttribute('aria-pressed') === 'true' ? ' on' : ''));
const note = (root) => {
  const n = section(root, 'Species').querySelector('.rail__note');
  return n.hidden ? null : n.textContent;
};
const rail = () => $('header');
"""


def test_with_no_place_picked_every_species_is_offered(tmp_path):
    r = page(tmp_path, SETUP + r"""
await boot(base, '/app/recordings', ['recordings']);
report({ species: chips(rail(), 'Species').sort(), note: note(rail()) });
""")
    assert r["species"] == ["Deer 2", "Red Fox 2", "Squirrel 2"]
    assert r["note"] is None


def test_a_location_narrows_the_species_to_what_was_seen_there(tmp_path):
    r = page(tmp_path, SETUP + r"""
await boot(base, '/app/recordings?location=Otteson', ['recordings']);
const cams = section(rail(), 'Location').querySelectorAll('.locgroup__cams .chip').map(c => c.dataset.value);
report({ species: chips(rail(), 'Species').sort(), note: note(rail()), cams: cams.sort(),
         label: section(rail(), 'Species').querySelector('.chip-row').getAttribute('aria-label') });
""")
    assert r["species"] == ["Deer 1", "Squirrel 2"]
    assert r["note"] == "Seen at Otteson"
    assert r["label"] == "Species seen at Otteson"
    # The cameras are not narrowed: every one can still be picked.
    assert r["cams"] == ["cam1", "cam2", "cam3"]


def test_picking_a_place_in_the_rail_updates_the_species(tmp_path):
    r = page(tmp_path, SETUP + r"""
await boot(base, '/app/recordings', ['recordings']);
await click(section(rail(), 'Location').querySelectorAll('.chip--location')
  .filter(c => c.dataset.value === 'Asker')[0]);
await tick(1000);
const asker = chips(rail(), 'Species').sort(), askerNote = note(rail());
await click(section(rail(), 'Location').querySelectorAll('.locgroup__cams .chip')
  .filter(c => c.dataset.value === 'cam1')[0]);   // off again: no place
await click(section(rail(), 'Location').querySelectorAll('.locgroup__cams .chip')
  .filter(c => c.dataset.value === 'cam3')[0]);
await tick(1000);
report({ asker, askerNote, shed: chips(rail(), 'Species').sort(), shedNote: note(rail()) });
""")
    assert r["asker"] == ["Deer 1", "Red Fox 2"]
    assert r["askerNote"] == "Seen at Asker"
    assert r["shed"] == ["Squirrel 1"]
    assert r["shedNote"] == "Seen on Shed"


def test_a_species_picked_that_was_never_seen_there_keeps_its_chip(tmp_path):
    """Or it could not be switched off from the rail."""
    r = page(tmp_path, SETUP + r"""
await boot(base, '/app/recordings?location=Otteson&species=Red%20Fox', ['recordings']);
report({ species: chips(rail(), 'Species').sort(), note: note(rail()) });
""")
    assert r["species"] == ["Deer 1", "Red Fox 0 on", "Squirrel 2"]
    assert r["note"] == "Seen at Otteson"


def test_a_place_with_nothing_recorded_says_so(tmp_path):
    r = page(tmp_path, SETUP + r"""
archive.clips = archive.clips.filter(c => c.camera !== 'cam3');
await boot(base, '/app/recordings?cameras=cam3', ['recordings']);
report({ species: chips(rail(), 'Species'), note: note(rail()) });
""")
    assert r["species"] == []
    assert r["note"] == "No animals recorded on cam3"


def test_the_phone_sheet_follows_its_draft_before_show(tmp_path):
    r = page(tmp_path, SETUP + r"""
screen.wide = false;
const { router } = await boot(base, '/app/recordings', ['recordings']);
await click($$('button').filter(b => /Filters/.test(b.textContent))[0]);
const sheet = $('.sheet');
const before = chips(sheet, 'Species').sort();
await click(section(sheet, 'Location').querySelectorAll('.chip--location')
  .filter(c => c.dataset.value === 'Otteson')[0]);
await tick(1000);
const draft = chips(sheet, 'Species').sort(), draftNote = note(sheet);
const applied = location.search;
/* Back to every camera: the applied universe's own species, no request. */
const asks = asked('/api/recordings').length;
await click(section(sheet, 'Location').querySelectorAll('.chip--location')
  .filter(c => c.dataset.value === 'Otteson')[0]);
await tick(1000);
report({ before, draft, draftNote, applied, back: chips(sheet, 'Species').sort(),
         backNote: note(sheet), asked: asked('/api/recordings').length - asks });
""")
    assert r["before"] == ["Deer 2", "Red Fox 2", "Squirrel 2"]
    assert r["draft"] == ["Deer 1", "Squirrel 2"]
    assert r["draftNote"] == "Seen at Otteson"
    assert "location" not in r["applied"]          # nothing applied yet
    assert r["back"] == ["Deer 2", "Red Fox 2", "Squirrel 2"]
    assert r["backNote"] is None
    assert r["asked"] == 0


def test_a_sheet_closed_while_it_asks_does_not_paint(tmp_path):
    r = page(tmp_path, SETUP + r"""
screen.wide = false;
let wait = null;
serve(req => { const a = archive.answer(req); return wait ? wait.then(() => a) : a; });
await boot(base, '/app/recordings', ['recordings']);
await click($$('button').filter(b => /Filters/.test(b.textContent))[0]);
const sheet = $('.sheet');
wait = hold();
await click(section(sheet, 'Location').querySelectorAll('.chip--location')
  .filter(c => c.dataset.value === 'Otteson')[0]);
const busy = section(sheet, 'Species').querySelector('.chip-row').getAttribute('aria-busy');
fire(document, 'keydown', { key: 'Escape' });
await tick(1000);
const last = asked('/api/recordings').slice(-1)[0];
wait.give(); wait = null;
await tick(1000);
report({ busy, aborted: last.aborted, location: last.query.location || null, errors: toasts() });
""")
    assert r["busy"] == "true"
    assert r["location"] == "Otteson"
    assert r["aborted"] is True
    assert r["errors"] == []
