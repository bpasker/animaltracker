# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AI-powered multi-camera wildlife detection system using YOLO/SpeciesNet + RTSP + ONVIF for animal monitoring with PTZ camera tracking.

## Common Commands

```bash
# Run detection pipeline
python -m animaltracker.cli --config config/cameras.yml run

# Run specific camera only
python -m animaltracker.cli --config config/cameras.yml run --camera cam1

# Enable PTZ debug logging
python -m animaltracker.cli --config config/cameras.yml run --ptz-debug

# ONVIF camera discovery (find RTSP URLs, PTZ profiles)
python -m animaltracker.cli --config config/cameras.yml discover --inspect --presets

# Test PTZ controls
python -m animaltracker.cli --config config/cameras.yml ptz-test --camera cam1 --find-working

# Reprocess clips with SpeciesNet
python -m animaltracker.cli --config config/cameras.yml reprocess --camera cam1

# Second opinions from the local vision model (backfill, then tally)
python -m animaltracker.cli --config config/cameras.yml review --camera Otteson2 --days 7
python -m animaltracker.cli --config config/cameras.yml review --days 7 --summary

# Teach a camera your own dog, from clips that show nothing else (by the
# number their names start with); list and forget work alike
python -m animaltracker.cli --config config/cameras.yml pets learn --camera cam1 --name "Golden dog" 1797181192 1797181294 ...

# Teach a camera its own deer and rabbits, which the species model mixes up at
# night: 20 clips of each or more, once-misnamed rabbits among them
python -m animaltracker.cli --config config/cameras.yml animals learn --camera cam1 --name rabbit 1797181192 ...

# Prepare the Yard page by hand (the service does it by itself); it only
# writes <storage>/yard, so try a change on a copy of the archive's paths
python -m animaltracker.yard --storage /path/to/storage --camera cam1 --days 7

# Make the large pictures by hand (the service does this by itself too); only
# writes <storage>/pictures
python -m animaltracker.pictures --storage /path/to/storage --camera cam1

# Cleanup old clips (preview first)
python -m animaltracker.cli --config config/cameras.yml cleanup --dry-run

# Calibrate zoom FOV mapping between cam1 (wide) and cam2 (zoom)
python -m animaltracker.cli --config config/cameras.yml zoom-calibrate -w cam1 -z cam2

# Install in dev mode
pip install -e .
```

## Architecture

### Split-Model Detection Pipeline

The system uses a two-stage detection approach:

1. **Real-time detection** (pipeline.py → StreamWorker): Fast MegaDetector/YOLO (~50-150ms) for immediate PTZ tracking triggers
2. **Post-processing** (postprocess.py → ClipPostProcessor): Accurate SpeciesNet (~200-500ms) for species classification on saved clips

### Core Components

- `cli.py` - Entry point, command parsing
- `pipeline.py` - `PipelineOrchestrator` manages all cameras, spawns `StreamWorker` per camera
  Each worker runs under `_run_worker_supervised`: an unexpected error in one
  camera's `run()` is logged, its open event is closed, and that worker
  restarts after a growing pause while the others carry on. Never gather
  `worker.run()` bare; one camera's exception then ends the whole process.
  The web server is deliberately not supervised (a second instance must fail).
  `_memory_watchdog` judges held memory (the cgroup's total less its file
  cache) against the lowest of `MemoryHigh`, `MemoryMax` and the machine's own
  size. Never judge `memory.current` or systemd's "memory peak": file cache
  fills both up to the limit on any long run. The limits live in
  `systemd/animaltracker.service.d/memory.conf`, sized for a 32 GB VM, and
  `git pull` does not install them.
  Open a camera's stream only through `open_stream`: OpenCV holds a lock of
  its own for the whole of an open (30 s against a camera that never
  answers), so every other open, clips included, waits behind it. It asks the
  camera's port first and caps the open at `STREAM_OPEN_TIMEOUT_MS`.
  `include_species` / `exclude_species` never judge the live label "animal",
  the only one MegaDetector has. The include list decides the alert once the
  analysis has named the clip (`_alerts_for`, `species_could_include`:
  "coyote" takes a coyote and a clip the analysis could only call a canid, not
  a dog); the clip is kept either way. The exclude list is exact, because it
  deletes: "coyote" never takes a "Dog/Canid" clip.
  The live `ObjectTracker` is ticked through `_tick_live_tracker`, which
  forgets tracks ByteTrack has given up on, but only between events.
  `ObjectTracker` is not thread-safe: every use of `self.tracker` holds
  `_tracker_lock`, because a close forced from the read loop can run while
  an update is in flight on an executor thread.
  The blur filter (`thresholds.blur_threshold`) only runs on a camera the
  PTZ tracker moves, within `BLUR_AFTER_MOVE_S` of a move or during a patrol
  sweep (`PTZTracker.is_sweeping`): on a fixed camera
  it dropped every night infrared frame (Otteson1 never recorded at night).
  `motion.MotionGate` (`thresholds.motion_gate`: off / observe / on,
  default observe) compares each frame with a 160-px background before the
  live detector. Observing, it checks every frame and only counts the
  frames it would skip, and those that held a detection its next check did
  not find ("missed", logged as `[MOTION_GATE]`, shown on the Monitor card;
  the ones its next check found are "late"); switch a camera to `on`
  only once that count stays at zero. It never skips while an event is
  open, while the PTZ tracker the camera feeds is following something, or
  within `LINGER_S` (60 s) of a frame it let through that held a detection,
  and lets a frame through every `HEARTBEAT_S`. Only a frame it lets
  through starts the linger, never a skipped one, or observing would
  promise more than `on` does. Without the linger a rabbit sitting still at
  night, checked every 5 s, rarely adds up to `min_frames`: 75 of
  jessDahuaBack's 129 events in six days (2026-12) had detections the gate
  would have skipped before they started. Skipped frames do not
  tick the tracker, so a still animal's track does not age out.
  While an event is open the live detector runs at
  `thresholds.sustain_confidence` (default 0.2) instead of `confidence`,
  when it has one threshold (`BaseDetector.single_threshold`: MegaDetector
  and YOLO, not SpeciesNet). The boxes in between are split off before
  anything else sees them and only keep the event open
  (`_sustaining_detections`, `EventState.sustain`), and only when about the
  size of a full-strength box from the last `SUSTAIN_ANCHOR_S` and within one
  body length of it, capped at `SUSTAIN_REACH_FRAC` of the frame. They never
  start an event, never tick the tracker or PTZ, and never add species or key
  frames. Without this a sitting IR rabbit (0.2-0.45, with an occasional 0.5)
  split into a clip every minute.
- `detector.py` - Detection backends: MegaDetector, YOLO, SpeciesNet
  Every forward pass runs under `self.model_lock`, which is the instance's
  own lock plus the process-wide `MODEL_LOAD_GATE` held shared; every model
  build (the three constructors) holds the gate alone, because unpickling
  SpeciesNet's classifier traces a `torch.fx` GraphModule and the tracer
  patches `torch.nn.Module.__call__` process-wide while it runs. A new
  backend must do both, and must never load a model from inside a forward.
  Post-processing calls `infer_batch`: one entry per frame, the answer or the
  exception it raised. `BaseDetector`'s loops over `infer`; SpeciesNet's pools
  the classifier crops of `INFER_CHUNK_FRAMES` frames, at most
  `CLASSIFIER_BATCH` to a forward pass, each pass taking `model_lock` for
  itself so a live check gets its turn. A frame with no MegaDetector box is
  blank without asking the classifier. Frames go to PIL through `_to_rgb`,
  never as a `[:, :, ::-1]` view, which holds the GIL for 25 ms.
  A detection carries the look (`Detection.look`) of the box it is placed in.
  Where every box of a frame is faint (under `PER_BOX_MIN_CONF`) the classifier
  is shown the first one alone, so the look goes along unless the animal is
  placed in another box. Until 2026-12-23 such a frame had none as soon as it
  held two boxes, and a night rabbit seen ten times had three to compare.
- `tracker.py` - ByteTrack object tracking with persistent IDs
  `TrackInfo.best_frame` and `species_best_frames` share one copy of the
  frame; copy it before drawing. Which frame a track keeps is its best
  picture (`key_frames.py`), not its surest sighting: every comparison goes
  through `TrackInfo._worth`, and a pass that joins tracks hands their
  pictures over with `adopt_pictures`.
  ByteTrack needs one box to overlap the next, so an animal that covers its
  own length between two sampled frames is never tracked (22% of
  jessDahuaBack's accepted detections, 2026-12). A clip's analysis therefore
  builds its tracker with `keep_unlinked` and calls `link_by_motion`, which
  joins tracks and leftover detections by distance (body lengths, growing with
  the seconds in between) and heading. Never set `keep_unlinked` on the live
  tracker: nothing would empty `unlinked`. Judge any change to the `MOTION_*`
  limits by both mistakes, animals split and animals joined: a wider reach
  always links more detections, and the first version reached 99% by joining
  two different animals in two of three spliced clips. Species that contradict
  each other at the order level are not joined there, and it runs in two
  rounds because a second animal's first box is often a bare "animal".
- `key_frames.py` - which sighting makes an animal's best picture: the key
  frame (card thumbnail, alert photo) of every track. Score: confidence cubed
  x box size x 0.7 per frame edge the box touches x blur, where blur is the
  box's sharpness at 160 px (`measure`) against the track's own median, and
  only ever counts against a sighting. Before (2026-12-21) it was the surest
  sighting, and of an animal seen well nearly every frame reads 0.95-1.00.
  Sharpness must never count for a picture: branches, a tree trunk or the
  feeder's pole across a deer, and busy grass behind a blurred rabbit, are
  the sharpest boxes of their tracks. Lower the confidence power and those
  win again (tried at 2). The median is only known once the track is whole,
  so the frame kept while it grew may not be the best: `missing_key_frame`
  says so and `_find_missing_key_frames` reads it again from the clip. Judge
  a change on picture sheets of real tracks, old pick beside new.
- `postprocess.py` - Clip post-analysis, track merging, species finalization
  Frames come through `ClipReader`: OpenCV answers a read it gave up on (30 s
  on a stalled archive) like the end of the file, so frames running out well
  short of the header's count are checked by opening the clip again. A clip
  that could not be read on, or whose log could not be written, is a failed
  job that renames nothing. Every write of a clip's `.log.json` goes through
  `storage.write_json_atomically`.
  The clip is renamed LAST: key frames and the sidecar are written under the
  name the clip is about to take, and only then does the rename commit. The
  rename is what tells the recovery sweep a clip is finished, so renaming
  first let a kill strand a clip with its species name and no outputs, which
  nothing would ever revisit.
  Tracks are made in this order: ByteTrack, person-shadow filter (by place,
  then `_people_among` by looks), `_link_tracks`, `_name_pets`,
  `_name_rabbits`, `_merge_tracks`. The filter must come before
  the link, or a person's boxes are strung onto the dog beside them, and
  before the pets, because a person in the dusk resembles the dog. Pets are
  named on linked tracks and before the merges, which would keep the dog's
  stretch as a "bird" apart from its stretch as a "cat". A detection still alone
  at the end (`tracker.unlinked`) votes for the clip's name
  (`_tracked_species_votes`) but is no animal: no track in the summary, no key
  frame. It has no vote when nothing else in the clip is of its family: one
  stray "reptile" frame would name, and so delete, an "animal" clip.
  Leftover detections are kept without their frames (12 MB each);
  `_find_missing_key_frames` gets the one a track needs, if need be from the
  clip again.
  `_conclude` adds the clip up with cautious names first (no stray frame names
  it, no blur is the dog), and where the live path would delete it on those
  (`_goes`), once more without the caution, from a snapshot taken after the
  link. So being careful about a name never costs a clip: an "animal" beside an
  excluded squirrel counts as the squirrel, and some cameras exclude "animal".
  A new rule that takes a name away belongs inside that (`cautious`).
  Wildlife names a clip the household's dog is in too (the user's choice,
  2026-12-20), whoever is on more frames: `_find_wildlife` runs before
  `_name_pets`, and `_name_for_wildlife` takes the vote from every other
  species. It is the first of the rules `_conclude` tries, so it too never
  costs a clip. The link may have strung the animal onto the dog's path, so a
  stretch at either end of a track that is another animal, the rest being
  recognised as the pet, is split off first (`ObjectTracker.split_track`);
  one in the middle is the pet in a blur. The mistake to fear is the dog read
  as a deer: hence the `WILD_*` limits, and an animal in the box the dog was
  in (`WILD_SAME_PLACE`), or read as what the dog's own track was read as, is
  the dog again: its back at the edge of the picture was a "squirrel" for four
  frames at up to 0.87 (1793559395). Try a change to them on clips of the dog
  that were read as wildlife, not only on those with wildlife in them. Without a pet recognised in
  the clip nothing changes. A rabbit seen once or twice and never clearly
  still goes under the dog's name.
  A detection counts for the species of the track it ends up in, so on a
  camera with exclusions `_exclusion_boundary` (`tracker.keep_apart`) stops
  the link and the spatial merge from folding an animal's track into an
  excluded one's: that names the clip for the excluded animal and deletes it.
  A new pass that joins tracks without comparing species must ask it too.
  `PostProcessResult.detection_frames` is what `clip.min_detection_frames` is
  measured against: sampled frames with an accepted detection that is neither
  a person's shadow nor part of a track dropped as one (`_evidence_frames`).
  The live path's false-positive gate must use it, never a recount of the
  processing log, which still holds the shadow frames.
  Before a clip is given up for want of an animal, `_look_closer` analyses it
  again just where the live detector saw something (half a second around each
  sighting, at most half of `max_frames`), because an even sample of 110 frames
  steps over a two-second visit: the household's dog and a squirrel were
  deleted that way in one day, each named on one frame (2026-12-19). It is
  held to the same bar, and its answer counts only where it keeps the clip;
  otherwise the even one stands. So it can turn a delete into a keep and never
  the reverse, and a clip the even look keeps is not touched. A closer look
  that could not be made is a failed job, never grounds to delete.
  It is told what the even look knew, or it brings back what that one rightly
  dropped: the people of the clip (`PeopleOfClip`; the closer look sees only
  the moments they were taken for an animal, and kept someone crouching as a
  crow), and the excluded animals (`_could_be_excluded`). Where its frames
  would lie no closer than the even ones it is not made.
  The sightings are `EventState.sightings` (those that opened the event
  included, the weak ones that only sustain it not);
  `StreamingClipWriter.frames_at` turns them into frames of the clip by
  capture time, never by the frame rate, which is wrong once the encoder has
  shed frames. `_park_sightings` writes them to the sidecar as `seen_live`
  before the analysis waits its turn, and the analysis keeps them there, so
  the recovery sweep and a reanalysis look in the same places.
  Measured 2026-12-21 (`tmp/closer-look-2026-12-21/`) over 24 clips of real
  animals with 2 to 5 sightings, from every start of the even grid: 11 of
  them could be deleted before, 4 still can (cam1 5 of 11, now none;
  jessDahuaBack 6 of 13, now 4). What it does not save is an animal the model
  never names: "animal" under `post_analysis_generic_confidence` leaves no
  trace, and three of those four are plain night rabbits read so on dozens of
  frames. The fixed object at the wood's edge on jessDahuaBack gets through a
  little more often (event-sized pieces of its clip: 74%, was 69%).
  An excluded species has no vote in the clip's name (`_weigh_exclusions`),
  nor do generic labels on its branch ("animal", "rodent" beside a squirrel):
  the clip is named for an excluded animal only when the rest of it falls
  short of `min_detection_frames`, and that name is what makes the live path
  delete it. From the family down a broader label loses its vote only when
  the vote itself calls it the excluded species: two coyote frames beside
  thirty "canidae" ones are no coyote. So every caller passes the clip's own camera's exclusions to
  `build_processing_settings` (`excluded_species_for`), or a later analysis
  names the clip differently from the live one.
  Excluding "animal" means the clips the analysis could not name; it never
  applies to a clip whose analysis failed or is switched off.
- `people.py` - people the detector took for an animal, told by how they look.
  Someone who bends over in the dusk is an "animal" to MegaDetector and a
  raven or a cow to SpeciesNet, in another box than the one they were
  recognised in, so the overlap test for a person's shadow misses them.
  `PeopleSeen` keeps up to 16 crops of people the detector was sure of, and
  `ClipPostProcessor._people_among` compares every accepted detection's
  `look` with them: same clip, same clothes, same light. The ones that are
  people (`person_recognized` in the log, beside their "accepted" entry) go to
  `NonAnimalBoxes.look_alikes`, count as a shadow in every test of one, and
  are taken off their tracks one by one (`TrackInfo.take_out`): a track of the
  dog and then of whoever knelt beside it stays the dog's.
  Anything that reads a saved log for animals uses `animals_in_log`.
  Its word never deletes a clip. `_conclude` runs twice, on copies and without
  those people first, and where the live path would delete on the second
  result and not on the first, the clip is named "person" and kept without an
  alert (`_people_only`); excluding "person" on a camera deletes those. The
  live path's delete rule is `no_animal_in`, the one copy of it: a new reason
  to delete a clip goes in there. Do not estimate what the first result would
  have been; the version that did lost 188 of 9,600 random clips. Test a
  change here against the code without it over random clips
  (`test_no_clip_is_lost_to_it_whatever_is_in_it`).
  What protects an animal, each for a clip that went wrong without it: a dog
  label stands (2 of 264 people were read as one; a visitor's dog is in no
  pets file), so does a species read at 0.95; a likeness to the camera's own
  dog counts against; three frames of people at least; and a "person" the
  classifier reads as another mammal is not compared with (the dog curled up
  on the step was one to the detector, and then all of it was). Never add the
  people found to the ones compared with: in three rounds a dog was gone.
  Most clips with people show someone walking the dog, seen on a hundred
  frames to the dog's three, so never judge a clip by how much of it is people.
- `pets.py` - the household's own dogs, told apart by how they look.
  `SpeciesNetDetector` keeps what its classifier had made of each crop just
  before the label (`Detection.look`, 1,280 numbers, at no extra model time),
  and `_name_pets` compares a track's looks with the pictures kept in
  `<storage_root>/pets/<camera>/<name>.npz`: at a median likeness of
  `PET_LIKENESS` the track is named a domestic dog, whatever SpeciesNet read.
  Nothing is trained. Only the name changes: sightings, confidence and the
  log's "accepted" entries stay SpeciesNet's, and a `pet_recognized` or
  `pet_compared` entry says why. The name counts everywhere a name does, so
  excluding "dog" on that camera deletes the clip.
  Never compare with another camera's pictures: with both dogs' pooled, a
  coyote reached 0.64. A likeness alone is not proof either: a patched cat scored
  0.78, so a track SpeciesNet is sure about (`_sure_of_another`) keeps its
  name. Judge a change to `PET_*` against pictures from other days than the
  clip's own, and by the clips it names wrongly, not by those it catches.
  A new name can delete a clip the old one kept (found in review, 2026-12-19):
  so a track another animal walked into (`_another_among`), one hardly
  compared, and a single sighting beside other tracks are left as they were,
  and a track beside the pet's that was compared, is not it and has a name of
  its own (`TrackInfo.is_pet` False) is not merged into it by family. Test a change here with "dog", "cat" and
  "squirrel" excluded.
  Rabbits come closest to the dog (0.68 over six sightings, from behind), so
  three sightings, and a track a quarter of which was read as a family of
  another order, need `PET_LIKENESS_FEW` (`_hard_to_tell`). Readings of the
  dog's own order say nothing against it: counting "cat" there lost real dogs.
  Pictures age with the scene: after the first snow the dog's clips fell from
  0.69 to 0.50 until pictures in snow were added. `pets learn` replaces what a
  name was known by, so give it the old clips and the new ones together.
  Looks belong to one classifier version: after changing
  `speciesnet_version`, run `pets learn` and `animals learn` again (until then
  nothing is recognised, and a warning says so).
- `rabbits.py` - a night rabbit read as a deer, told by how it looks. The same
  idea as the pets, with pictures of the camera's own deer and rabbits in
  `<storage_root>/animals/<camera>/{Deer,Rabbit}.npz` (`animals learn`; a camera
  that does not know both is left alone). `_name_rabbits` asks only about what
  would be named in the deer family, and only whether it is nearer the rabbits
  (`RABBIT_*`), so no other animal can change. The log says why in a
  `rabbit_recognized` or `rabbit_compared` entry.
  It is part of the cautious passes of `_conclude`, tried in front of the ones
  there were and never in place of them: a clip kept only by a cautious name
  would otherwise fall through to the last pass and be deleted. So where
  rabbits are excluded, its clip stays a "deer" and is kept.
  Dogs, raccoons and opossums lie between the two and would pass for a rabbit
  if they were read as a deer. The dog is compared as well and left alone; of
  the others none was among 375 clips named Deer (2026-12-23).
  What it is taught decides how good it is, more than the limits do: from
  rabbits the species model had recognised by itself it caught 30 of 45, with
  ten once-misnamed ones among them 44. From 10 clips of deer instead of 20 it
  took one or two of 331 real deer for rabbits. Fawns were never tested: the
  clips are from October to December. Judge a change on clips from another half
  of the archive than the pictures.
- `ptz_tracker.py` - PTZ auto-tracking controller, pixel-to-PTZ coordinate mapping
  `PTZTracker._lock` is held for the whole of an update, ONVIF requests
  included, and cam1 and cam2 share one tracker. Nothing the event loop
  calls may wait for it: call lock-taking methods through `run_in_executor`.
  The decision log has its own `_decision_lock`, never held across I/O, so
  the pipeline can read and trim it on the loop, and `clear_lock()` never
  blocks (a contended reset is done by the next update before it looks at a
  detection).
  Two guards against false locks: a first lock on a detection ByteTrack has
  not confirmed needs 0.75 until the episode has locked (`_episode_locked`;
  never test `_mode` for this, every update path sets TRACKING before it
  selects), and the static-target watchdog remembers the spot it released
  (`_static_rejects`, per camera, ten minutes) so the blob is dropped before
  it counts as a sighting and patrol can resume.
  `_do_patrol` re-issues its sweep only when the cached `_patrol_velocity`
  differs, so every way into PATROL, and every Stop the tracker issues, must
  clear that cache or the camera sits still until the 90 s reversal.
- `analysis_recovery.py` - `ClipAnalysisRegistry` (every clip analysis in
  flight: live event, reanalysis, recovery) and `RecoverySweeper`, a daemon
  thread that finishes the post-processing a restart interrupted: shortly
  after startup and every 30 min it finds `<epoch>_animal.mp4` clips with
  no analysis sidecar and runs them, newest first, one at a time, only while
  no live event needs the post-processor; no alert, no false-positive delete.
  "No analysis sidecar" is `has_analysis_sidecar`: no `.log.json`, an empty
  one, or one holding only what the pipeline parks there: the live sightings
  (`seen_live`), and on a PTZ camera the PTZ decisions a failed analysis
  leaves. A job whose detector raised
  on half or more of the sampled frames, whose clip could not be read through,
  or whose log could not be written returns `success=False` and leaves no new
  log, so it lands here; a result with any `inference_errors` or
  `unread_frames` is never grounds for the false-positive delete.
  The API reports `analysis: running|queued|unfinished` for such clips and
  a visit's page says so and looks again until it is done.
  `clip.recover_unfinished_clips` switches it off.
- `storage.py` - `StorageManager` and `StreamingClipWriter`. An event records
  to `logs_root/event_temp/<camera>_<epoch>_<tag>.temp.avi`, the only copy
  until it is transcoded. `StreamWorker._save_event_clip` does that as soon as
  the event closes, *before* the job waits for a post-processing slot, so a
  restart costs the analysis (which the sweep redoes) and never the clip.
  The finalize job also drains the writer (`writer.close()`); the coroutine
  that closes the event must never wait for it, because it runs inside the
  camera's inference task and the read loop drops every frame until that
  task ends.
  The writer is stamped at the rate the frames were captured at, measured
  from the pre-roll buffer's timestamps (`StreamWorker._open_event_writer`,
  `measured_frame_rate`); never pass it a fixed rate, which is what made
  clips play slow motion. A camera whose encoder sheds more than 5% of an
  event's live frames records every 2nd (up to 4th) frame from its next
  event on, stamped to match (`_learn_record_stride`), so a truthful stamp
  never plays a clip fast. `RecordStrides` keeps that in
  `logs_root/record_strides.json`: forgotten at a restart, it cost the first
  clip after nearly every one a tenth to four tenths of its frames. The note
  carries the stream's pixels a second and holds only while the camera sends
  about as much (`_stride_for`), and at a start it is no older than 30 days.
  Once the clip is saved, the analysis and the alert are queued on
  `StreamWorker._analysis_workers` (`AnalysisWorkers`: daemon threads, one
  per post-processing slot). Never leave a job waiting for a slot on the
  event loop's default executor: that pool is `cpu_count + 4` threads and
  every camera read, inference call and web request needs one.
  Transcodes take turns through `StreamWorker._transcodes` (`TranscodeTurns`):
  `live()` for an event, `backlog()` for recordings an earlier run left, which
  wait while any live clip does. ffmpeg's exit code is not proof of a clip:
  `mp4_is_complete` looks for the index before the AVI is deleted.
  Building a `StorageManager` touches nothing there (the `cleanup` command
  builds one next to the running service). At startup the pipeline turns
  whatever a previous run left behind into `<epoch>_animal.mp4` clips
  (`recover_orphan_event_temp`), which the recovery sweep then analyses.
  That is only safe because `run` first takes `claim_event_temp` (a flock
  in `event_temp`) and refuses to start if another pipeline holds it.
  A transcode that fails keeps the AVI and notes it (`keep_recording`), and
  `_save_unsaved_recordings` tries it again every 10 minutes once the archive
  has room for it (after three failures, at the next startup). A writer that
  takes over two minutes to drain is noted only once it has finished
  (`StreamWorker._drain_writer`), or the retry would save half of it and
  delete the rest. Only startup
  used to: in October 2026 the archive filled, 16 GB of kept AVIs filled the
  local disk, and every clip stopped short for three days. `cv2.VideoWriter`
  drops frames silently on a full disk, so the writer checks that its file
  grows (`stalled_at`, an ERROR line), and the Monitor shows the local disk
  beside the archive's, with the recordings not saved yet.
  Retention is `prune_clips`, run by `cleanup` from the daily
  `ssd-cleaner.timer`. Its `find_leftovers` sweeps key frames and logs whose
  clip is gone; it groups files by directory and event epoch, never by name,
  because mid-analysis the outputs carry the new name and the video the old
  one. Any video in the group (even `.tmp.mp4`), a recording in `event_temp`
  for that event, or a file the pipeline does not write holds the group.
- `review.py` - a second opinion from a local vision model (Ollama on the
  prod box, `qwen3.5:4b`): four of the clip's accepted detections, boxed,
  and one question, "is there really a live animal in the box?". It only
  observes: the verdict goes into the sidecar as `review` and a `[REVIEW]`
  log line, and a visit's page shows it under "More"; nothing deletes, renames or holds
  back an alert on it. `clip.review_enabled` (off by default) runs it on
  every clip whose alert reached someone, on a worker thread of its own
  (`StreamWorker._review_workers`) so the next clip's analysis never waits
  for it. It claims the renamed clip in the analysis registry (source
  `review`) before the event's claim on the old name is released, since it
  rewrites the sidecar; a clip that kept its name is handed over
  (`ClipAnalysisRegistry.hand_over`), never released and claimed again. It reads
  the clip and sidecar from disk, never the post-processor's result, so the
  `review` command (backfill, `--summary` to tally verdicts) shares the code.
  It never creates a sidecar: one holding only a review would tell the
  recovery sweep the analysis is done. Species names stay SpeciesNet's; the
  model's are poor at night.
- `species_names.py` - display names, and the one specificity scale:
  `species_lineage` / `species_rank` read a label's taxonomy depth (0 animal,
  1 class, 2 order, 3 family, 4 genus, 5+ species) and `pick_species_by_lineage`
  is the vote every species choice goes through: a specific label beats its own
  generic ancestors, labels that contradict each other are settled by their
  votes. Below the family the bar is higher (`SPECIES_MIN_VOTES`, `_SHARE`,
  `_PRESENCE`), and frames that disagree there give the family or genus they
  share, so the winner may be a label nobody voted for: look its votes up with
  `labels_under`, never by key.
  Above the family a specific label has no such bar unless the vote is
  `cautious`: one "mephitidae" frame among thirteen "animal" ones named a clip
  of the dog a Skunk, and of 31 clips named by a frame or two, 18 were wrong
  (2026-12-20). A cautious name needs `NAME_MIN_PRESENCE` of all the votes
  (`_ALONE` when a single frame says it; two that contradict each other name
  neither), or the answer is what the frames do agree on, down to "animal",
  for which `labels_under` is empty. Only final names are cautious
  (`TrackInfo.cautious`, set after the merges, and `_select_best_species`):
  links and merges go by any hint, as before.
  Labels carry genus and species since 2026-12-11 (`species_label`,
  `mammalia_carnivora_canidae_canis_latrans`); clips from before stop at the
  family and keep that name until they are reanalysed. Whether two sightings
  are the same animal is still asked at the family (`family_label`,
  `FAMILY_RANK`), because SpeciesNet wavers between a dog and a coyote from
  frame to frame: track merging, the repeat-alert timer (`same_animal` in
  `notification.py`: a family and a species in it share a wait, two species do
  not), the archive's filters (a clip's `species_group`) and the name the pages
  use (`animal_kind`: "Deer" for a White-tailed Deer, "Bird" for a Robin).
  `could_be_domestic` says whether a label may be somebody's animal, or stops
  short of telling ("canidae"); it goes by the model's own "Domestic ..." names.
  Names come from `SPECIES_MAP` first, then `data/species_names.tsv`, which
  `scripts/build_species_names.py` writes from the model's own label list.
  What people type is matched on an animal's own names (`species_matches`):
  add everyday words to `_ALSO_CALLED` only if they fit every animal under the
  taxon, since an ignore list that names one deletes the clip. The search has
  everyday words of its own (`core/ask.js`), where a wide one does no harm.
  `TrackInfo`, `ObjectTracker` and the post-processor all rank through these;
  never add a keyword list of families or orders, an unlisted family then
  scores differently from a listed one at the same level.
- `yard.py`, `yard_film.py` - the Yard page (`/app/yard`): everybody who came
  on a day, moving at once in one night picture of the yard, and every visit
  of one animal the same way. `yard_film.make_visit` turns a clip into a visit:
  the best 17 s of its animal cut out of the picture (`strip.mp4`, colour above
  mask), its place at every frame, the empty yard behind it. `CameraYard` picks
  who is shown (`chosen`: each wild visitor, each of the household's dogs once
  a day, 16 at most), lays them out in a loop so that nobody walks through
  anybody (`plan_loop`) and packs one film per view (`pack_film`), because a
  phone plays one video well and eight badly.
  All of it lives in `<storage_root>/yard/<camera>` and can be deleted at any
  time; clips and sidecars are only read. A visit takes about half a minute.
  `YardKeeper` (a thread of the service, `background.Keeper`) looks every two minutes whether a clip
  of the window (`general.yard.days`) is new and then starts
  `python -m animaltracker.yard` at the lowest priority, so a crash or a leak
  in there never touches the cameras (1.4 GB at its peak; the live detector ran
  as fast during a run as without one, 2026-12-21).
  A camera a PTZ tracker turns has no yard (`cameras_that_stay_put`), nor has
  one that saw nothing but the dog all week.
  Bump `VISIT_VERSION` when a visit would come out different (all are made
  again, half an hour for a full week) and `PACK_VERSION` when only a view
  would. Judge a change to the cutting on sheets of real visits, night and day.
  `YardReader` is what the web server uses. Names, and whether a clip still
  exists, come from the archive on every request, never from what was written
  when the yard was made: a deleted clip is off the page at once, a reanalysed
  one goes by its new name. `clip_names` raises when the share does not
  answer; taking that for an empty day would delete the visits.
  Films and pictures carry their version in the name or the query and are
  served as immutable, so one that changes must get another name.
- `background.py` - `Keeper`, the thread behind the yard and the pictures: every
  two minutes it asks `wanted()`, and another answer than last time starts a run
  in a process of its own, at the lowest priority, so that decoding video never
  gets in the way of the cameras.
- `pictures.py` - the large picture of every analysed clip, cut from the footage
  (a key frame is 200 px wide): the four best sightings are read and the
  sharpest is kept, in two sizes, `<storage_root>/pictures/<camera>/<epoch>.jpg`
  and `-s.jpg`. By the epoch, since the clip's name changes. Made again when the
  sidecar changes or `VERSION` is bumped (the whole archive takes about two
  hours); a clip without one shows its key frame. `clips_of` raises when the
  share does not answer: pictures are deleted on the strength of that list.
- `sightings.py` - where a clip's animal is, from the clip's own log:
  `best_sightings` for the picture, `path_of` for the video that follows it
  (`follow` in `/api/clip`). Both go by the animal the clip is named for.
- `hand_names.py` - a name given by a person (`POST /recordings/name`). The clip
  is renamed as by an analysis, video last, and the sidecar says under `named`
  who said so and what the analysis had called it (`was`). A later analysis
  keeps the name and brings `was` up to date (`process_clip`). A household dog's
  name is a clip of a domestic dog plus `named.pet`, which `pets_in_log` puts
  before what the analysis recognised. Whatever writes a sidecar anew must carry
  `named` along. It never teaches the camera anything; `pets learn` does.
- `visits.py` - the archive as visits: clips of one animal on one camera, each
  no more than ten minutes after the one before. `GET /api/visits` sends all of
  them at once, packed and with an ETag; the page asks every minute.
- `ptz_calibration.py` - Auto-calibration via ORB feature matching between wide/zoom frames
- `onvif_client.py` - ONVIF camera control and discovery
- `web.py` - aiohttp JSON API, MJPEG/snapshot streams, PTZ control and the shell of the client-side app (which lives in `static/`, served at `/app`)
  Every handler that takes a clip path from a request resolves it through
  `_confined_clip_path`, which refuses anything that leaves `clips/` (an
  absolute path, a climbing `..`, a symlink out); never join a request path
  onto the clips directory directly or test it for the substring `..`.
  Clip files are read in executor threads, not with sendfile on the loop:
  `animaltracker/__init__.py` sets `AIOHTTP_NOSENDFILE`, which aiohttp reads
  once, so nothing may import aiohttp ahead of the package.
  Handlers get the archive from `await self._archive_clips()`, which shares
  one scan between every request waiting for it. Anything that changes the
  archive calls `_invalidate_scan_cache()` afterwards; its generation counter
  keeps out a scan that began earlier.
  `_same_origin_middleware` refuses a request other than GET/HEAD/OPTIONS that
  another site's page sent, so a GET must never change anything. Browsers
  leave `Sec-Fetch-Site` out on a plain-http LAN address; there it compares
  `Origin` with `Host`.
  In `/api/monitor`'s system figures null means "could not be read": never
  send or draw 0 for it, or let it clear an alarm.
  A reanalysis (`POST /recordings/reprocess`) runs on the pipeline's cached
  post-processing detector (`_postprocess_detector_for`), fetched on the
  executor thread; never build a detector in a handler, the model load
  stalls every camera. It claims the clip in the analysis registry only once
  nothing before the `try` can fail.
- `configstore.py` - the settings editor's transaction on `config/cameras.yml`:
  read + validate, deep-merge the managed keys, back up, atomic write, apply
  live-safe fields to the running process, diff file vs. runtime for the
  pending-restart banner, RTSP/ONVIF probes, systemd restart

### The Web App

`static/`, plain ES modules without a build step, for Safari 15 and up: no
optional chaining, no `??`. The user is on an iPhone. Three places: **Now**
(`views/now.js`), **Yard** (`views/yard.js`), **Find** (`views/find.js`); a
visit is `views/visit.js` at `/app/clips/<path>`. One camera (`views/live.js`,
`/app/live?camera=`), Monitor and Settings belong to Now and are links on it.

- **The URL is the state.** A tap changes the URL and the page's `draw` (the
  Yard's `follow`) makes the page match it, so Back, a reload and a shared link
  take one path. Never set a mode from a tap. A visit's URL carries the search
  it was found with: Earlier, Later and Back stay inside it.
- **One copy of the archive.** `core/archive.js` holds the visits, everything
  else reads them: the search (`core/ask.js`, no page and no server in it), the
  counts, the neighbours, "here last". Whatever changes a clip calls
  `archive.refresh()`.
- **Words** (`core/words.js`): one name per animal and per place (`placeName`,
  `inPlace`), times as the camera's wall clock whatever zone the phone is in.
  Every question gets an answer: no match says so and gives the nearest there
  is. A number in a chooser is what the choice then shows.
- **The look** (`tokens.css`, `places.css`): one night, no light theme, white
  type; all colour comes from the cameras, and `--c-danger` marks only what is
  wrong or about to be deleted. Size is rarity (`arrange`). Health is silent
  while all is well (`core/health.js`). No boxes, pills, labels in capitals,
  middle dots or arrows. `app.css` styles Monitor, Settings and the dialogs.
- A view's `unmount` sets its session `S` to null, so anything that can run
  after it (a request still decoding, a sheet's close animation, a job that
  takes minutes) must compare the session it started with. Reading `S.anything`
  in a late callback throws.
- What is done to clips is in `core/clips.js` (delete with Undo, reanalyse,
  name) and outlives the page that asked. A clip being deleted is in
  `store.deletingClips`, and `core/archive.js` leaves it out of every list.
- A clip is renamed when its analysis ends or somebody names it. `/api/clip`
  answers for the old name with `renamed_to`, and the visit's page goes along.
- The visit's video plays just the stretch its animal is in, over and over,
  until somebody moves the line out of it (`S.free`). `core/follow.js` lays the
  whole video so that the animal fills the picture; the clip opens with ten
  seconds of empty yard, so never start at zero.
- Now shows snapshots fetched one after the other (`/snapshot/<id>?w=`), not
  streams: Safari allows few connections. A picture no longer coming must not
  look like one that is. Never give an `<img>` that is on the page another
  `src`: it is empty until the new picture is decoded, a flicker at nearly
  every refresh. `picture(url)` in `core/dom.js` decodes it first; then swap
  the element.
- Safari never stops loading an MJPEG stream by itself, whatever becomes of its
  `<img>`, and six of them stop the whole app. So whatever shows `/stream/<id>`
  gives it a `viewer` id and posts `/stream/close` when done (`letGo` in
  `live.js`), and the server ends it.
- A camera's full screen pins the picture over the window (`.is-full`,
  `setFull` in `live.js`) and only then asks for the Fullscreen API: iPhone
  Safari has none for an `<img>`, and a native video player would drop the
  veil and hatch that mark a frozen frame. The picture is letterboxed there, so
  anything drawn over it must take the `--full-w/--full-h` box (app.css "FULL
  SCREEN") or it lands on the bars.
- The Yard is drawn by `core/yardgl.js` with WebGL 2. The film's `<video>` is in
  the document at a size of its own, or iOS does not decode it, and everything
  on the graphics card must be freed in `drop` / `unload`. An underline over a
  picture must be opaque: Safari drops a translucent one under a text shadow.
- The shell moves focus to a view's `h1` only when the view mounts or focus was
  lost, never on a query change.
- Client behaviour is tested by running the real modules under Node on a stub
  browser: `tests/client_page.py` mounts one view, `tests/client_dom.py` can
  start the whole app. Both skip when `node` is not on PATH.
- Toasts follow the house style at the top of `core/toast.js` (kinds,
  "Could not …" headlines with no full stop, who closes what and when);
  `tests/test_client_toast_style.py` checks every call site against it.

### Multi-Camera PTZ Tracking

Cam1 (wide-angle) detects animals and controls cam2 (zoom) PTZ movements. With `multi_camera_tracking` enabled (default), cam2 can take over tracking once the object is in its frame for finer control:

```yaml
cameras:
  - id: cam1
    ptz_tracking:
      enabled: true
      target_camera_id: cam2          # cam1 detections drive cam2's PTZ
      multi_camera_tracking: true     # cam2 can take over tracking (default: true)
  - id: cam2
    ptz_tracking:
      self_track: true                # Allows cam2 to contribute to tracking
```

**How it works:**
1. cam1 (wide-angle) detects an object and moves cam2's PTZ to point at it
2. Once the object is in cam2's frame, cam2 detects it too
3. cam2's detections take priority for fine tracking (since they show exactly where the object is in cam2's view)
4. If cam2 loses the object but cam1 still sees it, cam1 repositions the PTZ

Both cameras share pan/tilt hardware but cam2 has zoom control. The `PTZTracker` converts pixel coordinates from cam1's frame to PTZ commands for cam2, and uses `update_multi_camera()` when both cameras contribute detections.

### Key Data Flow

```
RTSP Stream → StreamWorker → Real-time Detector → ObjectTracker → PTZTracker
                                                          ↓
                                                    ClipBuffer
                                                          ↓
                                               Save MP4 → PostProcessor Queue
                                                                    ↓
                                              ClipPostProcessor → SpeciesNet → Rename/Notify
```

## Configuration

- `config/cameras.yml` - Camera RTSP URIs, detection thresholds, PTZ settings
- `config/secrets.env` - ONVIF credentials, Pushover tokens, Kaggle API keys
- `config/backups/` - the last 20 versions of `cameras.yml` written by the
  settings page (gitignored)

### Settings page (`/app/settings`)

`static/views/settings.js` talks to `GET/POST /api/config`,
`POST /api/config/probe` and `POST /api/system/restart` (all in `web.py`,
backed by `configstore.py`). Rules that keep it safe:

- The file is the source of truth: GET returns the validated file with every
  schema default filled in, plus runtime annotations per camera.
- `GENERAL_FIELDS` / `CAMERA_FIELDS` in `configstore.py` list the managed keys
  and whether the pipeline reads each one live (`True`) or at startup
  (`False`). The client inventory (`GENERAL_SECTIONS` / `CAMERA_GROUPS` in
  `settings.js`) must carry the matching `restart` flag; adding a field means
  touching both lists.
  `tests/test_settings_inventory.py` enforces that. A control must also
  *do* something: before adding one, follow the value to the code that reads
  it, and if nothing acts on it, say so in its hint rather than implying it
  works.
- POST deep-merges into the parsed file, validates the result with
  `RuntimeConfig`, backs up, writes atomically, then `setattr`s live fields on
  the running models. Restart-only fields are never applied live, because the
  pending-restart banner is the diff between file and runtime.
- `hot_apply` reconciles **every** live key whose file value differs from the
  running one, not just the keys the payload changed: a value edited in the
  file by hand is already in the file the payload merged into, so it never
  shows up as a change. `unapplied_live_changes` reports any that are still
  out of step (`describe()` returns them under `unapplied`), because the
  restart banner only compares restart-only keys and said nothing about these.
  The page shows them as "not in effect" with an Apply button, which posts
  with `save({apply: true})` — a plain Save returns early when the form is
  clean, which is exactly the case here.
- Values equal to the schema default are not written for keys the file lacks,
  so hand-kept files stay compact.
- Pushover recipients: `general.notification.destinations` is a list of
  `{id, name, user_key_env, app_token_env?}` and each camera's
  `notification.destinations` names ids (absent = every destination, `[]` =
  none). `PushoverNotifier` holds the live `NotificationSettings` object
  and resolves recipients on every send, so these and the variable-name
  fields apply without a restart; with no destinations the fallback
  `pushover_user_key_env` (comma-separated keys allowed) is used. The store
  refuses a camera naming an unknown destination (`check_destination_refs`);
  the pipeline only warns and skips it.
- Repeat alerts: `general.notification.cooldown_minutes` (every animal) and
  `species_cooldowns` (`{species, minutes}`, the most specific match wins,
  `species_match_depth`) hold back a
  camera's next alert for the same animal; the clip is still recorded,
  analysed and kept. A name matches through `species_matches` (each word in
  the alert's common name, "dog" in "Dog/Canid", or a taxon). The clock is
  the events' start times, kept in `logs_root/alert_times.json` so a restart
  does not re-alert, and an alert that reached nobody gives its time back.
  Every alert time in the window is kept (analyses finish out of order), and
  a clip held back only by an alert still being sent waits for its outcome.
  The exclusion lists are not this: they delete the clip.
- A reload of the file never replaces the draft: `takeServerModel` in
  `settings.js` keeps what the operator changed and takes the rest from the
  server, and a reload that lands while `S.saving` is ignored. A save has no
  abort signal and outlives the page, so its callbacks compare the session
  they started with (`here()`), not just `S`.
- Secrets are write-only: `POST /api/secrets` (`configstore.set_secret`)
  writes `NAME=value` into `config/secrets.env` beside the config (backup,
  atomic replace, 0600 when created) and into `os.environ`, only for names
  the saved configuration references (`env_references`) or any `PUSHOVER_…`
  name (so the add-destination dialog can take the key). The value is
  never logged or returned; `describe()` lists the variables under
  `secrets.variables` with who uses them and whether the process reads them
  live (Pushover) or at startup (ONVIF).
- Old addresses still work: `/` opens Now, `/live`, `/recordings`,
  `/recording/<path>`, `/monitor` and `/settings` redirect into the app
  (`/app/...`), query string intact, and `/app/recordings?…` becomes the
  same search in Find (`fromOldQuery` in `core/ask.js`), so bookmarks and
  alert links land on the right screen.

PTZ calibration parameters in cameras.yml:
```yaml
ptz_tracking:
  pan_scale: 0.8      # PTZ range as fraction of wide FOV
  tilt_scale: 0.6
  pan_center_x: 0.5   # Where PTZ (0,0) appears on wide frame
  tilt_center_y: 0.5
```

## Key Classes

- `PTZTracker` (ptz_tracker.py) - Auto-tracking controller with `update()` for single-camera and `update_multi_camera()` for multi-camera tracking
- `PTZCalibration` (ptz_tracker.py) - Stores pan/tilt/zoom mapping parameters
- `PTZAutoCalibrator` (ptz_calibration.py) - Finds zoom view within wide frame using ORB features
- `ZoomFOVCalibration` (ptz_calibration.py) - Maps what area of cam1 is visible in cam2 at different zoom levels
- `ZoomFOVCalibrator` (ptz_calibration.py) - Calibrates zoom-level to FOV mapping
- `CalibrationPoint` / `CalibrationResult` - Calibration data structures

## Zoom FOV Calibration

The `zoom-calibrate` command maps what portion of cam1 (wide) is visible in cam2 (zoom) at different zoom levels (0%, 50%, 100%). This enables checking if a detection in cam1 would be visible in cam2's current FOV:

```python
from animaltracker.ptz_calibration import ZoomFOVCalibration
import json

# Load saved calibration
with open('config/zoom_fov_calibration.json') as f:
    calib = ZoomFOVCalibration.from_dict(json.load(f))

# Check if detection would be visible at current zoom
bbox = (100, 200, 300, 400)  # Detection from cam1 in pixels
current_zoom = 0.5  # 50% zoom on cam2
if calib.is_detection_visible(bbox, current_zoom):
    print("Detection is in cam2's FOV")
```

## SpeciesNet Setup

Requires Kaggle credentials for model download (~1.5GB):
```bash
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_api_key
```

Set geographic filtering in cameras.yml for accurate species ID:
```yaml
detector:
  country: USA
  admin1_region: MN
```

## Logging

- Configured by `logging_setup.configure_logging()`, called from `cli.py`
  **after** the pipeline imports: `onvif-zeep` calls `logging.basicConfig`
  at import time, so the call uses `force=True` or it would be a no-op.
- Under systemd (`JOURNAL_STREAM` set) lines go only to the journal as
  `LEVEL name: message` with a `<N>` syslog prefix, so app levels become
  journal priorities: `journalctl -u animaltracker -p err` works and the
  web UI Logs page level filter depends on it. Set
  `ANIMALTRACKER_LOG_JOURNAL=0/1` to override the detection.
- Elsewhere: timestamped stderr plus a rotating `logs/animaltracker.log`
  (attached by `cmd_run` once the config is loaded); `logs/web_access.log`
  is the aiohttp access log, rotated in-process at 50 MB.
- Volume controls: `[PERF]` per-camera lines are DEBUG every 10 s with an
  INFO roll-up every 60 s; `[REALTIME]` raw detections are INFO for the
  first frame after a 10 s quiet gap and DEBUG after; RTSP open failures
  log ERROR once, then a WARNING roll-up per minute, then INFO on reconnect.
  `run --debug` turns everything to DEBUG.
