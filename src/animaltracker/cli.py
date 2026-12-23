"""Command-line entrypoints."""
from __future__ import annotations

import argparse
import sys
import time
import asyncio
import logging
import os
from pathlib import Path

from .config import load_runtime_config
from .onvif_client import OnvifClient
from .pipeline import PipelineAlreadyRunning, PipelineOrchestrator
from .logging_setup import attach_file_log, configure_logging
from .storage import StorageManager

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

# Must run *after* the imports above: onvif-zeep calls logging.basicConfig()
# when it is imported (via .pipeline -> .onvif_client), and a second plain
# basicConfig is silently ignored. configure_logging() forces its way in and
# picks the journald or timestamped style for this process.
configure_logging()
LOGGER = logging.getLogger(__name__)


def _load_secrets(config_path: str) -> None:
    """Load secrets from secrets.env in the same directory as config."""
    if load_dotenv is None:
        LOGGER.warning("python-dotenv not installed; skipping automatic .env loading")
        return
        
    config_dir = Path(config_path).parent
    secrets_path = config_dir / "secrets.env"
    if secrets_path.exists():
        LOGGER.info("Loading secrets from %s", secrets_path)
        load_dotenv(secrets_path)
    else:
        LOGGER.debug("No secrets.env found at %s", secrets_path)


def cmd_run(args: argparse.Namespace) -> int | None:
    _load_secrets(args.config)

    # Enable debug logging if requested
    if getattr(args, 'debug', False):
        # Enable DEBUG for all animaltracker modules
        logging.getLogger('animaltracker').setLevel(logging.DEBUG)
        logging.getLogger('ptz.decisions').setLevel(logging.DEBUG)
        LOGGER.info("Debug logging enabled for animaltracker.* and ptz.decisions")
    elif getattr(args, 'ptz_debug', False):
        # Just PTZ decision logging
        ptz_logger = logging.getLogger('ptz.decisions')
        ptz_logger.setLevel(logging.DEBUG)
        LOGGER.info("PTZ decision logging enabled (ptz.decisions)")
    
    runtime = load_runtime_config(args.config)
    app_log = attach_file_log(Path(runtime.general.logs_root))
    if app_log is not None:
        LOGGER.info("Also logging to %s (stderr is not the systemd journal)", app_log)
    orchestrator = PipelineOrchestrator(
        runtime=runtime,
        model_path=args.model,
        camera_filter=args.camera if args.camera else None,
        config_path=Path(args.config),
    )
    target_cams = args.camera if args.camera else [cam.id for cam in runtime.cameras]
    LOGGER.info("Launching pipeline for cameras: %s", ", ".join(target_cams))
    try:
        asyncio.run(orchestrator.run())
    except PipelineAlreadyRunning as exc:
        LOGGER.error("Not starting: %s", exc)
        return 1


def cmd_discover(args: argparse.Namespace) -> int:
    """Report each camera's ONVIF status and profiles; 1 if any camera failed.

    A camera without an ``onvif:`` block is skipped with a note (every
    production camera lacks one, and this used to die on the first with an
    AttributeError), and one camera that does not answer does not stop the
    others from being reported.
    """
    _load_secrets(args.config)
    runtime = load_runtime_config(args.config)
    failed = 0
    for camera in runtime.cameras:
        if camera.onvif is None:
            LOGGER.info("Camera %s has no onvif: block; skipped", camera.id)
            continue
        username, password = camera.onvif.credentials()
        if not username or not password:
            LOGGER.warning("Camera %s missing ONVIF credentials", camera.id)
            continue
        try:
            _discover_one(camera, username, password, args)
        except Exception as e:  # noqa: BLE001 - report and move on to the next camera
            failed += 1
            LOGGER.error("Camera %s (%s:%s): %s", camera.id, camera.onvif.host, camera.onvif.port, e)
    return 1 if failed else 0


def _discover_one(camera, username: str, password: str, args: argparse.Namespace) -> None:
    client = OnvifClient(camera.onvif.host, camera.onvif.port, username, password)
    status = client.get_status()
    profiles = client.get_profiles()
    LOGGER.info(
        "Camera %s (%s) -> %s | Profiles: %d",
        camera.id,
        camera.name,
        status,
        len(profiles),
    )
    if args.inspect:
        for profile in profiles:
            LOGGER.info("- %s", profile)
    
    # List PTZ presets if requested
    if args.presets:
        LOGGER.info("\nPTZ Presets for %s:", camera.id)
        for profile in profiles:
            token = profile.metadata.get('token')
            if token:
                try:
                    presets = client.ptz_get_presets(token)
                    if presets:
                        LOGGER.info("  Profile '%s' presets:", token)
                        for p in presets:
                            pos_str = ""
                            if 'pan' in p:
                                pos_str = f" (pan={p['pan']:.2f}, tilt={p['tilt']:.2f})"
                            LOGGER.info("    - Token: '%s', Name: '%s'%s", 
                                       p.get('token', '?'), p.get('name', '?'), pos_str)
                except Exception as e:
                    LOGGER.debug("Could not get presets for %s: %s", token, e)


def cmd_ptz_test(args: argparse.Namespace) -> int:
    """Test PTZ capabilities and find working profile."""
    _load_secrets(args.config)
    runtime = load_runtime_config(args.config)
    
    camera_id = args.camera
    camera = None
    for cam in runtime.cameras:
        if cam.id == camera_id:
            camera = cam
            break
    
    if not camera:
        LOGGER.error("Camera %s not found in config", camera_id)
        return 1
    if camera.onvif is None:
        LOGGER.error("Camera %s has no onvif: block; PTZ needs one", camera_id)
        return 1
    
    username, password = camera.onvif.credentials()
    if not username or not password:
        LOGGER.error("Camera %s missing ONVIF credentials", camera_id)
        return 1
    
    client = OnvifClient(camera.onvif.host, camera.onvif.port, username, password)
    
    # List all profiles
    profiles = client.get_profiles()
    LOGGER.info("Available profiles for %s:", camera_id)
    for p in profiles:
        token = p.metadata.get('token', 'unknown')
        LOGGER.info("  - Token: %s", token)
    
    # Get PTZ configurations
    LOGGER.info("\nPTZ Configurations:")
    try:
        configs = client.ptz_get_configurations()
        for cfg in configs:
            LOGGER.info("  - Token: %s, Name: %s, NodeToken: %s", 
                       cfg.get('token'), cfg.get('name'), cfg.get('node_token'))
    except Exception as e:
        LOGGER.warning("Failed to get PTZ configurations: %s", e)
    
    # Try to find working PTZ profile
    if args.find_working:
        LOGGER.info("\nSearching for working PTZ profile (will move camera)...")
        try:
            working_token = client.ptz_find_working_profile()
            if working_token:
                LOGGER.info("SUCCESS! Working PTZ profile token: %s", working_token)
                LOGGER.info("Update your cameras.yml profile setting to: %s", working_token)
            else:
                LOGGER.warning("No working PTZ profile found")
        except Exception as e:
            LOGGER.error("Error finding working profile: %s", e, exc_info=True)
    
    # Get current position for all profiles
    LOGGER.info("\nCurrent PTZ positions by profile:")
    for p in profiles:
        token = p.metadata.get('token', 'unknown')
        try:
            pos = client.ptz_get_position(token)
            LOGGER.info("  %s: pan=%.4f, tilt=%.4f, zoom=%.4f", 
                       token, pos.get('pan', 0), pos.get('tilt', 0), pos.get('zoom', 0))
        except Exception as e:
            LOGGER.info("  %s: Error - %s", token, e)


def cmd_cleanup(args: argparse.Namespace) -> int:
    _load_secrets(args.config)
    runtime = load_runtime_config(args.config)
    retention = runtime.general.retention
    storage = StorageManager(
        storage_root=Path(runtime.general.storage_root),
        logs_root=Path(runtime.general.logs_root),
        max_utilization_pct=retention.max_utilization_pct,
    )
    try:
        report = storage.prune_clips(
            max_days=retention.max_days,
            min_days=retention.min_days,
            max_utilization_pct=retention.max_utilization_pct,
            dry_run=args.dry_run,
        )
    except OSError as e:
        LOGGER.error("Retention pass failed: %s", e)
        return 1

    def when(ts):
        return time.strftime("%Y-%m-%d", time.localtime(ts)) if ts else "-"

    lead = "[dry-run] would remove" if report.dry_run else "Removed"
    # report.deleted also lists interrupted recordings, which are reported on
    # their own below and are not among the clips examined.
    clips_removed = len(report.deleted) - report.interrupted_removed
    LOGGER.info(
        "%s %d of %d clip(s), %d file(s), %.2f GB — keeping at most %d days, at least %d days",
        lead, clips_removed, report.examined, report.files_removed,
        report.freed_bytes / 1_073_741_824, retention.max_days, retention.min_days,
    )
    if report.deleted:
        LOGGER.info("  dated %s to %s", when(report.oldest), when(report.newest))
        for camera in sorted(report.by_camera):
            LOGGER.info("  %-14s %d", camera, report.by_camera[camera])
    if report.protected:
        LOGGER.info("  %d clip(s) held back as younger than %d days", report.protected, retention.min_days)
    if report.utilization_pct is not None:
        LOGGER.info("  disk would be at %.0f%% (ceiling %d%%)" if report.dry_run
                    else "  disk at %.0f%% (ceiling %d%%)",
                    report.utilization_pct, retention.max_utilization_pct)
    if report.still_over_ceiling:
        LOGGER.warning(
            "  still above the ceiling with nothing left to remove that is older than %d days",
            retention.min_days,
        )
    if report.interrupted_removed:
        LOGGER.info("  %d interrupted recording(s) past the limit went with them",
                    report.interrupted_removed)
    kept_stranded = report.interrupted_seen - report.interrupted_removed
    if kept_stranded > 0:
        LOGGER.warning(
            "  %d interrupted recording(s) kept: an event that never finished its "
            "transcode, recent enough to still be worth recovering",
            kept_stranded,
        )
        for f in storage.find_interrupted_recordings()[:10]:
            LOGGER.warning("    %s", f.relative_to(storage.storage_root))
    if report.leftovers_removed:
        LOGGER.info(
            "  %s key frames and logs of %d event(s) whose clip is already gone: %d file(s), %.2f GB",
            "would also remove" if report.dry_run else "also removed",
            report.leftovers_removed, report.leftover_files, report.leftover_bytes / 1_073_741_824,
        )
    leftovers_kept = report.leftovers_seen - report.leftovers_removed
    if leftovers_kept > 0:
        LOGGER.info("  %d more event(s) with key frames but no clip, kept until they pass %d days",
                    leftovers_kept, retention.max_days)
    if report.failed:
        LOGGER.error("  %d file(s) could not be removed", len(report.failed))
        return 1
    if report.dry_run and (report.deleted or report.leftovers_removed):
        LOGGER.info("Nothing was removed. Run without --dry-run to apply.")
    return 0


def cmd_zoom_calibrate(args: argparse.Namespace) -> int:
    """Calibrate zoom FOV mapping between wide and zoom cameras."""
    import json
    import cv2
    from pathlib import Path
    from .ptz_calibration import ZoomFOVCalibrator, ZoomFOVCalibration

    _load_secrets(args.config)
    runtime = load_runtime_config(args.config)

    # Find both cameras
    wide_cam = None
    zoom_cam = None
    for cam in runtime.cameras:
        if cam.id == args.wide_camera:
            wide_cam = cam
        if cam.id == args.zoom_camera:
            zoom_cam = cam

    if not wide_cam:
        LOGGER.error("Wide camera %s not found in config", args.wide_camera)
        return 1
    if not zoom_cam:
        LOGGER.error("Zoom camera %s not found in config", args.zoom_camera)
        return 1
    if zoom_cam.onvif is None:
        LOGGER.error("Zoom camera %s has no onvif: block; zoom calibration needs one", args.zoom_camera)
        return 1

    # Get ONVIF client for zoom camera
    username, password = zoom_cam.onvif.credentials()
    if not username or not password:
        LOGGER.error("Zoom camera %s missing ONVIF credentials", args.zoom_camera)
        return 1

    onvif_client = OnvifClient(zoom_cam.onvif.host, zoom_cam.onvif.port, username, password)

    # Find PTZ profile token
    profile_token = zoom_cam.onvif.profile
    if not profile_token:
        profiles = onvif_client.get_profiles()
        if profiles:
            profile_token = profiles[0].metadata.get('token')

    if not profile_token:
        LOGGER.error("No PTZ profile found for zoom camera")
        return 1

    LOGGER.info("Using PTZ profile: %s", profile_token)

    # Open RTSP streams
    LOGGER.info("Opening camera streams...")
    wide_cap = cv2.VideoCapture(wide_cam.rtsp.uri)
    zoom_cap = cv2.VideoCapture(zoom_cam.rtsp.uri)

    if not wide_cap.isOpened():
        LOGGER.error("Failed to open wide camera stream: %s", wide_cam.rtsp.uri)
        return 1
    if not zoom_cap.isOpened():
        LOGGER.error("Failed to open zoom camera stream: %s", zoom_cam.rtsp.uri)
        wide_cap.release()
        return 1

    # Let streams stabilize
    import time
    LOGGER.info("Waiting for streams to stabilize...")
    time.sleep(2.0)

    # Read a few frames to clear buffers
    for _ in range(10):
        wide_cap.read()
        zoom_cap.read()

    # Frame getters
    def get_wide_frame():
        ret, frame = wide_cap.read()
        return frame if ret else None

    def get_zoom_frame():
        ret, frame = zoom_cap.read()
        return frame if ret else None

    # Parse zoom levels
    zoom_levels = [float(x) for x in args.zoom_levels.split(',')]
    LOGGER.info("Calibrating at zoom levels: %s", zoom_levels)

    # Run calibration
    calibrator = ZoomFOVCalibrator(
        onvif_client=onvif_client,
        profile_token=profile_token,
    )

    wide_frame = get_wide_frame()
    if wide_frame is None:
        LOGGER.error("Could not capture wide frame")
        wide_cap.release()
        zoom_cap.release()
        return 1

    result = calibrator.calibrate_zoom_fov(
        get_wide_frame=get_wide_frame,
        get_zoom_frame=get_zoom_frame,
        zoom_levels=zoom_levels,
        settle_time=args.settle_time,
    )

    # Cleanup
    wide_cap.release()
    zoom_cap.release()

    if result.error:
        LOGGER.error("Calibration failed: %s", result.error)
        return 1

    # Print results
    LOGGER.info("\n" + "=" * 60)
    LOGGER.info("ZOOM FOV CALIBRATION RESULTS")
    LOGGER.info("=" * 60)
    LOGGER.info("Wide frame: %dx%d", result.wide_frame_width, result.wide_frame_height)
    LOGGER.info("\nMeasured FOV at each zoom level:")

    for point in result.points:
        LOGGER.info(
            "  Zoom %.0f%%: FOV covers (%.1f%%, %.1f%%) to (%.1f%%, %.1f%%) "
            "[%.1f%% x %.1f%% of wide view] confidence=%.2f",
            point.zoom_level * 100,
            point.x1 * 100, point.y1 * 100,
            point.x2 * 100, point.y2 * 100,
            point.width * 100, point.height * 100,
            point.confidence,
        )

    # Save to file
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(result.to_dict(), f, indent=2)

    LOGGER.info("\nCalibration saved to: %s", output_path)
    LOGGER.info("\nTo use this calibration, load it with:")
    LOGGER.info("  ZoomFOVCalibration.from_dict(json.load(open('%s')))", output_path)
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    """Second opinions from the local vision model on clips already saved.

    Uses ``clip.review_model`` / ``review_url`` whether or not
    ``review_enabled`` is on: running the command is the request. Clips that
    already carry a verdict are skipped unless ``--force``; one whose last
    review failed has no verdict and is asked about again. ``--summary``
    asks nothing and tallies the verdicts already stored. Beside the running
    service the model shares the GPU with the live detector, like the
    service's own reviews, one clip at a time.
    """
    import time as _time
    from .review import ReviewConfig, read_sidecar, review_clip, write_review

    runtime = load_runtime_config(args.config)
    clips_dir = Path(runtime.general.storage_root) / "clips"
    if args.clip:
        candidate = Path(args.clip)
        clips = [candidate if candidate.is_absolute() else clips_dir / candidate]
    else:
        cutoff = _time.time() - args.days * 86400
        cameras = args.camera or sorted(p.name for p in clips_dir.iterdir() if p.is_dir())
        clips = []
        for cam in cameras:
            for p in (clips_dir / cam).rglob("*.mp4"):
                if p.name.endswith(".tmp.mp4") or not p.with_suffix(".log.json").exists():
                    continue
                try:
                    if p.stat().st_mtime >= cutoff:
                        clips.append(p)
                except OSError:
                    continue
        clips.sort(key=lambda p: p.name, reverse=True)

    if args.summary:
        tally: dict = {}
        for p in clips:
            rev = read_sidecar(p).get("review")
            cam = p.relative_to(clips_dir).parts[0] if p.is_relative_to(clips_dir) else "?"
            row = tally.setdefault(cam, {"clips": 0, "real": 0, "not_animal": 0, "error": 0, "unreviewed": 0})
            row["clips"] += 1
            if not rev:
                row["unreviewed"] += 1
            elif rev.get("error"):
                row["error"] += 1
            elif rev.get("real_animal"):
                row["real"] += 1
            else:
                row["not_animal"] += 1
                print(f"NOT AN ANIMAL  {p.relative_to(clips_dir)}  ({rev.get('description', '')})")
        for cam, row in sorted(tally.items()):
            print(f"{cam}: {row}")
        return 0

    def wanted(p: Path) -> bool:
        review = read_sidecar(p).get("review")
        return bool(args.force or not review or review.get("error"))

    cfg = ReviewConfig.from_clip_settings(runtime.general.clip)
    if args.limit:
        clips = [p for p in clips if wanted(p)][: args.limit]
    done = failed = 0
    for p in clips:
        if not wanted(p):
            continue
        record = review_clip(p, cfg)
        rel = p.relative_to(clips_dir) if p.is_relative_to(clips_dir) else p
        try:
            write_review(p, record)
        except OSError as err:   # renamed or pruned since the listing: go on
            failed += 1
            print(f"ERROR          {rel}: could not save the review: {err}")
            continue
        if record.get("error"):
            failed += 1
            print(f"ERROR          {rel}: {record['error']}")
        else:
            done += 1
            verdict = "real animal  " if record["real_animal"] else "NOT AN ANIMAL"
            print(f"{verdict}  {rel}  {record.get('seconds')}s  {record.get('animal')}: {record.get('description')}")
    print(f"Reviewed {done} clip(s) with {cfg.model}" + (f"; {failed} failed" if failed else ""))
    return 0


def cmd_reprocess(args: argparse.Namespace) -> int:
    """Reprocess clips to improve species classifications.

    The same detector and the same settings the running pipeline uses for
    a live event or a reanalysis from the clip page: ``postprocess_backend``
    (it used to read the legacy ``backend`` key, which agrees with it on
    production only by coincidence) and ``general.clip`` (it used to take
    the defaults, so the same clip came out differently here than from the
    web). ``--sample-rate`` and ``--model`` override the configuration.

    This is a second process with its own copy of the model. Beside the
    running service it competes for the GPU, and neither knows what the
    other is analysing; prefer the archive's Reanalyze for a few clips.
    """
    from .detector import create_detector, create_postprocess_detector
    from .postprocess import process_all_clips, ClipPostProcessor, build_processing_settings, excluded_species_for
    
    _load_secrets(args.config)
    runtime = load_runtime_config(args.config)
    
    detector_cfg = runtime.general.detector
    if args.model:
        detector = create_detector(
            backend=detector_cfg.postprocess_backend or detector_cfg.backend,
            model_path=args.model,
            model_version=detector_cfg.speciesnet_version,
            country=detector_cfg.country,
            admin1_region=detector_cfg.admin1_region,
            latitude=detector_cfg.latitude,
            longitude=detector_cfg.longitude,
            generic_confidence=detector_cfg.generic_confidence,
        )
    else:
        detector = create_postprocess_detector(detector_cfg)
    LOGGER.info("Using %s detector for reprocessing", detector.backend_name)
    overrides = {'sample_rate': args.sample_rate} if args.sample_rate is not None else None
    settings = build_processing_settings(runtime.general.clip, overrides)
    
    storage_root = Path(runtime.general.storage_root)
    
    if args.clip:
        # Process single clip
        clip_path = Path(args.clip)
        if not clip_path.is_absolute():
            # Check if path already contains 'storage/clips' or 'clips/'
            path_str = str(clip_path)
            if path_str.startswith('storage/clips/') or path_str.startswith('clips/'):
                # Path is relative to project root, make it absolute
                clip_path = Path.cwd() / clip_path
            else:
                # Just a filename, look in storage_root/clips
                clip_path = storage_root / 'clips' / clip_path
        
        # Named with its camera's exclusions, as the live event named it.
        try:
            camera_id = clip_path.resolve().relative_to((storage_root / 'clips').resolve()).parts[0]
        except (ValueError, IndexError, OSError):
            camera_id = None
        processor = ClipPostProcessor(
            detector=detector,
            storage_root=storage_root,
            settings=build_processing_settings(
                runtime.general.clip, overrides,
                exclude_species=excluded_species_for(runtime, camera_id),
            ),
        )
        
        result = processor.process_clip(
            clip_path,
            update_filename=not args.no_rename,
            regenerate_thumbnails=not args.no_thumbnails,
        )
        
        if result.success:
            LOGGER.info("Processed: %s", result.original_path.name)
            LOGGER.info("  Original species: %s", result.original_species)
            LOGGER.info("  New species: %s (%.1f%% confidence)", 
                       result.new_species, result.confidence * 100)
            LOGGER.info("  Frames analyzed: %d/%d", 
                       result.frames_analyzed, result.total_frames)
            LOGGER.info("  Species found: %s", 
                       ", ".join(result.species_results.keys()) or "None")
            if result.new_path:
                LOGGER.info("  Renamed to: %s", result.new_path.name)
            LOGGER.info("  Thumbnails saved: %d", len(result.thumbnails_saved))
        else:
            LOGGER.error("Failed: %s - %s", result.original_path, result.error)
            return 1
        return 0
    else:
        # Process all clips
        results = process_all_clips(
            storage_root=storage_root,
            detector=detector,
            camera_filter=args.camera if args.camera else None,
            update_filenames=not args.no_rename,
            regenerate_thumbnails=not args.no_thumbnails,
            settings=settings,
            exclusions_for=lambda camera_id: excluded_species_for(runtime, camera_id),
        )
        
        # Print summary
        successful = [r for r in results if r.success]
        failed = [r for r in results if not r.success]
        updated = [r for r in results if r.new_path is not None]
        
        LOGGER.info("=" * 50)
        LOGGER.info("Reprocessing Summary:")
        LOGGER.info("  Total clips: %d", len(results))
        LOGGER.info("  Successful: %d", len(successful))
        LOGGER.info("  Failed: %d", len(failed))
        LOGGER.info("  Classifications updated: %d", len(updated))
        
        if updated:
            LOGGER.info("\nUpdated classifications:")
            for r in updated:
                LOGGER.info("  %s: %s -> %s", 
                           r.original_path.name, r.original_species, r.new_species)
        # Scripts and the shell can tell a run that failed on some clips.
        return 1 if failed else 0


def _describe_pet(camera_id: str, pet) -> str:
    return (f"{camera_id}: {pet.name}, {len(pet.looks)} pictures from "
            f"{len(set(pet.clips))} clips ({pet.model})")


def cmd_pets(args: argparse.Namespace) -> int:
    """The dogs each camera knows by sight (see pets.py): list, learn, forget.
    The same for its deer and rabbits (rabbits.py), under ``animals``.

    ``learn`` looks at clips somebody has checked, given by event epoch (the
    number their file names start with), and changes none of them. The
    running service uses the result from the next clip it analyses.
    """
    from . import pets, rabbits

    kept = args.command
    runtime = load_runtime_config(args.config)
    storage_root = Path(runtime.general.storage_root)
    cameras = [c.id for c in runtime.cameras]
    if args.camera and args.camera not in cameras:
        LOGGER.error("No camera %s; there are %s", args.camera, ", ".join(cameras))
        return 1

    if args.action == "list":
        for camera_id in [args.camera] if args.camera else cameras:
            for path in sorted(pets.pets_dir(storage_root, camera_id, kept).glob("*.npz")):
                print(_describe_pet(camera_id, pets.load_pet(path)))
        return 0

    if not args.camera or not args.name:
        LOGGER.error("--camera and --name say which %s", "dog" if kept == "pets" else "animal")
        return 1
    if kept == rabbits.KEPT:
        args.name = args.name.strip().capitalize()
        if args.name not in rabbits.NAMES:
            LOGGER.error("Only %s can be told apart this way", " and ".join(rabbits.NAMES).lower())
            return 1
    try:
        path = pets.pets_dir(storage_root, args.camera, kept) / f"{pets.check_name(args.name)}.npz"
        if args.action == "forget":
            if not path.exists():
                raise ValueError(f"{args.camera} knows no {args.name}")
            path.unlink()
            print(f"Forgot {args.name} on {args.camera}")
            return 0
        before = _describe_pet(args.camera, pets.load_pet(path)) if path.exists() else None

        def make_detector():
            from .detector import create_postprocess_detector
            _load_secrets(args.config)
            return create_postprocess_detector(runtime.general.detector)

        pet, strays = pets.learn(storage_root, args.camera, args.name, args.clips, make_detector, kept)
    except (ValueError, OSError) as e:
        LOGGER.error("%s", e)
        return 1
    if before:
        print(f"Replaced {before}")
    print(_describe_pet(args.camera, pet)
          + (f"; {strays} more left out for looking like something else" if strays else ""))
    if kept == rabbits.KEPT:
        if len(set(pet.clips)) < rabbits.ENOUGH_CLIPS:
            print(f"That is few clips: {rabbits.ENOUGH_CLIPS} of each, from different nights, tell them apart well")
        both = rabbits.known_to(storage_root, args.camera, pet.model)
        if both is None:
            print("Nothing is compared until the camera knows both its deer and its rabbits")
        for name, clip in both.doubtful_clips() if both else ():
            print(f"Look at {clip} again: taught as a {name.lower()}, it looks more like the other animal")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Animal Tracker CLI")
    parser.add_argument("--config", default="config/cameras.yml", help="Config file path")
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Run streaming pipeline")
    # No default: the model comes from detector.model_path in the config. A
    # default here was always truthy, so it overrode the configured path on
    # every start and left the settings page's restart banner permanently on.
    run_cmd.add_argument("--model", default=None,
                         help="YOLO model path (overrides detector.model_path from the config)")
    run_cmd.add_argument(
        "--camera",
        action="append",
        help="Camera id to run (repeatable); default=all",
    )
    run_cmd.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG logging for all animaltracker modules",
    )
    run_cmd.add_argument(
        "--ptz-debug",
        action="store_true",
        help="Enable detailed PTZ decision logging (ptz.decisions logger)",
    )
    run_cmd.set_defaults(func=cmd_run)

    discover_cmd = sub.add_parser("discover", help="Run ONVIF discovery")
    discover_cmd.add_argument("--inspect", action="store_true", help="Print profile details")
    discover_cmd.add_argument("--presets", action="store_true", help="List PTZ presets for each camera")
    discover_cmd.set_defaults(func=cmd_discover)

    ptz_test_cmd = sub.add_parser("ptz-test", help="Test PTZ capabilities and find working profile")
    ptz_test_cmd.add_argument("--camera", "-c", required=True, help="Camera ID to test")
    ptz_test_cmd.add_argument("--find-working", "-f", action="store_true", 
                              help="Try to find working PTZ profile by testing movement")
    ptz_test_cmd.set_defaults(func=cmd_ptz_test)

    cleanup_cmd = sub.add_parser("cleanup", help="Prune old clips")
    cleanup_cmd.add_argument("--dry-run", action="store_true")
    cleanup_cmd.set_defaults(func=cmd_cleanup)

    reprocess_cmd = sub.add_parser("reprocess", help="Reprocess clips to improve classifications")
    reprocess_cmd.add_argument("--model", help="Model path (overrides config)")
    reprocess_cmd.add_argument(
        "--camera",
        action="append",
        help="Only reprocess clips from this camera (repeatable); default=all",
    )
    reprocess_cmd.add_argument(
        "--clip",
        help="Reprocess a single clip (path relative to clips/ or absolute)",
    )
    reprocess_cmd.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Analyze every Nth frame (default: clip.sample_rate from the config; lower=more thorough but slower)",
    )
    reprocess_cmd.add_argument(
        "--no-rename",
        action="store_true",
        help="Don't rename clips even if species changes",
    )
    reprocess_cmd.add_argument(
        "--no-thumbnails",
        action="store_true",
        help="Don't regenerate detection thumbnails",
    )
    reprocess_cmd.set_defaults(func=cmd_reprocess)

    review_cmd = sub.add_parser("review", help="Ask the local vision model whether saved clips hold a real animal")
    review_cmd.add_argument("--camera", action="append", help="Only this camera (repeatable); default=all")
    review_cmd.add_argument("--clip", help="One clip (path relative to clips/ or absolute)")
    review_cmd.add_argument("--days", type=float, default=1.0, help="Clips saved in the last N days (default 1)")
    review_cmd.add_argument("--limit", type=int, default=0, help="Review at most N clips (newest first); 0 = all")
    review_cmd.add_argument("--force", action="store_true", help="Review clips that already have a verdict again")
    review_cmd.add_argument("--summary", action="store_true", help="Tally the stored verdicts instead of reviewing")
    review_cmd.set_defaults(func=cmd_review)

    # A parser for each action, and clips that cannot be none: the server's Python
    # (3.12.3) takes an optional list as empty when options come before it.
    for command, what, one, name_help in (
        ("pets", "Teach a camera to tell your own dog from other animals", "dog", "What to call it, e.g. 'Spotted dog'"),
        ("animals", "Teach a camera its own deer and rabbits, which look alike to the species model at night",
         "animal", "deer or rabbit"),
    ):
        pets_cmd = sub.add_parser(command, help=what)
        pets_cmd.set_defaults(func=cmd_pets)
        pets_actions = pets_cmd.add_subparsers(dest="action", required=True)
        for action, action_help in (("list", f"Show the {one}s each camera knows"),
                                    ("learn", f"Learn one {one} from clips that show nothing else"),
                                    ("forget", f"Forget one {one}")):
            action_cmd = pets_actions.add_parser(action, help=action_help)
            action_cmd.add_argument("--camera", help=f"The camera that sees the {one}")
            if action != "list":
                action_cmd.add_argument("--name", help=name_help)
            if action == "learn":
                action_cmd.add_argument("clips", nargs="+", help="The number each clip's name starts with")

    zoom_cal_cmd = sub.add_parser(
        "zoom-calibrate",
        help="Calibrate zoom FOV mapping between wide and zoom cameras"
    )
    zoom_cal_cmd.add_argument(
        "--wide-camera", "-w",
        required=True,
        help="Camera ID for wide-angle camera (cam1)"
    )
    zoom_cal_cmd.add_argument(
        "--zoom-camera", "-z",
        required=True,
        help="Camera ID for zoom camera (cam2)"
    )
    zoom_cal_cmd.add_argument(
        "--zoom-levels",
        default="0.0,0.5,1.0",
        help="Comma-separated zoom levels to calibrate (default: 0.0,0.5,1.0)"
    )
    zoom_cal_cmd.add_argument(
        "--settle-time",
        type=float,
        default=2.0,
        help="Seconds to wait after zoom change before capturing (default: 2.0)"
    )
    zoom_cal_cmd.add_argument(
        "--output", "-o",
        default="config/zoom_fov_calibration.json",
        help="Output file path (default: config/zoom_fov_calibration.json)"
    )
    zoom_cal_cmd.set_defaults(func=cmd_zoom_calibrate)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    # A command's non-zero return becomes the exit status, so a failed
    # retention pass is visible to systemd instead of looking like success.
    raise SystemExit(args.func(args) or 0)


if __name__ == "__main__":
    main()
