"""`tocc` command line: the product's entry point (also used by Docker and tasks.py).

tocc run --source 0 --show            webcam, OpenCV window + API on :8000
tocc run --source rtsp://127.0.0.1:8554/cam1
tocc run --simulate                   no camera, no model: simulated restaurant
tocc calibrate --source data/videos/test.mp4 --camera-id cam1
tocc simulate --duration 1800         occupancy logic on simulated detections (fast)
tocc evaluate --truth gt.csv --camera-id cam1
tocc extract-frames --video data/videos/test.mp4 --out data/frames --every 2
tocc export-model                     export RF-DETR to OpenVINO (fast on Intel CPUs/iGPUs)
tocc export-model --cleanliness       the same for the table_dirty model
tocc dataset download | merge          public fine-tuning data (configs/datasets.yaml)
tocc dataset build table_dirty         training set for one task (configs/datasets.yaml tasks:)
tocc db init
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import threading
import time
from pathlib import Path

from app.config import CameraConfig, Settings, load_settings, resolve_path
from app.logging_setup import setup_logging

log = logging.getLogger("tocc")

SHOW_WINDOW_WAIT_MS = 30


# --------------------------------------------------------------------------- run


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from app.api.main import create_app
    from app.events import EventBus
    from app.pipeline.manager import PipelineManager
    from app.storage import Repository, init_db, make_engine

    repo = Repository(init_db(make_engine(settings.database.resolved_url())))
    bus = EventBus()
    manager = PipelineManager(settings, bus, repo)
    if args.simulate:
        manager.start_simulation(zones_file=args.zones, speed=args.sim_speed)
    elif args.source is not None:
        manager.start([CameraConfig(id=args.camera_id, source=args.source)])
    else:
        manager.start()
    if not manager.workers:
        log.error("No cameras to run: enable one in configs/settings.yaml or pass --source")
        return 1

    server: uvicorn.Server | None = None
    if not args.no_api:
        app = create_app(settings, bus, repo, manager)
        server = uvicorn.Server(
            uvicorn.Config(app, host=settings.api.host, port=settings.api.port, log_level="warning")
        )
        threading.Thread(target=server.run, name="api", daemon=True).start()
        log.info("API on http://%s:%d (dashboard: /, docs: /docs)", settings.api.host, settings.api.port)
        _start_bot(settings, manager)

    try:
        if args.show:
            _show_windows(manager)
        else:
            while any(w.status().source.value != "ended" for w in manager.workers.values()):
                time.sleep(0.5)
            log.info("All sources ended")
    except KeyboardInterrupt:
        log.info("Stopping (Ctrl+C)")
    finally:
        if server is not None:
            server.should_exit = True
        manager.stop()
    return 0


def _show_windows(manager) -> None:  # type: ignore[no-untyped-def]
    import cv2

    for worker in manager.workers.values():
        worker.keep_annotated = True
    log.info("Press q in a video window to quit")
    while True:
        for camera_id, worker in manager.workers.items():
            image = worker.latest_annotated()
            if image is not None:
                cv2.imshow(f"tocc {camera_id}", image)
        key = cv2.waitKey(SHOW_WINDOW_WAIT_MS) & 0xFF
        if key in (ord("q"), 27):
            break
        visible = [cv2.getWindowProperty(f"tocc {c}", cv2.WND_PROP_VISIBLE) for c in manager.workers]
        if (
            visible
            and all(v < 1 for v in visible)
            and any(w.latest_annotated() is not None for w in manager.workers.values())
        ):
            break
    cv2.destroyAllWindows()


def _start_bot(settings: Settings, manager) -> None:  # type: ignore[no-untyped-def]
    if not settings.bot.enabled:
        return
    from app.bot.bot import run_bot
    from app.pipeline.worker import state_dict

    def tables() -> list[dict]:
        return [state_dict(s) for w in manager.workers.values() for s in w.snapshot()]

    threading.Thread(
        target=lambda: asyncio.run(run_bot(settings.bot, tables)), name="bot", daemon=True
    ).start()


# --------------------------------------------------------------------------- other commands


def cmd_calibrate(args: argparse.Namespace, settings: Settings) -> int:
    from app.tools.calibrate import calibrate

    return 0 if calibrate(args.source, args.camera_id, settings, args.warmup) else 1


def cmd_simulate(args: argparse.Namespace, settings: Settings) -> int:
    from app.config import ROOT_DIR, FilterSettings
    from app.simulation.run import SimulationResult, simulate
    from app.simulation.simulator import SimConfig
    from app.zones.io import load_zones

    zones = load_zones(
        resolve_path(args.zones) if args.zones else ROOT_DIR / "configs" / "zones" / "example.json"
    )
    cfg = SimConfig(staff_count=args.staff, arrivals_per_minute=args.arrivals)

    def run(filters: FilterSettings | None) -> SimulationResult:
        return simulate(
            zones,
            settings.occupancy,
            zones.anchor or settings.zones.anchor,
            args.duration,
            fps=settings.pipeline.detect_fps or 2.0,
            sim_cfg=cfg,
            seed=args.seed,
            start_time=0.0,
            filters=filters,
        )

    result = run(None if args.no_filters else settings.filters)
    if args.events:
        for e in result.events:
            print(f"{e.at:8.1f}s  {e.table_id:6} {e.old.value:>15} -> {e.new.value:<15} people={e.people}")
    runs = [("guest filters off" if args.no_filters else "guest filters on", result)]
    if args.compare and not args.no_filters:
        runs.append(("guest filters off", run(None)))
    print(f"{args.duration:.0f} s simulated, {args.staff} waiter(s); outside confirmation delays:")
    for label, r in runs:
        n = max(1, r.samples)
        print(
            f"  {label:18} agreement {r.agreement:6.1%}   falsely occupied {r.false_occupied / n:5.1%}"
            f"   guests missed {r.missed_occupied / n:5.1%}   events {len(r.events)}"
        )
    return 0


def cmd_evaluate(args: argparse.Namespace, settings: Settings) -> int:
    from sqlalchemy import select

    from app.storage import init_db, make_engine
    from app.storage.models import RunORM, StatusEventORM
    from app.tools.evaluate import evaluate, load_truth, predictions_from_events

    factory = init_db(make_engine(settings.database.resolved_url()))
    with factory() as s:
        query = select(RunORM).where(RunORM.camera_id == args.camera_id)
        run = s.get(RunORM, args.run) if args.run else s.scalars(query.order_by(RunORM.id.desc())).first()
        if run is None:
            log.error("No run found for camera %s", args.camera_id)
            return 1
        events = list(s.scalars(select(StatusEventORM).where(StatusEventORM.run_id == run.id)))
    predicted = predictions_from_events(events, run.started_at, args.time_scale)
    report = evaluate(load_truth(Path(args.truth)), predicted, step=args.step)
    print(f"run {run.id} of {args.camera_id}: {len(events)} events")
    print(report.format())
    return 0


def cmd_extract_frames(args: argparse.Namespace, settings: Settings) -> int:
    from app.tools.extract_frames import extract_frames

    count = extract_frames(resolve_path(args.video), resolve_path(args.out), args.every)
    print(f"Saved {count} frames to {resolve_path(args.out)}")
    return 0


def cmd_export_model(args: argparse.Namespace, settings: Settings) -> int:
    from app.detection.export import export_model

    cfg = settings.detection
    section = "detection"
    if args.cleanliness:
        cfg, section = settings.cleanliness.detection_settings(cfg), "cleanliness"
    elif args.size:
        cfg = cfg.model_copy(update={"model_size": args.size})
    path = export_model(cfg, args.format, Path(args.out) if args.out else None)
    print(f"Exported: {path}")
    if args.format == "openvino":
        print(f"Use it: set {section}.backend: openvino (and device: gpu for Intel graphics) in the config")
    return 0


def cmd_dataset(args: argparse.Namespace, settings: Settings) -> int:
    from app.training.datasets import api_key, build_task, download_source, load_manifest, merge

    manifest = load_manifest(Path(args.manifest) if args.manifest else None)
    sources = [s for s in manifest.sources if (s.name in args.only if args.only else s.enabled)]
    if args.action == "download":
        key = api_key()
        for source in sources:
            path = download_source(source, key, manifest.raw_dir())
            print(f"{source.name}: {path}")
        print("Next: python -m app.cli dataset merge  (or: dataset build <task>)")
        return 0
    if args.action == "build":
        if not args.task:
            print(f"Name a task: {', '.join(sorted(manifest.tasks)) or '(none in the manifest)'}")
            return 2
        report = build_task(manifest.model_copy(update={"sources": sources}), args.task)
        print(report.format())
        print(f"Dataset: {manifest.task_dir(args.task)}  (see ATTRIBUTION.md and REPORT.txt there)")
        return 0
    report = merge(manifest.model_copy(update={"sources": sources}))
    print(report.format())
    print(f"Merged dataset: {manifest.merged_dir()}  (see ATTRIBUTION.md and REPORT.txt there)")
    return 0


def cmd_db(args: argparse.Namespace, settings: Settings) -> int:
    from app.storage import init_db, make_engine

    url = settings.database.resolved_url()
    init_db(make_engine(url))
    print(f"Database ready: {url}")
    return 0


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tocc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, help="YAML settings file (default configs/settings.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run the pipeline (+ API)")
    p.add_argument("--source", help='"0" (webcam), a video file or rtsp://... (overrides the config)')
    p.add_argument("--camera-id", default="cam1")
    p.add_argument("--show", action="store_true", help="show an OpenCV window")
    p.add_argument("--no-api", action="store_true", help="do not start the HTTP API")
    p.add_argument("--simulate", action="store_true", help="simulated camera and detections (no model)")
    p.add_argument("--sim-speed", type=float, default=1.0, help="simulation fast-forward factor")
    p.add_argument("--zones", help="zone file for --simulate (default configs/zones/example.json)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("calibrate", help="draw zones on a camera frame")
    p.add_argument("--source", required=True)
    p.add_argument("--camera-id", required=True)
    p.add_argument("--warmup", type=int, default=15, help="frames to skip first (webcam exposure)")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("simulate", help="occupancy logic on simulated detections")
    p.add_argument("--duration", type=float, default=1800)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--staff", type=int, default=1)
    p.add_argument("--arrivals", type=float, default=1.5, help="parties per minute")
    p.add_argument("--zones")
    p.add_argument("--no-filters", action="store_true", help="count everybody in a zone")
    p.add_argument("--compare", action="store_true", help="also run without guest filters")
    p.add_argument("--events", action="store_true", help="print every status change")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("evaluate", help="compare a run with ground truth CSV")
    p.add_argument("--truth", required=True, help="CSV: time,table_id,status")
    p.add_argument("--camera-id", default="cam1")
    p.add_argument("--run", type=int, help="run id (default: latest of the camera)")
    p.add_argument("--time-scale", type=float, default=1.0, help="occupancy.time_scale used in that run")
    p.add_argument("--step", type=float, default=1.0)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("extract-frames", help="save frames for labelling")
    p.add_argument("--video", required=True)
    p.add_argument("--out", default="data/frames")
    p.add_argument("--every", type=float, default=2.0, help="seconds between frames")
    p.set_defaults(func=cmd_extract_frames)

    p = sub.add_parser("export-model", help="export the detector (OpenVINO / ONNX)")
    p.add_argument("--format", choices=["openvino", "onnx"], default="openvino")
    p.add_argument("--size", choices=["nano", "small", "medium"], help="default: detection.model_size")
    p.add_argument(
        "--cleanliness", action="store_true", help="export the cleanliness model (cleanliness.checkpoint)"
    )
    p.add_argument("--out", help="output folder (default: data/models/rfdetr-<size>-<format>)")
    p.set_defaults(func=cmd_export_model)

    p = sub.add_parser("dataset", help="download / merge / build public fine-tuning datasets")
    p.add_argument("action", choices=["download", "merge", "build"])
    p.add_argument("task", nargs="?", help="build: task name from the manifest's tasks: (e.g. table_dirty)")
    p.add_argument("--manifest", help="default: configs/datasets.yaml")
    p.add_argument("--only", nargs="+", help="source names to process (default: all)")
    p.set_defaults(func=cmd_dataset)

    p = sub.add_parser("db", help="database commands")
    p.add_argument("action", choices=["init"])
    p.set_defaults(func=cmd_db)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.config)
    setup_logging(settings.app.log_level)
    return int(args.func(args, settings) or 0)


if __name__ == "__main__":
    sys.exit(main())
