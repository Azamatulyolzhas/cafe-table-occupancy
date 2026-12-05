# CLAUDE.md — context for Claude Code sessions

Cafe/restaurant **table occupancy from CCTV video**, built for a real client. Read this first,
then README.md (Russian, user-facing docs) and THIRD_PARTY_LICENSES.md.

## Working with the user

- The user writes **Russian**: answer in Russian. Code, comments, commit messages: **English**.
  Dashboard UI text: Russian.
- Work step by step; after a change say how to verify it. Ask before outward-facing actions
  (pushing, publishing, deleting user files) unless the user already said to.
- The GitHub repo is **public** (user's choice): https://github.com/Azamatulyolzhas/cafe-table-occupancy.
  Never commit secrets, client footage, datasets, model weights or `.env`. No LICENSE file on purpose
  (all rights reserved). Commits use the GitHub noreply email already set in the repo's git config.

## Hard rules

- **Licenses:** only MIT / BSD / Apache-2.0 (+ PSF for matplotlib, approved). **No GPL/AGPL/LGPL,
  no Ultralytics.** Check every new dependency; run `python tasks.py licenses`. Code adapted from MIT
  repos keeps its copyright notice (file header + THIRD_PARTY_LICENSES.md). Reference repos in `_refs/`
  (gitignored): RestuarentCCTV and TableVision have **no license — ideas only, never copy code**.
- RF-DETR: only Nano/Small/Medium weights (Apache-2.0). Datasets: commercial-use licenses only
  (CC BY 4.0 needs attribution; CC BY-NC is not allowed).
- Privacy: store statuses/counts/timestamps only, never video or identities; previews blur people.
- All thresholds live in config (`configs/settings.yaml`, `TOCC_*` env overrides), no magic numbers.

## Environment quirks (Windows, this machine)

- **Smart App Control is on** and blocks unsigned, low-reputation binaries. Do not try to bypass it.
  - The pip launcher `.venv\Scripts\tocc.exe` is blocked → always run **`.venv\Scripts\python -m app.cli ...`**.
  - SQLAlchemy's compiled `.pyd` modules get blocked → they are deleted so the pure-Python twins load
    (`python tasks.py setup` does this automatically). The `kernels` package (transformers dep) is
    removed for the same reason. `mediamtx.exe` (fake RTSP camera) is blocked too.
- No NVIDIA GPU (i5-13420H + Intel UHD). Use **OpenVINO** (`detection.backend: openvino`,
  `device: gpu`) for speed; train models in **Google Colab** (`notebooks/finetune_colab.ipynb`).
- No `make`, no Docker on this machine: use `python tasks.py <task>`. Python 3.11 venv in `.venv`.

## Commands

```powershell
python tasks.py setup                                   # venv + deps + frontend; applies the workarounds above
.venv\Scripts\python -m pytest -q                       # 66 tests, no camera/GPU/weights needed
.venv\Scripts\python -m ruff check . ; .venv\Scripts\python -m ruff format .
python tasks.py licenses                                # dependency license allowlist
.venv\Scripts\python -m app.cli run --simulate          # full system without camera/model, http://127.0.0.1:8000
.venv\Scripts\python -m app.cli --config configs/timelapse.yaml run   # demo on data/videos/test.mp4 (OpenVINO iGPU)
.venv\Scripts\python -m app.cli simulate --staff 2 --compare          # guest filters on/off on the simulator
.venv\Scripts\python -m app.cli export-model            # RF-DETR -> OpenVINO (data/models/)
.venv\Scripts\python -m app.cli dataset download|merge  # public fine-tuning data (needs ROBOFLOW_API_KEY in .env)
cd frontend; npm run build                              # dashboard served by the backend at /
```

## Architecture (backend/app)

```
sources/ (file/webcam/rtsp, latest-frame reader) -> pipeline/worker.py (per camera: detect thread + render thread)
  detection/ (RfDetrDetector | OpenVinoDetector | FakeDetector; sv.Detections everywhere)
  tracking/bytetrack.py (Roboflow `trackers`)
  pipeline/guests.py GuestSelector: IgnoreZone + SettledFilter + RoamingStaffClassifier (+ model `staff` class)
      over occupancy/dwell.py DwellTracker
  pipeline/observe.py -> occupancy/ (pure logic, no CV): state_machine.py FREE/CHECKING/OCCUPIED/
      NEEDS_CLEANING/AWAY/UNKNOWN with enter/leave/presence-hold timers, smoothing.py, clock.py (wall/video,
      time_scale), engine.py (OccupancyStrategy)
  storage/ SQLite event log = source of truth; sessions.py rebuilds sessions from events + runs
  api/main.py FastAPI REST + WebSocket /ws + MJPEG + zone editor API; bot/ aiogram /status
  simulation/ simulator + simulated camera/detector (tests and demos without a model)
  training/datasets.py Roboflow REST download + merge (configs/datasets.yaml)
frontend/  React + Vite + Tailwind: Live Monitor, Table Setup (react-konva zone editor), Analytics stub
```

## State (2026-12-06)

Done: skeleton per the original spec; OpenVINO (139 ms/frame on Intel UHD vs 667 ms PyTorch CPU;
~6.7 fps live); guest filters (simulator: falsely-occupied time ~13% → ~2–3%, no missed guests);
fine-tuning tooling + Colab notebook; detection.checkpoint / staff_classes for fine-tuned models.

Findings that matter:
- Public data: only **SENUS** (Roboflow `b-harald/senus`, CC BY 4.0, 2520 CCTV frames, 6–8 cameras) is
  usable. Its `table_dirty` boxes are good (3291). Its guest/staff boxes are **heads** (median 26 px of
  640), ~7–9 % are privacy-masked patches, some frames have another model's boxes burned in → guest/staff
  training on it is experimental at best. Two other datasets are disabled in configs/datasets.yaml (why is
  documented there).
- Fine-tuning replaces the detector head: a model trained only on `table_dirty` no longer detects
  people → would need a second model (COCO person + dirty-table) or mixed classes.
- Guest filters and thresholds are validated on the simulator and a 15 s timelapse only, not on real
  client footage.

## Next steps (agreed direction, user decides order)

1. Prepare and train a `table_dirty` model on SENUS in Colab (the user runs Colab), then wire a
   CleanlinessChecker (occupancy/cleanliness.py) → NEEDS_CLEANING.
2. Client footage (real-time, 10–20+ min) → ground truth CSV → `app.cli evaluate`; full-body guest/staff
   labels (300–500 frames) for a proper staff class.
3. GitHub Actions CI (tests + ruff on push).
4. Alerts (service wait, uncleaned table, camera offline) + Telegram delivery; analytics metrics.
5. Pilot hardening: API auth (none yet), autostart on the mini-PC, Docker build check, Alembic.

Known gaps: SeatedFilter (pose) deferred — rfdetr only ships an XLarge keypoint *preview* whose weight
license is not confirmed; uniform-colour staff vote; GhostFilter; AWAY; alerts/analytics are stubs.
