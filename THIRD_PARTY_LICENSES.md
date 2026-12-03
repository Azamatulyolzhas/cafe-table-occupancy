# Third-party licenses

Policy: only MIT, BSD, Apache-2.0 (and the equivalent permissive PSF / ISC)
dependencies. No GPL / AGPL / LGPL code is linked or copied. In particular
**Ultralytics is not used**. Check before adding a dependency:

```
python tasks.py licenses        # Python: fails on anything outside the allowlist
```

## 1. Adapted source code

Code adapted from these MIT-licensed projects keeps the copyright notice below
and a reference in the header of each adapted file.

### Restaurant-Table-Occupancy-Detection

<https://github.com/Amirezamky9/Restaurant-Table-Occupancy-Detection>

| Our file | Adapted from |
|---|---|
| `backend/app/sources/base.py`, `backend/app/sources/rtsp.py` | `backend/app/sources.py` (latest-frame reader, reconnect, RTSP probe) |
| `backend/app/zones/geometry.py` (area, compactness, self-intersection) | `backend/app/geometry.py` |
| `backend/app/occupancy/state_machine.py` (enter / leave / presence-hold design) | `backend/app/occupancy.py` |
| `fake_camera/start_camera.py`, `fake_camera/download_mediamtx.py`, `fake_camera/mediamtx.yml` | `fake_camera/*` |

```
MIT License

Copyright (c) 2026 Zihad

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Restaurant-Analysis

<https://github.com/Raafat-Nagy/Restaurant-Analysis>

| Our file | Adapted from |
|---|---|
| `backend/app/occupancy/smoothing.py` | `src/counting/logged_count.py` |

```
MIT License

Copyright (c) 2026 Raafat Nagy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Ideas only (no code copied)

These repositories have **no license**, so no code was copied from them; only
ideas were reimplemented from scratch:

- <https://github.com/nihal8547/RestuarentCCTV>: staff heuristics (roaming, uniform colour vote),
  NEEDS_CLEANING by dishes / reference photo, alerts, simulator, ground-truth evaluation.
- <https://github.com/viwe-monai/TableVision>: CHECKING state, ignore zones, reference resolution
  scaling, ghost filter, track-id handoff.

The supervision `examples/time_in_zone` (MIT, Copyright (c) 2022 Roboflow) was studied; we
use the supervision library API, no example code was copied.

## 2. Runtime dependencies (Python)

| Package | License | Note |
|---|---|---|
| rfdetr | Apache-2.0 | only Nano / Small / Medium weights (Apache-2.0); larger RF-DETR weights have another license and are blocked in config |
| openvino, openvino-telemetry | Apache-2.0 | the model converter sends anonymous usage statistics without asking unless `OPENVINO_TELEMETRY_OPTOUT=1`; the project sets it in `detection/export.py` and `detection/openvino.py` |
| supervision | MIT | |
| trackers (ByteTrack) | Apache-2.0 | |
| torch, torchvision | BSD-3-Clause (+ permissive notices) | |
| transformers | Apache-2.0 | transitive via rfdetr |
| opencv-python | Apache-2.0 | wheels bundle FFmpeg under **LGPL-2.1**, dynamically linked, unmodified |
| numpy, scipy | BSD-3-Clause | |
| fastapi, starlette, pydantic, pydantic-settings, sqlalchemy, pyyaml, aiogram | MIT | |
| uvicorn, httpx | BSD-3-Clause | |

Reviewed exceptions (see `APPROVED_EXCEPTIONS` in `tasks.py`):

| Package | License | Why acceptable |
|---|---|---|
| matplotlib | PSF-based (BSD-style) | transitive via supervision; not imported at runtime |
| certifi | MPL-2.0 | file-level copyleft, used unmodified (CA bundle) |
| tqdm | MPL-2.0 AND MIT | used unmodified, transitive |
| av (PyAV) | BSD-3-Clause | wheels bundle FFmpeg under LGPL, dynamically linked, unmodified |

## 3. Frontend (npm)

Shipped in the browser bundle: react, react-dom, scheduler, konva, react-konva - all **MIT**.

Build-time only (not shipped): vite, @vitejs/plugin-react, tailwindcss, @tailwindcss/vite,
typescript (Apache-2.0), lightningcss (**MPL-2.0**, used unmodified), graceful-fs (BlueOak-1.0.0,
permissive), others MIT / ISC / BSD.

Note: `kernels` (Apache-2.0, a transformers dependency for downloading GPU kernels from the Hugging Face Hub) is removed by `tasks.py setup` when Windows application control blocks its native DLL; transformers only imports it when installed and it is not used on CPU.

## 4. Development tools (not distributed)

- **MediaMTX** (MIT) - fake RTSP camera, downloaded into `fake_camera/bin/`, not committed.
- **ffmpeg** - used as an external program for the fake camera only. Many Windows builds (e.g.
  gyan.dev "full") are **GPL**: fine for local development, but never ship an ffmpeg binary
  with the product.
- RF-DETR weights are downloaded by `rfdetr` into `~/.roboflow/models` (Apache-2.0 for Nano/Small/Medium).
