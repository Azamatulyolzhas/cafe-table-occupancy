r"""Fake CCTV camera: publish a video file as a live, looping RTSP stream.

Starts MediaMTX when nothing listens on the RTSP port yet, then runs ffmpeg to
push the video in real time, looping forever. The pipeline then reads
rtsp://127.0.0.1:8554/cam1 exactly like a real camera. Development only.

    python fake_camera/start_camera.py data/videos/test.mp4
    python fake_camera/start_camera.py data/videos/test.mp4 --url rtsp://127.0.0.1:8554/cam2

Needs ffmpeg on PATH (or --ffmpeg) and MediaMTX in fake_camera/bin/
(`python fake_camera/download_mediamtx.py`). Standard library only.

Adapted from Restaurant-Table-Occupancy-Detection (fake_camera/start_camera.py),
Copyright (c) 2026 Zihad, MIT License. See THIRD_PARTY_LICENSES.md.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_URL = os.environ.get("TOCC_FAKE_CAMERA_URL", "rtsp://127.0.0.1:8554/cam1")
MEDIAMTX_START_TIMEOUT_S = 10.0
FFMPEG_SOCKET_TIMEOUT_US = 5_000_000  # without it a failed connection can hang forever on Windows
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_listening(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def stop_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def find_mediamtx() -> str:
    for candidate in (HERE / "bin" / "mediamtx.exe", HERE / "bin" / "mediamtx"):
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("mediamtx")
    if found:
        return found
    sys.exit("MediaMTX not found. Run: python fake_camera/download_mediamtx.py")


def start_mediamtx(host: str, port: int) -> subprocess.Popen[bytes]:
    bind = "127.0.0.1" if host in LOCAL_HOSTS else ""
    env = {**os.environ, "MTX_RTSPADDRESS": f"{bind}:{port}"}
    print(f"Starting MediaMTX on {bind or '*'}:{port} ...", flush=True)
    process = subprocess.Popen([find_mediamtx(), str(HERE / "mediamtx.yml")], cwd=HERE, env=env)
    deadline = time.monotonic() + MEDIAMTX_START_TIMEOUT_S
    try:
        while not is_listening(host, port):
            if process.poll() is not None:
                sys.exit(f"MediaMTX exited with code {process.returncode}, see its output above.")
            if time.monotonic() > deadline:
                sys.exit(f"MediaMTX did not open port {port} within {MEDIAMTX_START_TIMEOUT_S:.0f} s.")
            time.sleep(0.25)
    except BaseException:
        stop_process(process)
        raise
    return process


def ffmpeg_command(ffmpeg: str, video: Path, url: str) -> list[str]:
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "warning",
        "-re",  # real-time speed, like a live camera
        "-stream_loop",
        "-1",  # loop forever
        "-i",
        str(video),
        "-map",
        "0:v:0",  # video only
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",  # H.264 needs even sizes
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-tune",
        "zerolatency",
        "-pix_fmt",
        "yuv420p",
        "-force_key_frames",
        "expr:gte(t,n_forced*2)",  # keyframe every 2 s so readers start fast
        "-f",
        "rtsp",
        "-rtsp_transport",
        "tcp",
        "-timeout",
        str(FFMPEG_SOCKET_TIMEOUT_US),
        url,
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Loop a video file as a fake live RTSP camera.")
    parser.add_argument("video", type=Path, help="video file to publish")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"RTSP URL to publish to (default {DEFAULT_URL})")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable")
    args = parser.parse_args()

    video = args.video if args.video.is_absolute() else (Path.cwd() / args.video)
    if not video.is_file():
        video = ROOT / args.video
    if not video.is_file():
        sys.exit(f"Video not found: {args.video}")
    parts = urlsplit(args.url)
    if parts.scheme != "rtsp" or not parts.hostname or not parts.path.strip("/"):
        sys.exit(f"--url must look like rtsp://host:port/path, got {args.url}")
    host, port = parts.hostname, parts.port or 554
    ffmpeg = shutil.which(args.ffmpeg) or sys.exit(f"ffmpeg not found: {args.ffmpeg}")

    mediamtx = None if is_listening(host, port) else start_mediamtx(host, port)
    try:
        print(f"Streaming {video.name} to {args.url} on a loop. Ctrl+C to stop.", flush=True)
        process = subprocess.Popen(ffmpeg_command(ffmpeg, video, args.url))
        try:
            return process.wait()
        except KeyboardInterrupt:
            stop_process(process)
            return 0
    finally:
        if mediamtx is not None:
            stop_process(mediamtx)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
