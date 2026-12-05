"""Developer tasks, cross-platform, standard library only.

    python tasks.py setup                 create .venv (Python 3.11) and install backend + frontend
    python tasks.py run --source 0        run the pipeline + API (any `tocc run` options)
    python tasks.py dev [--video FILE]    backend + frontend (+ fake camera) together; Ctrl+C stops all
    python tasks.py fake-camera --video data/videos/test.mp4
    python tasks.py simulate              run the simulator
    python tasks.py test | lint | format
    python tasks.py licenses              check dependency licenses against the allowlist

Product commands live in the `tocc` CLI (backend/app/cli.py); this file only
wraps them for development. The Makefile forwards to this file.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
VENV_PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
FRONTEND = ROOT / "frontend"
IS_WINDOWS = os.name == "nt"

# Licenses allowed for closed-source distribution. Matched against the license
# expression / classifiers of every installed distribution.
ALLOWED_LICENSE_MARKERS = (
    "MIT",
    "BSD",
    "Apache",
    "PSF",
    "Python Software Foundation",
    "ISC",
    "Unlicense",
    "CC0",
    "Zlib",
    "HPND",
    "0BSD",
)
# Reviewed exceptions: package -> why it is acceptable.
APPROVED_EXCEPTIONS: dict[str, str] = {
    "certifi": "MPL-2.0, file-level copyleft; used unmodified (CA bundle for requests/aiohttp)",
    "matplotlib": "PSF-based license; transitive via supervision, not imported at runtime",
    "fqdn": "MPL-2.0, used unmodified (transitive)",
    "tqdm": "MPL-2.0 AND MIT, used unmodified (transitive via rfdetr)",
    "pathspec": "MPL-2.0, used unmodified (transitive)",
}
OWN_PACKAGE = "table-occupancy"
FORBIDDEN_MARKERS = ("GPL", "AGPL", "LGPL", "SSPL", "Commons Clause", "Proprietary")


def _run(cmd: list[str | Path], **kwargs: object) -> int:
    print("$", " ".join(str(part) for part in cmd), flush=True)
    return subprocess.call([str(part) for part in cmd], cwd=kwargs.pop("cwd", ROOT), **kwargs)  # type: ignore[arg-type]


def _python() -> Path:
    if not VENV_PY.exists():
        sys.exit("No .venv found. Run `python tasks.py setup` first.")
    return VENV_PY


def _npm() -> str:
    npm = shutil.which("npm")
    if npm is None:
        sys.exit("npm not found. Install Node.js 20+.")
    return npm


def _find_python311() -> list[str]:
    if IS_WINDOWS and shutil.which("py"):
        return ["py", "-3.11"]
    for name in ("python3.11", "python3", "python"):
        exe = shutil.which(name)
        if exe:
            return [exe]
    sys.exit("Python 3.11 not found.")


# --------------------------------------------------------------------- tasks


def task_setup(args: argparse.Namespace) -> int:
    if not VENV_PY.exists():
        code = _run([*_find_python311(), "-m", "venv", VENV])
        if code:
            return code
    code = _run([VENV_PY, "-m", "pip", "install", "--upgrade", "pip"])
    code = code or _run([VENV_PY, "-m", "pip", "install", "-e", ".[dev]"])
    if code == 0:
        _drop_blocked_kernels()
        _use_pure_python_sqlalchemy_if_blocked()
    if code == 0 and not args.no_frontend and (FRONTEND / "package.json").exists():
        code = _run([_npm(), "install"], cwd=FRONTEND)
    return code


def _drop_blocked_kernels() -> None:
    """Windows Smart App Control may block the native DLL of `kernels` (pulled in by transformers).

    The package only downloads GPU kernels from the Hugging Face Hub and transformers imports it only
    when installed, so removing it is safe for us; keeping it would make `import rfdetr` fail.
    """
    probe = subprocess.run([str(VENV_PY), "-c", "import kernels"], capture_output=True, text=True)
    if probe.returncode != 0 and "DLL load failed" in probe.stderr:
        print("`kernels` is blocked by Windows application control; removing it (not needed on CPU).")
        _run([VENV_PY, "-m", "pip", "uninstall", "-y", "kernels"])


def _use_pure_python_sqlalchemy_if_blocked() -> None:
    """SQLAlchemy ships every compiled (Cython) module also as plain Python. If Windows application
    control blocks the compiled .pyd files, delete them so the pure-Python twins are used."""
    probe = subprocess.run([str(VENV_PY), "-c", "import sqlalchemy.orm"], capture_output=True, text=True)
    if probe.returncode == 0 or "DLL load failed" not in probe.stderr:
        return
    site = subprocess.run(
        [str(VENV_PY), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    compiled = [
        p
        for p in (Path(site) / "sqlalchemy").rglob("*.pyd")
        if p.with_name(p.name.split(".")[0] + ".py").exists()
    ]
    print(
        "SQLAlchemy extensions are blocked by Windows application control; "
        f"using pure Python ({len(compiled)} files)."
    )
    for path in compiled:
        path.unlink()


def task_run(args: argparse.Namespace, extra: list[str]) -> int:
    return _run([_python(), "-m", "app.cli", "run", *extra])


def task_simulate(args: argparse.Namespace, extra: list[str]) -> int:
    return _run([_python(), "-m", "app.cli", "simulate", *extra])


def task_calibrate(args: argparse.Namespace, extra: list[str]) -> int:
    return _run([_python(), "-m", "app.cli", "calibrate", *extra])


def task_fake_camera(args: argparse.Namespace, extra: list[str]) -> int:
    return _run([sys.executable, ROOT / "fake_camera" / "start_camera.py", *extra])


def task_test(args: argparse.Namespace, extra: list[str]) -> int:
    return _run([_python(), "-m", "pytest", *extra])


def task_lint(args: argparse.Namespace) -> int:
    py = _python()
    return _run([py, "-m", "ruff", "check", "."]) or _run([py, "-m", "ruff", "format", "--check", "."])


def task_format(args: argparse.Namespace) -> int:
    py = _python()
    return _run([py, "-m", "ruff", "check", "--fix", "."]) or _run([py, "-m", "ruff", "format", "."])


_LICENSE_SCRIPT = r"""
import json, importlib.metadata as md
out = []
for dist in md.distributions():
    meta = dist.metadata
    expr = meta.get("License-Expression") or ""
    classifiers = [c for c in (meta.get_all("Classifier") or []) if c.startswith("License ::")]
    raw = (meta.get("License") or "").splitlines()[0][:80] if meta.get("License") else ""
    out.append({"name": meta["Name"], "version": dist.version, "expr": expr,
                "classifiers": classifiers, "raw": raw})
print(json.dumps(out))
"""


def task_licenses(args: argparse.Namespace) -> int:
    result = subprocess.run(
        [str(_python()), "-c", _LICENSE_SCRIPT], capture_output=True, text=True, check=True
    )
    problems = []
    seen: set[str] = set()
    for dist in sorted(json.loads(result.stdout), key=lambda d: d["name"].lower()):
        name = dist["name"]
        if name.lower() in seen or name.lower() == OWN_PACKAGE:
            continue  # our own (proprietary) package and duplicate metadata entries
        seen.add(name.lower())
        text = " ".join([dist["expr"], *dist["classifiers"], dist["raw"]])
        allowed = any(marker.lower() in text.lower() for marker in ALLOWED_LICENSE_MARKERS)
        forbidden = any(marker in text for marker in FORBIDDEN_MARKERS)
        label = (
            dist["expr"] or "; ".join(c.split("::")[-1].strip() for c in dist["classifiers"]) or dist["raw"]
        )
        if name.lower() in APPROVED_EXCEPTIONS:
            status = "EXCEPTION"
        elif forbidden or not allowed:
            status = "REVIEW"
            problems.append(name)
        else:
            status = "ok"
        if args.verbose or status != "ok":
            print(f"{status:9} {name} {dist['version']}: {label or '(no license metadata)'}")
    if problems:
        print(f"\n{len(problems)} package(s) need review: {', '.join(problems)}")
        return 1
    print("All dependency licenses are on the allowlist (exceptions listed above).")
    return 0


def task_dev(args: argparse.Namespace) -> int:
    """Start everything for local development; Ctrl+C stops every child process."""
    py = _python()
    procs: list[subprocess.Popen[bytes]] = []
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if IS_WINDOWS else 0  # type: ignore[attr-defined]

    def start(cmd: list[str | Path], cwd: Path = ROOT) -> None:
        print("$", " ".join(str(part) for part in cmd), flush=True)
        procs.append(
            subprocess.Popen(
                [str(p) for p in cmd], cwd=cwd, creationflags=flags, start_new_session=not IS_WINDOWS
            )
        )

    run_args: list[str | Path] = []
    if args.video:
        start([sys.executable, ROOT / "fake_camera" / "start_camera.py", args.video])
        run_args = ["--source", "rtsp://127.0.0.1:8554/cam1"]
    elif args.source:
        run_args = ["--source", args.source]
    start([py, "-m", "app.cli", "run", *run_args])
    if (FRONTEND / "node_modules").exists():
        start([_npm(), "run", "dev"], cwd=FRONTEND)
    else:
        print("frontend/node_modules missing: run `python tasks.py setup` to enable the dashboard")

    try:
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for proc in procs:
            _stop_tree(proc)
    return 0


def _stop_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if IS_WINDOWS:
        subprocess.call(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            os.killpg(proc.pid, signal.SIGKILL)


# --------------------------------------------------------------------- CLI


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="task", required=True)

    p = sub.add_parser("setup", help="create .venv and install everything")
    p.add_argument("--no-frontend", action="store_true")
    p.set_defaults(func=task_setup)

    # These forward any extra arguments to the underlying command.
    for name, func in [
        ("run", task_run),
        ("simulate", task_simulate),
        ("calibrate", task_calibrate),
        ("fake-camera", task_fake_camera),
        ("test", task_test),
    ]:
        p = sub.add_parser(name, add_help=False)
        p.set_defaults(func=func, passthrough=True)

    p = sub.add_parser("dev", help="backend + frontend (+ fake camera)")
    p.add_argument("--video", help="publish this file as a fake RTSP camera and use it")
    p.add_argument("--source", help="camera source for the backend")
    p.set_defaults(func=task_dev)

    sub.add_parser("lint").set_defaults(func=task_lint)
    sub.add_parser("format").set_defaults(func=task_format)
    p = sub.add_parser("licenses")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=task_licenses)

    args, extra = parser.parse_known_args()
    if getattr(args, "passthrough", False):
        return args.func(args, extra)
    if extra:
        parser.error(f"unknown arguments: {' '.join(extra)}")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
