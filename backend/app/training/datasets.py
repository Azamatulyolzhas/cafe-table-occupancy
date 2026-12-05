"""Download public datasets from Roboflow Universe and merge them into one fine-tuning set.

    python -m app.cli dataset download     # needs ROBOFLOW_API_KEY in .env (free account)
    python -m app.cli dataset merge        # -> data/datasets/merged/{train,valid,test}
    python -m app.cli dataset build table_dirty   # one task -> data/datasets/table_dirty/

`merge` keeps every class and the sources' own splits. `build <task>` makes the set for
one model (configs/datasets.yaml `tasks:`): only its classes, minus images whose file
names match `exclude` (e.g. frames labelled for people only, where a missing box does not
mean "absent"), re-split by group (e.g. shooting day) so near-identical frames never land
in both train and test. Images left without boxes stay in as negatives.

Every set uses the layout RF-DETR trains on (Roboflow COCO export):
``<split>/_annotations.coco.json`` with the images next to it. Source classes
are mapped onto our classes by configs/datasets.yaml; unmapped ones are dropped
and reported. ATTRIBUTION.md lists every source, as CC BY 4.0 requires.

Downloads are untrusted data: archives are extracted only inside their own
folder (no "../" paths), and only JSON annotations and images are read.
Uses the REST API with the standard library: the `roboflow` SDK would pull in
opencv-python-headless, which clashes with opencv-python.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from app.config import ROOT_DIR, resolve_path

log = logging.getLogger(__name__)

API_ROOT = "https://api.roboflow.com"
EXPORT_FORMAT = "coco"
SPLITS = ("train", "valid", "test")
ANNOTATIONS = "_annotations.coco.json"
EXPORT_POLL_SECONDS = 5.0
EXPORT_MAX_WAIT_SECONDS = 600.0
HTTP_TIMEOUT_SECONDS = 60.0
ROOT_CATEGORY = "objects"  # synthetic root category, as in Roboflow exports (RF-DETR drops it)


class SourceDataset(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9_-]+$")
    workspace: str
    project: str
    version: int | None = None
    license: str
    url: str
    note: str = ""
    enabled: bool = True  # disabled sources stay documented in the manifest but are skipped
    classes: dict[str, str]  # source class name (case-insensitive) -> our class


class TrainingTask(BaseModel):
    """A training set for one model: a subset of our classes, filtered and re-split by group."""

    classes: list[str] = Field(min_length=1)
    exclude: list[str] = []  # regexes on source file names: images to leave out entirely
    group_by: str | None = None  # regex on file names; group 1 (or the match) = group key
    valid_fraction: float = Field(0.15, ge=0.0, lt=1.0)
    test_fraction: float = Field(0.15, ge=0.0, lt=1.0)


class DatasetManifest(BaseModel):
    classes: list[str]
    out_dir: Path = Path("data/datasets")
    sources: list[SourceDataset]
    tasks: dict[str, TrainingTask] = {}

    def raw_dir(self) -> Path:
        return resolve_path(self.out_dir) / "raw"

    def merged_dir(self) -> Path:
        return resolve_path(self.out_dir) / "merged"

    def task_dir(self, name: str) -> Path:
        return resolve_path(self.out_dir) / name


def load_manifest(path: Path | None = None) -> DatasetManifest:
    path = path or ROOT_DIR / "configs" / "datasets.yaml"
    manifest = DatasetManifest.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    for source in manifest.sources:
        unknown = set(source.classes.values()) - set(manifest.classes)
        if unknown:
            raise ValueError(f"{source.name}: maps onto unknown classes {sorted(unknown)}")
    for name, task in manifest.tasks.items():
        unknown = set(task.classes) - set(manifest.classes)
        if unknown:
            raise ValueError(f"task {name}: unknown classes {sorted(unknown)}")
        if name in ("raw", "merged") or not re.fullmatch(r"[a-z0-9_-]+", name):
            raise ValueError(f"task name {name!r} must be [a-z0-9_-]+ and not raw/merged")
        if task.valid_fraction + task.test_fraction >= 1.0:
            raise ValueError(f"task {name}: valid_fraction + test_fraction must be < 1")
        for pattern in [*task.exclude, *([task.group_by] if task.group_by else [])]:
            re.compile(pattern)
    return manifest


# ---------------------------------------------------------------------------- download


def api_key() -> str:
    """ROBOFLOW_API_KEY from the environment or .env (never from settings.yaml or git)."""
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    env_file = ROOT_DIR / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "ROBOFLOW_API_KEY":
                key = value.strip().strip("'\"")
    if not key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY is not set. Create a free account at roboflow.com, copy the private API key "
            "(Settings -> API Keys) and add a line ROBOFLOW_API_KEY=... to the .env file."
        )
    return key


def _redact(url: str) -> str:
    return re.sub(r"api_key=[^&]+", "api_key=***", url)


def _get_json(path: str, key: str) -> dict:
    url = f"{API_ROOT}/{path}?{urllib.parse.urlencode({'api_key': key})}"
    request = urllib.request.Request(url, headers={"User-Agent": "table-occupancy-dataset-tool"})
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Roboflow API {_redact(url)} answered HTTP {exc.code}") from None


def latest_version(source: SourceDataset, key: str) -> int:
    data = _get_json(f"{source.workspace}/{source.project}", key)
    versions = data.get("versions") or []
    numbers = [
        int(str(v.get("id", "")).rsplit("/", 1)[-1]) for v in versions if str(v.get("id", ""))[-1:].isdigit()
    ]
    if not numbers:
        raise RuntimeError(f"{source.name}: no published versions found (response keys: {sorted(data)})")
    return max(numbers)


def export_link(source: SourceDataset, version: int, key: str) -> str:
    """Ask Roboflow for a COCO export; it may need time to prepare it the first time."""
    deadline = time.monotonic() + EXPORT_MAX_WAIT_SECONDS
    path = f"{source.workspace}/{source.project}/{version}/{EXPORT_FORMAT}"
    while True:
        data = _get_json(path, key)
        link = (data.get("export") or {}).get("link")
        if link:
            return link
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"{source.name}: export not ready after {EXPORT_MAX_WAIT_SECONDS:.0f} s ({sorted(data)})"
            )
        log.info("%s: Roboflow is preparing the export, waiting...", source.name)
        time.sleep(EXPORT_POLL_SECONDS)


def safe_extract(archive: Path, dest: Path) -> None:
    """Extract a zip without letting any member escape ``dest`` (zip-slip)."""
    dest = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if dest not in target.parents and target != dest:
                raise RuntimeError(f"unsafe path in {archive.name}: {member.filename}")
        zf.extractall(dest)


def download_source(source: SourceDataset, key: str, raw_dir: Path) -> Path:
    version = source.version or latest_version(source, key)
    dest = raw_dir / source.name
    marker = dest / ".version"
    if marker.exists() and marker.read_text().strip() == str(version):
        log.info("%s v%d already downloaded", source.name, version)
        return dest
    link = export_link(source, version, key)
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / f"{source.name}.zip"
    log.info("Downloading %s v%d ...", source.name, version)
    request = urllib.request.Request(link, headers={"User-Agent": "table-occupancy-dataset-tool"})
    with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response, archive.open("wb") as fh:
        shutil.copyfileobj(response, fh)
    if dest.exists():
        shutil.rmtree(dest)
    safe_extract(archive, dest)
    archive.unlink()
    marker.write_text(str(version))
    return dest


# ---------------------------------------------------------------------------- merge


@dataclass
class MergeReport:
    images: Counter[str] = field(default_factory=Counter)  # split -> images
    negatives: Counter[str] = field(default_factory=Counter)  # split -> images without boxes
    boxes: Counter[str] = field(default_factory=Counter)  # our class -> boxes
    dropped: Counter[str] = field(default_factory=Counter)  # "source:class" -> boxes dropped
    per_source: Counter[str] = field(default_factory=Counter)  # source -> images
    excluded: int = 0  # images left out by a task's `exclude` patterns
    duplicates: int = 0  # augmented copies left out of valid/test by a task's re-split
    groups: dict[str, list[str]] = field(default_factory=dict)  # split -> group keys (task re-split)

    def format(self) -> str:
        lines = ["images per split: " + ", ".join(f"{s} {self.images[s]}" for s in SPLITS)]
        if self.negatives:
            lines.append(
                "images without boxes (negatives): " + ", ".join(f"{s} {self.negatives[s]}" for s in SPLITS)
            )
        lines.append(
            "images per source: " + ", ".join(f"{k} {v}" for k, v in sorted(self.per_source.items()))
        )
        lines.append("boxes per class: " + ", ".join(f"{k} {v}" for k, v in sorted(self.boxes.items())))
        if self.dropped:
            lines.append(
                "dropped (unmapped classes): " + ", ".join(f"{k} {v}" for k, v in self.dropped.most_common())
            )
        if self.excluded:
            lines.append(f"excluded by file name: {self.excluded} images")
        if self.duplicates:
            lines.append(f"augmented copies kept out of valid/test: {self.duplicates} images")
        for split, keys in self.groups.items():
            lines.append(f"{split} groups ({len(keys)}): " + ", ".join(keys))
        return "\n".join(lines)


@dataclass
class _Box:
    cls: str  # our class
    bbox: list[float]  # COCO x, y, w, h
    area: float
    iscrowd: int


@dataclass
class _Image:
    source: str
    split: str
    path: Path
    width: int
    height: int
    boxes: list[_Box]

    @property
    def base(self) -> str:
        """File name without Roboflow's ".rf.<hash>" suffix: augmented copies share it."""
        return self.path.name.split(".rf.")[0]


def _find_split_dirs(source_dir: Path) -> dict[str, Path]:
    """Roboflow exports have train/valid/test folders, sometimes one level deeper."""
    found: dict[str, Path] = {}
    for ann_file in source_dir.rglob(ANNOTATIONS):
        split = ann_file.parent.name.lower()
        if split in SPLITS and split not in found:
            found[split] = ann_file.parent
    return found


def _collect(manifest: DatasetManifest, raw_dir: Path, report: MergeReport) -> list[_Image]:
    """Every downloaded image with its boxes mapped onto our classes (unmapped boxes are reported)."""
    images: list[_Image] = []
    for source in manifest.sources:
        source_dir = raw_dir / source.name
        if not source_dir.exists():
            log.warning("%s: not downloaded, skipped", source.name)
            continue
        mapping = {k.lower(): v for k, v in source.classes.items()}
        for split, split_dir in _find_split_dirs(source_dir).items():
            data = json.loads((split_dir / ANNOTATIONS).read_text(encoding="utf-8"))
            cat_names = {c["id"]: str(c["name"]) for c in data.get("categories", [])}
            by_id: dict[int, _Image] = {}
            for image in data.get("images", []):
                path = split_dir / Path(image["file_name"]).name
                if path.is_file():
                    by_id[image["id"]] = _Image(source.name, split, path, image["width"], image["height"], [])
            for ann in data.get("annotations", []):
                target = by_id.get(ann.get("image_id"))
                if target is None:
                    continue
                name = cat_names.get(ann.get("category_id"), "?")
                ours = mapping.get(name.lower())
                if ours is None:
                    report.dropped[f"{source.name}:{name}"] += 1
                    continue
                x, y, w, h = ann["bbox"]
                target.boxes.append(_Box(ours, [x, y, w, h], ann.get("area", w * h), ann.get("iscrowd", 0)))
            images.extend(by_id.values())
    return images


def _write(
    images: list[_Image], classes: list[str], manifest: DatasetManifest, out_dir: Path, report: MergeReport
) -> None:
    """Write the RF-DETR layout: <split>/_annotations.coco.json with the images next to it."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    our_ids = {name: i + 1 for i, name in enumerate(classes)}
    categories = [{"id": 0, "name": ROOT_CATEGORY, "supercategory": "none"}] + [
        {"id": i, "name": name, "supercategory": ROOT_CATEGORY} for name, i in our_ids.items()
    ]
    merged = {s: {"images": [], "annotations": [], "categories": categories} for s in SPLITS}
    for image in images:
        coco = merged[image.split]
        target_dir = out_dir / image.split
        target_dir.mkdir(parents=True, exist_ok=True)
        new_name = f"{image.source}__{image.path.name}"
        shutil.copy2(image.path, target_dir / new_name)
        image_id = len(coco["images"])
        coco["images"].append(
            {"id": image_id, "file_name": new_name, "width": image.width, "height": image.height}
        )
        report.images[image.split] += 1
        report.per_source[image.source] += 1
        if not image.boxes:
            report.negatives[image.split] += 1
        for box in image.boxes:
            coco["annotations"].append(
                {
                    "id": len(coco["annotations"]),
                    "image_id": image_id,
                    "category_id": our_ids[box.cls],
                    "bbox": box.bbox,
                    "area": box.area,
                    "iscrowd": box.iscrowd,
                }
            )
            report.boxes[box.cls] += 1
    for split in SPLITS:
        if merged[split]["images"]:
            (out_dir / split / ANNOTATIONS).write_text(json.dumps(merged[split]), encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_attribution(manifest, out_dir)
    (out_dir / "REPORT.txt").write_text(report.format() + "\n", encoding="utf-8")


def merge(manifest: DatasetManifest, raw_dir: Path | None = None, out_dir: Path | None = None) -> MergeReport:
    """All sources, all our classes, the sources' own train/valid/test splits."""
    report = MergeReport()
    images = _collect(manifest, raw_dir or manifest.raw_dir(), report)
    _write(images, manifest.classes, manifest, out_dir or manifest.merged_dir(), report)
    return report


# ---------------------------------------------------------------------------- tasks


def _group_key(image: _Image, pattern: re.Pattern[str] | None) -> str:
    match = pattern.search(image.path.name) if pattern else None
    if match is None:
        return f"{image.source}:{image.base}"
    return f"{image.source}:{match.group(1) if match.groups() else match.group(0)}"


def _resplit(images: list[_Image], task: TrainingTask, report: MergeReport) -> list[_Image]:
    """New train/valid/test split by groups, so near-identical frames never straddle two splits.

    Groups go largest first to the split furthest below its target share (deterministic).
    Augmented copies (same base name) are kept in train only: valid/test get one image per base.
    """
    pattern = re.compile(task.group_by) if task.group_by else None
    groups: dict[str, list[_Image]] = {}
    for image in images:
        groups.setdefault(_group_key(image, pattern), []).append(image)

    def unique(members: list[_Image]) -> int:
        return len({m.base for m in members})

    total = sum(unique(m) for m in groups.values())
    share = {"test": task.test_fraction, "valid": task.valid_fraction}
    share["train"] = 1.0 - share["test"] - share["valid"]
    filled = dict.fromkeys(SPLITS, 0)
    assigned: dict[str, list[str]] = {s: [] for s in SPLITS}
    for key in sorted(groups, key=lambda k: (-unique(groups[k]), k)):
        split = max(SPLITS, key=lambda s: share[s] * total - filled[s])
        filled[split] += unique(groups[key])
        assigned[split].append(key)

    out: list[_Image] = []
    for split, keys in assigned.items():
        for key in keys:
            seen: set[str] = set()
            for image in groups[key]:
                if split != "train" and image.base in seen:
                    report.duplicates += 1
                    continue
                seen.add(image.base)
                image.split = split
                out.append(image)
    report.groups = {s: sorted(k.split(":", 1)[1] for k in assigned[s]) for s in SPLITS if s != "train"}
    return out


def build_task(
    manifest: DatasetManifest, name: str, raw_dir: Path | None = None, out_dir: Path | None = None
) -> MergeReport:
    """A training set for one task (configs/datasets.yaml `tasks:`): its classes only, re-split by group."""
    if name not in manifest.tasks:
        raise ValueError(f"unknown task {name!r}; configs/datasets.yaml has: {sorted(manifest.tasks)}")
    task = manifest.tasks[name]
    report = MergeReport()
    exclude = [re.compile(p) for p in task.exclude]
    keep = set(task.classes)
    images = []
    for image in _collect(manifest, raw_dir or manifest.raw_dir(), report):
        if any(p.search(image.path.name) for p in exclude):
            report.excluded += 1
            continue
        image.boxes = [b for b in image.boxes if b.cls in keep]
        images.append(image)
    images = _resplit(images, task, report)
    _write(images, task.classes, manifest, out_dir or manifest.task_dir(name), report)
    return report


def write_attribution(manifest: DatasetManifest, out_dir: Path) -> Path:
    lines = [
        "# Dataset attribution",
        "",
        "The merged fine-tuning dataset is built from these sources (Roboflow Universe).",
        "Images and annotations remain under their original licenses; class names were remapped.",
        "",
        "| Dataset | Author (workspace) | License | Link |",
        "|---|---|---|---|",
    ]
    lines += [f"| {s.project} | {s.workspace} | {s.license} | {s.url} |" for s in manifest.sources]
    path = out_dir / "ATTRIBUTION.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
