"""Download public datasets from Roboflow Universe and merge them into one fine-tuning set.

    python -m app.cli dataset download     # needs ROBOFLOW_API_KEY in .env (free account)
    python -m app.cli dataset merge        # -> data/datasets/merged/{train,valid,test}

The merged set uses the layout RF-DETR trains on (Roboflow COCO export):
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


class DatasetManifest(BaseModel):
    classes: list[str]
    out_dir: Path = Path("data/datasets")
    sources: list[SourceDataset]

    def raw_dir(self) -> Path:
        return resolve_path(self.out_dir) / "raw"

    def merged_dir(self) -> Path:
        return resolve_path(self.out_dir) / "merged"


def load_manifest(path: Path | None = None) -> DatasetManifest:
    path = path or ROOT_DIR / "configs" / "datasets.yaml"
    manifest = DatasetManifest.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    for source in manifest.sources:
        unknown = set(source.classes.values()) - set(manifest.classes)
        if unknown:
            raise ValueError(f"{source.name}: maps onto unknown classes {sorted(unknown)}")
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
    boxes: Counter[str] = field(default_factory=Counter)  # our class -> boxes
    dropped: Counter[str] = field(default_factory=Counter)  # "source:class" -> boxes dropped
    per_source: Counter[str] = field(default_factory=Counter)  # source -> images

    def format(self) -> str:
        lines = ["images per split: " + ", ".join(f"{s} {self.images[s]}" for s in SPLITS)]
        lines.append(
            "images per source: " + ", ".join(f"{k} {v}" for k, v in sorted(self.per_source.items()))
        )
        lines.append("boxes per class: " + ", ".join(f"{k} {v}" for k, v in sorted(self.boxes.items())))
        if self.dropped:
            lines.append(
                "dropped (unmapped classes): " + ", ".join(f"{k} {v}" for k, v in self.dropped.most_common())
            )
        return "\n".join(lines)


def _find_split_dirs(source_dir: Path) -> dict[str, Path]:
    """Roboflow exports have train/valid/test folders, sometimes one level deeper."""
    found: dict[str, Path] = {}
    for ann_file in source_dir.rglob(ANNOTATIONS):
        split = ann_file.parent.name.lower()
        if split in SPLITS and split not in found:
            found[split] = ann_file.parent
    return found


def merge(manifest: DatasetManifest, raw_dir: Path | None = None, out_dir: Path | None = None) -> MergeReport:
    raw_dir = raw_dir or manifest.raw_dir()
    out_dir = out_dir or manifest.merged_dir()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    report = MergeReport()
    our_ids = {name: i + 1 for i, name in enumerate(manifest.classes)}
    categories = [{"id": 0, "name": ROOT_CATEGORY, "supercategory": "none"}] + [
        {"id": i, "name": name, "supercategory": ROOT_CATEGORY} for name, i in our_ids.items()
    ]
    merged = {s: {"images": [], "annotations": [], "categories": categories} for s in SPLITS}
    next_image = dict.fromkeys(SPLITS, 0)
    next_ann = dict.fromkeys(SPLITS, 0)

    for source in manifest.sources:
        source_dir = raw_dir / source.name
        if not source_dir.exists():
            log.warning("%s: not downloaded, skipped", source.name)
            continue
        mapping = {k.lower(): v for k, v in source.classes.items()}
        for split, split_dir in _find_split_dirs(source_dir).items():
            data = json.loads((split_dir / ANNOTATIONS).read_text(encoding="utf-8"))
            cat_names = {c["id"]: str(c["name"]) for c in data.get("categories", [])}
            target_dir = out_dir / split
            target_dir.mkdir(parents=True, exist_ok=True)
            image_ids: dict[int, int] = {}
            for image in data.get("images", []):
                src_file = split_dir / Path(image["file_name"]).name
                if not src_file.is_file():
                    continue
                new_name = f"{source.name}__{src_file.name}"
                shutil.copy2(src_file, target_dir / new_name)
                image_ids[image["id"]] = next_image[split]
                merged[split]["images"].append(
                    {
                        "id": next_image[split],
                        "file_name": new_name,
                        "width": image["width"],
                        "height": image["height"],
                    }
                )
                next_image[split] += 1
                report.images[split] += 1
                report.per_source[source.name] += 1
            for ann in data.get("annotations", []):
                if ann.get("image_id") not in image_ids:
                    continue
                name = cat_names.get(ann.get("category_id"), "?")
                ours = mapping.get(name.lower())
                if ours is None:
                    report.dropped[f"{source.name}:{name}"] += 1
                    continue
                x, y, w, h = ann["bbox"]
                merged[split]["annotations"].append(
                    {
                        "id": next_ann[split],
                        "image_id": image_ids[ann["image_id"]],
                        "category_id": our_ids[ours],
                        "bbox": [x, y, w, h],
                        "area": ann.get("area", w * h),
                        "iscrowd": ann.get("iscrowd", 0),
                    }
                )
                next_ann[split] += 1
                report.boxes[ours] += 1

    for split in SPLITS:
        if merged[split]["images"]:
            (out_dir / split / ANNOTATIONS).write_text(json.dumps(merged[split]), encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_attribution(manifest, out_dir)
    (out_dir / "REPORT.txt").write_text(report.format() + "\n", encoding="utf-8")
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
