"""Dataset tooling: manifest, merge with class mapping, safe extraction. No network."""

import json
import zipfile
from pathlib import Path

import pytest

from app.config import ROOT_DIR
from app.training import datasets as ds


def write_export(
    root: Path, split: str, categories: dict[int, str], boxes: list[tuple[int, int]], n_images: int = 2
):
    """A Roboflow-style COCO export split: images + _annotations.coco.json."""
    split_dir = root / split
    split_dir.mkdir(parents=True)
    images = []
    for i in range(n_images):
        (split_dir / f"img{i}.jpg").write_bytes(b"\xff\xd8fake")
        images.append({"id": i, "file_name": f"img{i}.jpg", "width": 640, "height": 480})
    cats = [{"id": cid, "name": name, "supercategory": "none"} for cid, name in categories.items()]
    anns = [
        {"id": k, "image_id": img, "category_id": cat, "bbox": [10, 10, 50, 80], "area": 4000, "iscrowd": 0}
        for k, (img, cat) in enumerate(boxes)
    ]
    (split_dir / ds.ANNOTATIONS).write_text(
        json.dumps({"images": images, "annotations": anns, "categories": cats})
    )


def manifest(tmp_path: Path) -> ds.DatasetManifest:
    return ds.DatasetManifest(
        classes=["guest", "staff", "table_dirty"],
        out_dir=tmp_path,
        sources=[
            ds.SourceDataset(
                name="a",
                workspace="w",
                project="pa",
                license="CC BY 4.0",
                url="https://x/a",
                classes={"Customer": "guest", "Staff": "staff"},
            ),
            ds.SourceDataset(
                name="b",
                workspace="w2",
                project="pb",
                license="CC BY 4.0",
                url="https://x/b",
                classes={"waiter": "staff", "dirty_table": "table_dirty"},
            ),
        ],
    )


def test_repository_manifest_is_valid():
    m = ds.load_manifest(ROOT_DIR / "configs" / "datasets.yaml")
    assert m.classes == ["guest", "staff", "table_dirty"]
    assert {s.name for s in m.sources} >= {"senus", "restaurant-staff-customer"}
    assert all("CC BY" in s.license for s in m.sources)
    assert m.tasks["table_dirty"].classes == ["table_dirty"]


def test_manifest_rejects_mapping_to_unknown_class(tmp_path: Path):
    path = tmp_path / "m.yaml"
    source = "{name: a, workspace: w, project: p, license: x, url: u, classes: {c: staff}}"
    path.write_text(f"classes: [guest]\nsources:\n  - {source}\n")
    with pytest.raises(ValueError, match="unknown classes"):
        ds.load_manifest(path)


def test_merge_maps_classes_prefixes_files_and_reports_drops(tmp_path: Path):
    m = manifest(tmp_path)
    raw = m.raw_dir()
    write_export(raw / "a", "train", {0: "people", 1: "Customer", 2: "Staff"}, [(0, 1), (0, 2), (1, 1)])
    write_export(raw / "a", "valid", {0: "people", 1: "Customer", 2: "Staff"}, [(0, 2)], n_images=1)
    # Source b is nested one level deeper and has a class we do not map.
    write_export(
        raw / "b" / "export", "train", {1: "waiter", 2: "dirty_table", 3: "chair"}, [(0, 1), (0, 2), (1, 3)]
    )

    report = ds.merge(m)
    out = m.merged_dir()
    train = json.loads((out / "train" / ds.ANNOTATIONS).read_text())
    names = {c["id"]: c["name"] for c in train["categories"]}
    assert names == {0: "objects", 1: "guest", 2: "staff", 3: "table_dirty"}
    assert {c["supercategory"] for c in train["categories"] if c["id"]} == {"objects"}
    assert len(train["images"]) == 4 and report.images["train"] == 4 and report.images["valid"] == 1
    assert {i["file_name"] for i in train["images"]} == {
        "a__img0.jpg",
        "a__img1.jpg",
        "b__img0.jpg",
        "b__img1.jpg",
    }
    assert all((out / "train" / i["file_name"]).exists() for i in train["images"])
    assert report.boxes == {"guest": 2, "staff": 3, "table_dirty": 1}
    assert report.dropped == {"b:chair": 1}
    assert "CC BY 4.0" in (out / "ATTRIBUTION.md").read_text()
    assert (out / "REPORT.txt").exists()


def test_safe_extract_blocks_zip_slip(tmp_path: Path):
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../outside.txt", "x")
    with pytest.raises(RuntimeError, match="unsafe path"):
        ds.safe_extract(evil, tmp_path / "dest")
    assert not (tmp_path / "outside.txt").exists()


def test_latest_version_and_key_redaction(monkeypatch: pytest.MonkeyPatch):
    source = ds.SourceDataset(name="a", workspace="w", project="p", license="x", url="u", classes={})
    monkeypatch.setattr(ds, "_get_json", lambda path, key: {"versions": [{"id": "w/p/2"}, {"id": "w/p/7"}]})
    assert ds.latest_version(source, "k") == 7
    assert ds._redact("https://api/x?api_key=SECRET&b=1") == "https://api/x?api_key=***&b=1"


def test_missing_api_key_explains_what_to_do(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    monkeypatch.setattr(ds, "ROOT_DIR", tmp_path)  # no .env there
    with pytest.raises(RuntimeError, match="ROBOFLOW_API_KEY"):
        ds.api_key()


def task_manifest(tmp_path: Path) -> ds.DatasetManifest:
    m = manifest(tmp_path)
    task = ds.TrainingTask(
        classes=["table_dirty"],
        exclude=["^skip_"],
        group_by=r"day(\d)",
        valid_fraction=0.25,
        test_fraction=0.25,
    )
    return m.model_copy(update={"sources": m.sources[1:], "tasks": {"table_dirty": task}})


def write_named(split_dir: Path, names: list[str], boxes: dict[str, list[int]]) -> None:
    """Export split with given file names; boxes: file name -> category ids (1 waiter, 2 dirty_table)."""
    split_dir.mkdir(parents=True)
    images, anns = [], []
    for i, name in enumerate(names):
        (split_dir / name).write_bytes(b"\xff\xd8fake")
        images.append({"id": i, "file_name": name, "width": 640, "height": 640})
        for cat in boxes.get(name, []):
            anns.append({"id": len(anns), "image_id": i, "category_id": cat, "bbox": [1, 2, 30, 40]})
    cats = [{"id": 1, "name": "waiter"}, {"id": 2, "name": "dirty_table"}]
    (split_dir / ds.ANNOTATIONS).write_text(
        json.dumps({"images": images, "annotations": anns, "categories": cats})
    )


def test_build_task_filters_classes_excludes_and_resplits_by_group(tmp_path: Path):
    m = task_manifest(tmp_path)
    src = m.raw_dir() / "b"
    # 4 days x 2 frames; day1 frame "a" also has a Roboflow-augmented copy. Original splits are mixed.
    write_named(
        src / "train",
        ["day1_a.rf.x1.jpg", "day1_a.rf.x2.jpg", "day2_a.rf.y.jpg", "day3_a.rf.z.jpg", "skip_1.rf.q.jpg"],
        {"day1_a.rf.x1.jpg": [2], "day1_a.rf.x2.jpg": [2], "day2_a.rf.y.jpg": [1, 2], "skip_1.rf.q.jpg": [2]},
    )
    write_named(
        src / "valid",
        ["day1_b.rf.k.jpg", "day2_b.rf.l.jpg", "day4_a.rf.m.jpg", "day4_b.rf.n.jpg"],
        {"day4_a.rf.m.jpg": [2]},
    )
    write_named(src / "test", ["day3_b.rf.p.jpg"], {"day3_b.rf.p.jpg": [2]})

    report = ds.build_task(m, "table_dirty")
    out = m.task_dir("table_dirty")
    assert out == tmp_path / "table_dirty"
    names = {}
    for split in ds.SPLITS:
        coco = json.loads((out / split / ds.ANNOTATIONS).read_text())
        assert [c["name"] for c in coco["categories"]] == ["objects", "table_dirty"]
        assert {a["category_id"] for a in coco["annotations"]} <= {1}
        names[split] = {i["file_name"].split("__", 1)[1].split(".rf.")[0] for i in coco["images"]}
    # Each day sits in exactly one split; the excluded file is gone; waiter boxes are not kept.
    days = {s: {n.split("_")[0] for n in v} for s, v in names.items()}
    assert sorted(d for v in days.values() for d in v) == ["day1", "day2", "day3", "day4"]
    assert all(len(v) == 1 for s, v in days.items() if s != "train")
    assert not any("skip" in n for v in names.values() for n in v)
    assert report.excluded == 1
    assert report.boxes == {"table_dirty": 5 if "day1" in days["train"] else 4}
    assert sum(report.negatives.values()) == 4  # day1_b, day2_b, day3_a, day4_b
    # The augmented copy appears twice only if day1 went to train.
    assert report.duplicates == (0 if "day1" in days["train"] else 1)
    assert report.images["train"] + report.images["valid"] + report.images["test"] == 9 - report.duplicates
    assert "test groups" in (out / "REPORT.txt").read_text()


def test_build_task_rejects_unknown_task(tmp_path: Path):
    with pytest.raises(ValueError, match="unknown task"):
        ds.build_task(task_manifest(tmp_path), "nope")


def test_manifest_rejects_bad_task(tmp_path: Path):
    path = tmp_path / "m.yaml"
    source = "{name: a, workspace: w, project: p, license: x, url: u, classes: {c: guest}}"
    path.write_text(f"classes: [guest]\nsources:\n  - {source}\ntasks:\n  t: {{classes: [staff]}}\n")
    with pytest.raises(ValueError, match="unknown classes"):
        ds.load_manifest(path)
    path.write_text(
        f"classes: [guest]\nsources:\n  - {source}\ntasks:\n"
        "  t: {classes: [guest], valid_fraction: 0.6, test_fraction: 0.5}\n"
    )
    with pytest.raises(ValueError, match="must be < 1"):
        ds.load_manifest(path)
