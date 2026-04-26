
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import TypedDict

DEFAULT_RAW = Path(os.environ.get("KV_DATA_ROOT", "./data")) / "raw"
DEFAULT_INTERIM = Path(os.environ.get("KV_DATA_ROOT", "./data")) / "interim"

class ManifestRow(TypedDict, total=False):
    id: str
    filename: str
    path: str
    duration_sec: float | None
    sample_rate: int
    label: str | None
    split: str
    spk_id: str | None
    gender: str | None
    ext: str
    domain: str | None

def _measure_duration(path: Path) -> float | None:
    try:
        import soundfile as sf

        return float(sf.info(str(path)).duration)
    except Exception:
        return None

def _row_from_csv(
    csv_row,
    raw_dir: Path,
    split: str,
    train_speakers: set[str],
    measure_duration: bool,
) -> ManifestRow:
    filename: str = csv_row["filename"]
    abs_path = (raw_dir / filename).resolve()
    spk_id: str | None = None
    if csv_row.get("spk_id"):
        spk_id = str(csv_row["spk_id"])

    # Domain:
    #   - train rows are inD by definition (they ARE the training speakers).
    #   - val rows are inD if their spk_id appears in train_speakers, else ooD.
    #   - test rows have spk_id unpublished -> domain = None.
    domain: str | None
    if split == "train":
        domain = "inD"
    elif split == "val" and spk_id is not None:
        domain = "inD" if spk_id in train_speakers else "ooD"
    else:
        domain = None

    out: ManifestRow = {
        "id": Path(filename).stem,
        "filename": filename,
        "path": str(abs_path),
        "sample_rate": int(csv_row["samplerate"]),
        "split": split,
        "ext": str(csv_row["ext"]),
        "label": None,
        "spk_id": spk_id,
        "gender": None,
        "duration_sec": None,
        "domain": domain,
    }
    if "transcription" in csv_row and csv_row["transcription"] is not None:
        lab = str(csv_row["transcription"])
        if lab != "nan":
            out["label"] = lab
    if "gender" in csv_row:
        out["gender"] = str(csv_row["gender"]) if csv_row["gender"] else None
    if measure_duration:
        out["duration_sec"] = _measure_duration(abs_path)
    return out

def _collect_train_speakers(raw_dir: Path) -> set[str]:
    import csv

    speakers: set[str] = set()
    train_csv = raw_dir / "train.csv"
    if not train_csv.exists():
        return speakers
    with train_csv.open() as f:
        for row in csv.DictReader(f):
            if row.get("spk_id"):
                speakers.add(row["spk_id"])
    return speakers

def scan_raw(raw_dir: Path, measure_duration: bool = False) -> Iterable[ManifestRow]:
    import csv

    train_speakers = _collect_train_speakers(raw_dir)

    mapping = [
        ("train.csv", "train"),
        ("dev.csv",   "val"),
        ("test.csv",  "test"),
    ]
    for csv_name, split in mapping:
        csv_path = raw_dir / csv_name
        if not csv_path.exists():
            continue
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                yield _row_from_csv(row, raw_dir, split, train_speakers, measure_duration)

def write_manifests(
    raw_dir: Path = DEFAULT_RAW,
    interim_dir: Path = DEFAULT_INTERIM,
    measure_duration: bool = False,
) -> dict[str, Path]:
    interim_dir.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, list[ManifestRow]] = {"train": [], "val": [], "test": []}
    for row in scan_raw(raw_dir, measure_duration=measure_duration):
        buckets[row["split"]].append(row)

    if not any(buckets.values()):
        raise RuntimeError(
            f"No rows found under {raw_dir}. Did you run `make data`?"
        )

    outputs = {
        "train": interim_dir / "train.jsonl",
        "val":   interim_dir / "val.jsonl",
        "test":  interim_dir / "test.jsonl",
    }
    for split, path in outputs.items():
        _write_jsonl(path, buckets[split])
    return outputs

def _write_jsonl(path: Path, rows: Iterable[ManifestRow]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=str(DEFAULT_RAW), type=Path)
    parser.add_argument("--interim", default=str(DEFAULT_INTERIM), type=Path)
    parser.add_argument(
        "--measure-duration",
        action="store_true",
        help="call soundfile.info on every file to record duration_sec",
    )
    args = parser.parse_args(argv)
    out = write_manifests(
        raw_dir=args.raw,
        interim_dir=args.interim,
        measure_duration=args.measure_duration,
    )
    for split, path in out.items():
        n = sum(1 for _ in path.open())
        print(f"[manifest] {split}: {n:>5d} rows -> {path}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
