
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_COMPETITION = "asr-2026-spoken-numbers-recognition-challenge"

def build_submission(
    run_dir: Path,
    sample_csv: Path | None,
    out_path: Path,
    test_manifest: Path | None = None,
) -> Path:
    import pandas as pd

    preds_path = run_dir / "preds.jsonl"
    if not preds_path.exists():
        raise FileNotFoundError(f"No preds.jsonl in {run_dir}. Run kv-predict first.")

    rows = [
        json.loads(line)
        for line in preds_path.read_text().splitlines()
        if line.strip()
    ]
    pred_by_filename: dict[str, str] = {}
    pred_by_id: dict[str, str] = {}
    for r in rows:
        pred = r["prediction"]
        if r.get("filename"):
            pred_by_filename[r["filename"]] = pred
        if r.get("id"):
            pred_by_id[r["id"]] = pred

    if sample_csv and sample_csv.exists():
        sample = pd.read_csv(sample_csv)
        filename_col = sample.columns[0]
        label_col = sample.columns[1]
    else:
        filename_col, label_col = "filename", "transcription"
        sample = None

    driver_filenames: list[str]
    if test_manifest and test_manifest.exists():
        manifest_rows = [
            json.loads(line)
            for line in test_manifest.read_text().splitlines()
            if line.strip()
        ]
        driver_filenames = [r["filename"] for r in manifest_rows if r.get("filename")]
    elif sample is not None:
        driver_filenames = sample[filename_col].tolist()
    else:
        driver_filenames = list(pred_by_filename)

    def _lookup(fn: str) -> str | None:
        if fn in pred_by_filename:
            return pred_by_filename[fn]
        stem = Path(fn).stem
        return pred_by_id.get(stem)

    preds_for_rows = [_lookup(fn) for fn in driver_filenames]
    missing = [fn for fn, p in zip(driver_filenames, preds_for_rows) if p is None]
    if missing:
        raise RuntimeError(
            f"{len(missing)} files have no prediction (first: {missing[0]!r}). "
            "Re-run kv-predict over the test manifest."
        )

    df = pd.DataFrame({
        filename_col: driver_filenames,
        label_col: pd.Series([str(p).strip() for p in preds_for_rows], dtype="string")
    })

    if not df[label_col].str.fullmatch(r"\d+").all():
        bad = df.loc[~df[label_col].str.fullmatch(r"\d+"), [filename_col, label_col]]
        raise RuntimeError(
            f"{len(bad)} predictions are not digit-only strings; first: "
            f"{bad.iloc[0].to_dict()}. Competition format is digit-only "
            "(no spaces, no words, no leading zeros)."
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[submit] wrote {out_path} ({len(df)} rows)")
    return out_path

def upload(csv_path: Path, competition: str, message: str) -> None:
    cmd = ["kaggle", "competitions", "submit", "-c", competition, "-f", str(csv_path), "-m", message]
    print("[submit] $", " ".join(cmd))
    subprocess.check_call(cmd)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--experiments-root", default="./experiments", type=Path)
    parser.add_argument("--sample", default="./data/raw/sample_submission.csv", type=Path)
    parser.add_argument("--test-manifest", default="./data/interim/test.jsonl", type=Path,
                        help="authoritative list of test filenames to cover")
    parser.add_argument("--out-dir", default="./submissions", type=Path)
    parser.add_argument("--competition", default=DEFAULT_COMPETITION)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--message", default=None, help="Submission message (defaults to run-id)")
    args = parser.parse_args(argv)

    run_dir = args.experiments_root / args.run_id
    out_path = args.out_dir / f"{args.run_id}.csv"
    build_submission(run_dir, args.sample, out_path, test_manifest=args.test_manifest)

    if args.upload:
        msg = args.message or args.run_id
        upload(out_path, args.competition, msg)
    return 0

if __name__ == "__main__":
    sys.exit(main())
