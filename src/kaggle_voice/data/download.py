
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

DEFAULT_COMPETITION = os.environ.get(
    "KAGGLE_COMPETITION", "asr-2026-spoken-numbers-recognition-challenge"
)
DEFAULT_DEST = Path(os.environ.get("KV_DATA_ROOT", "./data")) / "raw"

def download(competition: str, dest: Path, force: bool = False) -> None:
    dest.mkdir(parents=True, exist_ok=True)

    marker = dest / ".downloaded"
    if marker.exists() and not force:
        print(f"[kv-download] Data already present at {dest} (use --force to redownload).")
        return

    cmd = ["kaggle", "competitions", "download", "-c", competition, "-p", str(dest)]
    if force:
        cmd.append("--force")
    print("[kv-download] $", " ".join(cmd))
    subprocess.check_call(cmd)

    for z in dest.glob("*.zip"):
        print(f"[kv-download] unpacking {z.name}")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)
        z.unlink()

    marker.touch()
    print(f"[kv-download] done. Files in {dest}:")
    for p in sorted(dest.iterdir()):
        print(f"   {p.name}")

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition", default=DEFAULT_COMPETITION)
    parser.add_argument("--dest", default=str(DEFAULT_DEST), type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    download(args.competition, args.dest, force=args.force)
    return 0

if __name__ == "__main__":
    sys.exit(main())
