from __future__ import annotations

import json
import logging
import os
import platform
import socket
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

def _git_sha(cwd: str | os.PathLike[str] = ".") -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(cwd), stderr=subprocess.DEVNULL
        ).decode().strip()
        dirty = (
            subprocess.call(
                ["git", "diff", "--quiet"], cwd=str(cwd), stderr=subprocess.DEVNULL
            )
            != 0
        )
        return sha, dirty
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", False

def ensure_run_dir(run_id: str, output_root: str | os.PathLike[str] = "./experiments") -> Path:
    run_dir = Path(output_root) / run_id
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    return run_dir

def get_logger(run_dir: Path, name: str = "kaggle_voice", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    # Clear old handlers so re-entry from the same process doesn't duplicate lines.
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(run_dir / "logs" / "train.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.propagate = False
    return logger

def write_meta(
    run_dir: Path,
    *,
    cli: list[str] | None = None,
    cfg: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    sha, dirty = _git_sha()
    try:
        import torch

        torch_version = torch.__version__
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        torch_version = "n/a"
        gpu = "unknown"
    try:
        import transformers

        tfx = transformers.__version__
    except ImportError:
        tfx = "n/a"

    meta = {
        "run_id": run_dir.name,
        "created_at": datetime.now(UTC).isoformat(),
        "git_sha": sha,
        "git_dirty": dirty,
        "host": socket.gethostname(),
        "gpu": gpu,
        "python": platform.python_version(),
        "torch": torch_version,
        "transformers": tfx,
        "cli": " ".join(cli) if cli else None,
        "cfg": cfg,
    }
    if extra:
        meta.update(extra)

    out = run_dir / "meta.json"
    out.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return out
