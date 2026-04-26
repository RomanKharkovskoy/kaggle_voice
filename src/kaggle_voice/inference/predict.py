
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from kaggle_voice.data.dataset import ManifestDataset
from kaggle_voice.models import get_model
from kaggle_voice.utils.logging import ensure_run_dir, get_logger

def _load_cfg(run_dir: Path) -> dict[str, Any]:
    p = run_dir / "config.yaml"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing — was this run created via kv-train?")
    return yaml.safe_load(p.read_text())

def predict(run_dir: Path, manifest: Path, zero_shot: bool = False,
            checkpoint: str = "best",
            decoder: str = "greedy", beam_size: int = 16,
            lm_path: Path | None = None, alpha: float = 0.5,
            beta: float = 0.0,
            enforce_integer_range: bool = False,
            out: Path | None = None) -> Path:
    log = get_logger(ensure_run_dir(run_dir.name, run_dir.parent))
    cfg = _load_cfg(run_dir)

    model = get_model(cfg["model"]["family"], cfg["model"])

    import torch

    if not zero_shot:
        ckpt_dir = run_dir / "checkpoint"
        ckpt_path = ckpt_dir / f"{checkpoint}.pt"
        if ckpt_path.exists():
            sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(sd)
            log.info("loaded checkpoint %s", ckpt_path)
        elif ckpt_dir.exists() and any(ckpt_dir.iterdir()):
            alt = next(ckpt_dir.glob("*.pt"), None)
            if alt:
                sd = torch.load(alt, map_location="cpu", weights_only=True)
                model.load_state_dict(sd)
                log.info("loaded fallback checkpoint %s", alt)
            else:
                log.warning("no .pt in %s; running zero-shot", ckpt_dir)
        else:
            log.warning("no checkpoint at %s; running zero-shot", ckpt_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    lm = None
    if decoder == "beam+lm":
        from kaggle_voice.inference.ctc_decode import load_lm_from_train

        lm_path = lm_path or Path("data/interim/train_words.txt")
        lm = load_lm_from_train(lm_path, n=3)
        log.info("loaded trigram LM from %s (vocab=%d)", lm_path, len(lm.vocab))

    ds = ManifestDataset(
        manifest,
        sample_rate=cfg["data"]["sample_rate"],
        min_duration_sec=0.0,
        max_duration_sec=1e9,
        as_tensor=True,
    )
    out_path = out if out is not None else (run_dir / "preds.jsonl")
    n = 0
    with out_path.open("w") as f:
        for row in ds:
            wav = row["wav"]
            if decoder != "greedy" and hasattr(model, "transcribe"):
                pred = model.transcribe(wav, row["sr"], decoder=decoder,
                                         beam_size=beam_size, lm=lm,
                                         alpha=alpha, beta=beta,
                                         enforce_integer_range=enforce_integer_range)
            else:
                pred = model.transcribe(wav, row["sr"])
            out_row = {
                "id": row["id"],
                "filename": row.get("filename"),
                "prediction": pred,
            }
            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                log.info("predicted %d/%d", n, len(ds))

    log.info("wrote %d predictions to %s", n, out_path)
    return out_path

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--experiments-root", default="./experiments", type=Path)
    parser.add_argument("--manifest", default="./data/interim/test.jsonl", type=Path)
    parser.add_argument("--zero-shot", action="store_true")
    parser.add_argument("--checkpoint", default="best",
                        help="checkpoint name under run_dir/checkpoint/ (best|last|<custom>)")
    parser.add_argument("--decoder", default="greedy",
                        choices=["greedy", "beam", "beam+lm"])
    parser.add_argument("--beam-size", type=int, default=16)
    parser.add_argument("--lm", default=None, type=Path,
                        help="path to train_words.txt-like file (for beam+lm)")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--enforce-integer-range", action="store_true",
                        help="hard-constrain decoder output to integers in "
                             "[1000, 999999] with 4-6 digits and no leading zero")
    parser.add_argument("--out", default=None, type=Path,
                        help="where to write preds.jsonl (default run_dir/preds.jsonl)")
    args = parser.parse_args(argv)

    run_dir = args.experiments_root / args.run_id
    if not run_dir.exists():
        raise SystemExit(f"run dir not found: {run_dir}. Did you run kv-train?")

    predict(run_dir, args.manifest,
            zero_shot=args.zero_shot,
            checkpoint=args.checkpoint,
            decoder=args.decoder,
            beam_size=args.beam_size,
            lm_path=args.lm,
            alpha=args.alpha,
            beta=args.beta,
            enforce_integer_range=args.enforce_integer_range,
            out=args.out)
    return 0

if __name__ == "__main__":
    sys.exit(main())
