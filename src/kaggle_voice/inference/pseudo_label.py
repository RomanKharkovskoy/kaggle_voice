from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

def _load_model(run_dir: Path, device: str):
    import torch
    from kaggle_voice.models import get_model

    cfg_p = run_dir / "config.yaml"
    cfg = yaml.safe_load(cfg_p.read_text())
    model = get_model(cfg["model"]["family"], cfg["model"])
    sd = torch.load(run_dir / "checkpoint" / "best.pt",
                    map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.to(device)
    assert model.model is not None
    model.model.eval()
    return model, cfg

def pseudo_label(run_dir: Path, test_manifest: Path, train_manifest: Path,
                 out: Path, decoder: str = "beam+lm",
                 beam_size: int = 16, alpha: float = 0.5, beta: float = 0.0,
                 min_len: int = 4, max_len: int = 6,
                 vad_trim: bool = True) -> dict:
    import torch

    from kaggle_voice.data.dataset import ManifestDataset
    from kaggle_voice.inference.ctc_decode import load_lm_from_train

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = _load_model(run_dir, device)

    lm = None
    if decoder == "beam+lm":
        lm = load_lm_from_train(Path("data/interim/train_words.txt"), n=3)

    sr = int(cfg["data"]["sample_rate"])
    ds = ManifestDataset(test_manifest, sample_rate=sr,
                         min_duration_sec=0.0, max_duration_sec=1e9,
                         as_tensor=True)

    test_rows: dict[str, dict] = {}
    with test_manifest.open() as f:
        for line in f:
            r = json.loads(line)
            test_rows[r["id"]] = r

    kept = 0
    dropped_empty = 0
    dropped_range = 0
    pseudo_rows: list[dict] = []

    for i, row in enumerate(ds):
        wav = row["wav"]

        with torch.no_grad():
            pred = model.transcribe(wav, row["sr"],
                                    decoder=decoder, beam_size=beam_size,
                                    lm=lm, alpha=alpha, beta=beta)

        if not pred or pred == "0":
            dropped_empty += 1
            continue
        if not (pred.isdigit() and min_len <= len(pred) <= max_len):
            dropped_range += 1
            continue

        meta = test_rows[row["id"]]
        pseudo_rows.append({
            "id": f"pseudo_{row['id']}",
            "filename": meta["filename"],
            "path": meta["path"],
            "sample_rate": meta["sample_rate"],
            "split": "train",
            "ext": meta["ext"],
            "label": pred,
            "spk_id": "pseudo",
            "gender": None,
            "duration_sec": meta.get("duration_sec"),
            "domain": "pseudo",
        })
        kept += 1
        if (i + 1) % 100 == 0:
            print(f"[pseudo] {i+1}/{len(ds)}  kept={kept} drop_empty={dropped_empty} drop_range={dropped_range}",
                  flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    n_train_orig = 0
    with out.open("w") as fout:
        with train_manifest.open() as fin:
            for line in fin:
                fout.write(line)
                n_train_orig += 1
        for r in pseudo_rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "train_orig": n_train_orig,
        "test_total": len(ds),
        "pseudo_kept": kept,
        "dropped_empty": dropped_empty,
        "dropped_range": dropped_range,
        "manifest_rows": n_train_orig + kept,
        "out": str(out),
    }
    print(f"[pseudo] {json.dumps(stats, indent=2)}", flush=True)
    return stats

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--experiments-root", default="./experiments", type=Path)
    parser.add_argument("--test-manifest", default=Path("data/interim/test.jsonl"),
                        type=Path)
    parser.add_argument("--train-manifest", default=Path("data/interim/train.jsonl"),
                        type=Path)
    parser.add_argument("--out", default=Path("data/interim/train_plus_pseudo.jsonl"),
                        type=Path)
    parser.add_argument("--decoder", default="beam+lm",
                        choices=["greedy", "beam", "beam+lm"])
    parser.add_argument("--beam-size", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--min-len", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=6)
    parser.add_argument("--no-vad-trim", action="store_true")
    args = parser.parse_args(argv)

    run_dir = args.experiments_root / args.run_id
    if not (run_dir / "checkpoint" / "best.pt").exists():
        raise SystemExit(f"missing best.pt at {run_dir}")

    pseudo_label(run_dir, args.test_manifest, args.train_manifest,
                 args.out, decoder=args.decoder, beam_size=args.beam_size,
                 alpha=args.alpha, beta=args.beta,
                 min_len=args.min_len, max_len=args.max_len,
                 vad_trim=not args.no_vad_trim)
    return 0

if __name__ == "__main__":
    sys.exit(main())
