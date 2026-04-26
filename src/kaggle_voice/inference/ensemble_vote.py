from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

def char_vote(preds: list[str]) -> str:
    ml = max((len(p) for p in preds), default=0)
    out: list[str] = []
    for i in range(ml):
        chars = [p[i] for p in preds if i < len(p)]
        if not chars:
            continue
        c = Counter(chars)
        top, n = c.most_common(1)[0]
        if n >= 2 or len(preds) == 1:
            out.append(top)
        else:
            first = preds[0]
            out.append(first[i] if i < len(first) else top)
    return "".join(out)

def majority_then_char(preds: list[str]) -> str:
    nonempty = [p for p in preds if p]
    if not nonempty:
        return "0"
    c = Counter(nonempty)
    top, n = c.most_common(1)[0]
    if n >= 2:
        return top
    return char_vote(nonempty)

def _load_preds(run_dir: Path, split: str) -> dict[str, dict]:
    path = run_dir / f"preds_{split}.jsonl"
    if not path.exists():
        if split == "test" and (run_dir / "preds.jsonl").exists():
            path = run_dir / "preds.jsonl"
        else:
            raise SystemExit(f"missing {path} — run `make predict-{split}` first")
    return {json.loads(l)["id"]: json.loads(l) for l in path.open()}

def _load_manifest(manifest: Path) -> dict[str, dict]:
    return {json.loads(l)["id"]: json.loads(l) for l in manifest.open()}

def ensemble_vote(run_dirs: list[Path], split: str, out_jsonl: Path,
                  out_csv: Path | None = None,
                  manifest: Path | None = None) -> dict:
    members = [_load_preds(rd, split) for rd in run_dirs]
    ids = list(members[0].keys())
    rows = []
    agree3 = agree2 = no_maj = 0
    manifest_rows: dict[str, dict] = {}
    if manifest is not None:
        manifest_rows = _load_manifest(manifest)

    for tid in ids:
        preds = [m[tid]["prediction"] for m in members if tid in m]
        c = Counter(preds)
        top, n = c.most_common(1)[0]
        winner = top if n >= 2 else char_vote(preds)
        if not winner or not winner.isdigit():
            winner = "0"
        if n == len(members):
            agree3 += 1
        elif n >= 2:
            agree2 += 1
        else:
            no_maj += 1
        rows.append({
            "id": tid,
            "filename": members[0][tid].get("filename"),
            "prediction": winner,
        })

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[ensemble_vote] wrote {len(rows)} to {out_jsonl}")
    print(f"[ensemble_vote] all-agree={agree3}  majority={agree2}  no-majority={no_maj}")

    if out_csv is not None and split == "test":
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["filename", "transcription"])
            for r in rows:
                fn = r["filename"]
                if fn is None and manifest_rows:
                    fn = manifest_rows[r["id"]]["filename"]
                w.writerow([fn, r["prediction"]])
        print(f"[ensemble_vote] wrote Kaggle CSV to {out_csv}")

    return {"n": len(rows), "all_agree": agree3, "majority": agree2,
            "no_majority": no_maj}

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-ids", nargs="+", required=True)
    parser.add_argument("--experiments-root", default="./experiments", type=Path)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--out-jsonl", default=None, type=Path)
    parser.add_argument("--out", default=None, type=Path,
                        help="Kaggle submission CSV path (test split only)")
    parser.add_argument("--manifest", default=None, type=Path,
                        help="manifest for filename lookups if preds lack them")
    args = parser.parse_args(argv)

    run_dirs = [args.experiments_root / rid for rid in args.run_ids]
    out_jsonl = args.out_jsonl or Path(f"/tmp/ensemble_{args.split}.jsonl")

    if args.manifest is None:
        args.manifest = Path(f"data/interim/{args.split}.jsonl")

    ensemble_vote(run_dirs, args.split, out_jsonl,
                  out_csv=args.out, manifest=args.manifest)
    return 0

if __name__ == "__main__":
    sys.exit(main())
