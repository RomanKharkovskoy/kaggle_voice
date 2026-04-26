
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .metrics import cer, cer_grouped, harmonic_mean_cer, numeric_accuracy, wer

def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def evaluate_run(run_dir: Path, refs_manifest: Path) -> dict:
    preds_path = run_dir / "preds.jsonl"
    if not preds_path.exists():
        raise FileNotFoundError(f"No preds.jsonl in {run_dir}. Run inference first.")

    preds_by_id = {r["id"]: r["prediction"] for r in _load_jsonl(preds_path)}

    manifest_rows = _load_jsonl(refs_manifest)
    manifest_rows = [r for r in manifest_rows if r.get("label") is not None]

    missing = [r["id"] for r in manifest_rows if r["id"] not in preds_by_id]
    if missing:
        raise RuntimeError(
            f"{len(missing)} manifest rows have no prediction in {preds_path}. "
            f"First missing id: {missing[0]!r}. Fix the inference run, don't score partial."
        )

    preds = [preds_by_id[r["id"]] for r in manifest_rows]
    refs = [r["label"] for r in manifest_rows]
    domains = [r.get("domain") for r in manifest_rows]

    grouped = cer_grouped(preds, refs, domains)
    cer_inD = grouped.get("inD")
    cer_ooD = grouped.get("ooD")

    if cer_inD is not None and cer_ooD is not None:
        final = harmonic_mean_cer(cer_inD, cer_ooD)
    else:
        final = None

    metrics = {
        "n_scored": len(preds),
        "n_scored_inD": sum(1 for d in domains if d == "inD"),
        "n_scored_ooD": sum(1 for d in domains if d == "ooD"),
        "n_scored_unknown_domain": sum(1 for d in domains if d is None),
        "cer_inD": cer_inD,
        "cer_ooD": cer_ooD,
        "harmonic_mean_cer": final,
        "cer_pooled": cer(preds, refs),
        "wer_pooled": wer(preds, refs),
        "numeric_accuracy": numeric_accuracy(preds, refs),
    }

    eval_dir = run_dir / "eval"
    eval_dir.mkdir(exist_ok=True)
    (eval_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    _write_errors_jsonl(eval_dir / "errors.jsonl", manifest_rows, preds, refs)

    summary = _format_summary(run_dir.name, metrics)
    (eval_dir / "SUMMARY.md").write_text(summary)

    return metrics

def _write_errors_jsonl(
    out_path: Path,
    manifest_rows: list[dict],
    preds: list[str],
    refs: list[str],
) -> None:
    import jiwer

    rows = []
    for r, p, ref in zip(manifest_rows, preds, refs):
        c = float(jiwer.cer([ref], [p]))
        if c > 0:
            rows.append({
                "id": r["id"],
                "filename": r.get("filename"),
                "ref": ref,
                "pred": p,
                "cer": c,
                "spk_id": r.get("spk_id"),
                "domain": r.get("domain"),
                "label_len": len(ref),
            })
    rows.sort(key=lambda x: x["cer"], reverse=True)
    with out_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def _fmt_cer(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.4f} ({x*100:.2f}%)"

def _format_summary(run_id: str, m: dict) -> str:
    lines = [
        f"# {run_id} — eval summary",
        "",
        "## Official leaderboard metric",
        f"- **harmonic_mean_cer: {_fmt_cer(m['harmonic_mean_cer'])}**  (lower is better)",
        f"  - cer_inD: {_fmt_cer(m['cer_inD'])}  (n={m['n_scored_inD']})",
        f"  - cer_ooD: {_fmt_cer(m['cer_ooD'])}  (n={m['n_scored_ooD']})",
        "",
        "## Diagnostics (not the leaderboard path)",
        f"- cer_pooled: {_fmt_cer(m['cer_pooled'])}",
        f"- wer_pooled: {_fmt_cer(m['wer_pooled'])}",
        f"- numeric_accuracy: {m['numeric_accuracy']:.4f}",
        "",
        f"n_scored: {m['n_scored']} (unknown domain: {m['n_scored_unknown_domain']})",
    ]
    if m["cer_inD"] is not None and m["cer_ooD"] is not None:
        gap = m["cer_ooD"] - m["cer_inD"]
        lines += [
            "",
            "## inD/ooD gap",
            f"- raw gap (ooD-inD): {gap:+.4f}",
            (
                "- speaker overfitting warning: ooD is worse than inD by"
                f" {gap:.4f}" if gap > 0.02 else "- gap is small (<=0.02)"
            ),
        ]
    return "\n".join(lines) + "\n"

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--experiments-root", default="./experiments", type=Path)
    parser.add_argument("--refs", default="./data/interim/val.jsonl", type=Path)
    parser.add_argument("--preds", default=None, type=Path,
                        help="preds.jsonl path (default run_dir/preds.jsonl)")
    args = parser.parse_args(argv)

    run_dir = args.experiments_root / args.run_id
    if args.preds is not None and args.preds.exists():
        import shutil

        dst = run_dir / "preds.jsonl"
        if args.preds.resolve() != dst.resolve():
            shutil.copy(args.preds, dst)
    metrics = evaluate_run(run_dir, args.refs)
    print(json.dumps(metrics, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
