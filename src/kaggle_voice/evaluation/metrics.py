
from __future__ import annotations

import re
from collections.abc import Iterable

_WORD_TO_INT: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "thousand": 1_000, "million": 1_000_000,
}

_FILLERS: set[str] = {"and"}

def _normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s-]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def words_to_number(text: str) -> int | None:
    norm = _normalize(text).replace("-", " ")
    if not norm:
        return None

    tokens = [t for t in norm.split() if t not in _FILLERS]
    if not tokens:
        return None

    if not all(t in _WORD_TO_INT or t.isdigit() for t in tokens):
        return None

    if all(t.isdigit() for t in tokens):
        try:
            return int("".join(tokens))
        except ValueError:
            return None

    total = 0
    current = 0
    for t in tokens:
        if t.isdigit():
            current += int(t)
            continue
        v = _WORD_TO_INT[t]
        if v == 100:
            current = max(current, 1) * 100
        elif v in (1_000, 1_000_000):
            current = max(current, 1) * v
            total += current
            current = 0
        else:
            current += v
    return total + current

def text_to_digits(text: str) -> str | None:
    n = words_to_number(text)
    return None if n is None else str(n)

def numeric_accuracy(preds: Iterable[str], refs: Iterable[str]) -> float:
    preds_l = list(preds)
    refs_l = list(refs)
    if not preds_l:
        return 0.0
    assert len(preds_l) == len(refs_l), "preds and refs must be same length"
    hits = 0
    for p, r in zip(preds_l, refs_l):
        pn = words_to_number(p)
        rn = words_to_number(r)
        if pn is not None and rn is not None and pn == rn:
            hits += 1
    return hits / len(preds_l)

def wer(preds: Iterable[str], refs: Iterable[str]) -> float:
    import jiwer

    preds_l, refs_l = list(preds), list(refs)
    if not preds_l:
        return 0.0
    return float(jiwer.wer(refs_l, preds_l))

def cer(preds: Iterable[str], refs: Iterable[str]) -> float:
    import jiwer

    preds_l, refs_l = list(preds), list(refs)
    if not preds_l:
        return 0.0
    return float(jiwer.cer(refs_l, preds_l))

def cer_grouped(
    preds: Iterable[str],
    refs: Iterable[str],
    groups: Iterable[str | None],
) -> dict[str, float]:
    preds_l = list(preds)
    refs_l = list(refs)
    groups_l = list(groups)
    assert len(preds_l) == len(refs_l) == len(groups_l), (
        "preds, refs, and groups must be parallel"
    )
    buckets: dict[str, tuple[list[str], list[str]]] = {}
    for p, r, g in zip(preds_l, refs_l, groups_l):
        if g is None:
            continue
        pp, rr = buckets.setdefault(g, ([], []))
        pp.append(p)
        rr.append(r)
    return {g: cer(pp, rr) for g, (pp, rr) in buckets.items()}

def harmonic_mean_cer(cer_a: float, cer_b: float) -> float:
    denom = cer_a + cer_b
    if denom == 0.0:
        return 0.0
    return 2.0 * cer_a * cer_b / denom
