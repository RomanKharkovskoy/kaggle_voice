from __future__ import annotations

import collections
import math
from collections.abc import Iterable
from pathlib import Path

import numpy as np

def greedy_decode(
    log_probs: np.ndarray,
    id2ch: dict[int, str],
    blank_id: int = 0,
    length: int | None = None,
) -> str:
    ids = log_probs.argmax(axis=-1)
    if length is not None:
        ids = ids[:length]
    out: list[str] = []
    prev = -1
    for i in ids:
        i = int(i)
        if i != prev and i != blank_id:
            out.append(id2ch[i])
        prev = i
    return "".join(out)


def beam_decode(
    log_probs: np.ndarray,
    id2ch: dict[int, str],
    blank_id: int = 0,
    beam_size: int = 16,
    length: int | None = None,
) -> list[tuple[str, float]]:
    T = log_probs.shape[0] if length is None else length

    beams: dict[str, tuple[float, float]] = {"": (0.0, -math.inf)}

    for t in range(T):
        lp_t = log_probs[t]
        new_beams: dict[str, list[float]] = collections.defaultdict(lambda: [-math.inf, -math.inf])

        for prefix, (lp_b, lp_nb) in beams.items():
            last_ch = prefix[-1] if prefix else ""
            for c, lpc in enumerate(lp_t):
                lpc = float(lpc)
                if c == blank_id:
                    cur = new_beams[prefix]
                    cur[0] = _logaddexp(cur[0], _logaddexp(lp_b, lp_nb) + lpc)
                    new_beams[prefix] = cur
                else:
                    ch = id2ch[c]
                    if ch == last_ch:
                        new_pref = prefix + ch
                        cur2 = new_beams[new_pref]
                        cur2[1] = _logaddexp(cur2[1], lp_b + lpc)
                        new_beams[new_pref] = cur2
                        cur = new_beams[prefix]
                        cur[1] = _logaddexp(cur[1], lp_nb + lpc)
                        new_beams[prefix] = cur
                    else:
                        new_pref = prefix + ch
                        cur2 = new_beams[new_pref]
                        total_prev = _logaddexp(lp_b, lp_nb)
                        cur2[1] = _logaddexp(cur2[1], total_prev + lpc)
                        new_beams[new_pref] = cur2

        ranked = sorted(
            ((_logaddexp(b, nb), k) for k, (b, nb) in new_beams.items()),
            reverse=True,
        )[:beam_size]
        beams = {k: (new_beams[k][0], new_beams[k][1]) for _, k in ranked}

    result = [(k, _logaddexp(b, nb)) for k, (b, nb) in beams.items()]
    return sorted(result, key=lambda x: x[1], reverse=True)

def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


class RussianNumericsLM:

    def __init__(self, n: int = 2, smoothing: float = 1e-3) -> None:
        self.n = max(1, n)
        self.smoothing = smoothing
        self._grams: list[collections.Counter[tuple[str, ...]]] = [
            collections.Counter() for _ in range(self.n + 1)
        ]
        self.vocab: set[str] = set()
        self._total_tokens = 0

    def fit(self, sentences: Iterable[str]) -> RussianNumericsLM:
        for s in sentences:
            toks = ["<s>"] + s.split() + ["</s>"]
            for i in range(len(toks)):
                for k in range(1, self.n + 1):
                    if i + k <= len(toks):
                        self._grams[k][tuple(toks[i : i + k])] += 1
                self.vocab.add(toks[i])
                self._total_tokens += 1
        return self

    def log_prob_word(self, prev: tuple[str, ...], word: str) -> float:
        backoff_penalty = math.log(0.4)
        for k in range(self.n, 0, -1):
            ctx = tuple(prev[-(k - 1):]) if k > 1 else ()
            num = self._grams[k].get(ctx + (word,), 0) + self.smoothing
            den = (
                sum(self._grams[k][ctx + (w,)] for w in self.vocab)
                + self.smoothing * max(1, len(self.vocab))
            ) if k > 1 else (sum(self._grams[1].values()) + self.smoothing * len(self.vocab))
            if num > self.smoothing:
                return math.log(num / den)
        return math.log(self.smoothing / max(1, self._total_tokens)) + backoff_penalty

    def log_prob_sequence(self, tokens: list[str]) -> float:
        toks = ["<s>"] + tokens + ["</s>"]
        lp = 0.0
        for i in range(1, len(toks)):
            prev = tuple(toks[max(0, i - (self.n - 1)) : i])
            lp += self.log_prob_word(prev, toks[i])
        return lp

def load_lm_from_train(
    train_words_path: str | Path = "data/interim/train_words.txt",
    n: int = 3,
) -> RussianNumericsLM:
    p = Path(train_words_path)
    sentences = [line for line in p.read_text().splitlines() if line.strip()]
    return RussianNumericsLM(n=n).fit(sentences)


def rescore_with_lm(
    hypotheses: list[tuple[str, float]],
    lm: RussianNumericsLM,
    alpha: float = 0.5,
    beta: float = 0.0,
    top: int = 1,
    snap_vocab: bool = False,
    enforce_integer_range: bool = False,
    integer_range: tuple[int, int] = (1000, 999999),
    allowed_lengths: tuple[int, ...] = (4, 5, 6),
) -> list[tuple[str, float, float]]:
    from kaggle_voice.data.numword_ru import russian_to_digits

    rescored: list[tuple[str, float, float]] = []
    vocab_words = {w for w in lm.vocab if w not in ("<s>", "</s>")} if snap_vocab else None

    for prefix, am_lp in hypotheses:
        words = [w for w in prefix.split() if w]
        if snap_vocab and vocab_words:
            words = [_snap(w, vocab_words) for w in words]
            prefix = " ".join(words)
        lm_lp = lm.log_prob_sequence(words) if words else -1e9
        final = am_lp + alpha * lm_lp + beta * len(words)
        rescored.append((prefix, final, lm_lp))
    rescored.sort(key=lambda x: x[1], reverse=True)

    if not enforce_integer_range:
        return rescored[:top]

    lo, hi = integer_range
    allowed = set(allowed_lengths)

    def _valid_int(s: str | None) -> bool:
        if not s:
            return False
        if not s.isdigit():
            return False
        if s[0] == "0":
            return False
        if len(s) not in allowed:
            return False
        try:
            n = int(s)
        except ValueError:
            return False
        return lo <= n <= hi

    kept: list[tuple[str, float, float, str]] = []
    for prefix, score, lm_lp in rescored:
        digits = russian_to_digits(prefix) or ""
        if _valid_int(digits):
            kept.append((prefix, score, lm_lp, digits))
            if len(kept) >= top:
                break

    if kept:
        return kept

    if not rescored:
        return []
    prefix, score, lm_lp = rescored[0]
    raw = russian_to_digits(prefix) or ""
    digits_only = "".join(c for c in raw if c.isdigit())
    digits_only = digits_only.lstrip("0")
    if digits_only and len(digits_only) in allowed:
        n = int(digits_only)
        n = max(lo, min(hi, n))
        digits = str(n)
    elif digits_only:
        if len(digits_only) > 6:
            digits = digits_only[:6]
        elif len(digits_only) < 4:
            digits = (digits_only + digits_only[-1] * 4)[:4]
        else:
            digits = digits_only
        digits = str(max(lo, min(hi, int(digits))))
    else:
        digits = str(lo)
    n = max(lo, min(hi, int(digits)))
    digits = str(n)
    return [(prefix, score, lm_lp, digits)]

def _snap(word: str, vocab_words: set[str]) -> str:
    if word in vocab_words:
        return word
    best = None
    best_d = 10**9
    for v in vocab_words:
        d = _edit_distance(word, v)
        if d < best_d:
            best_d = d
            best = v
    return best or word

def _edit_distance(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]
