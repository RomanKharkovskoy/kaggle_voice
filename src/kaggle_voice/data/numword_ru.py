
from __future__ import annotations

from functools import cache

ALPHABET: tuple[str, ...] = (
    " ",
    "а", "в", "д", "е", "и", "к", "м", "н", "о", "п",
    "р", "с", "т", "ц", "ч", "ш", "ы", "ь", "я",
)

CTC_BLANK = "<blank>"

@cache
def digits_to_russian(s: str | int) -> str:
    from num2words import num2words

    if isinstance(s, int):
        n = s
    else:
        s = str(s).strip()
        if not s.isdigit():
            raise ValueError(f"expected digit-only string, got {s!r}")
        n = int(s)
    if n < 0:
        raise ValueError(f"negative labels not supported: {n}")
    return num2words(n, lang="ru")

_WORD_TO_VALUE: dict[str, int] = {
    "ноль": 0,
    "один": 1, "одна": 1, "одну": 1, "одно": 1,
    "два": 2, "две": 2,
    "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7,
    "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
    "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16,
    "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400,
    "пятьсот": 500, "шестьсот": 600, "семьсот": 700,
    "восемьсот": 800, "девятьсот": 900,
}
_MULTIPLIER: dict[str, int] = {
    "тысяча": 1_000, "тысячи": 1_000, "тысяч": 1_000, "тысячу": 1_000,
    "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000,
}

def russian_to_digits(text: str) -> str | None:
    tokens = [t for t in text.lower().split() if t]
    if not tokens:
        return None
    total = 0
    current = 0
    for tok in tokens:
        if tok in _WORD_TO_VALUE:
            v = _WORD_TO_VALUE[tok]
            if v == 100:
                current = max(current, 1) * 100
            else:
                current += v
        elif tok in _MULTIPLIER:
            m = _MULTIPLIER[tok]
            total += max(current, 1) * m
            current = 0
        else:
            return None
    total += current
    return str(total)

def alphabet() -> list[str]:
    return list(ALPHABET)

def vocab(with_blank: bool = True) -> list[str]:
    if with_blank:
        return [CTC_BLANK, *ALPHABET]
    return list(ALPHABET)

# --- stable char <-> int mapping (useful for the CTC head / dataset) --------

def char_to_id(with_blank: bool = True) -> dict[str, int]:
    v = vocab(with_blank=with_blank)
    return {c: i for i, c in enumerate(v)}

def id_to_char(with_blank: bool = True) -> dict[int, str]:
    v = vocab(with_blank=with_blank)
    return dict(enumerate(v))

def encode_label(digits: str | int, with_blank: bool = True) -> list[int]:
    word = digits_to_russian(digits)
    ch2id = char_to_id(with_blank=with_blank)
    return [ch2id[c] for c in word]
