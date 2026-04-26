
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

TARGET_SR = 16_000

def load_wav(
    path: str | os.PathLike[str],
    target_sr: int = TARGET_SR,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    import soundfile as sf

    p = Path(path)
    try:
        wav, sr = sf.read(str(p), dtype="float32", always_2d=False)
    except Exception:
        import librosa

        wav, sr = librosa.load(str(p), sr=None, mono=mono)
        wav = wav.astype(np.float32)

    if wav.ndim == 2 and mono:
        wav = wav.mean(axis=1)

    if sr != target_sr:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr
    return wav, sr
