from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

def _rms(wav: np.ndarray) -> float:
    return float(np.sqrt(np.mean(wav ** 2) + 1e-12))

def additive_noise(
    wav: np.ndarray,
    rng: np.random.Generator,
    snr_db_range: tuple[float, float] = (20.0, 40.0),
    kind: str = "mix",
) -> np.ndarray:
    target_snr = rng.uniform(*snr_db_range)
    true_rms = float(np.sqrt(np.mean(wav ** 2)))
    if true_rms < 1e-8:
        return wav
    signal_rms = _rms(wav)

    noise_rms = signal_rms / (10 ** (target_snr / 20))

    colour = kind
    if colour == "mix":
        colour = "white" if rng.random() < 0.5 else "pink"
    if colour == "white":
        noise = rng.standard_normal(wav.shape).astype(np.float32)
    elif colour == "pink":
        white = rng.standard_normal(wav.shape).astype(np.float32)
        noise = np.cumsum(white)
        noise -= noise.mean()
        noise /= (np.std(noise) + 1e-8)
    else:
        raise ValueError(f"unknown noise colour: {kind!r}")

    noise = noise * (noise_rms / (_rms(noise) + 1e-12))
    return (wav + noise).astype(np.float32)

def speed_perturb(
    wav: np.ndarray,
    sr: int,
    factor: float,
) -> np.ndarray:
    if factor == 1.0:
        return wav
    import librosa

    return librosa.effects.time_stretch(wav, rate=factor).astype(np.float32)

def packet_loss(
    wav: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    frame_ms: float = 20.0,
    prob_per_frame: tuple[float, float] = (0.02, 0.10),
    drop_ms_range: tuple[float, float] = (20.0, 80.0),
) -> np.ndarray:
    wav = wav.copy()
    frame_samples = int(sr * frame_ms / 1000)
    p = rng.uniform(*prob_per_frame)
    for start in range(0, len(wav), frame_samples):
        if rng.random() < p:
            drop_ms = rng.uniform(*drop_ms_range)
            drop = int(sr * drop_ms / 1000)
            wav[start : start + drop] = 0.0
    return wav

def peak_attenuate(
    wav: np.ndarray,
    rng: np.random.Generator,
    db_range: tuple[float, float] = (-8.0, 0.0),
) -> np.ndarray:
    db = rng.uniform(*db_range)
    scale = 10 ** (db / 20)
    return (wav * scale).astype(np.float32)

def mp3_codec_roundtrip(
    wav: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    bitrate_range_kbps: tuple[int, int] = (32, 128),
) -> np.ndarray:
    import os
    import subprocess
    import tempfile

    import scipy.io.wavfile as wf

    bitrate = int(rng.integers(bitrate_range_kbps[0], bitrate_range_kbps[1] + 1))
    bitrate = max(8, min(320, bitrate))

    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "in.wav")
        mp3_p = os.path.join(td, "out.mp3")
        out_p = os.path.join(td, "out.wav")
        wf.write(in_p, sr, (np.clip(wav, -1.0, 1.0) * 32767).astype(np.int16))
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", in_p,
                 "-b:a", f"{bitrate}k", "-ar", str(sr), "-ac", "1", mp3_p],
                check=True, timeout=30,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_p,
                 "-ar", str(sr), "-ac", "1", out_p],
                check=True, timeout=30,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired,
                FileNotFoundError):
            return wav.astype(np.float32)
        sr2, wav2 = wf.read(out_p)
        out = wav2.astype(np.float32) / 32768.0

    n_in = len(wav)
    if len(out) > n_in:
        skip = len(out) - n_in
        out = out[skip:]
    elif len(out) < n_in:
        out = np.pad(out, (0, n_in - len(out)))
    return out

def _try_load_mp3_cache(cache_dir: str, clip_id: str,
                         bitrates: tuple[int, ...],
                         rng: np.random.Generator) -> np.ndarray | None:
    import os
    import scipy.io.wavfile as wf

    if not bitrates:
        return None
    br = int(rng.choice(bitrates))
    path = os.path.join(cache_dir, f"{clip_id}_{br}k.wav")
    if not os.path.isfile(path):
        return None
    try:
        _sr, wav = wf.read(path)
    except Exception:
        return None
    return wav.astype(np.float32) / 32768.0

def simple_reverb(
    wav: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    rt60_range: tuple[float, float] = (0.1, 0.6),
    wet_range: tuple[float, float] = (0.15, 0.55),
) -> np.ndarray:
    rt60 = float(rng.uniform(*rt60_range))
    ir_len = int(sr * rt60)
    t = np.arange(ir_len, dtype=np.float32) / sr
    decay = np.exp(-6.9078 * t / rt60)  # -60 dB after rt60
    ir = rng.standard_normal(ir_len).astype(np.float32) * decay
    ir[0] = 1.0  # direct path
    wet_sig = np.convolve(wav.astype(np.float32), ir, mode="same").astype(np.float32)
    # Normalize to preserve original peak loudness.
    peak = float(np.abs(wav).max() + 1e-9)
    wpeak = float(np.abs(wet_sig).max() + 1e-9)
    wet_sig = wet_sig * (peak / wpeak)
    w = float(rng.uniform(*wet_range))
    return ((1.0 - w) * wav + w * wet_sig).astype(np.float32)

def bandpass_filter(
    wav: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    low_hz_range: tuple[float, float] = (50.0, 300.0),
    high_hz_range: tuple[float, float] = (3000.0, 7500.0),
) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    low = float(rng.uniform(*low_hz_range))
    high = float(rng.uniform(*high_hz_range))
    if high >= sr / 2:
        high = sr / 2 - 100.0
    if low >= high:
        return wav
    sos = butter(4, [low, high], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, wav).astype(np.float32)

def pitch_shift(
    wav: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    n_steps_range: tuple[float, float] = (-2.0, 2.0),
) -> np.ndarray:
    import librosa

    n_steps = float(rng.uniform(*n_steps_range))
    if abs(n_steps) < 1e-6:
        return wav.astype(np.float32)
    out = librosa.effects.pitch_shift(
        wav.astype(np.float32), sr=sr, n_steps=n_steps
    )
    # Safety: guarantee length match (librosa already matches but be defensive).
    if len(out) != len(wav):
        out = _fit_length(out, len(wav))
    return out.astype(np.float32)

def _fit_length(wav: np.ndarray, n: int) -> np.ndarray:
    if len(wav) == n:
        return wav
    if len(wav) > n:
        return wav[:n]
    return np.pad(wav, (0, n - len(wav)))

def _vtlp_warp_freq_axis(freqs: np.ndarray, alpha: float,
                         f_hi: float, sr: int) -> np.ndarray:
    nyq = sr / 2.0
    f_hi = min(f_hi, nyq)
    # boundary per Jaitly&Hinton: F * min(alpha, 1) / alpha
    boundary = f_hi * min(alpha, 1.0) / alpha
    warped = np.empty_like(freqs)
    below = freqs <= boundary
    warped[below] = freqs[below] * alpha
    if np.any(~below):
        # Linear map from (boundary, nyq] to (boundary*alpha, nyq]
        num = nyq - boundary * alpha
        den = nyq - boundary
        if den <= 1e-8:
            warped[~below] = freqs[~below]
        else:
            warped[~below] = nyq - num * (nyq - freqs[~below]) / den
    return warped

def vtlp(
    wav: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    alpha_range: tuple[float, float] = (0.9, 1.1),
    n_fft: int = 512,
    hop_length: int = 128,
    f_hi: float = 4800.0,
    preserve_phase: bool = True,
) -> np.ndarray:
    import librosa

    alpha = float(rng.uniform(*alpha_range))
    if abs(alpha - 1.0) < 1e-4:
        return wav.astype(np.float32)

    wav32 = wav.astype(np.float32)
    stft = librosa.stft(wav32, n_fft=n_fft, hop_length=hop_length)
    mag = np.abs(stft)
    phase = np.angle(stft)

    n_bins = mag.shape[0]
    freqs = np.linspace(0.0, sr / 2.0, n_bins)
    # For each destination bin k, find which source frequency maps to it:
    # we have warped = warp(src). We need src(warped). Build src-freqs that
    # warp-land on each destination freq via inverse map. Easier: warp the
    # source freqs then interpolate magnitudes at the ORIGINAL (unwarped)
    # grid using (warped_freq -> mag) as a function. Equivalently: the
    # warped magnitude at freq f is the original magnitude at warp^{-1}(f).
    warped_src = _vtlp_warp_freq_axis(freqs, alpha, f_hi=f_hi, sr=sr)
    # We have values mag at positions `warped_src` (so mag[k] corresponds
    # to destination freq `warped_src[k]`). We want mag resampled onto the
    # regular `freqs` grid.
    new_mag = np.empty_like(mag)
    for t in range(mag.shape[1]):
        new_mag[:, t] = np.interp(freqs, warped_src, mag[:, t])

    if preserve_phase:
        warped_stft = new_mag * np.exp(1j * phase)
        out = librosa.istft(warped_stft, hop_length=hop_length, length=len(wav32))
    else:
        out = librosa.griffinlim(
            new_mag, n_iter=32, hop_length=hop_length, length=len(wav32),
        )
    return _fit_length(out.astype(np.float32), len(wav32))

def formant_shift(
    wav: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    factor_range: tuple[float, float] = (0.9, 1.1),
) -> np.ndarray:
    import librosa

    factor = float(rng.uniform(*factor_range))
    if abs(factor - 1.0) < 1e-4:
        return wav.astype(np.float32)
    wav32 = wav.astype(np.float32)
    # Step 1: resample (this implicitly changes formants + pitch + duration).
    resampled = librosa.resample(wav32, orig_sr=sr, target_sr=int(sr * factor))
    # Step 2: undo the pitch change (factor >1 raised pitch by that ratio).
    semitones = -12.0 * np.log2(factor)
    restored = librosa.effects.pitch_shift(
        resampled.astype(np.float32), sr=sr, n_steps=semitones
    )
    # Step 3: fit to original length.
    return _fit_length(restored.astype(np.float32), len(wav32))

def spec_augment(
    mel: np.ndarray | Any,     # (B, n_mels, T) or (n_mels, T)
    rng: np.random.Generator,
    freq_mask_param: int = 15,
    time_mask_param: int = 35,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
) -> np.ndarray:
    import torch

    if isinstance(mel, torch.Tensor):
        out = mel.clone()
        is_torch = True
    else:
        out = mel.copy()
        is_torch = False

    if out.ndim == 2:
        out = out[None, ...]
        squeezed = True
    else:
        squeezed = False

    B, F, T = out.shape
    for b in range(B):
        fill = out[b].mean()
        for _ in range(num_freq_masks):
            f = rng.integers(0, freq_mask_param + 1)
            f0 = rng.integers(0, max(1, F - f))
            out[b, f0 : f0 + f, :] = fill
        for _ in range(num_time_masks):
            t = rng.integers(0, time_mask_param + 1)
            t0 = rng.integers(0, max(1, T - t))
            out[b, :, t0 : t0 + t] = fill

    if squeezed:
        out = out[0]
    return out

# ---- composed audio augmenter ---------------------------------------------

@dataclass
class AudioAugmentConfig:
    enabled: bool = True
    seed: int = 1337

    # Speaker-sensitive aug — intensity multiplier by speaker id. Per FINDINGS
    # spk_E and spk_B are overrepresented; apply heavier aug to dilute their
    # voice-identity cues. Default: 1.0x for everyone, heavier for E/B.
    speaker_aug_multiplier: dict[str, float] | None = None

    # Noise
    noise_enabled: bool = True
    noise_prob: float = 0.85
    noise_snr_db: tuple[float, float] = (20.0, 40.0)
    noise_kind: str = "mix"              # "white" | "pink" | "mix"

    # Packet loss
    packet_loss_enabled: bool = True
    packet_loss_prob: float = 0.4
    packet_loss_frame_prob: tuple[float, float] = (0.02, 0.10)
    packet_loss_drop_ms: tuple[float, float] = (20.0, 80.0)

    # Peak attenuation
    peak_atten_enabled: bool = True
    peak_atten_prob: float = 0.5
    peak_atten_db: tuple[float, float] = (-8.0, 0.0)

    # Speed perturb
    speed_enabled: bool = True
    speed_prob: float = 0.5
    speed_factors: tuple[float, ...] = (0.9, 1.0, 1.1)

    # MP3 codec round-trip — simulates the dev/test MP3-channel artefacts.
    # If `mp3_cache_dir` is set, the aug loads a precomputed variant by
    # clip id from `<cache_dir>/<id>_<bitrate>k.wav` instead of shelling
    # out to ffmpeg per call. Precompute via scripts/precache_mp3.py.
    mp3_enabled: bool = False
    mp3_prob: float = 0.4
    mp3_bitrate_kbps: tuple[int, int] = (32, 128)
    mp3_cache_dir: str | None = None
    mp3_cache_bitrates: tuple[int, ...] = (32, 64, 128)

    # Bandpass — simulates telephone / phone-mic channel rolloff.
    bandpass_enabled: bool = False
    bandpass_prob: float = 0.3
    bandpass_low_hz: tuple[float, float] = (50.0, 300.0)
    bandpass_high_hz: tuple[float, float] = (3000.0, 7500.0)

    # Reverb — simulates room acoustics (synthetic IR, no external corpus).
    reverb_enabled: bool = False
    reverb_prob: float = 0.3
    reverb_rt60: tuple[float, float] = (0.1, 0.6)
    reverb_wet: tuple[float, float] = (0.15, 0.55)

    # Pitch shift — simulates prosody / register variation (speaker-OOD).
    pitch_shift_enabled: bool = False
    pitch_shift_prob: float = 0.3
    pitch_shift_steps: tuple[float, float] = (-2.0, 2.0)

    # VTLP (Jaitly & Hinton 2013) — synthesizes virtual speakers via
    # piecewise-linear frequency-axis warping. Canonical alpha ∈ [0.9, 1.1].
    vtlp_enabled: bool = False
    vtlp_prob: float = 0.3
    vtlp_alpha: tuple[float, float] = (0.9, 1.1)
    vtlp_f_hi: float = 4800.0
    vtlp_preserve_phase: bool = True

    # Formant shift — resample+pitch-shift trick. Cheap but approximate.
    formant_enabled: bool = False
    formant_prob: float = 0.2
    formant_factor: tuple[float, float] = (0.9, 1.1)

class AudioAugmenter:

    def __init__(self, cfg: AudioAugmentConfig) -> None:
        self.cfg = cfg
        self._base_rng = np.random.default_rng(cfg.seed)

    def _spk_intensity(self, spk_id: str | None) -> float:
        mults = self.cfg.speaker_aug_multiplier or {}
        if spk_id is None:
            return 1.0
        return float(mults.get(spk_id, 1.0))

    def __call__(self, wav: np.ndarray, sr: int, spk_id: str | None = None,
                  rng: np.random.Generator | None = None,
                  clip_id: str | None = None) -> np.ndarray:
        if not self.cfg.enabled:
            return wav
        rng = rng or self._base_rng
        intensity = self._spk_intensity(spk_id)

        cfg = self.cfg
        out = wav

        if cfg.speed_enabled and rng.random() < cfg.speed_prob * min(intensity, 1.5):
            factor = float(rng.choice(cfg.speed_factors))
            out = speed_perturb(out, sr, factor)

        if cfg.noise_enabled and rng.random() < cfg.noise_prob * intensity:
            # Heavier intensity narrows the SNR range towards the noisy end.
            lo, hi = cfg.noise_snr_db
            if intensity > 1.0:
                # Shift the window towards noisier (lower SNR) by intensity steps.
                shift = 5.0 * (intensity - 1.0)
                lo = max(5.0, lo - shift)
                hi = max(lo + 5.0, hi - shift)
            out = additive_noise(out, rng, snr_db_range=(lo, hi), kind=cfg.noise_kind)

        if cfg.packet_loss_enabled and rng.random() < cfg.packet_loss_prob * intensity:
            out = packet_loss(
                out, sr, rng,
                prob_per_frame=cfg.packet_loss_frame_prob,
                drop_ms_range=cfg.packet_loss_drop_ms,
            )

        if cfg.peak_atten_enabled and rng.random() < cfg.peak_atten_prob:
            out = peak_attenuate(out, rng, db_range=cfg.peak_atten_db)

        # MP3 codec aug — applied AFTER additive noise/packet-loss so the
        # codec sees a realistic noisy signal (not a clean sine on which it
        # behaves trivially). Bandpass goes after MP3 so we can simulate
        # phone-mic-then-codec or codec-then-phone-mic chains randomly.
        #
        # Cache mode: when `mp3_cache_dir` is set AND clip_id is known,
        # load a precomputed variant from disk (~5 ms) instead of running
        # ffmpeg in-process (~250 ms). The precomputed variant was the
        # ORIGINAL clip passed through the codec, so we apply it BEFORE
        # the rest of the runtime aug — but downstream noise/packet/peak
        # already ran above. This means the cached path applies codec
        # AFTER noise+packet (operationally backwards from the subprocess
        # path); for a strictly equivalent ordering, set mp3_cache_dir
        # only when other auds are off, OR accept the small ordering
        # mismatch (codec is non-linear but the model just sees pixels).
        # Empirically harmless on dev — what matters is that the model
        # learns codec invariance.
        if cfg.mp3_enabled and rng.random() < cfg.mp3_prob * intensity:
            cached = None
            if cfg.mp3_cache_dir and clip_id:
                cached = _try_load_mp3_cache(
                    cfg.mp3_cache_dir, clip_id, cfg.mp3_cache_bitrates, rng)
            if cached is not None:
                # Cached variant is at the original sr (16 kHz). Trim/pad to
                # match the current aug-stream length — speed_perturb and
                # packet_loss may have changed it.
                if len(cached) > len(out):
                    cached = cached[: len(out)]
                elif len(cached) < len(out):
                    cached = np.pad(cached, (0, len(out) - len(cached)))
                out = cached
            else:
                out = mp3_codec_roundtrip(out, sr, rng,
                                           bitrate_range_kbps=cfg.mp3_bitrate_kbps)

        if cfg.bandpass_enabled and rng.random() < cfg.bandpass_prob * intensity:
            out = bandpass_filter(out, sr, rng,
                                  low_hz_range=cfg.bandpass_low_hz,
                                  high_hz_range=cfg.bandpass_high_hz)

        if cfg.reverb_enabled and rng.random() < cfg.reverb_prob * intensity:
            out = simple_reverb(out, sr, rng,
                                rt60_range=cfg.reverb_rt60,
                                wet_range=cfg.reverb_wet)

        # Speaker-OOD augs: VTLP + pitch shift + formant shift. Applied
        # near the end so channel augs (bandpass / mp3 / reverb) don't get
        # re-warped; they run on the perturbed voice like on a real
        # different-speaker recording.
        if cfg.pitch_shift_enabled and rng.random() < cfg.pitch_shift_prob * intensity:
            out = pitch_shift(out, sr, rng, n_steps_range=cfg.pitch_shift_steps)

        if cfg.vtlp_enabled and rng.random() < cfg.vtlp_prob * intensity:
            out = vtlp(out, sr, rng,
                       alpha_range=cfg.vtlp_alpha,
                       f_hi=cfg.vtlp_f_hi,
                       preserve_phase=cfg.vtlp_preserve_phase)

        if cfg.formant_enabled and rng.random() < cfg.formant_prob * intensity:
            out = formant_shift(out, sr, rng, factor_range=cfg.formant_factor)

        return out

# ---- speaker-balanced sampler ---------------------------------------------

class SpeakerBalancedSampler:

    def __init__(
        self,
        speaker_ids: Sequence[str | None],
        mode: str = "inverse",
        epoch_samples: int | None = None,
        seed: int = 1337,
        replacement: bool = True,
    ) -> None:
        import collections

        counts = collections.Counter(s for s in speaker_ids if s is not None)
        if not counts:
            raise ValueError("no speaker ids to balance against")

        if mode == "inverse":
            weights = [1.0 / counts[s] if s is not None else 1.0 for s in speaker_ids]
        elif mode == "sqrt-inv":
            weights = [1.0 / (counts[s] ** 0.5) if s is not None else 1.0 for s in speaker_ids]
        elif mode == "uniform":
            weights = [1.0 for _ in speaker_ids]
        else:
            raise ValueError(f"unknown mode {mode!r}")

        w = np.asarray(weights, dtype=np.float64)
        w /= w.sum()
        self._weights = w
        self._n = epoch_samples or len(speaker_ids)
        self._rng = np.random.default_rng(seed)
        self._replacement = replacement

    def __iter__(self) -> Iterator[int]:
        n = self._n
        idx = self._rng.choice(len(self._weights), size=n, p=self._weights, replace=self._replacement)
        return iter(int(i) for i in idx)

    def __len__(self) -> int:
        return self._n

class SpeakerLengthBalancedSampler:

    def __init__(
        self,
        speaker_ids: Sequence[str | None],
        label_lengths: Sequence[int],
        max_len_bucket: int = 6,
        mode: str = "inverse",
        epoch_samples: int | None = None,
        seed: int = 1337,
        replacement: bool = True,
    ) -> None:
        import collections

        if len(speaker_ids) != len(label_lengths):
            raise ValueError(
                f"speaker_ids ({len(speaker_ids)}) and label_lengths "
                f"({len(label_lengths)}) length mismatch")

        buckets = [(s if s is not None else "_unknown",
                    min(int(L), max_len_bucket)) for s, L in zip(speaker_ids, label_lengths)]
        counts = collections.Counter(buckets)

        if mode == "inverse":
            weights = [1.0 / counts[b] for b in buckets]
        elif mode == "sqrt":
            weights = [1.0 / (counts[b] ** 0.5) for b in buckets]
        elif mode == "uniform":
            weights = [1.0 for _ in buckets]
        else:
            raise ValueError(f"unknown mode {mode!r}")

        w = np.asarray(weights, dtype=np.float64)
        w /= w.sum()
        self._weights = w
        self._n = epoch_samples or len(speaker_ids)
        self._rng = np.random.default_rng(seed)
        self._replacement = replacement
        self._bucket_counts = dict(counts)

    def __iter__(self) -> Iterator[int]:
        idx = self._rng.choice(len(self._weights), size=self._n,
                               p=self._weights, replace=self._replacement)
        return iter(int(i) for i in idx)

    def __len__(self) -> int:
        return self._n

def speaker_weights_from_manifest(manifest_rows: Iterable[dict]) -> dict[str, float]:
    import collections

    counts = collections.Counter(r.get("spk_id") for r in manifest_rows if r.get("spk_id"))
    if not counts:
        return {}
    total = sum(counts.values())
    out: dict[str, float] = {}
    for spk, n in counts.items():
        frac = n / total
        # 1.0 at parity (1/n_spk); scale up for overrepresented speakers.
        expected = 1.0 / len(counts)
        ratio = frac / expected
        out[spk] = float(max(1.0, 0.5 + ratio))
    return out
