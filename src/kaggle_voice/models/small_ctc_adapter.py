from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kaggle_voice.data.numword_ru import (
    CTC_BLANK,
    char_to_id,
    digits_to_russian,
    id_to_char,
    russian_to_digits,
)

class _GradReverse(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.neg() * ctx.lambda_, None

def grad_reverse(x: torch.Tensor, lambda_: float) -> torch.Tensor:
    return _GradReverse.apply(x, lambda_)

def _sinusoidal_pe(max_len: int, dim: int) -> torch.Tensor:
    pe = torch.zeros(max_len, dim)
    pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2).float() * (-np.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe

class SmallCTCModel(nn.Module):

    def __init__(
        self,
        n_mels: int = 80,
        d_model: int = 192,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 768,
        vocab_size: int = 21,
        dropout: float = 0.1,
        max_pe_len: int = 2048,
        inter_ctc_layers: list[int] | None = None,
        self_conditioned: bool = False,
        dat_num_speakers: int | None = None,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.inter_ctc_layers = sorted(set(inter_ctc_layers or []))
        self.self_conditioned = bool(self_conditioned and self.inter_ctc_layers)
        self.num_layers = num_layers

        self.stem = nn.Sequential(
            nn.Conv1d(n_mels, d_model // 2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model // 2, d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

        self.aux_norms = nn.ModuleDict()
        self.aux_heads = nn.ModuleDict()
        for li in self.inter_ctc_layers:
            if not (1 <= li <= num_layers):
                raise ValueError(f"inter_ctc_layers[{li}] out of range [1,{num_layers}]")
            self.aux_norms[str(li)] = nn.LayerNorm(d_model)
            self.aux_heads[str(li)] = nn.Linear(d_model, vocab_size)
        if self.self_conditioned:
            self.sc_proj = nn.Linear(vocab_size, d_model, bias=False)

        self.dat_num_speakers = int(dat_num_speakers) if dat_num_speakers else 0
        if self.dat_num_speakers > 0:
            self.speaker_head = nn.Linear(d_model, self.dat_num_speakers)
            self._last_pooled: torch.Tensor | None = None

        self.register_buffer("pe", _sinusoidal_pe(max_pe_len, d_model), persistent=False)

    def forward(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        B, _, T_mel = mel.shape
        x = self.stem(mel)
        x = x.transpose(1, 2)
        T_out = x.shape[1]
        x = x + self.pe[:T_out].unsqueeze(0)

        out_lengths = torch.div(mel_lengths + 3, 4, rounding_mode="floor")
        out_lengths = torch.clamp(out_lengths, max=T_out)
        idx = torch.arange(T_out, device=mel.device).unsqueeze(0)
        key_padding_mask = idx >= out_lengths.unsqueeze(1)

        aux_log_probs: list[torch.Tensor] = []
        if self.inter_ctc_layers:
            for i, layer in enumerate(self.encoder.layers):
                x = layer(x, src_key_padding_mask=key_padding_mask)
                li = i + 1
                if li in self.inter_ctc_layers:
                    aux = self.aux_norms[str(li)](x)
                    aux_logits = self.aux_heads[str(li)](aux)
                    aux_lp = F.log_softmax(aux_logits, dim=-1)
                    aux_log_probs.append(aux_lp)
                    if self.self_conditioned and li != self.num_layers:
                        x = x + self.sc_proj(aux_lp.exp())
        else:
            x = self.encoder(x, src_key_padding_mask=key_padding_mask)

        if self.dat_num_speakers > 0 and self.training:
            valid = (~key_padding_mask).float().unsqueeze(-1)
            denom = valid.sum(dim=1).clamp(min=1.0)
            self._last_pooled = (x * valid).sum(dim=1) / denom
        else:
            self._last_pooled = None

        x = self.norm(x)
        logits = self.head(x)
        return F.log_softmax(logits, dim=-1), out_lengths, aux_log_probs

class SmallCTCAdapter:
    name = "small_ctc"
    family = "small_ctc"

    def __init__(self) -> None:
        self.cfg: dict[str, Any] = {}
        self.model: SmallCTCModel | None = None
        self._device = torch.device("cpu")
        self.mel: nn.Module | None = None
        self.ch2id: dict[str, int] = {}
        self.id2ch: dict[int, str] = {}
        self.blank_id: int = 0
        self._spec_aug_cfg: dict[str, Any] | None = None
        self._spec_aug_rng = np.random.default_rng(1337)

    def load(self, cfg: dict[str, Any]) -> None:
        import torchaudio

        self.cfg = cfg
        arch = cfg.get("arch", {})
        sr = cfg.get("sample_rate", 16_000)
        mel_cfg = cfg.get("mel", {})
        n_fft = mel_cfg.get("n_fft", 400)
        hop = mel_cfg.get("hop_length", 160)
        n_mels = arch.get("n_mels", 80)

        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels,
            power=2.0, f_min=0.0, f_max=sr // 2,
        )

        self.ch2id = char_to_id(with_blank=True)
        self.id2ch = id_to_char(with_blank=True)
        self.blank_id = self.ch2id[CTC_BLANK]
        assert self.blank_id == 0, "blank expected at index 0 (see ADR-0003)"

        ictc_cfg = cfg.get("inter_ctc", {}) or {}
        self._inter_ctc_cfg = {
            "enabled": bool(ictc_cfg.get("enabled", False)),
            "layers": list(ictc_cfg.get("layers", [])),
            "weight": float(ictc_cfg.get("weight", 0.3)),
            "self_conditioned": bool(ictc_cfg.get("self_conditioned", False)),
        }
        ictc_layers = self._inter_ctc_cfg["layers"] if self._inter_ctc_cfg["enabled"] else None

        dat_cfg = cfg.get("dat", {}) or {}
        self._dat_cfg = {
            "enabled": bool(dat_cfg.get("enabled", False)),
            "speakers": list(dat_cfg.get("speakers", [])),
            "lambda_max": float(dat_cfg.get("lambda_max", 0.5)),
            "lambda_warmup_epochs": float(dat_cfg.get("lambda_warmup_epochs", 10)),
            "weight": float(dat_cfg.get("weight", 1.0)),
        }
        self._spk_to_idx: dict[str, int] = {
            s: i for i, s in enumerate(self._dat_cfg["speakers"])
        }
        self._dat_lambda: float = 0.0
        dat_n = len(self._dat_cfg["speakers"]) if self._dat_cfg["enabled"] else None

        self.model = SmallCTCModel(
            n_mels=n_mels,
            d_model=arch.get("d_model", 192),
            nhead=arch.get("nhead", 4),
            num_layers=arch.get("num_layers", 4),
            dim_feedforward=arch.get("dim_feedforward", 768),
            vocab_size=len(self.ch2id),
            dropout=arch.get("dropout", 0.1),
            max_pe_len=arch.get("max_pe_len", 8192),
            inter_ctc_layers=ictc_layers,
            self_conditioned=self._inter_ctc_cfg["self_conditioned"],
            dat_num_speakers=dat_n,
        )

        n_total = sum(p.numel() for p in self.model.parameters())
        cap = int(cfg.get("param_cap", 5_000_000))
        assert n_total <= cap, (
            f"SmallCTCModel has {n_total:,} params, cap is {cap:,}. "
            "Shrink d_model, num_layers, or dim_feedforward in the config."
        )

    def to(self, device):
        self._device = torch.device(device) if isinstance(device, str) else device
        if self.model is not None:
            self.model.to(self._device)
        if self.mel is not None:
            self.mel.to(self._device)
        return self

    def trainable_parameters(self):
        assert self.model is not None, "call load() first"
        return [p for p in self.model.parameters() if p.requires_grad]

    def param_count(self) -> dict[str, int]:
        assert self.model is not None
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def _wav_to_mel(self, wavs: torch.Tensor, wav_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.mel is not None
        # MelSpectrogram on (B, T) -> (B, n_mels, T_mel)
        mel = self.mel(wavs)
        mel = torch.log(mel.clamp(min=1e-10))
        # per-clip mean-variance norm using only the non-pad region
        # (approximation: global per-sample stats over the whole mel).
        mean = mel.mean(dim=(-1, -2), keepdim=True)
        std = mel.std(dim=(-1, -2), keepdim=True) + 1e-5
        mel = (mel - mean) / std

        # hop_length-driven mel-frame count per sample
        hop = self.cfg.get("mel", {}).get("hop_length", 160)
        mel_lengths = torch.div(wav_lengths + hop - 1, hop, rounding_mode="floor").clamp(max=mel.shape[-1])
        return mel, mel_lengths

    # ---- training ---------------------------------------------------------

    def encode_label(self, digits: str) -> list[int]:
        word = digits_to_russian(digits)
        return [self.ch2id[c] for c in word]

    def set_dat_lambda(self, epoch: int) -> None:
        if not self._dat_cfg.get("enabled", False):
            return
        lmax = self._dat_cfg["lambda_max"]
        warm = max(1.0, self._dat_cfg["lambda_warmup_epochs"])
        frac = min(1.0, float(epoch) / warm)
        self._dat_lambda = lmax * frac

    def set_spec_augment(self, cfg: dict[str, Any] | None) -> None:
        self._spec_aug_cfg = cfg
        seed = cfg.get("seed", 1337) if cfg else 1337
        self._spec_aug_rng = np.random.default_rng(seed)

    def train_step(self, batch: dict[str, Any]) -> dict[str, Any]:
        assert self.model is not None
        wavs = batch["wavs"].to(self._device)
        wav_lengths = batch["wav_lengths"].to(self._device)
        label_ids = batch["label_ids"].to(self._device)
        label_lengths = batch["label_lengths"].to(self._device)

        mel, mel_lengths = self._wav_to_mel(wavs, wav_lengths)

        # SpecAugment only during model.training (applied in-place on mel).
        if (self.model.training and self._spec_aug_cfg
                and self._spec_aug_cfg.get("enabled", False)):
            from kaggle_voice.data.augment import spec_augment

            cfg = self._spec_aug_cfg
            mel = spec_augment(
                mel,
                rng=self._spec_aug_rng,
                freq_mask_param=int(cfg.get("freq_mask_param", 15)),
                time_mask_param=int(cfg.get("time_mask_param", 35)),
                num_freq_masks=int(cfg.get("num_freq_masks", 2)),
                num_time_masks=int(cfg.get("num_time_masks", 2)),
            )

        log_probs, out_lengths, aux_log_probs = self.model(mel, mel_lengths)
        # CTC loss expects (T, B, V) log_probs
        main_loss = F.ctc_loss(
            log_probs.transpose(0, 1),
            label_ids,
            input_lengths=out_lengths,
            target_lengths=label_lengths,
            blank=self.blank_id,
            zero_infinity=True,
        )
        metrics: dict[str, float] = {"ctc_loss": float(main_loss.detach())}
        loss = main_loss
        ictc_cfg = getattr(self, "_inter_ctc_cfg", None)
        if aux_log_probs and ictc_cfg and ictc_cfg["enabled"]:
            w = ictc_cfg["weight"]
            aux_losses = []
            for aux_lp in aux_log_probs:
                aux_l = F.ctc_loss(
                    aux_lp.transpose(0, 1),
                    label_ids,
                    input_lengths=out_lengths,
                    target_lengths=label_lengths,
                    blank=self.blank_id,
                    zero_infinity=True,
                )
                aux_losses.append(aux_l)
            aux_mean = sum(aux_losses) / len(aux_losses)
            loss = main_loss + w * aux_mean
            metrics["aux_ctc_loss"] = float(aux_mean.detach())
            metrics["total_loss"] = float(loss.detach())

        # DAT / gradient-reversal speaker-adversarial loss. Only active
        # when the model exposes a speaker head AND the batch carries
        # spk_ids. Unknown speakers (e.g. ooD at val time) are ignored.
        dat_cfg = getattr(self, "_dat_cfg", None)
        if (dat_cfg and dat_cfg.get("enabled", False)
                and self.model.training
                and self.model._last_pooled is not None):
            spk_strings = batch.get("spk_ids") or []
            spk_target: list[int] = []
            keep: list[int] = []
            for i, s in enumerate(spk_strings):
                idx = self._spk_to_idx.get(s)
                if idx is not None:
                    spk_target.append(idx)
                    keep.append(i)
            if keep:
                pooled = self.model._last_pooled[keep]
                pooled = grad_reverse(pooled, self._dat_lambda)
                spk_logits = self.model.speaker_head(pooled)
                spk_y = torch.tensor(spk_target, device=pooled.device,
                                     dtype=torch.long)
                dat_loss = F.cross_entropy(spk_logits, spk_y)
                loss = loss + dat_cfg["weight"] * dat_loss
                with torch.no_grad():
                    acc = (spk_logits.argmax(-1) == spk_y).float().mean()
                metrics["dat_ce"] = float(dat_loss.detach())
                metrics["dat_spk_acc"] = float(acc)
                metrics["dat_lambda"] = float(self._dat_lambda)
                metrics["total_loss"] = float(loss.detach())
        return {"loss": loss, "metrics": metrics}

    # ---- inference --------------------------------------------------------

    @torch.no_grad()
    def transcribe(
        self,
        wav: torch.Tensor,
        sr: int,
        decoder: str = "greedy",
        beam_size: int = 16,
        lm: Any = None,
        alpha: float = 0.5,
        beta: float = 0.0,
        enforce_integer_range: bool = False,
    ) -> str:
        assert self.model is not None
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)

        max_mel_frames = self.model.pe.shape[0]
        hop = self.cfg.get("mel", {}).get("hop_length", 160)
        max_wav_samples = max_mel_frames * hop
        if wav.shape[-1] > max_wav_samples:
            wav = wav[..., :max_wav_samples]

        wav = wav.to(self._device)
        wav_lengths = torch.tensor([wav.shape[-1]], device=self._device, dtype=torch.long)

        self.model.eval()
        mel, mel_lengths = self._wav_to_mel(wav, wav_lengths)
        log_probs, out_lengths, _aux = self.model(mel, mel_lengths)
        T = int(out_lengths[0].item())
        lp_np = log_probs[0, :T].detach().cpu().numpy()

        word: str
        if decoder == "greedy":
            from kaggle_voice.inference.ctc_decode import greedy_decode

            word = greedy_decode(lp_np, self.id2ch, self.blank_id, length=T)
        elif decoder == "beam":
            from kaggle_voice.inference.ctc_decode import beam_decode

            beams = beam_decode(lp_np, self.id2ch, self.blank_id, beam_size=beam_size, length=T)
            word = beams[0][0] if beams else ""
        elif decoder == "beam+lm":
            from kaggle_voice.inference.ctc_decode import beam_decode, rescore_with_lm

            assert lm is not None, "decoder='beam+lm' needs an `lm` arg"
            beams = beam_decode(lp_np, self.id2ch, self.blank_id, beam_size=beam_size, length=T)
            rescored = rescore_with_lm(
                beams, lm, alpha=alpha, beta=beta, top=1, snap_vocab=True,
                enforce_integer_range=enforce_integer_range,
            )
            if enforce_integer_range and rescored and len(rescored[0]) >= 4:
                # Grammar on: short-circuit the digit output from the projector.
                return rescored[0][3]  # type: ignore[return-value]
            word = rescored[0][0] if rescored else ""
        else:
            raise ValueError(f"unknown decoder {decoder!r}")

        parsed = russian_to_digits(word)
        # Submission must be a digit-only non-empty string. On parse failure
        # (garbled output from an undertrained model, or an empty decode)
        # emit "0" so the submission CSV stays valid. CER on such a prediction
        # is near-1 — which is what we'd get anyway, but we don't want to
        # fail the whole pipeline at submit time.
        if parsed is None or parsed == "":
            return "0"
        return parsed

    # ---- checkpointing ----------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        assert self.model is not None
        return self.model.state_dict()

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        assert self.model is not None
        if "pe" in sd:
            saved_pe = sd["pe"]
            current_pe = self.model.pe
            if saved_pe.shape[0] != current_pe.shape[0]:
                del sd["pe"]
        self.model.load_state_dict(sd, strict=False)


def collate_ctc(batch: list[dict[str, Any]], adapter: SmallCTCAdapter) -> dict[str, Any]:
    items = [b for b in batch if b.get("label") is not None]
    if not items:
        raise ValueError("collate_ctc received a batch with no labels")

    wavs: list[torch.Tensor] = []
    for b in items:
        w = b["wav"]
        if not isinstance(w, torch.Tensor):
            w = torch.from_numpy(np.asarray(w))
        wavs.append(w.float())
    wav_lengths = torch.tensor([w.shape[-1] for w in wavs], dtype=torch.long)
    max_wav = int(wav_lengths.max().item())
    padded_wavs = torch.zeros(len(wavs), max_wav, dtype=torch.float)
    for i, w in enumerate(wavs):
        padded_wavs[i, : w.shape[-1]] = w

    label_lists = [adapter.encode_label(b["label"]) for b in items]
    label_lengths = torch.tensor([len(l) for l in label_lists], dtype=torch.long)
    max_lab = int(label_lengths.max().item())
    label_ids = torch.zeros(len(items), max_lab, dtype=torch.long)
    for i, l in enumerate(label_lists):
        label_ids[i, : len(l)] = torch.tensor(l, dtype=torch.long)

    return {
        "wavs": padded_wavs,
        "wav_lengths": wav_lengths,
        "label_ids": label_ids,
        "label_lengths": label_lengths,
        "ids": [b["id"] for b in items],
        "filenames": [b.get("filename") for b in items],
        "spk_ids": [b.get("spk_id") for b in items],
        "domains": [b.get("domain") for b in items],
    }
