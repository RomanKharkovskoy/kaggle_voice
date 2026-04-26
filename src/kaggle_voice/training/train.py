from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

from kaggle_voice.models import get_model
from kaggle_voice.utils.logging import ensure_run_dir, get_logger, write_meta
from kaggle_voice.utils.seeding import seed_all

CONFIG_ROOT = Path(__file__).resolve().parent.parent / "config"

def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text()) or {}

def _compose_config(config_name: str, overrides: list[str]) -> dict[str, Any]:
    from omegaconf import OmegaConf

    base = _load_yaml(CONFIG_ROOT / "base.yaml")

    top_cfg_path = CONFIG_ROOT / f"{config_name}.yaml"
    top: dict[str, Any] = {}
    if config_name != "base" and top_cfg_path.exists():
        top = _load_yaml(top_cfg_path)

    cfg = OmegaConf.merge(OmegaConf.create(base), OmegaConf.create(top))

    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))

    model_name = cfg.get("model_name")
    data_name = cfg.get("data_name")
    if model_name:
        model_yaml = CONFIG_ROOT / "model" / f"{model_name}.yaml"
        if model_yaml.exists():
            cfg = OmegaConf.merge(cfg, OmegaConf.create({"model": _load_yaml(model_yaml)}))
    if data_name:
        data_yaml = CONFIG_ROOT / "data" / f"{data_name}.yaml"
        if data_yaml.exists():
            cfg = OmegaConf.merge(cfg, OmegaConf.create({"data": _load_yaml(data_yaml)}))

    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))

    return OmegaConf.to_container(cfg, resolve=True)

def _resolve_run_id(cfg: dict[str, Any]) -> str:
    run = cfg.get("run", {})
    rid = run.get("id", "auto")
    if rid and rid != "auto":
        return str(rid)
    today = dt.date.today().isoformat()
    model_short = (cfg.get("model", {}).get("name") or cfg.get("model_name", "model")).replace("_", "-")
    tag = run.get("tag", "")
    suffix = f"-{tag}" if tag else ""
    return f"{today}-{model_short}{suffix}"

def _build_loaders(cfg: dict[str, Any], model: Any, log) -> tuple[Any, Any]:
    from torch.utils.data import DataLoader

    from kaggle_voice.data.dataset import AugmentedDataset, ManifestDataset

    data_cfg = cfg["data"]
    train_path = Path(data_cfg["manifest"]["train"])
    val_path = Path(data_cfg["manifest"]["val"])
    sr = int(data_cfg.get("sample_rate", 16_000))
    min_dur = float(data_cfg.get("min_duration_sec", 0.0))
    max_dur = float(data_cfg.get("max_duration_sec", 30.0))

    train_raw = ManifestDataset(train_path, sample_rate=sr,
                                min_duration_sec=min_dur, max_duration_sec=max_dur,
                                as_tensor=True)
    val_ds = ManifestDataset(val_path, sample_rate=sr,
                             min_duration_sec=min_dur, max_duration_sec=max_dur,
                             as_tensor=True)

    lt = int(data_cfg.get("limit_train") or 0)
    lv = int(data_cfg.get("limit_val") or 0)
    if lt > 0:
        train_raw.rows = train_raw.rows[: min(lt, len(train_raw.rows))]
    if lv > 0:
        val_ds.rows = val_ds.rows[: min(lv, len(val_ds.rows))]

    log.info("train dataset: %d rows", len(train_raw))
    log.info("val dataset:   %d rows", len(val_ds))

    train_cfg = cfg["training"]
    aug_cfg_dict = train_cfg.get("augment") or {}
    train_ds: Any = train_raw
    if aug_cfg_dict.get("enabled"):
        from kaggle_voice.data.augment import (
            AudioAugmentConfig,
            AudioAugmenter,
            speaker_weights_from_manifest,
        )

        spk_mult = aug_cfg_dict.get("speaker_aug_multiplier")
        if spk_mult == "auto":
            spk_mult = speaker_weights_from_manifest(train_raw.rows)
            log.info("auto speaker_aug_multiplier: %s", spk_mult)
        aug_cfg = AudioAugmentConfig(
            enabled=True,
            seed=int(cfg["run"]["seed"]),
            speaker_aug_multiplier=spk_mult if isinstance(spk_mult, dict) else None,
            noise_enabled=aug_cfg_dict.get("noise_enabled", True),
            noise_prob=float(aug_cfg_dict.get("noise_prob", 0.85)),
            noise_snr_db=tuple(aug_cfg_dict.get("noise_snr_db", (20.0, 40.0))),
            noise_kind=aug_cfg_dict.get("noise_kind", "mix"),
            packet_loss_enabled=aug_cfg_dict.get("packet_loss_enabled", True),
            packet_loss_prob=float(aug_cfg_dict.get("packet_loss_prob", 0.4)),
            packet_loss_frame_prob=tuple(aug_cfg_dict.get("packet_loss_frame_prob", (0.02, 0.10))),
            packet_loss_drop_ms=tuple(aug_cfg_dict.get("packet_loss_drop_ms", (20.0, 80.0))),
            peak_atten_enabled=aug_cfg_dict.get("peak_atten_enabled", True),
            peak_atten_prob=float(aug_cfg_dict.get("peak_atten_prob", 0.5)),
            peak_atten_db=tuple(aug_cfg_dict.get("peak_atten_db", (-8.0, 0.0))),
            speed_enabled=aug_cfg_dict.get("speed_enabled", True),
            speed_prob=float(aug_cfg_dict.get("speed_prob", 0.5)),
            speed_factors=tuple(aug_cfg_dict.get("speed_factors", (0.9, 1.0, 1.1))),
            mp3_enabled=aug_cfg_dict.get("mp3_enabled", False),
            mp3_prob=float(aug_cfg_dict.get("mp3_prob", 0.4)),
            mp3_bitrate_kbps=tuple(aug_cfg_dict.get("mp3_bitrate_kbps", (32, 128))),
            mp3_cache_dir=aug_cfg_dict.get("mp3_cache_dir"),
            mp3_cache_bitrates=tuple(aug_cfg_dict.get("mp3_cache_bitrates", (32, 64, 128))),
            bandpass_enabled=aug_cfg_dict.get("bandpass_enabled", False),
            bandpass_prob=float(aug_cfg_dict.get("bandpass_prob", 0.3)),
            bandpass_low_hz=tuple(aug_cfg_dict.get("bandpass_low_hz", (50.0, 300.0))),
            bandpass_high_hz=tuple(aug_cfg_dict.get("bandpass_high_hz", (3000.0, 7500.0))),
            reverb_enabled=aug_cfg_dict.get("reverb_enabled", False),
            reverb_prob=float(aug_cfg_dict.get("reverb_prob", 0.3)),
            reverb_rt60=tuple(aug_cfg_dict.get("reverb_rt60", (0.1, 0.6))),
            reverb_wet=tuple(aug_cfg_dict.get("reverb_wet", (0.15, 0.55))),
            pitch_shift_enabled=aug_cfg_dict.get("pitch_shift_enabled", False),
            pitch_shift_prob=float(aug_cfg_dict.get("pitch_shift_prob", 0.3)),
            pitch_shift_steps=tuple(aug_cfg_dict.get("pitch_shift_steps", (-2.0, 2.0))),
            vtlp_enabled=aug_cfg_dict.get("vtlp_enabled", False),
            vtlp_prob=float(aug_cfg_dict.get("vtlp_prob", 0.3)),
            vtlp_alpha=tuple(aug_cfg_dict.get("vtlp_alpha", (0.9, 1.1))),
            vtlp_f_hi=float(aug_cfg_dict.get("vtlp_f_hi", 4800.0)),
            vtlp_preserve_phase=bool(aug_cfg_dict.get("vtlp_preserve_phase", True)),
            formant_enabled=aug_cfg_dict.get("formant_enabled", False),
            formant_prob=float(aug_cfg_dict.get("formant_prob", 0.2)),
            formant_factor=tuple(aug_cfg_dict.get("formant_factor", (0.9, 1.1))),
        )
        augmenter = AudioAugmenter(aug_cfg)
        train_ds = AugmentedDataset(train_raw, augmenter)
        log.info("audio augmentation: enabled")
    else:
        log.info("audio augmentation: disabled")

    sampler_cfg = train_cfg.get("sampler") or {}
    sampler = None
    if sampler_cfg.get("kind") == "speaker_balanced":
        from kaggle_voice.data.augment import SpeakerBalancedSampler

        epoch_samples = sampler_cfg.get("epoch_samples") or len(train_raw)
        sampler = SpeakerBalancedSampler(
            train_raw.speaker_ids,
            mode=sampler_cfg.get("mode", "inverse"),
            epoch_samples=int(epoch_samples),
            seed=int(cfg["run"]["seed"]),
        )
        log.info("sampler: speaker_balanced (mode=%s, epoch_samples=%d)",
                 sampler_cfg.get("mode", "inverse"), int(epoch_samples))
    elif sampler_cfg.get("kind") == "speaker_length_balanced":
        from kaggle_voice.data.augment import SpeakerLengthBalancedSampler

        epoch_samples = sampler_cfg.get("epoch_samples") or len(train_raw)
        label_lengths = [
            len(str(r.get("label", ""))) for r in train_raw.rows
        ]
        sampler = SpeakerLengthBalancedSampler(
            train_raw.speaker_ids,
            label_lengths=label_lengths,
            max_len_bucket=int(sampler_cfg.get("max_len_bucket", 6)),
            mode=sampler_cfg.get("mode", "inverse"),
            epoch_samples=int(epoch_samples),
            seed=int(cfg["run"]["seed"]),
        )
        log.info("sampler: speaker_length_balanced (mode=%s, epoch_samples=%d, max_len_bucket=%d)",
                 sampler_cfg.get("mode", "inverse"), int(epoch_samples),
                 int(sampler_cfg.get("max_len_bucket", 6)))

    family = cfg["model"]["family"]
    if family == "small_ctc":
        from kaggle_voice.models.small_ctc_adapter import collate_ctc

        def collate(batch):
            return collate_ctc(batch, model)
    else:
        raise NotImplementedError(
            f"No collator wired for family={family!r}. Add one in "
            "_build_loaders or use family=small_ctc."
        )

    train_loader_kwargs: dict[str, Any] = dict(
        batch_size=int(train_cfg.get("batch_size", 8)),
        num_workers=int(data_cfg.get("num_workers", 0)),
        pin_memory=bool(data_cfg.get("pin_memory", False)),
        collate_fn=collate,
        drop_last=False,
    )
    if sampler is not None:
        train_loader_kwargs["sampler"] = sampler
    else:
        train_loader_kwargs["shuffle"] = True

    train_loader = DataLoader(train_ds, **train_loader_kwargs)
    val_loader = DataLoader(
        val_ds,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=collate,
        drop_last=False,
    )
    return train_loader, val_loader

def _save_checkpoint(model: Any, run_dir: Path, name: str = "last") -> None:
    import torch

    ckpt_dir = run_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"{name}.pt")

class _EMA:
    def __init__(self, model: Any, decay: float = 0.999) -> None:
        self.decay = float(decay)
        sd = model.state_dict()

        self._shadow: dict[str, Any] = {
            k: v.detach().clone()
            for k, v in sd.items()
            if hasattr(v, "dtype") and v.dtype.is_floating_point
        }
        self._backup: dict[str, Any] = {}

    def update(self, model: Any) -> None:
        sd = model.state_dict()
        for k, v in self._shadow.items():
            cur = sd[k].detach()
            v.mul_(self.decay).add_(cur, alpha=1.0 - self.decay)

    def apply_to(self, model: Any) -> None:
        sd = model.state_dict()
        self._backup = {k: sd[k].detach().clone() for k in self._shadow}
        for k, v in self._shadow.items():
            sd[k].copy_(v)

    def restore(self, model: Any) -> None:
        if not self._backup:
            return
        sd = model.state_dict()
        for k, v in self._backup.items():
            sd[k].copy_(v)
        self._backup = {}

    def state_dict(self) -> dict[str, Any]:
        return self._shadow

def _update_metrics(run_dir: Path, **kv: Any) -> None:
    p = run_dir / "metrics.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    cur.update(kv)
    p.write_text(json.dumps(cur, indent=2))

def train(cfg: dict[str, Any], cli_args: list[str]) -> Path:
    import torch

    seed_all(int(cfg["run"]["seed"]))
    run_id = _resolve_run_id(cfg)
    run_dir = ensure_run_dir(run_id, cfg["run"]["output_root"])
    log = get_logger(run_dir)

    import yaml
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    log.info("run_id=%s", run_id)
    log.info("model family=%s name=%s", cfg["model"]["family"], cfg["model"]["name"])

    model = get_model(cfg["model"]["family"], cfg["model"])

    pc: dict[str, int] = {}
    if hasattr(model, "param_count"):
        pc = model.param_count()
    else:
        total = sum(p.numel() for p in model.trainable_parameters())
        pc = {"total": total, "trainable": total}
    cap = int(cfg["model"].get("param_cap", 5_000_000))
    log.info("params total=%s trainable=%s cap=%s", pc["total"], pc["trainable"], cap)
    assert pc["total"] <= cap, (
        f"Model has {pc['total']:,} params, cap is {cap:,}. "
        "Competition disqualifies >5M — fix the config."
    )

    write_meta(run_dir, cli=cli_args, cfg=cfg,
               extra={"param_count": pc, "param_cap": cap})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    log.info("device=%s", device)

    spec_aug = cfg.get("training", {}).get("spec_augment")
    if spec_aug and hasattr(model, "set_spec_augment"):
        model.set_spec_augment({**spec_aug, "seed": int(cfg["run"]["seed"])})
        log.info("spec_augment: %s", spec_aug)

    train_loader, val_loader = _build_loaders(cfg, model, log)

    tcfg = cfg["training"]
    lr = float(tcfg.get("lr", 3.0e-4))
    wd = float(tcfg.get("weight_decay", 0.01))
    grad_clip = float(tcfg.get("max_grad_norm", 1.0))
    epochs = int(tcfg.get("epochs", 10))
    log_every = int(tcfg.get("log_every_steps", 20))

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=wd)
    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * epochs
    warmup = int(total_steps * float(tcfg.get("warmup_ratio", 0.03)))

    ema_cfg = tcfg.get("ema") or {}
    ema = None
    if ema_cfg.get("enabled"):
        ema = _EMA(model.model, decay=float(ema_cfg.get("decay", 0.999)))
        log.info("EMA: enabled (decay=%.4f) — val/best uses shadow weights",
                 ema.decay)
    else:
        log.info("EMA: disabled")

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return max(1e-6, step / max(1, warmup))
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    global_step = 0
    best_val_loss = float("inf")
    t_start = time.time()
    for epoch in range(epochs):
        assert model.model is not None
        model.model.train()
        if hasattr(model, "set_dat_lambda"):
            model.set_dat_lambda(epoch)
        epoch_loss = 0.0
        n = 0
        for step, batch in enumerate(train_loader):
            opt.zero_grad(set_to_none=True)
            out = model.train_step(batch)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), grad_clip)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model.model)
            global_step += 1
            epoch_loss += float(loss.detach())
            n += 1
            if global_step % log_every == 0:
                elapsed = time.time() - t_start
                log.info(
                    "step=%d epoch=%d step_in_epoch=%d loss=%.4f lr=%.2e elapsed=%.1fs",
                    global_step, epoch, step, float(loss.detach()),
                    sched.get_last_lr()[0], elapsed,
                )
        avg_loss = epoch_loss / max(1, n)
        log.info("epoch=%d train_loss_avg=%.4f", epoch, avg_loss)

        if ema is not None:
            ema.apply_to(model.model)
        val_loss = _quick_val_loss(model, val_loader, device)
        log.info("epoch=%d val_loss=%.4f%s", epoch, val_loss,
                 " (EMA)" if ema is not None else "")

        if ema is not None:
            ema.restore(model.model)
        _save_checkpoint(model, run_dir, name="last")
        if ema is not None:
            ema.apply_to(model.model)
            _save_checkpoint(model, run_dir, name="last_ema")
            ema.restore(model.model)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if ema is not None:
                ema.apply_to(model.model)
                _save_checkpoint(model, run_dir, name="best")
                ema.restore(model.model)
            else:
                _save_checkpoint(model, run_dir, name="best")
            log.info("epoch=%d new best val_loss=%.4f (saved)", epoch, val_loss)

        _update_metrics(
            run_dir,
            last_epoch=epoch,
            train_loss=avg_loss,
            val_loss=val_loss,
            best_val_loss=best_val_loss,
            total_steps=global_step,
            elapsed_sec=time.time() - t_start,
        )

    log.info("training complete — best_val_loss=%.4f", best_val_loss)
    return run_dir

def _quick_val_loss(model: Any, val_loader: Any, device: str) -> float:
    import torch

    assert model.model is not None 
    model.model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch in val_loader:
            out = model.train_step(batch)
            total += float(out["loss"].detach())
            n += 1
    return total / max(1, n)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Config name (without .yaml)")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="key=value overrides, e.g. training.lr=1e-4 training.batch_size=4",
    )
    args = parser.parse_args(argv)
    cfg = _compose_config(args.config, args.overrides)
    train(cfg, cli_args=[*sys.argv])
    return 0

if __name__ == "__main__":
    sys.exit(main())
