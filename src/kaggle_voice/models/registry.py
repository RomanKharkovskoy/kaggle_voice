from __future__ import annotations

from importlib import import_module
from typing import Any

_ADAPTERS: dict[str, tuple[str, str]] = {
    "small_ctc": ("kaggle_voice.models.small_ctc_adapter",  "SmallCTCAdapter"),
}

def list_models() -> list[str]:
    return sorted(_ADAPTERS.keys())

def get_model(family: str, cfg: dict[str, Any]):
    if family not in _ADAPTERS:
        raise ValueError(f"Unknown model family: {family!r}. Known: {list_models()}")
    mod_path, cls_name = _ADAPTERS[family]
    mod = import_module(mod_path)
    cls = getattr(mod, cls_name)
    inst = cls()
    inst.load(cfg)
    return inst
