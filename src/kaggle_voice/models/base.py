from __future__ import annotations

from typing import Any, Protocol, runtime_checkable
import torch


@runtime_checkable
class ASRModel(Protocol):
    name: str
    family: str

    def load(self, cfg: dict[str, Any]) -> None:
        ...

    def to(self, device: torch.device | str) -> ASRModel:  # type: ignore[name-defined]
        ...

    def trainable_parameters(self) -> list[torch.nn.Parameter]:  # type: ignore[name-defined]
        ...

    def train_step(self, batch: dict[str, Any]) -> dict[str, Any]:
        ...

    def transcribe(self, wav: torch.Tensor, sr: int) -> str:
        ...

    def state_dict(self) -> dict[str, Any]:
        ...

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        ...
