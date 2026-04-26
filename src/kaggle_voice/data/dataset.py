
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # torch is a hard dep of the project, but guard for doc builds
    Dataset = object  # type: ignore[misc,assignment]

from .audio import load_wav

class ManifestDataset(Dataset):

    def __init__(
        self,
        manifest_path: str | Path,
        sample_rate: int = 16_000,
        min_duration_sec: float = 0.0,
        max_duration_sec: float = 30.0,
        as_tensor: bool = True,
    ) -> None:
        self.path = Path(manifest_path)
        self.sample_rate = sample_rate
        self.as_tensor = as_tensor
        rows = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        # duration_sec may be absent (old manifest) or explicitly null in JSON
        # when `make manifests` was run without --measure-duration. In both
        # cases, fall back to 0.0 so the row is kept (min_duration_sec is 0
        # by default). Length filtering with max_duration_sec is a no-op on
        # unmeasured rows — that's deliberate: duration-filtering requires
        # measured manifests.
        def _dur(r: dict[str, Any]) -> float:
            v = r.get("duration_sec")
            return float(v) if v is not None else 0.0

        self.rows = [
            r for r in rows
            if min_duration_sec <= _dur(r) <= max_duration_sec
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        wav, sr = load_wav(row["path"], target_sr=self.sample_rate)
        if self.as_tensor:
            wav = torch.from_numpy(wav)
        return {
            "id": row["id"],
            # Relative filename (with split prefix, e.g., "test/xyz.mp3") —
            # needed by submission builder to join on sample_submission.csv.
            "filename": row.get("filename"),
            "wav": wav,
            "sr": sr,
            "label": row.get("label"),
            "spk_id": row.get("spk_id"),
            "domain": row.get("domain"),
        }

    @property
    def speaker_ids(self) -> list[str | None]:
        return [r.get("spk_id") for r in self.rows]

class AugmentedDataset(Dataset):

    def __init__(self, base: ManifestDataset, augmenter: Any) -> None:
        self.base = base
        self.augmenter = augmenter

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import numpy as np

        row = self.base[idx]
        wav = row["wav"]
        if hasattr(wav, "numpy"):
            arr = wav.numpy()
            is_tensor = True
        else:
            arr = np.asarray(wav, dtype=np.float32)
            is_tensor = False
        augmented = self.augmenter(arr, row["sr"], spk_id=row.get("spk_id"),
                                    clip_id=row.get("id"))
        if is_tensor:
            augmented = torch.from_numpy(augmented)
        out = dict(row)
        out["wav"] = augmented
        return out

    @property
    def speaker_ids(self):
        return self.base.speaker_ids
