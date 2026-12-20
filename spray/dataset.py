"""Training images and paired intensity/geometry augmentation."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .frames import read_gray
from .mask import remove_small_components


class LiquidPairDataset(Dataset):
    def __init__(
        self,
        pairs: list[tuple[Path, Path, str]],
        augment: bool = False,
        min_label_area: int = 9,
    ) -> None:
        self.pairs = list(pairs)
        self.augment = augment
        self.min_label_area = min_label_area

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        mix_path, oil_path, stem = self.pairs[index]
        image = read_gray(mix_path).astype(np.float32) / 255.0
        mask = (read_gray(oil_path) >= 127).astype(np.float32)
        mask = remove_small_components(mask, self.min_label_area)
        if image.shape != mask.shape:
            raise ValueError(f"{stem}  image and label shapes differ: {image.shape} / {mask.shape}")
        if self.augment:
            image, mask = _augment(image, mask)
        return (
            torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0),
            torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0),
            stem,
        )


def _augment(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if random.random() < 0.5:
        image = np.flip(image, axis=1)
        mask = np.flip(mask, axis=1)
    if random.random() < 0.5:
        image = np.flip(image, axis=0)
        mask = np.flip(mask, axis=0)
    scale = random.uniform(0.85, 1.15)
    image = np.clip(image * scale, 0.0, 1.0)
    return image, mask
