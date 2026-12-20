"""Shared liquid mask for tracking and gas PIV."""
from __future__ import annotations

import cv2
import numpy as np


def mask_from_probability(
    probability: np.ndarray,
    threshold: float = 0.5,
    fill_holes: bool = True,
    min_area: int = 4,
) -> np.ndarray:
    mask = np.where(probability >= threshold, np.uint8(255), np.uint8(0))
    if fill_holes:
        mask = _fill_holes(mask)
    if min_area > 1:
        mask = remove_small_components(mask, min_area)
    return mask


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Remove small eight-connected foreground components."""
    if min_area <= 1:
        return mask
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    kept = keep[labels]
    if np.issubdtype(mask.dtype, np.floating):
        return kept.astype(mask.dtype)
    return kept.astype(np.uint8) * np.uint8(255)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inverse = cv2.bitwise_not(padded)
    flood_mask = np.zeros((inverse.shape[0] + 2, inverse.shape[1] + 2), np.uint8)
    cv2.floodFill(inverse, flood_mask, (0, 0), 0)
    holes = inverse[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)
