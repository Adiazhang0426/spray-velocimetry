"""Read grayscale frames and enforce unambiguous consecutive exposure pairs."""
from pathlib import Path
import re

import cv2
import numpy as np


def read_gray(path):
    buf = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if buf.size else None
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit grayscale frame: {path}")
    return image


def pairs(folder: Path):
    """Accept a common prefix followed by four final digits."""
    frames = {}
    prefix = None
    for path in folder.iterdir():
        if path.suffix.lower() not in {".tif", ".tiff", ".png", ".bmp"}:
            continue
        # Camera filenames can include a numeric timestamp immediately before the counter.
        match = re.fullmatch(r"(.*)([0-9]{4})", path.stem)
        if match is None or prefix not in (None, match[1]):
            raise ValueError(f"Use one recording with a common prefix and a four-digit counter: {path}")
        prefix = match[1]
        index = int(match[2])
        if index in frames:
            raise ValueError(f"Duplicate frame {index} in {folder}")
        frames[index] = path
    if not frames:
        raise ValueError(f"No frames in {folder}")
    start = min(frames)
    if start % 2 or len(frames) % 2 or max(frames) != start + len(frames) - 1:
        raise ValueError(f"Expected consecutive even/odd frame pairs in {folder}")
    return [(i // 2, frames[i], frames[i+1]) for i in range(start, start + len(frames), 2)]
