"""Two-pass gas PIV. All native displacements are in pixels per exposure pair."""
from __future__ import annotations

import numpy as np


def gas_vectors(a, b, mask_a, mask_b):
    """Return x, y, dx, dy, valid in row-major order. Invalid dx, dy are NaN."""
    if not a.shape == b.shape == mask_a.shape == mask_b.shape:
        raise ValueError("Both frames and both masks must have the same shape")
    ma, mb = mask_a > 0, mask_b > 0
    left, right = a.copy(), b.copy()
    left[ma] = 0
    right[mb] = 0
    field = _multipass_piv(left, right, [64, 32], 0.5, 1.3, ma, mb, 0.25)
    return np.column_stack([field[k] for k in ("x", "y", "u", "v", "valid")]).astype(np.float32)


def _fill(patches, mask, y, x, window):
    if mask is None:
        return patches
    # Clipped indices are used only for out-of-frame windows already marked unusable.
    rows = np.clip(y, 0, mask.shape[0] - window)[:, None, None] + np.arange(window)[None, :, None]
    cols = np.clip(x, 0, mask.shape[1] - window)[:, None, None] + np.arange(window)[None, None, :]
    covered = mask[rows, cols]
    count = (~covered).sum(axis=(1, 2))
    means = patches.sum(axis=(1, 2)) / np.maximum(count, 1)
    return np.where(covered, means.astype(np.float32)[:, None, None], patches)


def _multipass_piv(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    windows: list[int],
    overlap: float,
    snr_min: float,
    mask_a: np.ndarray | None = None,
    mask_b: np.ndarray | None = None,
    mask_fraction: float = 0.25,
) -> dict[str, np.ndarray]:
    if frame_a.shape != frame_b.shape:
        raise ValueError(f"Frame dimensions differ: {frame_a.shape} / {frame_b.shape}")
    image_a = frame_a.astype(np.float32)
    image_b = frame_b.astype(np.float32)
    estimate_u = None
    estimate_v = None
    estimate_y0 = None
    estimate_x0 = None
    result = None
    for window in windows:
        step = max(int(round(window * (1.0 - overlap))), 1)
        y0, x0 = window_origins(image_a.shape, window, step)
        prior_u, prior_v = interpolate_prior(y0, x0, estimate_y0, estimate_x0, estimate_u, estimate_v)
        result = one_pass(
            image_a,
            image_b,
            y0,
            x0,
            window,
            prior_u,
            prior_v,
            snr_min,
            mask_a,
            mask_b,
            mask_fraction,
        )
        estimate_u = result["u"]
        estimate_v = result["v"]
        estimate_y0 = y0
        estimate_x0 = x0
    if result is None:
        raise ValueError("Empty window list")
    return result


def one_pass(
    image_a: np.ndarray,
    image_b: np.ndarray,
    y0: np.ndarray,
    x0: np.ndarray,
    window: int,
    prior_u: np.ndarray,
    prior_v: np.ndarray,
    snr_min: float,
    mask_a: np.ndarray | None,
    mask_b: np.ndarray | None,
    mask_fraction: float,
) -> dict[str, np.ndarray]:
    count = y0.size
    patches_a = np.zeros((count, window, window), np.float32)
    patches_b = np.zeros((count, window, window), np.float32)
    usable = np.ones(count, dtype=bool)
    shift_u = np.rint(prior_u).astype(np.int32)
    shift_v = np.rint(prior_v).astype(np.int32)
    height, width = image_a.shape
    for index in range(count):
        ya = int(y0[index])
        xa = int(x0[index])
        yb = ya + int(shift_v[index])
        xb = xa + int(shift_u[index])
        if ya < 0 or xa < 0 or ya + window > height or xa + window > width:
            usable[index] = False
            continue
        if yb < 0 or xb < 0 or yb + window > height or xb + window > width:
            usable[index] = False
            continue
        patches_a[index] = image_a[ya : ya + window, xa : xa + window]
        patches_b[index] = image_b[yb : yb + window, xb : xb + window]
        if patches_a[index].std() < 0.5 or patches_b[index].std() < 0.5:
            usable[index] = False
        if mask_fraction > 0 and (mask_a is not None or mask_b is not None):
            fraction = max(
                _mask_fraction(mask_a, ya, xa, window),
                _mask_fraction(mask_b, yb, xb, window),
            )
            if fraction > mask_fraction:
                usable[index] = False
    # Contrast was screened with zeroed pixels. Correlation uses a new
    # unmasked mean for each exposure, pass and shifted window.
    patches_a = _fill(patches_a, mask_a, y0, x0, window)
    patches_b = _fill(patches_b, mask_b, y0 + shift_v, x0 + shift_u, window)
    residual_u, residual_v, snr = correlate_patches(patches_a, patches_b)
    velocity_u = shift_u.astype(np.float32) + residual_u
    velocity_v = shift_v.astype(np.float32) + residual_v
    valid = usable & np.isfinite(snr) & (snr >= snr_min)
    valid = suppress_outliers(velocity_u, velocity_v, valid, y0, x0)
    velocity_u = np.where(valid, velocity_u, np.nan).astype(np.float32)
    velocity_v = np.where(valid, velocity_v, np.nan).astype(np.float32)
    return {
        "x": (x0 + window / 2.0).astype(np.float32),
        "y": (y0 + window / 2.0).astype(np.float32),
        "u": velocity_u,
        "v": velocity_v,
        "snr": snr.astype(np.float32),
        "valid": valid,
        "ny": int(np.unique(y0).size),
        "nx": int(np.unique(x0).size),
    }


def correlate_patches(patches_a: np.ndarray, patches_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    window = patches_a.shape[-1]
    hann = np.hanning(window).astype(np.float32)
    weight = hann[:, None] * hann[None, :]
    centered_a = (patches_a - patches_a.mean(axis=(1, 2), keepdims=True)) * weight
    centered_b = (patches_b - patches_b.mean(axis=(1, 2), keepdims=True)) * weight
    spectrum = np.fft.rfft2(centered_b) * np.conj(np.fft.rfft2(centered_a))
    correlation = np.fft.fftshift(np.fft.irfft2(spectrum, s=(window, window)), axes=(1, 2))
    flat = correlation.reshape(correlation.shape[0], -1)
    peak_index = np.argmax(flat, axis=1)
    peak_y = peak_index // window
    peak_x = peak_index % window
    offset_y, offset_x = subpixel_offset(correlation, peak_y, peak_x)
    snr = peak_ratio(correlation, peak_y, peak_x)
    return (peak_x + offset_x - window / 2.0).astype(np.float32), (peak_y + offset_y - window / 2.0).astype(np.float32), snr


def subpixel_offset(correlation: np.ndarray, peak_y: np.ndarray, peak_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count, height, width = correlation.shape
    offset_y = np.zeros(count, np.float32)
    offset_x = np.zeros(count, np.float32)
    for index in range(count):
        y = int(peak_y[index])
        x = int(peak_x[index])
        if y <= 0 or x <= 0 or y >= height - 1 or x >= width - 1:
            continue
        offset_y[index] = three_point(correlation[index, y - 1, x], correlation[index, y, x], correlation[index, y + 1, x])
        offset_x[index] = three_point(correlation[index, y, x - 1], correlation[index, y, x], correlation[index, y, x + 1])
    return offset_y, offset_x


def three_point(left: float, center: float, right: float) -> float:
    left = max(float(left), 1e-6)
    center = max(float(center), 1e-6)
    right = max(float(right), 1e-6)
    denominator = np.log(left) - 2.0 * np.log(center) + np.log(right)
    if abs(denominator) < 1e-12:
        return 0.0
    delta = (np.log(left) - np.log(right)) / (2.0 * denominator)
    if abs(delta) > 1.0:
        return 0.0
    return float(delta)


def peak_ratio(correlation: np.ndarray, peak_y: np.ndarray, peak_x: np.ndarray, radius: int = 2) -> np.ndarray:
    count = correlation.shape[0]
    ratios = np.ones(count, np.float32)
    for index in range(count):
        peak = float(correlation[index, peak_y[index], peak_x[index]])
        masked = correlation[index].copy()
        y = int(peak_y[index])
        x = int(peak_x[index])
        masked[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1] = 0.0
        second = float(masked.max())
        ratios[index] = peak / second if second > 1e-6 else 0.0
    return ratios


def suppress_outliers(
    velocity_u: np.ndarray,
    velocity_v: np.ndarray,
    valid: np.ndarray,
    y0: np.ndarray,
    x0: np.ndarray,
    threshold: float = 3.0,
) -> np.ndarray:
    rows = np.unique(y0)
    cols = np.unique(x0)
    grid_u = np.full((rows.size, cols.size), np.nan, np.float32)
    grid_v = np.full_like(grid_u, np.nan)
    row_index = {int(value): index for index, value in enumerate(rows)}
    col_index = {int(value): index for index, value in enumerate(cols)}
    kept = valid.copy()
    for index in range(y0.size):
        if not valid[index]:
            continue
        grid_u[row_index[int(y0[index])], col_index[int(x0[index])]] = velocity_u[index]
        grid_v[row_index[int(y0[index])], col_index[int(x0[index])]] = velocity_v[index]
    for index in range(y0.size):
        if not valid[index]:
            continue
        iy = row_index[int(y0[index])]
        ix = col_index[int(x0[index])]
        patch_u = grid_u[max(0, iy - 1) : iy + 2, max(0, ix - 1) : ix + 2]
        patch_v = grid_v[max(0, iy - 1) : iy + 2, max(0, ix - 1) : ix + 2]
        # The tested vector contributes to the count and both medians.
        finite = np.isfinite(patch_u)
        if int(finite.sum()) < 5:
            continue
        median_u = float(np.nanmedian(patch_u))
        median_v = float(np.nanmedian(patch_v))
        residual = np.hypot(patch_u - median_u, patch_v - median_v)
        scale = float(np.nanmedian(residual)) + 0.2
        own = float(np.hypot(velocity_u[index] - median_u, velocity_v[index] - median_v))
        if own > threshold * scale:
            kept[index] = False
    return kept


def window_origins(shape: tuple[int, int], window: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = shape
    if height < window or width < window:
        raise ValueError(f"Image {shape} smaller than window {window}")
    y0 = np.arange(0, height - window + 1, step)
    x0 = np.arange(0, width - window + 1, step)
    yy, xx = np.meshgrid(y0, x0, indexing="ij")
    return yy.ravel().astype(np.int32), xx.ravel().astype(np.int32)


def interpolate_prior(
    y0: np.ndarray,
    x0: np.ndarray,
    source_y0: np.ndarray | None,
    source_x0: np.ndarray | None,
    source_u: np.ndarray | None,
    source_v: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if source_u is None or source_y0 is None or source_x0 is None or source_v is None:
        return np.zeros(y0.shape, np.float32), np.zeros(y0.shape, np.float32)
    source = np.stack([source_y0, source_x0], axis=1).astype(np.float32)
    target = np.stack([y0, x0], axis=1).astype(np.float32)
    distance = (target[:, None, 0] - source[None, :, 0]) ** 2 + (target[:, None, 1] - source[None, :, 1]) ** 2
    nearest = np.argmin(distance, axis=1)
    prior_u = np.nan_to_num(source_u[nearest], nan=0.0).astype(np.float32)
    prior_v = np.nan_to_num(source_v[nearest], nan=0.0).astype(np.float32)
    return prior_u, prior_v


def _mask_fraction(mask: np.ndarray | None, y0: int, x0: int, window: int) -> float:
    if mask is None:
        return 0.0
    patch = mask[y0 : y0 + window, x0 : x0 + window]
    if patch.size == 0:
        return 1.0
    return float(patch.mean())
