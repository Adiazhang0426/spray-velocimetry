"""Conditional averaging on complete 48-pixel cells, starting at pixel (8, 8)."""
import numpy as np


def shape_of_grid(shape):
    # PIV centres start at 16 pixels, with a 16-pixel pitch.
    return tuple(((length // 16 - 1) * 16) // 48 for length in shape)


def locate(data, shape):
    ny, nx = shape_of_grid(shape)
    i, j = np.floor((data[:, :2] - 8) / 48).astype(int).T
    inside = (i >= 0) & (j >= 0) & (i < nx) & (j < ny) & np.isfinite(data[:, 2:4]).all(1)
    return inside, j[inside] * nx + i[inside], ny * nx


def bin_pair(data, shape):
    """Flattened row-major cells. Empty rows have count and mean set to zero internally."""
    ok, indices, n = locate(data, shape)
    count = np.bincount(indices, minlength=n)
    total = np.array([np.bincount(indices, weights=v, minlength=n) for v in data[ok, 2:4].T]).T
    return np.c_[count, total / np.maximum(count, 1)[:, None]]


def _field(stack, factor, common=None):
    available = stack[:, :, 0] > 0
    if common is not None:
        available &= common
    count = np.where(available, stack[:, :, 0], 0).sum(0).astype(int)
    n = available.sum(0)
    uv = (stack[:, :, 1:] * available[:, :, None]).sum(0) * factor / np.maximum(n, 1)[:, None]
    return count, n, uv


def mean_fields(liquid, gas, shape, factor):
    """Return velocity in m/s with samples and pairs for each mean. No imputation."""
    ny, nx = shape_of_grid(shape)
    y, x = np.indices((ny, nx))
    result = {"x_px": 32 + 48*x, "y_px": 32 + 48*y}
    both = (liquid[:, :, 0] > 0) & (gas[:, :, 0] > 0)
    paired_count = np.where(both, liquid[:, :, 0], 0).sum(0)
    for name, stack, common in [
        ("liquid", liquid, None), ("gas", gas, None),
        ("paired_liquid", liquid, both), ("paired_gas", gas, both),
    ]:
        count, frames, uv = _field(stack, factor, common)
        if common is not None:
            valid = paired_count >= 15
        elif name == "liquid":
            valid = count >= 15
        else:
            valid = frames >= 30
        uv[~valid] = np.nan
        result[name + "_ms"] = uv.reshape(ny, nx, 2)
        result[name + "_samples"] = count.reshape(ny, nx)
        result[name + "_pairs"] = frames.reshape(ny, nx)
    result["liquid_minus_gas_ms"] = result["paired_liquid_ms"] - result["paired_gas_ms"]
    return result


def local_motion(tracks, gas, gas_bins, shape):
    """Keep in-region tracks. Missing neighbors propagate NaN, even at zero weight."""
    valid, idx, _ = locate(tracks, shape)
    r = tracks[valid, :4]
    coarse = gas_bins[idx]
    cell = np.where((coarse[:, 0] > 0)[:, None], coarse[:, 1:], np.nan)
    xs, ys = [np.unique(x) for x in gas[:, :2].T]
    velocity = gas[:, 2:4].reshape(len(ys), len(xs), 2)
    tx, ty = ((r[:, :2] - [xs[0], ys[0]]) / 16.).T
    inside = (tx >= 0) & (ty >= 0) & (tx <= len(xs)-1) & (ty <= len(ys)-1)
    x = np.clip(np.floor(tx).astype(int), 0, len(xs)-2)
    y = np.clip(np.floor(ty).astype(int), 0, len(ys)-2)
    a, b = (tx-x)[:, None], (ty-y)[:, None]
    local = ((1-a) * ((1-b)*velocity[y, x] + b*velocity[y+1, x])
             + a * ((1-b)*velocity[y, x+1] + b*velocity[y+1, x+1]))
    local[~inside] = np.nan
    return np.c_[r, cell, local]
