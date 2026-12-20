"""DeepFlow predicts the search position. The reported displacement joins two centroids."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def track(a, b):
    """Input is two 0/255 masks. Return x, y, dx, dy and two zero-based detection indices."""
    if not hasattr(getattr(cv2, "optflow", None), "createOptFlow_DeepFlow"):
        raise RuntimeError("DeepFlow requires opencv-contrib-python. Install only one OpenCV distribution.")
    flow = cv2.optflow.createOptFlow_DeepFlow().calc(a, b, None)
    if not np.isfinite(flow).all():
        raise RuntimeError("DeepFlow produced non-finite values")
    first = droplets_from_mask(a, flow, 16, 8000)
    last = droplets_from_mask(b, None, 16, 8000)
    matches = _assign(first, last)
    i = np.flatnonzero(matches >= 0)
    j = matches[i]
    return np.column_stack([
        first["x"][i], first["y"][i],
        last["x"][j] - first["x"][i], last["y"][j] - first["y"][i], i, j,
    ])


def _assign(a, b):
    """Each source may choose a private unmatched column at a cost of 18."""
    n, m = a["count"], b["count"]
    match = np.full(n, -1, np.int32)
    if not n or not m:
        return match
    predicted = np.c_[a["x"] + a["prior_u"], a["y"] + a["prior_v"]]
    candidates = np.c_[b["x"], b["y"]]
    distance = np.linalg.norm(candidates[None, :, :] - predicted[:, None, :], axis=2)
    limit = np.clip(np.hypot(a["prior_u"], a["prior_v"]) + 8, 18, 40)
    cost = distance + 0.3 * np.abs(a["diameter"][:, None] - b["diameter"][None, :])
    cost[distance > limit[:, None]] = 1e6
    augmented = np.full((n, m + n), 1e6, dtype=cost.dtype)
    augmented[:, :m] = cost
    augmented[np.arange(n), m + np.arange(n)] = 18.0
    rows, cols = linear_sum_assignment(augmented)
    accept = (cols < m) & (augmented[rows, cols] < 18.0)
    match[rows[accept]] = cols[accept]
    return match


def droplets_from_mask(mask: np.ndarray, flow: np.ndarray | None, min_area: int, max_area: int) -> dict:
    binary = (mask > 0).astype(np.uint8)
    count, labels = cv2.connectedComponents(binary, connectivity=8)
    if count <= 1:
        return _empty_droplets()
    ys, xs = np.nonzero(labels)
    component = labels[ys, xs]
    area = np.bincount(component, minlength=count).astype(np.float64)
    sum_x = np.bincount(component, weights=xs.astype(np.float64), minlength=count)
    sum_y = np.bincount(component, weights=ys.astype(np.float64), minlength=count)
    keep = (area >= min_area) & (area <= max_area)
    keep[0] = False
    index = np.flatnonzero(keep)
    center_x = sum_x[index] / area[index]
    center_y = sum_y[index] / area[index]
    diameter = np.sqrt(4.0 * area[index] / np.pi)
    prior_u = np.zeros(index.size, np.float32)
    prior_v = np.zeros(index.size, np.float32)
    if flow is not None and index.size:
        sum_u = np.bincount(component, weights=flow[ys, xs, 0].astype(np.float64), minlength=count)
        sum_v = np.bincount(component, weights=flow[ys, xs, 1].astype(np.float64), minlength=count)
        prior_u = (sum_u[index] / area[index]).astype(np.float32)
        prior_v = (sum_v[index] / area[index]).astype(np.float32)
    return {
        "count": int(index.size),
        "x": center_x.astype(np.float32),
        "y": center_y.astype(np.float32),
        "diameter": diameter.astype(np.float32),
        "prior_u": prior_u,
        "prior_v": prior_v,
    }


def _empty_droplets() -> dict:
    return {
        "count": 0,
        "x": np.zeros(0, np.float32),
        "y": np.zeros(0, np.float32),
        "diameter": np.zeros(0, np.float32),
        "prior_u": np.zeros(0, np.float32),
        "prior_v": np.zeros(0, np.float32),
    }
