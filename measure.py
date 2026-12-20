"""Separate mixed exposure pairs and recover liquid tracks and gas PIV."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from spray.frames import pairs, read_gray
from spray.gas import gas_vectors
from spray.grid import bin_pair, local_motion, mean_fields
from spray.mask import mask_from_probability
from spray.model import LiquidMaskUNet
from spray.tracking import track


@torch.inference_mode()
def predict(model, image, device):
    x = torch.from_numpy(image.astype(np.float32) / 255.0)[None, None].to(device)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        logits = model(x)
    prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
    if not np.isfinite(prob).all():
        raise RuntimeError("Non-finite liquid probabilities")
    return mask_from_probability(prob, threshold=0.5, fill_holes=True, min_area=4)


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = LiquidMaskUNet(base_channels=state.get("base_channels", 32))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def measure(args):
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    frames = pairs(args.frames)
    model = load_model(args.weights, device)
    args.out.mkdir(parents=True, exist_ok=False)
    info = dict(weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                device=str(device), torch=str(torch.__version__), opencv=cv2.__version__,
                dt_us=args.dt_us, um_per_pixel=args.um_per_pixel, masks_only=args.masks_only,
                pairs=[(i, a.name, b.name) for i, a, b in frames])
    (args.out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    liquid_bins, gas_bins = [], []
    shape = None
    for index, left, right in frames:
        a, b = read_gray(left), read_gray(right)
        if shape is None:
            shape = a.shape
        if a.shape != shape or b.shape != shape or min(shape) < 64:
            raise ValueError("Expected uniform images at least 64 pixels along each axis")
        ma, mb = predict(model, a, device), predict(model, b, device)
        for side, mask in enumerate((ma, mb)):
            path = args.out / f"mask_{2*index+side:04d}.png"
            path.write_bytes(cv2.imencode(".png", mask)[1].tobytes())
        if args.masks_only:
            continue
        liquid = track(ma, mb)
        gas = gas_vectors(a, b, ma, mb)
        liquid_bins.append(bin_pair(liquid, shape))
        gas_bins.append(bin_pair(gas, shape))
        local = local_motion(liquid, gas, gas_bins[-1], shape)
        np.savez_compressed(args.out / f"pair_{index:04d}.npz",
                            tracks=liquid, gas=gas, local=local)
        print(f"Pair {index}: {len(liquid)} tracks, {int(gas[:, 4].sum())} gas vectors", flush=True)
    if not args.masks_only:
        factor = args.um_per_pixel / args.dt_us
        fields = mean_fields(np.stack(liquid_bins), np.stack(gas_bins), shape, factor)
        np.savez_compressed(args.out / "fields.npz", **fields)
        if len(frames) < 30:
            print("Fewer than 30 pairs. Independent gas means are unavailable by design.")
    print(f"Completed {len(frames)} pairs in {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", required=True, type=Path, help="One recording of alternating A/B exposures")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True, help="A new output directory")
    parser.add_argument("--dt-us", type=float, help="Time within an exposure pair in microseconds")
    parser.add_argument("--um-per-pixel", type=float, default=55.4, help="Object-plane calibration")
    parser.add_argument("--masks-only", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.masks_only and (args.dt_us is None or not 0 < args.dt_us < np.inf):
        parser.error("--dt-us must be positive for velocity measurements")
    if not 0 < args.um_per_pixel < np.inf:
        parser.error("--um-per-pixel must be positive")
    if args.out.exists():
        parser.error("Choose a new --out directory")
    measure(args)


if __name__ == "__main__":
    main()
