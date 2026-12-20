"""Build the two training partitions from synchronized A/B pairs in separate recordings."""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2

from spray.frames import pairs, read_gray


def permutation(pressure, split, start, stop):
    """One derangement of gas pairs per block, preserving the exposure order."""
    liquid = list(range(start, stop))
    gas = liquid.copy()
    if len(gas) < 2:
        raise ValueError("Each block needs at least two pairs")
    rng = random.Random(f"42/{pressure}/{split}")
    while any(i == j for i, j in zip(liquid, gas)):
        rng.shuffle(gas)
    return zip(liquid, gas)


def build(raw, out, pressures, train_pairs, selection_pairs):
    blocks = {"train": (0, train_pairs), "val": (train_pairs, train_pairs + selection_pairs)}
    if min(train_pairs, selection_pairs) < 2:
        raise ValueError("At least two pairs per block are required")
    if len(set(pressures)) != len(pressures):
        raise ValueError("Duplicate pressure labels")
    records = {}
    for p in pressures:
        records[p] = []
        for phase in ("oil", "gas"):
            sequence = pairs(raw / phase / f"{p}_img")
            if sequence[0][0] != 0 or len(sequence) < train_pairs + selection_pairs:
                raise ValueError(f"Expected at least {train_pairs + selection_pairs} pairs starting at 0000 for {phase} {p}")
            records[p].append(sequence)

    out.mkdir(parents=True, exist_ok=False)
    shape = None
    for split, (start, stop) in blocks.items():
        for folder in ("mix", "mask"):
            (out / split / folder).mkdir(parents=True)
        with (out / split / "frames.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["pressure_kpa", "liquid_pair", "gas_pair", "exposure", "mix", "mask"])
            for p, (liquid, gas) in records.items():
                for i, j in permutation(p, split, start, stop):
                    for side in (0, 1):
                        a = read_gray(liquid[i][1+side])
                        b = read_gray(gas[j][1+side])
                        if shape is None:
                            shape = a.shape
                        if a.shape != shape or b.shape != shape or min(shape) < 32:
                            raise ValueError("Use one image size throughout, at least 32 pixels in each dimension")
                        name = f"p{p}_{2*i+side:04d}.png"
                        mix = f"{split}/mix/{name}"
                        mask = f"{split}/mask/{name}"
                        # Saturating addition. The foreground label comes only from the liquid exposure.
                        for dest, image in [(mix, cv2.add(a, b)), (mask, cv2.compare(a, 40, cv2.CMP_GE))]:
                            (out / dest).write_bytes(cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes())
                        writer.writerow([p, i, j, "AB"[side], mix, mask])
                print(f"{split} {p} kPa: {2*(stop-start)} frames", flush=True)
    config = dict(pressures=pressures, shape=shape, blocks=blocks, gray=40, pairing_seed=42)
    (out / "protocol.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pressures", type=float, nargs="+", default=[0.5, 1., 1.5, 2., 2.5, 3., 3.5])
    parser.add_argument("--train-pairs", type=int, default=200)
    parser.add_argument("--selection-pairs", type=int, default=25)
    args = parser.parse_args()
    build(args.raw, args.out, [str(p) for p in args.pressures], args.train_pairs, args.selection_pairs)


if __name__ == "__main__":
    main()
