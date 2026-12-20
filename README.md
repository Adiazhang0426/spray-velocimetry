# Spray velocimetry from mixed Mie-scattering images

[中文使用说明](README.zh-CN.md)

Recover liquid tracks and gas velocities from a single grayscale recording with alternating exposures. One U-Net mask per exposure serves two measurements. Liquid centroids are tracked using a DeepFlow prediction and one-to-one assignment. For gas particle image velocimetry (PIV), the masked intensities are replaced by the unmasked mean of each interrogation window.

This source distribution contains the method, training and inference. Experimental recordings and trained parameters are separate. Use a compatible checkpoint or train one with your own paired recordings. The software measures planar motion of visible image features. A connected component may contain more than one droplet.

## Setup

Run the commands from this folder in an isolated Python 3.10 environment. The reference environment used Python 3.10.16, PyTorch 2.5.0 with CUDA 11.8, OpenCV contrib 4.11.0.86, NumPy 1.26.4 and SciPy 1.14.1. Install the PyTorch build for your hardware first if you need GPU support. Install one OpenCV distribution in the environment. DeepFlow requires the contrib modules.

```shell
python -m pip install -r requirements.txt
python measure.py --help
```

CUDA is used when available. The CPU path works without CUDA. PyTorch uses mixed precision on CUDA. Rounding near a decision threshold can differ across devices.

## Run on a mixed recording

Supply one directory per recording. Use single-channel 8-bit grayscale images of a common size, at least 64 pixels per side. Use PNG, TIFF or BMP with a common prefix and a four-digit frame counter. A pair consists of an even frame and its next odd frame, e.g. frame0000.tif and frame0001.tif. Gaps, duplicate indices, mixed prefixes and incomplete pairs stop processing. Direct each run to a new folder.

```shell
python measure.py --frames data/mixed --weights weights/best.pt --dt-us 20 --um-per-pixel 55.4 --out results/run01
python measure.py --frames data/mixed --weights weights/best.pt --masks-only --out results/masks
```

The first command uses the 3.5 kPa setup as an example. **Supply the actual interval within each exposure pair** and the object-plane scale for your recording. The reference scale was 55.4 micrometres per pixel. Positive x points right and positive y points down. Both displacement components are multiplied by micrometres per pixel divided by microseconds to obtain m/s.

| Reference swirler pressure (kPa) | Interval within a pair (µs) |
|---|---:|
| 0.5, 1.0, 1.5 | 60 |
| 2.0, 2.5 | 40 |
| 3.0, 3.5 | 20 |

The reference checkpoint was selected at epoch 20. Its SHA-256 is `ace17e9fe80adc8db08f8d103ba5a2e24ed03bb41f013f3d93016693f3c8a0d1`. Checkpoints saved by `train.py` use the same model keys. Load only trusted files.

### Outputs

- `run.json` records the frame list, scale, time interval, software versions, device and weight hash. Input names are preserved locally.
- `mask_NNNN.png` marks liquid pixels with 255 and other pixels with 0. Mask-only mode stops here.
- `pair_NNNN.npz` contains the arrays below. Pair indices are the even frame index divided by two. Positions and displacements are in **pixels**.
- `fields.npz` contains grid coordinates in pixels, pair counts, sample counts and mean velocities in **m/s**. Missing velocities are NaN. Keep the counts when comparing measurements.

| Pair array | Columns in order |
|---|---|
| `tracks` | start x, start y, liquid dx, dy, detection index A, detection index B. The two indices are zero-based within their respective filtered detection lists and apply only to this pair. |
| `gas` | window center x, y, gas dx, dy, validity (1 or 0). A rejected vector has NaN displacement. |
| `local` | start x, y, liquid dx, dy, gas cell dx, dy, gas interpolated dx, dy. Only tracks starting within the grid are included. Interpolation needs four valid neighbors. |

The field prefixes are `liquid`, `gas`, `paired_liquid` and `paired_gas`. For each prefix, `_ms` contains the rightward and downward components on the last axis, `_pairs` counts contributing pairs, and `_samples` counts tracks or gas vectors. Grid centers are `x_px` and `y_px`. The signed `liquid_minus_gas_ms` field uses the paired means.

```python
import json
from pathlib import Path
import numpy as np

out = Path("results/run01")
run = json.loads((out / "run.json").read_text(encoding="utf-8"))
pair_id = run["pairs"][0][0]
with np.load(out / f"pair_{pair_id:04d}.npz") as pair:
    velocity = pair["tracks"][:, 2:4] * run["um_per_pixel"] / run["dt_us"]
    print("Liquid velocities in m/s", velocity[:3])
with np.load(out / "fields.npz") as fields:
    dv = fields["liquid_minus_gas_ms"][..., 1]
    print("Cells with a paired mean", np.isfinite(dv).sum())
```

## Train a mask model

Use separate liquid-only and gas-only recordings at each pressure. Under `data/source`, create `oil/0.5_img` and `gas/0.5_img`, then the equivalent directories for 1.0 through 3.5 in 0.5 kPa steps. The counter starts at 0000 in each folder. Both source types must have the same shape. Each preparation or training command expects a fresh output directory.

```shell
python prepare.py --raw data/source --out data/prepared
python train.py --data data/prepared --out runs/run01 --epochs 24 --batch-size 2 --num-workers 2 --seed 42
python measure.py --frames data/mixed --weights runs/run01/best.pt --dt-us 20 --out results/trained
```

The reference recording has 250 pairs per condition. Preparation uses pairs 0–199 for optimization and 200–224 for checkpoint selection. Later pairs are left untouched. Within each block the gas pairs are permuted without replacement or identical pair indices. A and B remain in order. Images are added with 8-bit saturation. A liquid pixel has intensity at least 40 in the source liquid image. `protocol.json` and the per-block manifests describe the resulting inputs. If needed, set `--pressures 0.5 3.5`, `--train-pairs` and `--selection-pairs` explicitly. Each block needs at least two pairs.

Training removes components below 9 pixels from optimization labels only. Augmentation uses independent horizontal and vertical flips and a brightness multiplier of 0.85–1.15. The objective combines weighted binary cross entropy (positive weight 3) and soft Dice loss. AdamW starts at 0.0003 with weight decay 0.0001 and cosine decay to 0.000001. Selection uses the equally weighted mean of per-pressure Dice at 0.5. Training stops after ten epochs without improvement. Outputs are `best.pt`, `last.pt`, `settings.json` and `history.csv`. Use `--num-workers 0` for single-process loading. Full-resolution training can require substantial memory.

## Processing choices

| Module | Operation |
|---|---|
| `spray/model.py` and `spray/mask.py` | U-Net with 32 initial channels, sigmoid cutoff 0.5, enclosed holes filled, components smaller than 4 pixels removed |
| `spray/tracking.py` | Binary-mask DeepFlow, 8-connected areas 16–8000 pixels, component mean prediction, one-to-one matching by distance plus 0.3 times the equivalent-diameter difference. Each source has a private unmatched option at cost 18. A real link must cost less than 18. |
| `spray/gas.py` | Two passes with 64- and 32-pixel windows and 50% overlap. The second window follows the rounded coarse displacement. The contrast screen uses zeroed pixels. Correlation uses a separate local mean for each window and exposure. Peak ratio at least 1.3 and mask coverage at most 25%. The 3×3 normalized median filter includes the central vector, with at least five valid vectors, a 0.2-pixel offset and cutoff 3. |
| `spray/grid.py` | Complete 48-pixel cells starting at (8, 8). Mean within each pair first, then equal weight per nonempty pair. Independent means need 15 liquid tracks or 30 contributing gas pairs. Paired means use only pairs containing both phases in the cell and require 15 liquid tracks on this subset. |

For 1280×1024 images the grid has 21 rows and 26 columns. A short run can yield valid per-pair vectors and no independent mean gas field. Overlapping windows can assign different intensities to the same masked pixel. A single globally filled gas image cannot reproduce those correlations.
