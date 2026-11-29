"""Shortcut-reducing preprocessing (identical for training and testing, no label information).

The baseline run showed that image size, aspect ratio, background fraction and brightness differ
systematically between classes in the training folder and between training and testing. Each
image is therefore:
  1. converted to greyscale,
  2. cropped to the bounding box of the head (convex hull of the Otsu-based foreground, v2) + 4% margin,
  3. zero-padded to a square (aspect ratio preserved, head centred),
  4. intensity-standardised: 1st..99th percentile of the head pixels mapped to 0..1 (clipped),
  5. resized to 256x256 and saved as 8-bit PNG under data/brain_mri_preprocessed/<split>/<class>/.
Also writes figures/preprocessing_examples.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from a2_common import RAW_TRAIN_ROOT, RAW_TEST_ROOT, PRE_ROOT, CLASS_NAMES, PRETTY, ROOT, head_mask_hull

OUT_SIZE = 256
MARGIN = 0.04


def head_mask_raw(a):
    """Head mask = convex hull of the main foreground components (v2).

    v1 (Otsu threshold -> largest component -> hole filling) failed when the brightest
    structure was an open skull/scalp ring: the holes could not be filled, the mask covered only
    the ring, and the brain interior was then zeroed (19 training and 28 test images were
    affected). The convex hull cannot hollow out the head.
    """
    return head_mask_hull(a)


def preprocess(path):
    a = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    m = head_mask_raw(a)
    if m.sum() < 0.02 * m.size:          # mask failed -> keep full image
        m = np.ones_like(m)
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my, mx = int(MARGIN * (y1 - y0)), int(MARGIN * (x1 - x0))
    y0, y1 = max(0, y0 - my), min(a.shape[0], y1 + my)
    x0, x1 = max(0, x0 - mx), min(a.shape[1], x1 + mx)
    crop, mcrop = a[y0:y1, x0:x1], m[y0:y1, x0:x1]
    lo, hi = np.percentile(crop[mcrop], [1, 99])
    crop = np.clip((crop - lo) / max(hi - lo, 1e-6), 0, 1)
    crop[~ndi.binary_dilation(mcrop, iterations=2)] = 0      # remove background text/noise outside head
    h, w = crop.shape
    s = max(h, w)
    sq = np.zeros((s, s), np.float32)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
    im = Image.fromarray((sq * 255).round().astype(np.uint8)).resize((OUT_SIZE, OUT_SIZE), Image.BILINEAR)
    return im, a


if __name__ == "__main__":
    examples = {}
    for split, src in (("training", RAW_TRAIN_ROOT), ("testing", RAW_TEST_ROOT)):
        n = 0
        for c in CLASS_NAMES:
            dst = PRE_ROOT / split / c
            dst.mkdir(parents=True, exist_ok=True)
            for f in sorted((src / c).iterdir()):
                im, raw = preprocess(f)
                im.save(dst / (f.stem + ".png"))
                n += 1
                if (split, c) not in examples:
                    examples[(split, c)] = (raw, np.asarray(im))
        print(split, n, "images ->", PRE_ROOT / split)

    fig, ax = plt.subplots(4, 4, figsize=(11, 11.5))
    for j, c in enumerate(CLASS_NAMES):
        for i, split in enumerate(("training", "testing")):
            raw, pre = examples[(split, c)]
            ax[2 * i, j].imshow(raw, cmap="gray")
            ax[2 * i, j].set_title(f"{split} / {PRETTY[c]}\nraw {raw.shape[1]}x{raw.shape[0]}", fontsize=9)
            ax[2 * i + 1, j].imshow(pre, cmap="gray", vmin=0, vmax=255)
            ax[2 * i + 1, j].set_title("preprocessed 256x256", fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle("Head crop, square padding and intensity standardisation (first file of each folder)")
    fig.tight_layout()
    (ROOT / "outputs" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "outputs" / "figures" / "preprocessing_examples.png", dpi=150)
