"""Duplicate structure relevant to the statistics (audit addition).

1. Test-set duplicate groups: test images are joined into one group when their MD5 is equal or
   their 256-bit dHash differs by <= 2 bits (same rule as the leakage filter). Statistical tests
   and bootstrap CIs use one value per group, so duplicates are not counted as independent.
2. Train/validation proximity: for each validation image, the Hamming distance to the nearest
   training-subset image. Near copies between training and validation make the validation
   accuracy optimistic (patient identifiers are unavailable, so slices of one patient can be split).
Outputs: outputs/test_dup_groups.csv, outputs/dup_summary.json
"""
import json

import numpy as np
import pandas as pd
import torchvision
from PIL import Image

from a2_common import RAW_TRAIN_ROOT, RAW_TEST_ROOT, SPLIT_PATH, ROOT, file_md5

OUT = ROOT / "outputs"


def dhash_bits(path, size=16):
    im = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    return (a[:, 1:] > a[:, :-1]).flatten()


te = torchvision.datasets.ImageFolder(str(RAW_TEST_ROOT))
tr = torchvision.datasets.ImageFolder(str(RAW_TRAIN_ROOT))
split = json.loads(SPLIT_PATH.read_text())

# ------------------------------------------------------------------ test groups (union-find)
H = np.stack([dhash_bits(p) for p, _ in te.samples])
md5 = [file_md5(p) for p, _ in te.samples]
n = len(H)
parent = list(range(n))


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


D = (H[:, None, :] != H[None, :, :]).sum(-1)
for i in range(n):
    for j in range(i + 1, n):
        if md5[i] == md5[j] or D[i, j] <= 2:
            parent[find(i)] = find(j)
groups = [find(i) for i in range(n)]
gmap = {g: k for k, g in enumerate(sorted(set(groups)))}
df = pd.DataFrame({"test_idx": range(n), "group": [gmap[g] for g in groups],
                   "label": [te.classes[y] for _, y in te.samples]})
df["group_size"] = df.groupby("group").test_idx.transform("size")
conflict = df.groupby("group").label.nunique().gt(1).sum()
df.to_csv(OUT / "test_dup_groups.csv", index=False)

# ------------------------------------------------------------------ train/val proximity
Htr = np.stack([dhash_bits(tr.samples[i][0]) for i in split["train"]])
Hva = np.stack([dhash_bits(tr.samples[i][0]) for i in split["val"]])
dmin = (Hva[:, None, :] != Htr[None, :, :]).sum(-1).min(1)
# reference: nearest training image for each test image (test images are a different source)
dmin_test = (H[:, None, :] != Htr[None, :, :]).sum(-1).min(1)
summary = {
    "test_images": n, "test_groups": int(df.group.nunique()),
    "test_images_in_multi_image_groups": int((df.group_size > 1).sum()),
    "test_groups_with_label_conflict": int(conflict),
    "val_images": int(len(Hva)),
    "val_nearest_train_hamming": {"<=2": int((dmin <= 2).sum()), "<=8": int((dmin <= 8).sum()),
                                  "<=16": int((dmin <= 16).sum()), "median": float(np.median(dmin))},
    "test_nearest_train_hamming": {"<=2": int((dmin_test <= 2).sum()), "<=8": int((dmin_test <= 8).sum()),
                                   "<=16": int((dmin_test <= 16).sum()), "median": float(np.median(dmin_test))},
}
(OUT / "dup_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
