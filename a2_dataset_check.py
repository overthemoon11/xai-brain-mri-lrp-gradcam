"""Task 1/2 evidence: inventory, readability, duplicate checks and the train/validation split.

Outputs:
  outputs/dataset_inventory.csv   per-class counts
  outputs/duplicates.csv          exact (MD5) and near (8x8 average-hash) duplicates
  outputs/split.json              training / validation indices (into ImageFolder order)
  outputs/dataset_check_log.txt   console log
"""
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torchvision
from PIL import Image
from sklearn.model_selection import train_test_split

from a2_common import TRAIN_ROOT, TEST_ROOT, OUT, SEED, file_md5

log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log_lines.append(s)


def dhash(path, size=16):
    """256-bit difference hash (horizontal gradient signs of a 17x16 greyscale thumbnail)."""
    im = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    return "".join("1" if v else "0" for v in (a[:, 1:] > a[:, :-1]).flatten())


NEAR_DUP_BITS = 2   # max Hamming distance (of 256 bits) treated as a near duplicate


train = torchvision.datasets.ImageFolder(root=str(TRAIN_ROOT))
test = torchvision.datasets.ImageFolder(root=str(TEST_ROOT))
log("TRAIN_ROOT =", TRAIN_ROOT)
log("TEST_ROOT  =", TEST_ROOT)
log("train class_to_idx:", train.class_to_idx)
log("test  class_to_idx:", test.class_to_idx)
log("mappings identical:", train.class_to_idx == test.class_to_idx)
log("n_train =", len(train), " n_test =", len(test))

# ---------------------------------------------------------------- readability + sizes
rows, records = [], []
for split, ds in (("training", train), ("testing", test)):
    for idx, (path, y) in enumerate(ds.samples):
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                w, h, mode = im.width, im.height, im.mode
            ok = True
        except Exception as e:  # noqa
            ok, w, h, mode = False, None, None, None
        records.append(dict(split=split, idx=idx, path=path, label=ds.classes[y], y=y,
                            readable=ok, width=w, height=h, mode=mode,
                            md5=file_md5(path) if ok else None,
                            dhash=dhash(path) if ok else None))
df = pd.DataFrame(records)
log("unreadable files:", int((~df.readable).sum()))
log("image modes:", dict(Counter(df["mode"])))
log("width range:", df.width.min(), "-", df.width.max(), " height range:", df.height.min(), "-", df.height.max())

inv = (df.groupby(["label", "split"]).size().unstack(fill_value=0)[["training", "testing"]])
inv["total"] = inv.sum(axis=1)
inv.loc["Total"] = inv.sum()
inv.to_csv(OUT / "dataset_inventory.csv")
log("\nInventory\n" + inv.to_string())

# ---------------------------------------------------------------- duplicate analysis
dup_rows = []
for key in ("md5", "dhash"):
    groups = defaultdict(list)
    for r in df.itertuples():
        groups[getattr(r, key)].append(r)
    within_train = within_test = cross = cross_label_conflict = 0
    for g in groups.values():
        if len(g) < 2:
            continue
        splits = {r.split for r in g}
        labels = {r.label for r in g}
        if splits == {"training"}:
            within_train += len(g) - 1
        elif splits == {"testing"}:
            within_test += len(g) - 1
        else:
            cross += 1
        if len(labels) > 1:
            cross_label_conflict += 1
        for r in g:
            dup_rows.append(dict(kind=key, group=getattr(r, key)[:12], split=r.split, label=r.label,
                                 path=r.path))
    log(f"\n[{key}] redundant copies within training: {within_train}; within testing: {within_test}; "
        f"groups spanning train+test: {cross}; groups with conflicting labels: {cross_label_conflict}")
pd.DataFrame(dup_rows).to_csv(OUT / "duplicates.csv", index=False)

# Training images whose exact bytes (MD5) match a test image, or whose 256-bit dHash is within
# NEAR_DUP_BITS of a test image's dHash, are
# excluded from training/validation so that no test image (or near copy) influences training
# or model selection. The test set is left untouched.
test_md5 = set(df[df.split == "testing"].md5)
tr = df[df.split == "training"].copy()
tr["leak_exact"] = tr.md5.isin(test_md5)
HB = lambda col: np.stack([np.frombuffer(h.encode(), dtype=np.uint8) - 48 for h in col])
hd = (HB(tr.dhash)[:, None, :] != HB(df[df.split == "testing"].dhash)[None, :, :]).sum(-1)
tr["leak_near"] = hd.min(1) <= NEAR_DUP_BITS
te_df = df[df.split == "testing"].reset_index(drop=True)
nn_idx = hd.argmin(1)
tr["near_test_label"] = te_df.label.values[nn_idx]
log("near matches with a different test label:",
    int((tr.leak_near & (tr.near_test_label != tr.label)).sum()))
excluded = tr[tr.leak_exact | tr.leak_near]
log(f"\nTraining images excluded (exact match to a test image): {int(tr.leak_exact.sum())}")
log(f"Training images excluded (exact OR near match to a test image, dHash <= {NEAR_DUP_BITS} bits): {len(excluded)}")
log("Excluded per class:", dict(Counter(excluded.label)))

# Within-training duplicates: keep the first copy only so validation cannot contain a copy of
# a training image.
tr_keep = tr[~(tr.leak_exact | tr.leak_near)]
tr_keep = tr_keep.drop_duplicates(subset="md5", keep="first")
tr_keep = tr_keep.drop_duplicates(subset="dhash", keep="first")
log("Training images kept after de-duplication:", len(tr_keep), dict(Counter(tr_keep.label)))

idx_train, idx_val = train_test_split(tr_keep.idx.values, test_size=0.15,
                                      stratify=tr_keep.y.values, random_state=SEED)
split = {"train": sorted(int(i) for i in idx_train), "val": sorted(int(i) for i in idx_val),
         "excluded_train_idx": sorted(int(i) for i in set(tr.idx) - set(tr_keep.idx))}
with open(OUT / "split.json", "w") as f:
    json.dump(split, f)
ytr = Counter(train.samples[i][1] for i in split["train"])
yva = Counter(train.samples[i][1] for i in split["val"])
log("\nFinal split sizes: train =", len(split["train"]), " val =", len(split["val"]),
    " test =", len(test))
log("train per class:", {train.classes[k]: v for k, v in sorted(ytr.items())})
log("val   per class:", {train.classes[k]: v for k, v in sorted(yva.items())})
log("test  per class:", dict(Counter(test.classes[y] for _, y in test.samples)))

(OUT / "dataset_check_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
