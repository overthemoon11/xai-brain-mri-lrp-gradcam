"""Bonus: quantify the acquisition/source shortcut that the baseline model exploited.

A random forest is given only global image statistics (no anatomy): width, height, aspect ratio,
squareness, mean/std intensity, fraction of near-black pixels, head-mask area. If it can predict
the tumour class on the training folder but not on the testing folder, the class labels are
confounded with image source in training, and a CNN can learn that confound.
Computed for the raw images and for the preprocessed images.
Outputs: outputs/shortcut_analysis.json, outputs/shortcut_features.csv
"""
import json

import numpy as np
import pandas as pd
import torchvision
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from a2_common import (RAW_TRAIN_ROOT, RAW_TEST_ROOT, PRE_ROOT, SPLIT_PATH, OUT, SEED)
from a2_preprocess import head_mask_raw


def feats(path):
    im = Image.open(path)
    a = np.asarray(im.convert("L"), dtype=np.float32)
    m = head_mask_raw(a)
    return dict(width=im.width, height=im.height, aspect=im.width / im.height,
                square=float(im.width == im.height), mean=a.mean(), std=a.std(),
                black=(a < 10).mean(), head_area=m.mean(), head_mean=a[m].mean() if m.any() else 0)


split = json.loads(SPLIT_PATH.read_text())
pool = sorted(split["train"] + split["val"])
res, allrows = {}, []
for name, tr_root, te_root in (("raw", RAW_TRAIN_ROOT, RAW_TEST_ROOT),
                               ("preprocessed", PRE_ROOT / "training", PRE_ROOT / "testing")):
    tr = torchvision.datasets.ImageFolder(str(tr_root))
    te = torchvision.datasets.ImageFolder(str(te_root))
    Xtr = pd.DataFrame([feats(tr.samples[i][0]) for i in pool])
    ytr = np.array([tr.samples[i][1] for i in pool])
    Xte = pd.DataFrame([feats(p) for p, _ in te.samples])
    yte = np.array([y for _, y in te.samples])
    cols = list(Xtr.columns) if name == "raw" else ["mean", "std", "black", "head_area", "head_mean"]
    rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    cv = cross_val_score(rf, Xtr[cols], ytr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    rf.fit(Xtr[cols], ytr)
    test_acc = float((rf.predict(Xte[cols]) == yte).mean())
    imp = dict(sorted(zip(cols, rf.feature_importances_.round(3)), key=lambda kv: -kv[1]))
    res[name] = dict(features=cols, train_cv_accuracy_mean=float(cv.mean()), train_cv_accuracy_sd=float(cv.std()),
                     test_accuracy=test_acc, n_train=len(ytr), n_test=len(yte), feature_importance=imp,
                     chance_majority_train=float(np.bincount(ytr).max() / len(ytr)))
    for X, y, s in ((Xtr, ytr, "train_pool"), (Xte, yte, "test")):
        X = X.copy()
        X["label"] = [tr.classes[k] for k in y]
        X["set"] = s
        X["variant"] = name
        allrows.append(X)
    print(name, json.dumps(res[name], indent=1))
pd.concat(allrows).to_csv(OUT / "shortcut_features.csv", index=False)
(OUT / "shortcut_analysis.json").write_text(json.dumps(res, indent=2))
