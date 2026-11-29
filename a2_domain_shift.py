"""Audit addition: quantify the train/test distribution shift that may contribute to the validation-test gap.

A 'domain classifier' tries to tell images apart using the final model's penultimate (fc7, 4096-d)
features: StandardScaler + L2 logistic regression (C = 0.01), evaluated with 5-fold
StratifiedGroupKFold cross-validation and ROC-AUC. Test images in the same duplicate group
(a2_dup_groups.py) share a group, so copies never sit on both sides of a fold; every training and
validation image is its own group (near copies were removed by a2_dataset_check.py).
  control : training subset vs validation subset (same sources -> AUC near 0.5 expected)
  shift   : training subset vs test folder
AUC near 1 means the test images are easily recognisable as coming from a different distribution.
No labels are used; the test set is used only as unlabeled inputs here.
Output: outputs/domain_shift.json
"""
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from a2_common import OUT, SEED, device, get_datasets, load_model, eval_tf, TRAIN_ROOT
import torchvision

model = load_model()
train_ds, val_ds, test_ds = get_datasets()
# training subset without augmentation
train_eval = torch.utils.data.Subset(torchvision.datasets.ImageFolder(str(TRAIN_ROOT), transform=eval_tf),
                                     train_ds.indices)


@torch.no_grad()
def fc7(ds):
    out = []
    for x, _ in torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False):
        v = model.vgg16
        h = torch.flatten(v.avgpool(v.features(x.to(device))), 1)
        out.append(v.classifier[:5](h).float().cpu())
    return torch.cat(out).numpy()


Ftr, Fva, Fte = fc7(train_eval), fc7(val_ds), fc7(test_ds)
cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
test_groups = pd.read_csv(OUT / "test_dup_groups.csv").sort_values("test_idx").group.values


def auc(A, B, groups_b=None):
    X = np.vstack([A, B])
    y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    gb = np.arange(len(B)) if groups_b is None else np.asarray(groups_b)
    groups = np.r_[np.arange(len(A)), len(A) + gb]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
    s = cross_val_score(clf, X, y, cv=cv, groups=groups, scoring="roc_auc")
    return {"auc_mean": float(s.mean()), "auc_sd": float(s.std()), "n_a": int(len(A)), "n_b": int(len(B)),
            "n_groups_b": int(len(np.unique(gb)))}


res = {"features": "fc7 (4096-d, after ReLU) of the final checkpoint",
       "classifier": "StandardScaler + LogisticRegression(C=0.01, L2, max_iter=3000)",
       "cv": "5-fold StratifiedGroupKFold (shuffle, seed 42), ROC-AUC; test duplicates grouped",
       "train_vs_val_control": auc(Ftr, Fva), "train_vs_test": auc(Ftr, Fte, test_groups)}
(OUT / "domain_shift.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
