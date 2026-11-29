"""Bonus: explanations of the shortcut-prone baseline model vs the final model on the same test images.

Selects the test images that the baseline misclassified as 'no tumour' but the final model
classified correctly (highest final-model confidence first) and shows, for each, LRP and
Grad-CAM of both models for their own predicted class.
Outputs: figures/baseline_vs_final.png, baseline_vs_final.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image

from a2_common import (CLASS_NAMES, PRETTY, ROOT, CNNModel, device, eval_tf, denormalise,
                       RAW_TEST_ROOT, PRE_ROOT)
from a2_xai import GradCAM, apply_lrp_on_vgg16, head_mask

OUTF = ROOT / "outputs"
base_pred = pd.read_csv(OUTF / "baseline" / "test_predictions.csv", index_col="test_idx")
final_pred = pd.read_csv(OUTF / "test_predictions.csv", index_col="test_idx")
sel = final_pred[(base_pred.pred == "no_tumor") & (base_pred.label != "no_tumor") & final_pred.correct]
sel = sel.sort_values("p_max", ascending=False)
# one per tumour class where possible
picks = []
for c in ("glioma_tumor", "meningioma_tumor", "pituitary_tumor"):
    s = sel[sel.label == c]
    if len(s):
        picks.append(int(s.index[0]))
picks = picks[:3]


def load(path):
    m = CNNModel(pretrained=False)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return m.to(device).eval()


models = {"Baseline (raw input)": (load(OUTF / "baseline" / "vgg16_brain_mri.pt"), RAW_TEST_ROOT, base_pred),
          "Final (preprocessed input)": (load(OUTF / "vgg16_brain_mri.pt"), PRE_ROOT / "testing", final_pred)}
rows = []
fig, axes = plt.subplots(len(picks), 5, figsize=(15.5, 3.45 * len(picks)), squeeze=False)
for r, ti in enumerate(picks):
    col = 0
    for name, (m, root, preds) in models.items():
        ds = torchvision.datasets.ImageFolder(str(root), transform=eval_tf)
        x, y = ds[ti]
        t = CLASS_NAMES.index(preds.loc[ti].pred)
        rel = apply_lrp_on_vgg16(m, x, target=t)
        gc = GradCAM(m)
        cam = gc(x, target=t)
        gc.remove()
        gray = denormalise(x[None])[0].mean(0).numpy()
        hm = head_mask(gray)
        pos = np.clip(rel, 0, None)
        rows.append(dict(test_idx=ti, model=name, label=preds.loc[ti].label, pred=preds.loc[ti].pred,
                         p=float(preds.loc[ti].p_max),
                         lrp_pos_inside_head=float(pos[hm].sum() / (pos.sum() + 1e-12)),
                         gradcam_inside_head=float(cam[hm].sum() / (cam.sum() + 1e-12))))
        if col == 0:
            axes[r, 0].imshow(gray, cmap="gray")
            axes[r, 0].set_title(f"test #{ti}  label: {PRETTY[preds.loc[ti].label]}\nbaseline input "
                                 "(raw, stretched to 224x224)", fontsize=9)
            col = 1
        c = np.percentile(np.abs(rel), 99.5) + 1e-12
        rn = np.clip(rel / c, -1, 1)
        rgba = plt.get_cmap("bwr")((rn + 1) / 2)
        rgba[..., 3] = np.abs(rn) ** 0.6 * 0.9
        axes[r, col].imshow(gray, cmap="gray")
        axes[r, col].imshow(rgba)
        axes[r, col].set_title(f"{name.split(' (')[0]} LRP\npred {PRETTY[preds.loc[ti].pred]} "
                               f"(p={preds.loc[ti].p_max:.2f})", fontsize=9)
        axes[r, col + 1].imshow(gray, cmap="gray")
        axes[r, col + 1].imshow(cam / (cam.max() + 1e-12), cmap="jet", alpha=0.42, vmin=0, vmax=1)
        axes[r, col + 1].set_title(f"{name.split(' (')[0]} Grad-CAM\npred {PRETTY[preds.loc[ti].pred]}",
                                   fontsize=9)
        col += 2
for a in axes.ravel():
    a.axis("off")
fig.suptitle("Same test images explained for the baseline (shortcut-prone) and the final model; "
             "each model explained for its own predicted class", fontsize=11)
fig.tight_layout()
fig.savefig(OUTF / "figures" / "baseline_vs_final.png", dpi=160)
(OUTF / "baseline_vs_final.json").write_text(json.dumps(rows, indent=2))
print(pd.DataFrame(rows).to_string())

# dataset-level: region relevance (share of positive LRP inside head) for both models, 80 test images
agg = []
for name, (m, root, preds) in models.items():
    ds = torchvision.datasets.ImageFolder(str(root), transform=eval_tf)
    vals_l, vals_c = [], []
    gc = GradCAM(m)
    for ti in range(0, len(ds), 5):
        x, _ = ds[ti]
        t = CLASS_NAMES.index(preds.loc[ti].pred)
        rel = apply_lrp_on_vgg16(m, x, target=t)
        cam = gc(x, target=t)
        gray = denormalise(x[None])[0].mean(0).numpy()
        hm = head_mask(gray)
        pos = np.clip(rel, 0, None)
        vals_l.append(pos[hm].sum() / (pos.sum() + 1e-12))
        vals_c.append(cam[hm].sum() / (cam.sum() + 1e-12))
    gc.remove()
    agg.append(dict(model=name, n=len(vals_l), lrp_inside_head_mean=float(np.mean(vals_l)),
                    gradcam_inside_head_mean=float(np.mean(vals_c))))
print(pd.DataFrame(agg).to_string())
(OUTF / "baseline_vs_final_rrs.json").write_text(json.dumps(agg, indent=2))
