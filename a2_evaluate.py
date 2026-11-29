"""Evaluate the selected checkpoint on the complete declared test set (394 images).

Outputs:
  outputs/test_predictions.csv     per-image label, prediction, softmax probabilities, entropy
  outputs/test_metrics.json        accuracy, macro/weighted F1, per-class metrics, ECE, binary
                                   tumour-vs-no-tumour sensitivity/specificity
  outputs/figures/confusion_matrix.png
  outputs/figures/reliability_diagram.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, balanced_accuracy_score)

from a2_common import CLASS_NAMES, FIG, OUT, PRETTY, ROOT, device, get_datasets, load_model

_, val_ds, test_ds = get_datasets()
model = load_model()
ckpt = torch.load(OUT / "vgg16_brain_mri.pt", map_location="cpu", weights_only=True)


@torch.no_grad()
def predict(ds):
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    Z, Y = [], []
    for x, y in loader:
        Z.append(model(x.to(device)).float().cpu())
        Y.append(y)
    Z = torch.cat(Z)
    return torch.softmax(Z, 1).numpy(), torch.cat(Y).numpy(), Z.numpy()


def ece_score(probs, y, n_bins=10):
    conf, pred = probs.max(1), probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    ece, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            rows.append((lo, hi, 0, np.nan, np.nan))
            continue
        acc, c = (pred[m] == y[m]).mean(), conf[m].mean()
        ece += m.mean() * abs(acc - c)
        rows.append((lo, hi, int(m.sum()), acc, c))
    return ece, rows


probs, y, logits = predict(test_ds)
pred = probs.argmax(1)
ent = -(probs * np.log(probs + 1e-12)).sum(1)
df = pd.DataFrame({
    "file": [p for p, _ in test_ds.samples],
    "label": [CLASS_NAMES[i] for i in y],
    "pred": [CLASS_NAMES[i] for i in pred],
    "correct": pred == y,
    "p_max": probs.max(1),
    "entropy": ent,
    **{f"p_{c}": probs[:, i] for i, c in enumerate(CLASS_NAMES)},
})
# identifier of the original dataset file (preprocessed copies keep the stem, .png)
df["file"] = [f"testing/{Path(p).parent.name}/{Path(p).stem}.jpg" for p in df.file]
df.to_csv(OUT / "test_predictions.csv", index_label="test_idx")

vprobs, vy, vlogits = predict(val_ds)
np.save(OUT / "test_logits.npy", logits)
np.save(OUT / "val_logits.npy", vlogits)
cm = confusion_matrix(y, pred, labels=range(4))
rep = classification_report(y, pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
ece, ece_rows = ece_score(probs, y)
tumour_true, tumour_pred = y != 2, pred != 2
tp = int((tumour_true & tumour_pred).sum()); fn = int((tumour_true & ~tumour_pred).sum())
tn = int((~tumour_true & ~tumour_pred).sum()); fp = int((~tumour_true & tumour_pred).sum())
metrics = {
    "checkpoint_epoch": ckpt["epoch"], "val_acc_at_selection": ckpt["val_acc"],
    "val_accuracy_recomputed": float((vprobs.argmax(1) == vy).mean()), "n_val": int(len(vy)),
    "n_test": int(len(y)),
    "accuracy": accuracy_score(y, pred),
    "balanced_accuracy": balanced_accuracy_score(y, pred),
    "macro_f1": f1_score(y, pred, average="macro"),
    "weighted_f1": f1_score(y, pred, average="weighted"),
    "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")}
                  for c in CLASS_NAMES},
    "confusion_matrix_rows_true_cols_pred": cm.tolist(),
    "ece_10_bins": ece,
    "mean_confidence": float(probs.max(1).mean()),
    "mean_conf_correct": float(probs.max(1)[pred == y].mean()),
    "mean_conf_incorrect": float(probs.max(1)[pred != y].mean()),
    "mean_entropy_correct": float(ent[pred == y].mean()),
    "mean_entropy_incorrect": float(ent[pred != y].mean()),
    "incorrect_with_conf_ge_0.9": int(((pred != y) & (probs.max(1) >= 0.9)).sum()),
    "n_incorrect": int((pred != y).sum()),
    "binary_tumour_vs_no_tumour": {
        "TP": tp, "FN": fn, "TN": tn, "FP": fp,
        "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
        "ppv": tp / (tp + fp), "npv": tn / (tn + fn) if tn + fn else None},
}


# ---------------------------------------------------------------- audit additions
def summary_metrics(yt, yp):
    tt, tp_ = yt != 2, yp != 2
    return dict(accuracy=float((yt == yp).mean()), balanced_accuracy=float(balanced_accuracy_score(yt, yp)),
                macro_f1=float(f1_score(yt, yp, average="macro")),
                sensitivity=float((tt & tp_).sum() / max(tt.sum(), 1)),
                specificity=float((~tt & ~tp_).sum() / max((~tt).sum(), 1)))


# (a) duplicate-aware evaluation: one image per test duplicate group (a2_dup_groups.py)
gpath = ROOT / "outputs" / "test_dup_groups.csv"
groups = pd.read_csv(gpath).set_index("test_idx").loc[np.arange(len(y)), "group"].values
first = pd.Series(np.arange(len(y))).groupby(groups).first().values
metrics["dedup_one_per_group"] = dict(n=int(len(first)), **summary_metrics(y[first], pred[first]))
# (b) cluster bootstrap (resampling duplicate groups), 2000 replicates, 95% percentile CI
rng = np.random.default_rng(42)
ug = np.unique(groups)
idx_by_g = {g: np.flatnonzero(groups == g) for g in ug}
boot = []
for _ in range(2000):
    gs = rng.choice(ug, size=len(ug), replace=True)
    ii = np.concatenate([idx_by_g[g] for g in gs])
    boot.append(summary_metrics(y[ii], pred[ii]))
boot = pd.DataFrame(boot)
metrics["bootstrap_ci_95_cluster"] = {k: [float(boot[k].quantile(.025)), float(boot[k].quantile(.975))]
                                      for k in boot.columns}
# (c) temperature scaling fitted on the validation set only (Guo et al. 2017)
from scipy.optimize import minimize_scalar  # noqa: E402


def nll(T, z, t):
    zz = z / T
    zz = zz - zz.max(1, keepdims=True)
    return float(-(zz[np.arange(len(t)), t] - np.log(np.exp(zz).sum(1))).mean())


T = float(minimize_scalar(lambda lt: nll(np.exp(lt), vlogits, vy), bounds=(-3, 3), method="bounded").x)
T = float(np.exp(T))
pT = torch.softmax(torch.tensor(logits / T), 1).numpy()
metrics["temperature_scaling"] = dict(T=T, ece_before=float(ece), ece_after=float(ece_score(pT, y)[0]),
                                      nll_before=nll(1.0, logits, y), nll_after=nll(T, logits, y),
                                      val_nll_before=nll(1.0, vlogits, vy), val_nll_after=nll(T, vlogits, vy),
                                      mean_conf_after=float(pT.max(1).mean()))
with open(OUT / "test_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=2))
print(classification_report(y, pred, target_names=CLASS_NAMES, digits=3, zero_division=0))

# ---------------------------------------------------------------- confusion matrix figure
names = [PRETTY[c] for c in CLASS_NAMES]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
cmn = cm / cm.sum(1, keepdims=True)
for ax, mat, title, fmt in ((axes[0], cm, "Counts", "d"), (axes[1], cmn, "Row-normalised (recall)", ".2f")):
    im = ax.imshow(mat, cmap="Blues", vmin=0)
    for i in range(4):
        for j in range(4):
            v = mat[i, j]
            ax.text(j, i, format(v, fmt), ha="center", va="center",
                    color="white" if v > mat.max() * 0.55 else "black", fontsize=11)
    ax.set_xticks(range(4), names, rotation=20)
    ax.set_yticks(range(4), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Dataset label (true)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle(f"VGG16 on the full test set (n = {len(y)}), accuracy = {metrics['accuracy']:.3f}")
fig.tight_layout()
fig.savefig(FIG / "confusion_matrix.png", dpi=200)

# ---------------------------------------------------------------- reliability diagram
fig, ax = plt.subplots(figsize=(4.8, 4.4))
mids = [(lo + hi) / 2 for lo, hi, *_ in ece_rows]
accs = [r[3] for r in ece_rows]
counts = [r[2] for r in ece_rows]
ax.bar(mids, [a if not np.isnan(a) else 0 for a in accs], width=0.09, edgecolor="k",
       color="#4C78A8", label="observed accuracy")
ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
for m, a, n in zip(mids, accs, counts):
    if n:
        ax.text(m, (a if not np.isnan(a) else 0) + 0.02, str(n), ha="center", fontsize=7)
ax.set(xlabel="Softmax confidence of predicted class", ylabel="Accuracy", xlim=(0, 1), ylim=(0, 1.08),
       title=f"Reliability diagram (ECE = {ece:.3f})")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "reliability_diagram.png", dpi=200)
print("ECE:", ece)
