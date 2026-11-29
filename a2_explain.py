"""Task 3 + bonus: LRP and Grad-CAM case figures, implementation checks and explanation metrics.

Run after a2_train.py and a2_evaluate.py.

Outputs (outputs/ and outputs/figures/):
  cases.csv                    selected cases and selection rule
  case_<ID>.png                three-panel figure(s) per case (A MRI, B LRP, C Grad-CAM)
  maps/<ID>_*.npy              raw (un-normalised) relevance / CAM maps
  implementation_checks.json   LRP conservation, Captum Grad-CAM agreement, class sensitivity
  xai_metrics_per_image.csv    per test image: region relevance, agreement, deletion/insertion AUC
  xai_metrics_summary.json     aggregated metrics (overall, correct, incorrect)
  randomisation_test.json      model-parameter randomisation sanity check
  figures/deletion_insertion.png, figures/explanation_metrics.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.stats import spearmanr, pearsonr

from a2_common import (CLASS_NAMES, FIG, OUT, PRETTY, CNNModel, black_value, denormalise,
                       device, get_datasets, load_model, set_seed)
from a2_xai import GradCAM, apply_lrp_on_vgg16, head_mask, pool_map

set_seed()
MAPS = OUT / "maps"
MAPS.mkdir(exist_ok=True)
_, _, test_ds = get_datasets()
model = load_model()
gradcam = GradCAM(model)
pred_df = pd.read_csv(OUT / "test_predictions.csv", index_col="test_idx")
C = CLASS_NAMES


# =========================================================================== case selection
def pick(df, sort_col, ascending=False):
    return int(df.sort_values([sort_col, "tidx"], ascending=[ascending, True]).index[0])


d = pred_df.copy()
d["tidx"] = d.index
d["true_i"] = d.label.map(C.index)
d["pred_i"] = d.pred.map(C.index)
cases = []
# A: typical correct tumour prediction (median confidence among correct tumour predictions)
ok_t = d[d.correct & (d.label != "no_tumor")]
med = ok_t.p_max.median()
ok_t = ok_t.assign(dist=(ok_t.p_max - med).abs())
cases.append(("A", pick(ok_t, "dist", True),
              "Correct tumour prediction with median confidence (typical correct case)"))
# B: false negative - tumour image predicted as no tumour, most confident
fn = d[(d.label != "no_tumor") & (d.pred == "no_tumor")]
if len(fn):
    cases.append(("B", pick(fn, "p_no_tumor"),
                  "False negative: tumour label predicted as 'no tumour' with the highest confidence"))
# C: false positive - no tumour image predicted as a tumour, most confident
fp = d[(d.label == "no_tumor") & (d.pred != "no_tumor")]
if len(fp):
    cases.append(("C", pick(fp, "p_max"),
                  "False positive: 'no tumour' label predicted as a tumour with the highest confidence"))
# D: most frequent tumour-type confusion, highest confidence
tt = d[(~d.correct) & (d.label != "no_tumor") & (d.pred != "no_tumor")]
if len(tt):
    top_pair = tt.groupby(["label", "pred"]).size().idxmax()
    sub = tt[(tt.label == top_pair[0]) & (tt.pred == top_pair[1])]
    cases.append(("D", pick(sub, "p_max"),
                  f"Most frequent tumour-type confusion ({PRETTY[top_pair[0]]} -> {PRETTY[top_pair[1]]}), "
                  "highest confidence"))
# E: correct 'no tumour' prediction (median confidence) - reference for a negative case
ok_n = d[d.correct & (d.label == "no_tumor")]
med_n = ok_n.p_max.median()
ok_n = ok_n.assign(dist=(ok_n.p_max - med_n).abs())
cases.append(("E", pick(ok_n, "dist", True), "Correct 'no tumour' prediction with median confidence"))
# Audit: the five images chosen by these rules for the first (pre-fix) model are kept so that the
# case narratives refer to the same scans; each still falls in its category under the corrected model.
PINNED = {"A": 134, "B": 87, "C": 260, "D": 39, "E": 221}
cases = [(cid, PINNED[cid], reason) for cid, _, reason in cases]

case_rows = []
for cid, ti, reason in cases:
    r = d.loc[ti]
    case_rows.append(dict(case=cid, test_idx=ti, file=r.file, label=r.label, pred=r.pred,
                          p_pred=r.p_max, p_label=r[f"p_{r.label}"], entropy=r.entropy,
                          **{f"p_{c}": r[f"p_{c}"] for c in C}, reason=reason))
case_df = pd.DataFrame(case_rows)
case_df.to_csv(OUT / "cases.csv", index=False)
print(case_df[["case", "test_idx", "file", "label", "pred", "p_pred", "p_label"]].to_string())


# =========================================================================== plotting
def gray_of(x):
    return denormalise(x.unsqueeze(0))[0].mean(0).numpy()


def lrp_overlay(ax, gray, rel):
    c = np.percentile(np.abs(rel), 99.5) + 1e-12
    rn = np.clip(rel / c, -1, 1)
    rgba = plt.get_cmap("bwr")((rn + 1) / 2)
    rgba[..., 3] = np.abs(rn) ** 0.6 * 0.9
    ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
    ax.imshow(rgba)
    return c


def cam_overlay(ax, gray, cam):
    cn = cam / (cam.max() + 1e-12)
    ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
    ax.imshow(cn, cmap="jet", alpha=0.42, vmin=0, vmax=1)


def case_figure(cid, ti, targets):
    x, y = test_ds[ti]
    gray = gray_of(x)
    r = d.loc[ti]
    nrow = len(targets)
    fig, axes = plt.subplots(nrow, 3, figsize=(12.2, 4.25 * nrow), squeeze=False)
    out = {}
    for row, t in enumerate(targets):
        rel, li = apply_lrp_on_vgg16(model, x, target=t, return_info=True)
        cam, gi = gradcam(x, target=t, return_info=True)
        np.save(MAPS / f"{cid}_lrp_target{t}.npy", rel)
        np.save(MAPS / f"{cid}_gradcam_target{t}.npy", cam)
        out[t] = (rel, cam, li, gi)
        a0, a1, a2 = axes[row]
        a0.imshow(gray, cmap="gray", vmin=0, vmax=1)
        a0.set_title(f"A  Preprocessed input (test #{ti})\nlabel: {PRETTY[r.label]} | "
                     f"pred: {PRETTY[r.pred]} (p={r.p_max:.3f})", fontsize=10)
        clip = lrp_overlay(a1, gray, rel)
        a1.set_title(f"B  LRP, target = {PRETTY[C[t]]} (logit {li['target_logit']:.2f})\n"
                     f"red = for, blue = against; clipped at ±{clip:.2e}", fontsize=10)
        cam_overlay(a2, gray, cam)
        a2.set_title(f"C  Grad-CAM (conv5_3), target = {PRETTY[C[t]]}\n"
                     f"positive part, scaled to max = 1 (max raw {cam.max():.2e})", fontsize=10)
        for a in (a0, a1, a2):
            a.axis("off")
        fig.colorbar(ScalarMappable(Normalize(-1, 1), "bwr"), ax=a1, fraction=0.046, pad=0.02,
                     label="relevance / clip value")
        fig.colorbar(ScalarMappable(Normalize(0, 1), "jet"), ax=a2, fraction=0.046, pad=0.02,
                     label="Grad-CAM / max")
    fig.suptitle(f"Case {cid}  ({r.file})", fontsize=11, y=0.995)
    fig.tight_layout()
    fig.savefig(FIG / f"case_{cid}.png", dpi=170)
    plt.close(fig)
    return out


checks = {"lrp_conservation": [], "gradcam_vs_captum": [], "class_sensitivity": []}
for cid, ti, _ in cases:
    r = d.loc[ti]
    targets = [int(r.pred_i)] + ([int(r.true_i)] if r.pred_i != r.true_i else [])
    res = case_figure(cid, ti, targets)
    for t, (rel, cam, li, gi) in res.items():
        checks["lrp_conservation"].append(dict(
            case=cid, target=C[t], target_logit=li["target_logit"], input_relevance_sum=li["relevance_sum"],
            ratio=li["relevance_sum"] / li["target_logit"] if li["target_logit"] else None,
            frac_positive_relevance=float(rel[rel > 0].sum() / np.abs(rel).sum()),
            input_relevance_shape=list(li["input_shape"])))

# A2_CASE_FIGURES_ONLY=1 regenerates only the case figures (used for the final layout pass)
import os as _os  # noqa: E402
if _os.environ.get("A2_CASE_FIGURES_ONLY"):
    raise SystemExit(0)

# ---------------------------------------------------------------- Captum cross-check of Grad-CAM
from captum.attr import LayerGradCam  # noqa: E402

lgc = LayerGradCam(model, model.vgg16.features[29])
for cid, ti, _ in cases:
    x, _ = test_ds[ti]
    t = int(d.loc[ti].pred_i)
    _, gi = gradcam(x, target=t, return_info=True)
    ref = lgc.attribute(x.unsqueeze(0).to(device), target=t, relu_attributions=True)[0, 0]
    ref = ref.detach().cpu().numpy()
    checks["gradcam_vs_captum"].append(dict(case=cid, pearson=float(pearsonr(gi["cam14"].ravel(), ref.ravel())[0]),
                                            max_abs_diff=float(np.abs(gi["cam14"] - ref).max())))
    # class sensitivity: maps for the predicted class vs every other class
    rp = pool_map(apply_lrp_on_vgg16(model, x, target=t))
    cp = gradcam(x, target=t)
    for o in range(4):
        if o == t:
            continue
        ro = pool_map(apply_lrp_on_vgg16(model, x, target=o))
        co = gradcam(x, target=o)
        checks["class_sensitivity"].append(dict(
            case=cid, target=C[t], other=C[o],
            lrp_spearman=float(spearmanr(rp.ravel(), ro.ravel())[0]),
            gradcam_spearman=float(spearmanr(pool_map(cp).ravel(), pool_map(co).ravel())[0])))
# dataset-level class sensitivity (audit): 60 evenly spaced test images, every non-predicted class.
# Spearman rank correlation (14x14 patches) between the map for the predicted class and the map for
# another class; computed for signed LRP, positive-part LRP and Grad-CAM. Signed LRP maps for a class
# with a negative logit are mostly negative, so a negative correlation there is partly a sign effect.
cs_rows = []
for ti in np.linspace(0, len(test_ds) - 1, 60).round().astype(int):
    x, _ = test_ds[ti]
    t = int(d.loc[ti].pred_i)
    rp = pool_map(apply_lrp_on_vgg16(model, x, target=t))
    cp = pool_map(gradcam(x, target=t))
    for o in range(4):
        if o == t:
            continue
        ro = pool_map(apply_lrp_on_vgg16(model, x, target=o))
        co = pool_map(gradcam(x, target=o))
        cs_rows.append(dict(test_idx=int(ti), target=C[t], other=C[o],
                            lrp_signed=float(spearmanr(rp.ravel(), ro.ravel())[0]),
                            lrp_positive=float(spearmanr(np.clip(rp, 0, None).ravel(),
                                                         np.clip(ro, 0, None).ravel())[0]),
                            gradcam=float(spearmanr(cp.ravel(), co.ravel())[0])))
csd = pd.DataFrame(cs_rows)
checks["class_sensitivity_dataset"] = {
    "n_images": int(csd.test_idx.nunique()), "n_pairs": int(len(csd)),
    **{k: {"mean": float(np.nanmean(csd[k])), "median": float(np.nanmedian(csd[k])),
           "frac_above_0.5": float((csd[k] > 0.5).mean())} for k in ("lrp_signed", "lrp_positive", "gradcam")}}
print("class sensitivity", json.dumps(checks["class_sensitivity_dataset"], indent=1))

# LRP conservation diagnostics (audit): 40 test images; relevance kept at the input for the
# composite rule, the composite rule without biases in the backward pass, and LRP-0 without
# biases or epsilon; plus the mean relevance total after each backward step (composite).
cons_rows, layer_curves = [], []
for ti in np.linspace(0, len(test_ds) - 1, 40).round().astype(int):
    x, _ = test_ds[ti]
    t = int(d.loc[ti].pred_i)
    r0, i0 = apply_lrp_on_vgg16(model, x, target=t, return_info=True)
    r1, i1 = apply_lrp_on_vgg16(model, x, target=t, return_info=True, bias=False)
    r2, i2 = apply_lrp_on_vgg16(model, x, target=t, return_info=True, bias=False, use_eps=False)
    z = i0["target_logit"]
    cons_rows.append(dict(test_idx=int(ti), logit=z, composite=i0["relevance_sum"] / z,
                          composite_no_bias=i1["relevance_sum"] / z,
                          lrp0_no_bias_no_eps=i2["relevance_sum"] / z,
                          spearman_composite_vs_nobias=float(spearmanr(pool_map(r0).ravel(),
                                                                       pool_map(r1).ravel())[0])))
    layer_curves.append(np.array(i0["layer_sums"]) / z)
cons = pd.DataFrame(cons_rows)
lc = np.stack(layer_curves).mean(0)
checks["lrp_conservation_diagnostics"] = {
    "n_images": int(len(cons)),
    **{k: {"mean": float(cons[k].mean()), "sd": float(cons[k].std()), "min": float(cons[k].min()),
           "max": float(cons[k].max())} for k in ("composite", "composite_no_bias", "lrp0_no_bias_no_eps",
                                                  "spearman_composite_vs_nobias")},
    "mean_relative_sum_by_layer_index": [float(v) for v in lc]}
print("conservation", json.dumps({k: v for k, v in checks["lrp_conservation_diagnostics"].items()
                                  if k != "mean_relative_sum_by_layer_index"}, indent=1))
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.plot(range(len(lc)), lc, "o-", ms=3)
for xv, lab in ((16.5, "gamma | epsilon"), (30.5, "epsilon | LRP-0")):
    ax.axvline(xv, color="grey", ls="--", lw=1)
    ax.text(xv, 1.03, lab, ha="center", fontsize=8)
ax.set(xlabel="layer index (0 = input pixels, 39 = output logit)", ylabel="total relevance / target logit",
       title="Relevance remaining after each backward step (composite rule, 40 test images)",
       ylim=(0, 1.12))
ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig(FIG / "lrp_conservation.png", dpi=200)
plt.close(fig)

with open(OUT / "implementation_checks.json", "w") as f:
    json.dump(checks, f, indent=2)
print(pd.DataFrame(checks["lrp_conservation"]).to_string())
print(pd.DataFrame(checks["gradcam_vs_captum"]).to_string())


# =========================================================================== dataset-wide metrics
PATCH, GRID = 16, 14
STEPS = list(range(0, GRID * GRID, 10)) + [GRID * GRID]
BLACK = black_value().to(device)


@torch.no_grad()
def perturbation_curves(x, order, target):
    """Deletion (MoRF): replace the most relevant 16x16 patches with black (MRI background).
    Insertion: start from a black image and restore the most relevant patches first."""
    x = x.to(device)
    masks = torch.zeros(len(STEPS), 1, GRID, GRID, device=device)
    for i, k in enumerate(STEPS):
        idx = torch.as_tensor(order[:k], device=device, dtype=torch.long)
        masks[i].view(-1)[idx] = 1.0
    m = torch.nn.functional.interpolate(masks, scale_factor=PATCH, mode="nearest")
    deleted = x * (1 - m) + BLACK * m
    inserted = x * m + BLACK * (1 - m)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        pd_ = torch.softmax(model(deleted).float(), 1)[:, target].cpu().numpy()
        pi_ = torch.softmax(model(inserted).float(), 1)[:, target].cpu().numpy()
    return pd_, pi_


def auc(curve):
    xs = np.array(STEPS) / (GRID * GRID)
    return float(getattr(np, "trapezoid", getattr(np, "trapz", None))(curve, xs))


def topk_iou(a, b, frac=0.10):
    k = int(round(frac * a.size))
    ia = set(np.argsort(a.ravel())[::-1][:k])
    ib = set(np.argsort(b.ravel())[::-1][:k])
    return len(ia & ib) / len(ia | ib)


rng = np.random.default_rng(42)
rows, curves = [], {m: {"del": [], "ins": []} for m in ("LRP", "Grad-CAM", "Random")}
for ti in range(len(test_ds)):
    x, y = test_ds[ti]
    t = int(d.loc[ti].pred_i)
    rel, li = apply_lrp_on_vgg16(model, x, target=t, return_info=True)
    cam, gi = gradcam(x, target=t, return_info=True)
    gray = gray_of(x)
    hm = head_mask(gray)
    pos = np.clip(rel, 0, None)
    area = hm.mean()
    rrs_lrp = pos[hm].sum() / (pos.sum() + 1e-12)
    rrs_cam = cam[hm].sum() / (cam.sum() + 1e-12)
    lp, cp = pool_map(rel, GRID), pool_map(cam, GRID)
    orders = {"LRP": np.argsort(lp.ravel())[::-1].copy(), "Grad-CAM": np.argsort(cp.ravel())[::-1].copy(),
              "Random": rng.permutation(GRID * GRID)}
    row = dict(test_idx=ti, label=d.loc[ti].label, pred=d.loc[ti].pred, correct=bool(d.loc[ti].correct),
               p_pred=d.loc[ti].p_max, head_area_frac=area,
               lrp_conservation_ratio=li["relevance_sum"] / li["target_logit"],
               lrp_frac_positive=float(pos.sum() / (np.abs(rel).sum() + 1e-12)),
               rrs_head_lrp=rrs_lrp, rrs_head_gradcam=rrs_cam,
               concentration_lrp=rrs_lrp / area, concentration_gradcam=rrs_cam / area,
               spearman_lrp_gradcam=float(spearmanr(np.clip(lp, 0, None).ravel(), cp.ravel())[0]),
               iou_top10_lrp_gradcam=topk_iou(lp, cp, 0.10),
               gradcam_frac_negative_cells=gi["frac_negative_cells"])
    for m, o in orders.items():
        cd, ci = perturbation_curves(x, o, t)
        curves[m]["del"].append(cd)
        curves[m]["ins"].append(ci)
        row[f"del_auc_{m}"] = auc(cd)
        row[f"ins_auc_{m}"] = auc(ci)
    rows.append(row)
    if ti % 50 == 0:
        print("metrics", ti, flush=True)
mdf = pd.DataFrame(rows)
mdf["group"] = pd.read_csv(OUT / "test_dup_groups.csv").set_index("test_idx").loc[mdf.test_idx, "group"].values
mdf.to_csv(OUT / "xai_metrics_per_image.csv", index=False)

metric_cols = ["rrs_head_lrp", "rrs_head_gradcam", "head_area_frac", "concentration_lrp",
               "concentration_gradcam", "spearman_lrp_gradcam", "iou_top10_lrp_gradcam",
               "lrp_conservation_ratio", "lrp_frac_positive", "gradcam_frac_negative_cells"] + \
              [f"{k}_auc_{m}" for k in ("del", "ins") for m in ("LRP", "Grad-CAM", "Random")]
summary = {}
for name, sub in (("all", mdf), ("correct", mdf[mdf.correct]), ("incorrect", mdf[~mdf.correct])):
    summary[name] = {"n": int(len(sub)),
                     **{c: {"mean": float(sub[c].mean()), "sd": float(sub[c].std()),
                            "median": float(sub[c].median())} for c in metric_cols}}
for name, sub in (("all", mdf), ("correct", mdf[mdf.correct]), ("incorrect", mdf[~mdf.correct])):
    # concentration = RRS / head-area fraction; the mean of per-image ratios is dominated by images
    # with small masks, so the ratio of means (and the median per-image ratio) are reported.
    for meth, col in (("lrp", "rrs_head_lrp"), ("gradcam", "rrs_head_gradcam")):
        summary[name][f"concentration_{meth}_ratio_of_means"] = float(sub[col].mean() / sub.head_area_frac.mean())
# Paired comparisons of deletion AUC (lower = more faithful) and insertion AUC (higher = better).
# Test duplicates are not independent: values are first averaged within each duplicate group
# (a2_dup_groups.py); a Wilcoxon signed-rank test and a 2000-replicate bootstrap CI of the mean
# difference are computed over groups. The image-level p-value is kept for reference only.
from scipy.stats import wilcoxon  # noqa: E402
gm = mdf.groupby("group")[[c for c in mdf.columns if c.startswith(("del_auc", "ins_auc"))]].mean()
rng_b = np.random.default_rng(42)
summary["paired_tests"] = {}
for k in ("del", "ins"):
    for a, b in (("LRP", "Grad-CAM"), ("LRP", "Random"), ("Grad-CAM", "Random")):
        diff_g = (gm[f"{k}_auc_{a}"] - gm[f"{k}_auc_{b}"]).values
        boots = [rng_b.choice(diff_g, len(diff_g), replace=True).mean() for _ in range(2000)]
        summary["paired_tests"][f"{k}_{a}_vs_{b}"] = {
            "mean_diff_images": float((mdf[f"{k}_auc_{a}"] - mdf[f"{k}_auc_{b}"]).mean()),
            "wilcoxon_p_images_n394": float(wilcoxon(mdf[f"{k}_auc_{a}"], mdf[f"{k}_auc_{b}"]).pvalue),
            "n_groups": int(len(diff_g)), "mean_diff_groups": float(diff_g.mean()),
            "ci95_groups": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "wilcoxon_p_groups": float(wilcoxon(diff_g).pvalue)}
summary["per_class_rrs"] = mdf.groupby("pred")[["rrs_head_lrp", "rrs_head_gradcam", "head_area_frac",
                                                "spearman_lrp_gradcam", "del_auc_LRP", "del_auc_Grad-CAM",
                                                "del_auc_Random", "ins_auc_LRP", "ins_auc_Grad-CAM",
                                                "ins_auc_Random"]].mean().to_dict()
summary["n_pred_per_class"] = mdf.pred.value_counts().to_dict()
with open(OUT / "xai_metrics_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps({k: {c: round(v["mean"], 4) for c, v in summary["all"].items() if isinstance(v, dict)}
                  for k in ["all"]}, indent=1))
print(json.dumps(summary["paired_tests"], indent=1))

# ---------------------------------------------------------------- figures
xs = np.array(STEPS) / (GRID * GRID) * 100
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
colors = {"LRP": "#d62728", "Grad-CAM": "#1f77b4", "Random": "#7f7f7f"}
for m in curves:
    for k, a in (("del", ax[0]), ("ins", ax[1])):
        arr = np.stack(curves[m][k])
        a.plot(xs, arr.mean(0), label=f"{m} (AUC {mdf[f'{k}_auc_{m}'].mean():.3f})", color=colors[m], lw=2)
        a.fill_between(xs, np.percentile(arr, 25, 0), np.percentile(arr, 75, 0), color=colors[m], alpha=.12)
ax[0].set(title="Deletion: most relevant patches -> black\n(lower curve = more faithful)",
          xlabel="% of 16x16 patches removed", ylabel="p(originally predicted class)")
ax[1].set(title="Insertion: most relevant patches restored first\n(higher curve = more faithful)",
          xlabel="% of 16x16 patches restored", ylabel="p(originally predicted class)")
for a in ax:
    a.grid(alpha=.3)
    a.legend(fontsize=8)
    a.set_ylim(0, 1.02)
fig.suptitle(f"Perturbation faithfulness on all {len(mdf)} test images (mean, IQR band)", fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "deletion_insertion.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8))
ax[0].boxplot([mdf.rrs_head_lrp, mdf.rrs_head_gradcam, mdf.head_area_frac],
              tick_labels=["LRP (+)", "Grad-CAM", "head area\nfraction"])
ax[0].set(title="Region relevance score: share inside head mask", ylabel="fraction")
ax[1].hist(mdf.spearman_lrp_gradcam, bins=25, color="#9467bd", edgecolor="k")
ax[1].set(title="LRP vs Grad-CAM agreement\n(Spearman, 14x14 patches)", xlabel="Spearman rho", ylabel="images")
ax[2].hist(mdf.iou_top10_lrp_gradcam, bins=25, color="#2ca02c", edgecolor="k")
ax[2].set(title="Overlap of top-10% patches (IoU)", xlabel="IoU", ylabel="images")
for a in ax:
    a.grid(alpha=.3)
fig.tight_layout()
fig.savefig(FIG / "explanation_metrics.png", dpi=200)
plt.close(fig)

# =========================================================================== randomisation sanity test
gradcam.remove()
rand_res = []
idxs = list(range(0, len(test_ds), 8))[:50]
base = {}
gc0 = GradCAM(model)
for ti in idxs:
    x, _ = test_ds[ti]
    t = int(d.loc[ti].pred_i)
    base[ti] = (pool_map(apply_lrp_on_vgg16(model, x, target=t)), pool_map(gc0(x, target=t)))
gc0.remove()
variants = {}
m1 = CNNModel(pretrained=False).to(device).eval()
m1.load_state_dict(model.state_dict())
torch.manual_seed(0)
for layer in m1.vgg16.classifier:
    if hasattr(layer, "reset_parameters"):
        layer.reset_parameters()
variants["classifier_randomised"] = m1
m2 = CNNModel(pretrained=False).to(device).eval()
m2.load_state_dict(m1.state_dict())
torch.manual_seed(0)
for layer in list(m2.vgg16.features)[24:]:          # conv5_1-conv5_3 (+ ReLUs, pool5)
    if hasattr(layer, "reset_parameters"):
        layer.reset_parameters()
variants["conv5_and_classifier_randomised"] = m2
torch.manual_seed(0)
variants["all_layers_randomised"] = CNNModel(pretrained=False).to(device).eval()
for name, mv in variants.items():
    gc = GradCAM(mv)
    rl, rc = [], []
    for ti in idxs:
        x, _ = test_ds[ti]
        t = int(d.loc[ti].pred_i)
        lv = pool_map(apply_lrp_on_vgg16(mv, x, target=t))
        cv = pool_map(gc(x, target=t))
        rl.append(spearmanr(np.abs(base[ti][0]).ravel(), np.abs(lv).ravel())[0])
        rc.append(spearmanr(base[ti][1].ravel(), cv.ravel())[0])
    gc.remove()
    rand_res.append(dict(variant=name, n_images=len(idxs),
                         lrp_spearman_mean=float(np.nanmean(rl)), lrp_spearman_sd=float(np.nanstd(rl)),
                         gradcam_spearman_mean=float(np.nanmean(rc)), gradcam_spearman_sd=float(np.nanstd(rc))))
with open(OUT / "randomisation_test.json", "w") as f:
    json.dump(rand_res, f, indent=2)
print(pd.DataFrame(rand_res).to_string())
print("done")
