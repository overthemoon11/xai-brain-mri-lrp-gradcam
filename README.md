# Explainable AI on Brain MRI: LRP and Grad-CAM

WQF7009 Assignment 2. A VGG16 classifier for four-class brain MRI slices (glioma, meningioma,
pituitary tumour, no tumour) explained with Layer-wise Relevance Propagation and Grad-CAM.

The work builds on the `05_lrp.py` starter script from
[deepfindr/xai-series](https://github.com/deepfindr/xai-series), whose original commit history is
kept. The dataset is [SartajBhuvaji/Brain-Tumor-Classification-DataSet](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet)
and is not included here.

## Environment

Python 3.11, tested with PyTorch 2.6.0 (CUDA 12.4) on an RTX 3050 Laptop GPU.

```powershell
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements_A2.txt
```

## Data

Copy the `Training` and `Testing` folders of the dataset (commit 3ea9f4e) to
`data/brain_mri/training` and `data/brain_mri/testing`, which are the paths used by `05_lrp.py`.

## Code

Run the scripts from this folder in this order. Results are written to `outputs/`, which already
contains the results of the run reported in the assignment: metrics, predictions, logs and figures.
Model checkpoints, `.npy` arrays and raw relevance maps are not included because of their size.

| Script | Purpose |
|---|---|
| `05_lrp.py` | Starter script with two fixes (test path, CPU fallback) |
| `a2_common.py` | Paths, transforms, `CNNModel` (VGG16, 4 classes), head mask |
| `a2_dataset_check.py` | Inventory, duplicate and leakage checks, train/validation split |
| `a2_dup_groups.py` | Duplicate groups in the test set, used by the statistics |
| `a2_preprocess.py` | Head crop, square padding and intensity normalisation |
| `a2_train.py` | Fine-tunes VGG16 (`A2_VARIANT=baseline` or `final`) |
| `a2_evaluate.py` | Test metrics, confusion matrix, calibration, bootstrap intervals |
| `a2_xai.py` | LRP (`apply_lrp_on_vgg16`) and Grad-CAM (`GradCAM`) |
| `a2_explain.py` | Case figures, implementation checks, deletion/insertion, region relevance, randomisation test |
| `a2_lrp_conservation.py` | Layer-wise LRP conservation diagnostics |
| `a2_compare_baseline.py` | Explanations of the baseline and final models |
| `a2_shortcut.py` | Metadata-only shortcut analysis |
| `a2_domain_shift.py` | Train/test domain classifier |
| `a2_patient_figure.py` | Simplified figure for the patient explanation |

Order: `a2_dataset_check.py`, `a2_dup_groups.py`, `a2_preprocess.py`, then `a2_train.py` and
`a2_evaluate.py` with `A2_VARIANT=baseline` and again with `A2_VARIANT=final`, then
`a2_explain.py`, `a2_lrp_conservation.py`, `a2_compare_baseline.py`, `a2_shortcut.py`,
`a2_domain_shift.py` and `a2_patient_figure.py`.
