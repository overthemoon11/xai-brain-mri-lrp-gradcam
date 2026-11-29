"""Shared settings, data loading and model definition for Assignment 2.

Derived from deepfindr/xai-series 05_lrp.py (VGG16 + 4-class head).
Run every a2_*.py script from inside the xai-series folder.
"""
import os
import random
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms

ROOT = Path(__file__).resolve().parent
RAW_TRAIN_ROOT = ROOT / "data" / "brain_mri" / "training"
RAW_TEST_ROOT = ROOT / "data" / "brain_mri" / "testing"
PRE_ROOT = ROOT / "data" / "brain_mri_preprocessed"   # written by a2_preprocess.py
SPLIT_PATH = ROOT / "outputs" / "split.json"           # shared by both variants

# A2_VARIANT=baseline -> first run: raw images, 05_lrp.py-style resize (outputs/baseline)
# A2_VARIANT=final    -> head crop + square pad + intensity standardisation (outputs/)
VARIANT = os.environ.get("A2_VARIANT", "final")
if VARIANT == "baseline":
    TRAIN_ROOT, TEST_ROOT = RAW_TRAIN_ROOT, RAW_TEST_ROOT
    OUT = ROOT / "outputs" / "baseline"
else:
    TRAIN_ROOT, TEST_ROOT = PRE_ROOT / "training", PRE_ROOT / "testing"
    OUT = ROOT / "outputs"
FIG = OUT / "figures"
CKPT = OUT / "vgg16_brain_mri.pt"
for d in (OUT, FIG):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]   # ImageNet statistics used by the pretrained VGG16
STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
PRETTY = {"glioma_tumor": "Glioma", "meningioma_tumor": "Meningioma",
          "no_tumor": "No tumour", "pituitary_tumor": "Pituitary"}

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# --------------------------------------------------------------------------- transforms
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
_aug = [transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))]
if VARIANT != "baseline":   # extra photometric augmentation against brightness/contrast shortcuts
    _aug.append(transforms.ColorJitter(brightness=0.25, contrast=0.25))
train_tf = transforms.Compose(_aug + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
display_tf = transforms.Compose([           # un-normalised 0..1 image for plotting
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

_mean_t = torch.tensor(MEAN).view(1, 3, 1, 1)
_std_t = torch.tensor(STD).view(1, 3, 1, 1)


def denormalise(x):
    """(N,3,H,W) normalised tensor -> 0..1 tensor."""
    return (x.cpu() * _std_t + _mean_t).clamp(0, 1)


def black_value():
    """Normalised value of a black pixel (MRI background) per channel, shape (1,3,1,1)."""
    return ((0 - _mean_t) / _std_t)


# --------------------------------------------------------------------------- data
def file_md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load_split_indices():
    """Train/validation split saved by a2_dataset_check.py (stratified, seed 42)."""
    import json
    with open(SPLIT_PATH) as f:
        return json.load(f)


def get_datasets():
    train_full = torchvision.datasets.ImageFolder(root=str(TRAIN_ROOT), transform=train_tf)
    train_eval = torchvision.datasets.ImageFolder(root=str(TRAIN_ROOT), transform=eval_tf)
    test = torchvision.datasets.ImageFolder(root=str(TEST_ROOT), transform=eval_tf)
    assert train_full.class_to_idx == test.class_to_idx, "class mapping mismatch"
    assert list(train_full.class_to_idx) == CLASS_NAMES
    if VARIANT != "baseline":   # preprocessed files keep the raw file stems -> same ordering
        raw = torchvision.datasets.ImageFolder(root=str(RAW_TRAIN_ROOT))
        assert [Path(p).stem for p, _ in raw.samples] == [Path(p).stem for p, _ in train_full.samples]
    split = load_split_indices()
    train_ds = torch.utils.data.Subset(train_full, split["train"])
    val_ds = torch.utils.data.Subset(train_eval, split["val"])
    return train_ds, val_ds, test


# --------------------------------------------------------------------------- model
class CNNModel(nn.Module):
    """VGG16 with the final layer replaced by a 4-class output (as in 05_lrp.py)."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vgg16 = models.vgg16(weights=weights)
        in_feats = self.vgg16.classifier[6].in_features
        self.vgg16.classifier[6] = nn.Linear(in_feats, 4)
        # Non in-place ReLUs so forward hooks (Grad-CAM) see un-modified tensors
        for seq in (self.vgg16.features, self.vgg16.classifier):
            for m in seq:
                if isinstance(m, nn.ReLU):
                    m.inplace = False

    def forward(self, x):
        return self.vgg16(x)


def load_model(path=CKPT):
    model = CNNModel(pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model


# --------------------------------------------------------------------------- head mask
def head_mask_hull(a, rel_thr=0.35, min_rel_size=0.10):
    """Foreground (head) mask for a greyscale image of any intensity scale.

    Gaussian smoothing (sigma 2) -> threshold at rel_thr x Otsu -> opening -> keep connected
    components with at least min_rel_size x the largest one (drops text labels / noise) ->
    convex hull. Used for preprocessing, the region relevance score and the shortcut features.
    """
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    from skimage.morphology import convex_hull_image
    a = np.asarray(a, dtype=np.float32)
    g = ndi.gaussian_filter(a, 2)
    try:
        t = threshold_otsu(g)
    except ValueError:
        return np.ones_like(a, bool)
    for thr in (rel_thr, 0.6, 1.0):          # raise the threshold if a grey background is captured
        m = ndi.binary_opening(g > thr * t, iterations=1)
        border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
        if border.mean() <= 0.5:
            break
    lab, n = ndi.label(m)
    if n == 0:
        return np.ones_like(a, bool)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    keep = np.flatnonzero(sizes >= min_rel_size * sizes.max()) + 1
    m = np.isin(lab, keep)
    return convex_hull_image(m)
