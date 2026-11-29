"""LRP (adapted from 05_lrp.py) and Grad-CAM for the VGG16 brain-MRI classifier.

LRP: Montavon et al. (2019) composite rules, as in 05_lrp.py, with three fixes/extensions:
  * the explanation target can be any class (05_lrp.py always used the arg-max),
  * the output relevance is the target logit (05_lrp.py used the max logit),
  * the input layer uses the z^B (bounded) rule, completing the "Potential Step 5" left open
    in 05_lrp.py, with bounds = the normalised values of black (0) and white (1) pixels.
Grad-CAM: Selvaraju et al. (2017) on the last convolutional block (features[29], ReLU after
conv5_3, 14x14x512), cross-checked against Captum's LayerGradCam.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from a2_common import MEAN, STD, device

LRP_GAMMA = 0.25
LRP_EPS_SCALE = 0.25


# --------------------------------------------------------------------------- LRP helpers
def new_layer(layer, g):
    """Clone a layer and pass its parameters through the function g (from 05_lrp.py)."""
    layer = copy.deepcopy(layer)
    try:
        layer.weight = nn.Parameter(g(layer.weight))
    except AttributeError:
        pass
    try:
        layer.bias = nn.Parameter(g(layer.bias))
    except AttributeError:
        pass
    return layer


def dense_to_conv(layers):
    """Converts the dense classifier layers into equivalent conv layers (from 05_lrp.py)."""
    newlayers = []
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Linear):
            if i == 0:
                m, n = 512, layer.weight.shape[0]
                newlayer = nn.Conv2d(m, n, 7)
                newlayer.weight = nn.Parameter(layer.weight.reshape(n, m, 7, 7))
            else:
                m, n = layer.weight.shape[1], layer.weight.shape[0]
                newlayer = nn.Conv2d(m, n, 1)
                newlayer.weight = nn.Parameter(layer.weight.reshape(n, m, 1, 1))
            newlayer.bias = nn.Parameter(layer.bias)
            newlayers.append(newlayer.to(layer.weight.device))
        else:
            newlayers.append(layer)
    return newlayers


def lrp_rule(layer_idx, use_eps=True):
    """Rule per layer index (same depth split as 05_lrp.py).
    0..16  (conv1_1-conv3_3 + pool): LRP-gamma (gamma = 0.25), favour positive contributions
    17..30 (conv4_1-conv5_3 + pools): LRP-epsilon, eps = 0.25 * RMS(z) = 0.25*sqrt(mean(z^2)) over
           the layer's pre-activations (as in 05_lrp.py / the Montavon tutorial; RMS, not SD)
    31..   (avgpool + fully connected): LRP-0
    """
    if layer_idx <= 16:
        return "gamma", (lambda p: p + LRP_GAMMA * p.clamp(min=0)), (lambda z: _stab(z, 1e-9))
    if layer_idx <= 30 and use_eps:
        return "epsilon", (lambda p: p), (lambda z: _stab(z, 1e-9 + LRP_EPS_SCALE * ((z ** 2).mean() ** .5).data))
    return "zero", (lambda p: p), (lambda z: _stab(z, 1e-9))


def _stab(z, eps):
    """Sign-aware stabiliser z + eps*sign(z) (sign(0)=+1). 05_lrp.py added +eps regardless of
    sign, which divides by ~0 when z is close to -eps and produced NaN relevance maps."""
    return z + eps * torch.where(z >= 0, 1.0, -1.0)


_LRP_CACHE = {}


def _no_bias(layer):
    layer = copy.deepcopy(layer)
    if getattr(layer, "bias", None) is not None:
        layer.bias = nn.Parameter(torch.zeros_like(layer.bias))
    return layer


def _lrp_layers(model, bias=True):
    """Layer list with the classifier converted to convs, plus the rho-transformed copies used
    in the backward pass. Built once per model (fc6 alone has 103M weights).
    bias=False builds a diagnostic variant whose backward-pass layers have zero bias (the forward
    activations are unchanged), used only to measure how much relevance the biases absorb."""
    key = (id(model), bias)
    if key not in _LRP_CACHE:
        with torch.no_grad():
            layers = list(model.vgg16.features) + [model.vgg16.avgpool] + \
                dense_to_conv(list(model.vgg16.classifier))
            back = []
            for l, layer in enumerate(layers):
                if isinstance(layer, nn.MaxPool2d):          # treat max-pooling as average pooling
                    back.append(nn.AvgPool2d(2))
                elif isinstance(layer, nn.Conv2d):
                    name, rho, _ = lrp_rule(l)
                    bl = new_layer(layer, rho) if name == "gamma" else layer
                    back.append(bl if bias else _no_bias(bl))
                else:
                    back.append(layer)
            first = layers[0]
            zb = (new_layer(first, lambda p: p.clamp(min=0)), new_layer(first, lambda p: p.clamp(max=0)))
        _LRP_CACHE[key] = (layers, back, zb)
    return _LRP_CACHE[key]


def apply_lrp_on_vgg16(model, image, target=None, return_info=False, bias=True, use_eps=True):
    """Layer-wise relevance propagation for one normalised image (3,H,W).

    Returns the input relevance summed over colour channels, shape (H,W), as numpy.
    Positive = evidence for `target`, negative = evidence against it.
    bias / use_eps are diagnostic switches (default = the composite rule used in the report).
    With return_info, info['layer_sums'] holds the total relevance after each backward step.
    """
    model.eval()
    x = image.unsqueeze(0).to(device).float()
    layers, back, (first_pos, first_neg) = _lrp_layers(model, bias)
    L = len(layers)

    # forward pass storing activations (no flattening needed: fc layers are now convs)
    A = [x] + [None] * L
    with torch.no_grad():
        for l in range(L):
            A[l + 1] = layers[l](A[l])
    logits = A[-1].flatten()
    if target is None:
        target = int(logits.argmax())
    T = torch.zeros_like(A[-1])
    T[0, target] = 1.0
    R = [None] * L + [(A[-1] * T).data]        # relevance at the output = target logit

    for l in range(1, L)[::-1]:
        layer = back[l]
        if isinstance(layer, (nn.Conv2d, nn.AvgPool2d)):
            _, _, incr = lrp_rule(l, use_eps)
            a = A[l].data.requires_grad_(True)
            z = incr(layer.forward(a))
            s = (R[l + 1] / z).data
            (z * s).sum().backward()
            R[l] = (a * a.grad).data
        else:                                  # ReLU, Dropout(eval), AdaptiveAvgPool(7->7 = identity)
            R[l] = R[l + 1]

    # input layer: z^B rule with pixel-value bounds [0,1] mapped through the normalisation
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    a = A[0].data.requires_grad_(True)
    lb = ((torch.zeros_like(a) - mean) / std).requires_grad_(True)
    hb = ((torch.ones_like(a) - mean) / std).requires_grad_(True)
    first = layers[0]
    z = first.forward(a) - first_pos.forward(lb) - first_neg.forward(hb)
    z = _stab(z, 1e-9)
    s = (R[1] / z).data
    (z * s).sum().backward()
    R0 = (a * a.grad + lb * lb.grad + hb * hb.grad).data

    rel = R0[0].sum(0).cpu().numpy()
    if return_info:
        info = dict(target=target, target_logit=float(logits[target]),
                    relevance_sum=float(rel.sum()), logits=logits.cpu().numpy(),
                    input_shape=tuple(R0.shape),
                    layer_sums=[float(R0.sum())] + [float(R[l].sum()) for l in range(1, L + 1)])
        return rel, info
    return rel


# --------------------------------------------------------------------------- Grad-CAM
class GradCAM:
    """Grad-CAM on model.vgg16.features[29] (ReLU output of conv5_3, 512x14x14)."""

    def __init__(self, model, layer=None):
        self.model = model.eval()
        self.layer = layer if layer is not None else model.vgg16.features[29]
        self.acts = self.grads = None
        self.handle = self.layer.register_forward_hook(self._fwd)

    def remove(self):
        self.handle.remove()

    def _fwd(self, module, inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(self._bwd)

    def _bwd(self, grad):
        self.grads = grad

    def __call__(self, image, target=None, return_info=False):
        x = image.unsqueeze(0).to(device).float()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            if target is None:
                target = int(logits.argmax())
            logits[0, target].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)          # alpha_k^c
        cam_raw = (w * self.acts).sum(1, keepdim=True)          # signed, 14x14
        cam = F.relu(cam_raw)
        cam_up = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        out = cam_up[0, 0].detach().cpu().numpy()
        if return_info:
            info = dict(target=target, target_logit=float(logits[0, target]),
                        cam14=cam[0, 0].detach().cpu().numpy(),
                        cam14_signed=cam_raw[0, 0].detach().cpu().numpy(),
                        frac_negative_cells=float((cam_raw <= 0).float().mean()))
            return out, info
        return out


# --------------------------------------------------------------------------- utilities
def pool_map(m, grid=14):
    """Sum-pool a (224,224) map into (grid,grid) patches."""
    H = m.shape[0] // grid
    return m[:grid * H, :grid * H].reshape(grid, H, grid, H).sum((1, 3))


def head_mask(gray):
    """Head mask for the region relevance score: convex hull of the foreground
    (a2_common.head_mask_hull). The earlier Otsu + hole-filling mask failed on images whose
    brightest structure is an open skull ring (48 of 394 test masks covered < 30% of the image)."""
    from a2_common import head_mask_hull
    return head_mask_hull(gray)
