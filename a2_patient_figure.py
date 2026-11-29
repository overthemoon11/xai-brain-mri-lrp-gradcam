"""Patient-facing version of Figure 4A (Case A): plain scan with the discussed area circled, and a
simplified overlay of where the computer looked (Grad-CAM, plain-language legend)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from scipy import ndimage as ndi

from a2_common import FIG, OUT, denormalise, get_datasets

case = pd.read_csv(OUT / "cases.csv").set_index("case").loc["A"]
_, _, test = get_datasets()
x, _ = test[int(case.test_idx)]
gray = denormalise(x[None])[0].mean(0).numpy()
rel = np.load(OUT / "maps" / "A_lrp_target1.npy")
cam = np.load(OUT / "maps" / "A_gradcam_target1.npy")

# centre of the discussed area: peak of smoothed positive LRP relevance (lesion rim -> centre)
sm = ndi.gaussian_filter(np.clip(rel, 0, None), 12)
cy, cx = np.unravel_index(np.argmax(sm), sm.shape)

fig, ax = plt.subplots(1, 2, figsize=(9, 4.9))
ax[0].imshow(gray, cmap="gray")
ax[0].add_patch(Circle((cx, cy), 38, fill=False, ec="#ffd400", lw=2.5))
ax[0].set_title("Your scan (one slice)\nyellow circle: the bright area we discussed", fontsize=11)
ax[1].imshow(gray, cmap="gray")
im = ax[1].imshow(cam / cam.max(), cmap="jet", alpha=0.42, vmin=0, vmax=1)
ax[1].set_title("Where the computer looked\nwhen it suggested 'meningioma'", fontsize=11)
cb = fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.03, ticks=[0, 1])
cb.ax.set_yticklabels(["looked at\nleast", "looked at\nmost"])
for a in ax:
    a.axis("off")
fig.text(0.5, 0.02, "The colours show the computer's focus, not the size of the growth. "
         "Specialists will review all of your images.", ha="center", fontsize=9.5, style="italic")
fig.tight_layout(rect=(0, 0.05, 1, 0.97))
fig.savefig(FIG / "patient_figure.png", dpi=180)
print("centre", cx, cy)
