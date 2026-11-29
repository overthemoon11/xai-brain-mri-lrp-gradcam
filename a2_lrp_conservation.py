"""Audit: where does LRP relevance get lost? Median relevance total after each backward step for
the composite rule, the composite rule without biases, and LRP-0 (no biases, no epsilon), on 20
evenly spaced test images. Output: outputs/lrp_conservation_layers.json"""
import json
import numpy as np
from a2_common import OUT, load_model, get_datasets
from a2_xai import apply_lrp_on_vgg16

m = load_model()
_, _, te = get_datasets()
res = {k: [] for k in ("composite", "no_bias", "lrp0_no_bias_no_eps")}
for ti in range(0, len(te), 20):
    x, _ = te[ti]
    for k, kw in (("composite", {}), ("no_bias", dict(bias=False)),
                  ("lrp0_no_bias_no_eps", dict(bias=False, use_eps=False))):
        _, i = apply_lrp_on_vgg16(m, x, return_info=True, **kw)
        res[k].append(np.array(i["layer_sums"]) / i["target_logit"])
out = {k: {"median_by_layer": [float(v) for v in np.median(np.stack(v), 0)], "n_images": len(v)}
       for k, v in res.items()}
(OUT / "lrp_conservation_layers.json").write_text(json.dumps(out, indent=2))
for k, v in out.items():
    mb = v["median_by_layer"]
    print(k, "input", round(mb[0], 3), "after eps layers (17)", round(mb[17], 3), "after classifier (31)", round(mb[31], 3))
