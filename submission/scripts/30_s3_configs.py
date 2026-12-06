"""Preregistered S3 (direct policy) config list. See results/030_S3_POLICY_PREREGISTRATION.md"""
import json
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "results" / "30_s3" / "configs"; OUT.mkdir(parents=True, exist_ok=True)
cfgs = []
for bat in ("lossless", "lossy"):
    for arch, ak in (("mlp256", {"model": "mlp", "hidden": 256, "layers": 2}),
                     ("mlp512", {"model": "mlp", "hidden": 512, "layers": 3}),
                     ("tf64", {"model": "transformer", "d_model": 64, "nhead": 4, "layers": 2, "head": "decoder"})):
        for h in (1, 2):
            for win in (5, 7):
                if arch != "mlp256" and (h == 2 or win == 7):
                    continue
                cfgs.append({"name": f"pol_{bat}_{arch}_h{h}_w{win}", "kind": "policy", **ak, "hist_days": h,
                             "battery": bat, "batteries": [bat], "window": win, "epochs": 150, "batch": 64,
                             "lr": 1e-3, "wd": 1e-2, "dropout": 0.1, "input_noise": 0.05})
    cfgs.append({"name": f"pol_{bat}_mlp256_h1_w5_lr3e-4", "kind": "policy", "model": "mlp", "hidden": 256, "layers": 2,
                 "hist_days": 1, "battery": bat, "batteries": [bat], "window": 5, "epochs": 150, "batch": 64,
                 "lr": 3e-4, "wd": 1e-2, "dropout": 0.1, "input_noise": 0.05})
    cfgs.append({"name": f"pol_{bat}_mlp256_h1_w5_nonoise", "kind": "policy", "model": "mlp", "hidden": 256, "layers": 2,
                 "hist_days": 1, "battery": bat, "batteries": [bat], "window": 5, "epochs": 150, "batch": 64,
                 "lr": 1e-3, "wd": 1e-2, "dropout": 0.1, "input_noise": 0.0})
n = 4
for c in range(n):
    (OUT / f"chunk_{c:02d}.json").write_text(json.dumps(cfgs[c::n], indent=1))
print(len(cfgs), "S3 configs in", n, "chunks")
