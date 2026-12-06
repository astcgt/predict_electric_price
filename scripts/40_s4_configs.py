"""Preregistered S4 (diffusion) config list. See results/040_S4_DIFFUSION_PREREGISTRATION.md"""
import json
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "results" / "40_s4" / "configs"; OUT.mkdir(parents=True, exist_ok=True)
cfgs = []
for tm in ("resid_mean7", "mean"):
    for h in (1, 2):
        for rule in ("mean", "cvar", "median"):
            if tm == "mean" and rule != "mean":
                continue
            cfgs.append({"name": f"diff_{tm}_h{h}_{rule}", "kind": "diffusion", "hist_days": h, "hidden": 256, "cond_dim": 128,
                         "layers": 3, "dropout": 0.1, "T": 200, "sample_steps": 50, "K": 64, "epochs": 1500, "lr": 1e-3,
                         "wd": 1e-4, "batch": 64, "target_mode": tm, "rule": rule, "alpha": 0.2, "beta": 0.5})
cfgs.append({"name": "diff_resid_mean7_h1_mean_big", "kind": "diffusion", "hist_days": 1, "hidden": 512, "cond_dim": 128,
             "layers": 4, "dropout": 0.1, "T": 200, "sample_steps": 50, "K": 64, "epochs": 1500, "lr": 1e-3,
             "wd": 1e-4, "batch": 64, "target_mode": "resid_mean7", "rule": "mean"})
n = 3
for c in range(n):
    (OUT / f"chunk_{c:02d}.json").write_text(json.dumps(cfgs[c::n], indent=1))
print(len(cfgs), "S4 configs in", n, "chunks")
