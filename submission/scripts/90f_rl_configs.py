"""090-F1/F2 PPO configs (prereg 090: 3 seeds, 10 folds, gate G2 = training return must rise)."""
import json
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "results" / "90f_rl" / "configs"; OUT.mkdir(parents=True, exist_ok=True)
cfgs = []
for bat in ("lossless", "lossy"):
    for variant in ("direct", "belief"):
        for lr in (3e-4, 1e-3):
            cfgs.append({"name": f"ppo_{variant}_{bat}_lr{lr:g}", "kind": "ppo", "variant": variant, "model": "mlp", "hidden": 256, "layers": 2,
                         "dropout": 0.0, "hist_days": 1, "battery": bat, "batteries": [bat], "window": 7, "epochs": 300, "batch": 128,
                         "lr": lr, "ppo_epochs": 4, "minibatch": 256, "ppo_clip": 0.2, "gae_lambda": 0.95, "ent_coef": 0.0,
                         "init_std": 0.5 if variant == "direct" else 0.3})
n = 4
for c in range(n):
    (OUT / f"ppo_{c:02d}.json").write_text(json.dumps(cfgs[c::n], indent=1))
(OUT / "all.json").write_text(json.dumps(cfgs, indent=1))
print(len(cfgs), "PPO configs in", n, "files:", [c["name"] for c in cfgs])
