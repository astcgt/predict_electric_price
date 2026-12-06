"""Generate the preregistered S1 search space (random, fixed seed) as JSON chunks."""
import json, random
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "results" / "10_s1" / "configs"
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(2026)
cfgs = []
for h in (1, 2, 7):
    for a in (1.0, 10.0, 100.0, 1000.0):
        cfgs.append({"name": f"ridge_h{h}_a{a:g}", "model": "ridge", "hist_days": h, "alpha": a})
for h in (1, 2):
    for n in (300, 800):
        for nl in (7, 15):
            cfgs.append({"name": f"lgbm_h{h}_n{n}_l{nl}", "model": "lgbm", "hist_days": h, "n_estimators": n,
                         "num_leaves": nl, "lr": 0.03})
controls = cfgs
neural = []
for i in range(24):
    neural.append({"name": f"mlp_{i:02d}", "model": "mlp", "hist_days": rng.choice([1, 2, 3, 7]),
                   "hidden": rng.choice([128, 256, 512]), "layers": rng.choice([1, 2, 3]),
                   "dropout": rng.choice([0.0, 0.1, 0.3]), "loss": rng.choice(["mse", "huber1"]),
                   "wd": rng.choice([1e-4, 1e-2, 1e-1]), "lr": rng.choice([3e-4, 1e-3, 3e-3]),
                   "epochs": rng.choice([100, 200, 400]), "batch": rng.choice([16, 32]),
                   "input_noise": rng.choice([0.0, 0.05])})
for i in range(32):
    neural.append({"name": f"tf_{i:02d}", "model": "transformer", "hist_days": rng.choice([1, 2, 7]),
                   "d_model": rng.choice([32, 64, 128]), "nhead": 4, "layers": rng.choice([1, 2, 3]),
                   "head": rng.choice(["today_linear", "decoder", "flat_mlp"]), "dec_layers": rng.choice([1, 2]),
                   "dropout": rng.choice([0.0, 0.1, 0.2]), "loss": rng.choice(["mse", "huber1"]),
                   "wd": rng.choice([1e-4, 1e-2]), "lr": rng.choice([3e-4, 1e-3]),
                   "epochs": rng.choice([100, 200, 400]), "batch": 32})
for i in range(12):
    neural.append({"name": f"nbeats_{i:02d}", "model": "nbeats", "hist_days": rng.choice([1, 2]),
                   "hidden": rng.choice([256, 512]), "blocks": rng.choice([2, 3, 4]), "layers": 2,
                   "dropout": rng.choice([0.1, 0.3]), "lr": 1e-3, "wd": rng.choice([1e-4, 1e-2]),
                   "epochs": 200, "batch": 32, "loss": rng.choice(["mse", "huber1"])})
(OUT / "controls.json").write_text(json.dumps(controls, indent=1))
rng.shuffle(neural)
n_chunks = 10
for c in range(n_chunks):
    (OUT / f"neural_{c:02d}.json").write_text(json.dumps(neural[c::n_chunks], indent=1))
print(len(controls), "controls;", len(neural), "neural in", n_chunks, "chunks")
