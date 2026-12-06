"""S1 stage-3 (appendix B of 010): today_linear head fixed, local search around tf_03/tf_28."""
import json, random
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "results" / "12_s1c" / "configs"; OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(12)
base = {"model": "transformer", "nhead": 4, "head": "today_linear", "lr": 3e-4, "wd": 1e-2, "batch": 32, "dec_layers": 1}
cfgs = [dict(hist_days=2, d_model=128, layers=3, dropout=0.1, loss="mse", epochs=100),     # tf_03 replica (seeds 2,3 effectively)
        dict(hist_days=2, d_model=128, layers=3, dropout=0.1, loss="mse", epochs=50),
        dict(hist_days=2, d_model=128, layers=3, dropout=0.1, loss="mse", epochs=150),
        dict(hist_days=2, d_model=128, layers=4, dropout=0.1, loss="mse", epochs=100),
        dict(hist_days=1, d_model=128, layers=3, dropout=0.1, loss="mse", epochs=100),
        dict(hist_days=3, d_model=128, layers=3, dropout=0.1, loss="mse", epochs=100),
        dict(hist_days=2, d_model=128, layers=3, dropout=0.2, loss="huber1", epochs=100),
        dict(hist_days=2, d_model=64, layers=3, dropout=0.1, loss="mse", epochs=100)]
seen = {json.dumps(c, sort_keys=True) for c in cfgs}
while len(cfgs) < 16:
    c = dict(hist_days=rng.choice([1, 2, 3]), d_model=rng.choice([64, 128]), layers=rng.choice([3, 4]),
             dropout=rng.choice([0.1, 0.2]), loss=rng.choice(["mse", "huber1"]), epochs=rng.choice([50, 100, 150]))
    k = json.dumps(c, sort_keys=True)
    if k not in seen:
        seen.add(k); cfgs.append(c)
cfgs = [{"name": f"s1c_{i:02d}", **base, **c} for i, c in enumerate(cfgs)]
for c in range(4):
    (OUT / f"chunk_{c:02d}.json").write_text(json.dumps(cfgs[c::4], indent=1))
print(len(cfgs), "S1c configs")
