"""S1 stage-2 local search around tf_20 (see appendix A of results/010_S1_PTO_PREREGISTRATION.md)."""
import json, random
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "results" / "11_s1b" / "configs"; OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(11)
base = {"model": "transformer", "nhead": 4, "loss": "mse", "lr": 3e-4, "batch": 32, "dec_layers": 1}
cfgs = []
seen = set()
# deterministic anchors first
anchors = [
    dict(hist_days=7, d_model=128, layers=2, head="today_linear", dropout=0.0, epochs=200, wd=1e-2),      # tf_20 replica (3rd seed later)
    dict(hist_days=7, d_model=128, layers=2, head="decoder", dropout=0.0, epochs=200, wd=1e-2),
    dict(hist_days=7, d_model=128, layers=2, head="today_linear", dropout=0.0, epochs=200, wd=1e-2, target_mode="resid_mean7", zero_init=True),
    dict(hist_days=7, d_model=256, layers=2, head="today_linear", dropout=0.0, epochs=200, wd=1e-2),
    dict(hist_days=7, d_model=128, layers=1, head="today_linear", dropout=0.0, epochs=200, wd=1e-2),
    dict(hist_days=5, d_model=128, layers=2, head="today_linear", dropout=0.0, epochs=200, wd=1e-2),
    dict(hist_days=3, d_model=128, layers=2, head="today_linear", dropout=0.0, epochs=200, wd=1e-2),
    dict(hist_days=7, d_model=128, layers=2, head="today_linear", dropout=0.1, epochs=400, wd=1e-2),
    dict(hist_days=7, d_model=128, layers=2, head="today_linear", dropout=0.0, epochs=200, wd=1e-1),
    dict(hist_days=7, d_model=64, layers=2, head="today_linear", dropout=0.0, epochs=200, wd=1e-2),
]
for a in anchors:
    cfgs.append({**base, **a})
while len(cfgs) < 24:
    a = dict(hist_days=rng.choice([3, 5, 7]), d_model=rng.choice([64, 128, 256]), layers=rng.choice([1, 2]),
             head=rng.choice(["today_linear", "decoder"]), dropout=rng.choice([0.0, 0.1]), epochs=rng.choice([200, 400]),
             wd=rng.choice([1e-2, 1e-1]))
    if rng.random() < 0.3:
        a.update(target_mode="resid_mean7", zero_init=True)
    key = json.dumps(a, sort_keys=True)
    if key in seen or any(json.dumps({k: c.get(k) for k in a}, sort_keys=True) == key for c in cfgs):
        continue
    seen.add(key); cfgs.append({**base, **a})
for i, c in enumerate(cfgs):
    c["name"] = f"s1b_{i:02d}"
n = 6
for c in range(n):
    (OUT / f"chunk_{c:02d}.json").write_text(json.dumps(cfgs[c::n], indent=1))
print(len(cfgs), "S1b configs in", n, "chunks")
