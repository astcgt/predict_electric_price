"""090-C random hyper-parameter search configs: 64 DFL (today_linear, SPO+/PFYL) + 32 MSE/Huber transformer configs,
written in chunks of 8 to results/90c_hpsearch/configs/{dfl,mse}_XX.json.  Deterministic (seed 90)."""
import json, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/90c_hpsearch/configs"; OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(90)
SPACE = dict(d_model=[64, 128, 256], layers=[1, 2, 3, 4], nhead=[4, 8], ff_mult=[2, 4], dropout=[0.0, 0.1, 0.2, 0.3],
             wd=[1e-4, 1e-2, 1e-1], lr=[1e-4, 3e-4, 1e-3], epochs=[50, 100, 200], batch=[16, 32, 64], hist_days=[1, 2, 3],
             input_noise=[0.0, 0.05], target_mode=["mean", "resid_mean7"], zero_init=[0, 1])
DFL = dict(loss=["dfl:spo", "dfl:pfyl"], dfl_alpha=[0.0, 0.25, 0.5], dfl_eta=[1.0, 0.95], dfl_sigma=[2.0, 5.0])


def draw(kind, i):
    c = {k: rng.choice(v) for k, v in SPACE.items()}
    c.update({"name": f"{kind}_{i:02d}", "model": "transformer", "head": "today_linear", "dec_layers": 1, "dfl_tau": 5.0})
    if c["d_model"] == 64 and c["nhead"] == 8:
        c["nhead"] = 4
    if kind == "dfl":
        c.update({k: rng.choice(v) for k, v in DFL.items()})
        if c["loss"] == "dfl:spo":
            c.pop("dfl_sigma")
    else:
        c["loss"] = rng.choice(["mse", "huber1"])
    if not c["zero_init"]:
        c.pop("zero_init")
    return c


def main():
    cfgs = [draw("dfl", i) for i in range(64)] + [draw("mse", i) for i in range(32)]
    seen = set()
    for c in cfgs:
        key = json.dumps({k: v for k, v in c.items() if k != "name"}, sort_keys=True)
        assert key not in seen, c["name"]; seen.add(key)
    for kind, n in (("dfl", 64), ("mse", 32)):
        sub = [c for c in cfgs if c["name"].startswith(kind)]
        for j in range(0, len(sub), 8):
            (OUT / f"{kind}_{j // 8:02d}.json").write_text(json.dumps(sub[j:j + 8], indent=1))
    (OUT / "all.json").write_text(json.dumps(cfgs, indent=1))
    print(len(cfgs), "configs ->", OUT)


if __name__ == "__main__":
    main()
