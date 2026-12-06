"""Gate check for 020 (S2): a zero-initialised resid_mean7 model must predict exactly mean7 before training,
so the DFL training starts from the mean7 decision. Writes results/20_s2/zero_init_check.json."""
import json, glob, sys, site
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.append(site.getusersitepackages())
import numpy as np, torch
from bess.data import load_market, split
from bess.features import fit_norm
from bess.models import build_model
from bess.train import predict_obs

market = load_market()
sp = split()
dev = sp["dev_days"]
train_days = sorted(dev)[:200]
norm = fit_norm(market, train_days)
out = {}
for name in ["pfyl_mlp_h1_e300", "pfyl_mlp_h1_eta95", "spo_tf_h1"]:
    cfg = json.load(open(glob.glob(f"results/20_s2/{name}_*/config.json")[0]))
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    obs = [market.obs(i, 5.0, 10) for i in range(7 + 40, 7 + 50)]
    with torch.no_grad():
        pred = predict_obs(model, norm, cfg, obs, device="cpu")[:, 0, :, 0]
    m7 = np.stack([np.asarray(o["past_realized_da_prices"], dtype=float).reshape(24, -1).mean(1) for o in obs])   # obs layout (24 hours, 7 days)
    out[name] = {"max_abs_diff_vs_mean7": float(np.abs(pred - m7).max()), "n_obs": len(obs), "zero_init": bool(cfg.get("zero_init"))}
    print(name, out[name])
json.dump(out, open("results/20_s2/zero_init_check.json", "w"), indent=1)
