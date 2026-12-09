"""140 gate G3: the default model path is unchanged. For every shipped member checkpoint (results/90_full/*/ckpt/full_seed0.pt.final)
the new bess/models.py must load the state dict strictly and give predictions identical to the committed HEAD version over all 366
trading days; the new positional variants (noday, t2v, rope, relday) must construct, run a forward pass and train one step. Also checks
that extreme_weights marks exactly 4 hours per day. Writes results/140_pe/g3_model_tests.json; exit 1 on failure (then no GPU job).
usage: python scripts/140_model_tests.py
"""
from __future__ import annotations
import glob, json, re, site, subprocess, sys, types
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from bess import models as M_new
from bess.data import load_market
from bess.features import fit_norm, obs_to_inputs, stack_inputs
from bess.train import extreme_weights, predict_obs, to_torch
OUT = ROOT / "results/140_pe/g3_model_tests.json"
MEMBERS = ("dfl_44", "e5fourier_dfl", "e1full_mse", "tl_spo_a0.5")


def head_models():
    src = subprocess.run(["git", "show", "HEAD:bess/models.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    mod = types.ModuleType("models_head")
    exec(compile(src.replace("from .features import CAL_DIM", "from bess.features import CAL_DIM"), "models_head.py", "exec"), mod.__dict__)
    return mod


def main():
    torch.manual_seed(0)
    m = load_market(); obs = [m.obs(i, 2.5, 3) for i in range(m.n_days)]
    M_old = head_models(); res = {}
    for name in MEMBERS:
        hits = [p for p in glob.glob(str(ROOT / "results/90_full" / f"{name}_*" / "ckpt/full_seed0.pt.final")) if re.search(rf"/{re.escape(name)}_[0-9a-f]{{8}}/", p)]
        assert len(hits) == 1, (name, hits)
        st = torch.load(hits[0], map_location="cpu", weights_only=False)
        cfg, norm = st["cfg"], st["norm"]
        outs = []
        for mod in (M_old, M_new):
            model = mod.build_model(cfg, include_state=cfg.get("include_state", False))
            model.load_state_dict(st["state"], strict=True); model.eval()
            with torch.no_grad():
                outs.append(predict_obs(model, norm, cfg, obs, device="cpu"))
        res[f"{name}_identical_to_HEAD"] = bool(np.array_equal(outs[0], outs[1]))
        res[f"{name}_max_abs_diff"] = float(np.abs(outs[0] - outs[1]).max())
    # variants: construct, forward, one training step
    base = json.load(open(glob.glob(str(ROOT / "results/90_full/dfl_44_*/config.json"))[0]))
    norm = fit_norm(m, np.arange(m.n_days))
    X = to_torch(stack_inputs([obs_to_inputs(o, base["hist_days"], norm) for o in obs[:8]]), "cpu")
    y = torch.as_tensor(np.stack([m.price[i + 7] for i in range(8)]), dtype=torch.float32)
    for pos in ("noday", "t2v", "rope", "relday"):
        model = M_new.build_model({**base, "pos": pos})
        out = model(X)
        loss = ((out[:, 0, :, 0] - (y - norm["price_mean"]) / norm["price_std"]) ** 2).mean(); loss.backward()
        n_grad = sum(int(p.grad is not None and p.grad.abs().sum() > 0) for p in model.parameters())
        res[f"variant_{pos}"] = {"out_shape": list(out.shape), "finite": bool(torch.isfinite(out).all()), "params_with_grad": n_grad,
                                 "has_blocks": hasattr(model, "blocks"), "day_emb_frozen": not model.day_emb.requires_grad}
    w = extreme_weights(y[:, None, :], 2.0)
    res["extreme_weights_4_hours_per_day"] = bool(((w > 1).sum(-1) == 4).all()) and float(w.max()) == 3.0
    res["pass"] = all(res[f"{n}_identical_to_HEAD"] for n in MEMBERS) and all(res[f"variant_{p}"]["finite"] for p in ("noday", "t2v", "rope", "relday")) and res["extreme_weights_4_hours_per_day"]
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
