"""100 (phase 3) GPU config generator: R2 robust price-augmentation training, P1-P5 preprocessing, H1-H4 prediction heads on the
backbones tf_03 / dfl_44 / e1full_mse (prereg results/100_TERMINAL_ROBUST_RETRAIN_PREREGISTRATION.md), plus the forward-chaining
member runs (dfl_44, e5fourier_dfl, e1full_mse, tl_spo_a0.5) for gate (ii). One config per file so gpusched spreads the jobs.
Backbone configs are read from the stored dev runs (results/<exp>/<name>_<hash>/config.json), so hashes stay traceable.
usage: python scripts/100_configs.py
"""
from __future__ import annotations
import glob, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = {"tf_03": "10_s1", "dfl_44": "90c_hpsearch", "e1full_mse": "90e_embed", "e5fourier_dfl": "90e_embed", "tl_spo_a0.5": "21_s2b"}


def backbone(name):
    hits = [p for p in glob.glob(str(ROOT / "results" / SRC[name] / f"{name}_*" / "config.json")) if re.search(rf"/{re.escape(name)}_[0-9a-f]{{8}}/config\.json$", p)]
    assert len(hits) == 1, (name, hits)
    cfg = json.load(open(hits[0])); cfg.pop("name", None)
    return cfg


def write(exp, cfgs):
    d = ROOT / "results" / exp / "configs"; d.mkdir(parents=True, exist_ok=True)
    for c in cfgs:
        (d / f"{c['name']}.json").write_text(json.dumps([c], indent=1))
    print(exp, len(cfgs), [c["name"] for c in cfgs])


def main():
    MSE = ("tf_03", "e1full_mse"); ALL = ("tf_03", "dfl_44", "e1full_mse")
    prep, head, rob, fwd = [], [], [], []
    # ---- P preprocessing
    for bb in MSE:
        prep.append({**backbone(bb), "name": f"{bb}__p1_asinh", "target_mode": "asinh"})                       # P1 asinh target (DFL loss needs linear targets -> MSE backbones only)
    for bb in ALL:
        prep.append({**backbone(bb), "name": f"{bb}__p2_robustnorm", "norm": "robust"})                        # P2 median/MAD normalisation
        prep.append({**backbone(bb), "name": f"{bb}__p3_recency90", "recency_half_life": 90})                  # P3 recency weights, half-life 90 days
        prep.append({**backbone(bb), "name": f"{bb}__p5_histclip3", "hist_clip": 3.0})                         # P5 clip price-history tokens at +-3 sd
    for bb in MSE:
        prep.append({**backbone(bb), "name": f"{bb}__p4_winsor1_99", "winsor": [0.01, 0.99]})                  # P4 winsorised MSE target (1-99 pct of training prices)
    # ---- H heads
    for bb in MSE:
        for lam in (0.1, 0.3):
            head.append({**backbone(bb), "name": f"{bb}__h1_shape_l{lam:g}", "loss": "mse+shape", "level_lambda": lam})   # H1 shape + level loss
        head.append({**backbone(bb), "name": f"{bb}__h2_q10_50_90", "quantiles": [0.1, 0.5, 0.9]})             # H2 three-quantile head (median schedules)
    for bb in ALL:
        head.append({**backbone(bb), "name": f"{bb}__h3_outaffine", "out_affine": 1})                           # H3 per-hour affine output calibration
        head.append({**backbone(bb), "name": f"{bb}__h4_peak_l0.1", "peak_head": 1, "peak_lambda": 0.1})        # H4 top-2/bottom-2 hour auxiliary head
    # ---- R2 robust training (price-level augmentation)
    for bb in ("dfl_44", "e5fourier_dfl", "e1full_mse"):
        rob.append({**backbone(bb), "name": f"{bb}__r2_aug", "price_aug": {"a": [0.7, 1.5], "c": [0, 50]}})
    # ---- forward-chaining runs of the incumbent members (mode forward; 7 folds)
    for bb in ("dfl_44", "e5fourier_dfl", "e1full_mse", "tl_spo_a0.5"):
        fwd.append({**backbone(bb), "name": bb})
    write("100_prep", prep); write("100_head", head); write("100_robust", rob)
    d = ROOT / "results/100_forward/configs"; d.mkdir(parents=True, exist_ok=True)
    (d / "members.json").write_text(json.dumps(fwd, indent=1)); print("100_forward", len(fwd), [c["name"] for c in fwd])


if __name__ == "__main__":
    main()
