"""Round-1 configs for 090-D1 (MoE model), 090-E (inputs/embedding) and 090-G1/G2 (ranking / PyEPO losses), derived from the two
incumbent configs tf_03 (MSE) and tl_spo_a0 (DFL). Written in chunks of 4 to results/<exp>/configs/*.json."""
import glob, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
base_mse = json.load(open(sorted(glob.glob(str(ROOT / "results/10_s1/tf_03_*/config.json")))[0]))
base_dfl = json.load(open(sorted(glob.glob(str(ROOT / "results/21_s2b/tl_spo_a0_*/config.json")))[0]))
FULL = ["m7", "s7", "med7", "y1", "fca", "dt"]


def mk(base, name, **kw):
    c = dict(base); c.update(kw); c["name"] = name; return c


def write(exp, cfgs):
    out = ROOT / "results" / exp / "configs"; out.mkdir(parents=True, exist_ok=True)
    for j in range(0, len(cfgs), 4):
        (out / f"r1_{j // 4:02d}.json").write_text(json.dumps(cfgs[j:j + 4], indent=1))
    (out / "all.json").write_text(json.dumps(cfgs, indent=1)); print(exp, len(cfgs), [c["name"] for c in cfgs])


E = []
for tag, base in (("mse", base_mse), ("dfl", base_dfl)):
    E += [mk(base, f"e1full_{tag}", today_channels=FULL), mk(base, f"e1lite_{tag}", today_channels=["m7", "y1", "fca"]),
          mk(base, f"e2cal_{tag}", cal_emb=1), mk(base, f"e3revin_{tag}", revin=1), mk(base, f"e4patch_{tag}", patch=4),
          mk(base, f"e5fourier_{tag}", fourier_hour=1), mk(base, f"e6all_{tag}", today_channels=FULL, cal_emb=1, revin=1),
          mk(base, f"e7chrev_{tag}", today_channels=FULL, revin=1)]
write("90e_embed", E)
D = []
for tag, base in (("mse", base_mse), ("dfl", base_dfl)):
    D += [mk(base, f"moe4k1_{tag}", ff="moe", n_experts=4, top_k=1, moe_aux=0.01), mk(base, f"moe4k2_{tag}", ff="moe", n_experts=4, top_k=2, moe_aux=0.01),
          mk(base, f"moe8k2_{tag}", ff="moe", n_experts=8, top_k=2, moe_aux=0.01)]
write("90d_moe", D)
G = [mk(base_mse, f"rank_l{l}", loss="mse+rank", rank_lambda=l, rank_margin=0.1) for l in (0.3, 1.0, 3.0)]
for kind in ("nce", "ltr_pair", "ltr_list"):
    for a in (0.0, 0.25):
        G.append(mk(base_dfl, f"{kind}_a{a}", loss=f"dfl:{kind}", dfl_alpha=a, ltr_margin=1.0, ltr_temp=10.0))
write("90g_lit", G)
