"""Pick the dev-CV winner of each strategy family (per battery) and write the hold-out config list.
Selection rule (preregistered in 000): highest dev seed-mean total revenue, lossless and lossy separately.
"""
import json, sys, glob
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
FAMILY_OF = {"10_s1": "S1", "11_s1b": "S1", "20_s2": "S2", "30_s3": "S3", "40_s4": "S4", "50_s5": "S5"}
df = pd.read_csv(ROOT / "results" / "aggregate_dev.csv")
df["family"] = df["exp"].map(FAMILY_OF)
df.loc[df.model.isin(["ridge", "lgbm"]), "family"] = "control"
df = df[df.folds == 10]
picked = {}
for b in ("lossless", "lossy"):
    for fam, g in df.dropna(subset=[b]).groupby("family"):
        r = g.sort_values(b, ascending=False).iloc[0]
        picked[f"{fam}|{b}"] = (r["exp"], r["name"])
cfgs, seen = [], set()
for key, (exp, name) in picked.items():
    d = glob.glob(str(ROOT / "results" / exp / f"{name}_*" / "config.json"))[0]
    cfg = json.load(open(d))
    tag = f"{exp}/{name}"
    if tag in seen:
        continue
    seen.add(tag)
    cfg["name"] = f"{exp.split('_')[1]}_{name}"
    cfg["src"] = tag
    cfgs.append(cfg)
out = ROOT / "results" / "80_holdout" / "configs"; out.mkdir(parents=True, exist_ok=True)
(out / "winners.json").write_text(json.dumps(cfgs, indent=1))
(out / "picked.json").write_text(json.dumps(picked, indent=1))
print(json.dumps(picked, indent=1)); print(len(cfgs), "hold-out configs")
