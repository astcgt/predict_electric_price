"""Pick the dev-CV winner of each strategy family (per battery) and write the hold-out config list.
Selection rule (preregistered in 000): highest dev seed-mean total revenue, lossless and lossy separately.
"""
import json, sys, glob
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
FAMILY_OF = {"10_s1": "S1", "11_s1b": "S1", "12_s1c": "S1", "20_s2": "S2", "21_s2b": "S2", "30_s3": "S3", "31_s3b": "S3", "40_s4": "S4", "50_s5": "S5"}
# always carried along as references (000: teammate defaults and the S1 stage-1 winner), even if not a family winner
REFERENCES = [("10_s1", "teammate_ref"), ("10_s1", "tf_03")]
df = pd.read_csv(ROOT / "results" / "aggregate_dev.csv")
df["family"] = df["exp"].map(FAMILY_OF)
df.loc[df.model.isin(["ridge", "lgbm"]), "family"] = "control"
# 50_s5's h1_* configs are same-architecture horizon-1 controls, not S5 methods
df.loc[(df.exp == "50_s5") & df.name.str.startswith("h1_"), "family"] = "S5_control"
df = df[df.family != "S5_control"]
df = df[df.folds == 10]
picked = {}
for b in ("lossless", "lossy"):
    for fam, g in df.dropna(subset=[b]).groupby("family"):
        r = g.sort_values(b, ascending=False).iloc[0]
        picked[f"{fam}|{b}"] = (r["exp"], r["name"])
cfgs, seen = [], set()
def hold_name(exp, name):
    return f"{exp.split('_')[1]}_{name}"
entries = [(exp, name, "winner") for (exp, name) in picked.values()] + [(e, n, "reference") for (e, n) in REFERENCES]
for exp, name, role in entries:
    hits = glob.glob(str(ROOT / "results" / exp / f"{name}_*" / "config.json"))
    if not hits:
        print("missing (not run yet?):", exp, name); continue
    cfg = json.load(open(hits[0]))
    tag = f"{exp}/{name}"
    if tag in seen:
        continue
    seen.add(tag)
    cfg["name"] = hold_name(exp, name)
    cfg["src"] = tag; cfg["role"] = role
    cfgs.append(cfg)
# warm-started configs must point at the hold-out run of their base model, which must appear earlier in the list
names = {c["src"]: c["name"] for c in cfgs}
for c in cfgs:
    src = c.get("init_from")
    if src:
        base_tag = f"{src['exp']}/{src['name']}"
        if base_tag not in names:
            d = glob.glob(str(ROOT / "results" / src["exp"] / f"{src['name']}_*" / "config.json"))[0]
            base = json.load(open(d)); base["name"] = hold_name(src["exp"], src["name"]); base["src"] = base_tag; base["role"] = "base"
            base.pop("init_from", None); cfgs.append(base); names[base_tag] = base["name"]
        c["init_from"] = {"exp": "80_holdout", "name": names[base_tag]}
cfgs.sort(key=lambda c: 1 if c.get("init_from") else 0)      # bases first, fine-tunes last
out = ROOT / "results" / "80_holdout" / "configs"; out.mkdir(parents=True, exist_ok=True)
(out / "winners.json").write_text(json.dumps(cfgs, indent=1))
(out / "picked.json").write_text(json.dumps(picked, indent=1))
print(json.dumps(picked, indent=1)); print(len(cfgs), "hold-out configs")
