"""Aggregate summary.json files of all experiments into one table (dev CV), ranked by revenue."""
import json, glob, sys
from pathlib import Path
import pandas as pd
rows = []
for f in glob.glob("results/*/*/summary.json"):
    s = json.loads(open(f).read())
    if "totals" not in s:
        continue
    t = s["totals"]
    cfg = s["cfg"]
    n_folds_done = len({k.split("/")[0] for k in s["folds"]})
    rows.append({"exp": s["exp"], "name": s["name"], "model": cfg.get("model", cfg.get("kind")), "loss": cfg.get("loss", ""),
                 "hist": cfg.get("hist_days"), "tm": cfg.get("target_mode", "mean")[:5],
                 "lossless": t.get("lossless", {}).get("seed_mean"), "lossless_sd": t.get("lossless", {}).get("seed_sd"),
                 "lossless_ens": t.get("lossless", {}).get("ens"),
                 "lossy": t.get("lossy", {}).get("seed_mean"), "lossy_sd": t.get("lossy", {}).get("seed_sd"),
                 "lossy_ens": t.get("lossy", {}).get("ens"), "mae": t.get("mae", {}).get("seed_mean"), "folds": n_folds_done})
df = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
exp = sys.argv[1] if len(sys.argv) > 1 else None
df.to_csv("results/aggregate_dev.csv", index=False)      # always the full table (all experiments)
view = df[df.exp == exp] if exp else df
for b in ("lossless", "lossy"):
    d = view.dropna(subset=[b]).sort_values(b, ascending=False)
    print(f"\n=== ranked by {b} (mean7 floor: {'89171' if b=='lossless' else '79460'}; oracle {'93717' if b=='lossless' else '84146'}) ===")
    print(d[["exp", "name", "model", "loss", "hist", "tm", b, b + "_sd", b + "_ens", "mae", "folds"]].round(1).head(int(sys.argv[2]) if len(sys.argv) > 2 else 25).to_string(index=False))
