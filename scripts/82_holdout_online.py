"""070 O2 on hold-out: wrap every forecast-type hold-out run (results/80_holdout/*) with BiasCorrected(shrink=0.25)
and write results in the format 81_holdout_analysis.py reads (holdout_{i}_ens.json + summary.json), under
results/80_holdout/<name>_bias025_online/. shrink is FIXED at 0.25 from dev (051); nothing is selected on hold-out.

Preregistration: results/070_FURTHER_OPTIMIZATION_PREREGISTRATION.md (O2). CPU only.
usage: python scripts/82_holdout_online.py [--seeds 0,1,2] [--shrink 0.25] [--only name1,name2]
"""
from __future__ import annotations
import argparse, glob, json, site, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.append(site.getusersitepackages())
import numpy as np, torch
torch.set_num_threads(4)
from bess.data import load_market, split
from bess.models import build_model
from bess.train import ForecastEnsemble
from bess.online import BiasCorrected
from bess.cv import evaluate_forecaster

HO = ROOT / "results/80_holdout"


def members(ckdir, fname, seeds):
    out = []
    for s in seeds:
        f = ckdir / f"{fname}_seed{s}.pt.final"
        if not f.exists():
            return None
        ck = torch.load(f, map_location="cpu", weights_only=False)
        m = build_model(ck["cfg"]); m.load_state_dict(ck["state"]); m.eval()
        out.append((m, ck["norm"], ck["cfg"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--shrink", type=float, default=0.25); ap.add_argument("--only", default=None)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    market = load_market(); sp = split()
    for sdir in sorted(glob.glob(str(HO / "*" / "summary.json"))):
        src = Path(sdir).parent
        s = json.load(open(sdir))
        cfg = s["cfg"]
        if cfg.get("kind", "forecast") != "forecast" or "_bias" in s["name"]:
            continue
        if a.only and s["name"] not in a.only.split(","):
            continue
        name = f"{s['name']}_bias{str(a.shrink).replace('.', '')}_online"
        dst = HO / name; dst.mkdir(exist_ok=True)
        summ = {"exp": "80_holdout", "name": name, "hash": "online", "cfg": {**cfg, "name": name, "online_bias_shrink": a.shrink, "wraps": s["name"]}, "folds": {}}
        ok = True
        for i, block in enumerate(sp["holdout_blocks"]):
            fname = f"holdout_{i}"
            fp = dst / f"{fname}_ens.json"
            if fp.exists():
                rec = json.loads(fp.read_text())
            else:
                mem = members(src / "ckpt", fname, seeds)
                if mem is None:
                    print("missing checkpoints for", s["name"], fname); ok = False; break
                ens = ForecastEnsemble(mem)
                fn = BiasCorrected(ens, max(c["hist_days"] for _, _, c in mem), shrink=a.shrink)
                t0 = time.time()
                ev = evaluate_forecaster(fn, market, block, ("lossless", "lossy"), cfg.get("horizon_used", 1), cfg.get("terminal_value", 0.0))
                rec = {"fold": fname, "mae": ev["mae"], **{b: ev[b]["total_revenue"] for b in ("lossless", "lossy")},
                       **{b + "_daily": ev[b]["daily_revenue"].tolist() for b in ("lossless", "lossy")}}
                fp.write_text(json.dumps(rec))
                print(f"{name} {fname}: lossless ${rec['lossless']:.0f} lossy ${rec['lossy']:.0f} ({time.time()-t0:.0f}s)", flush=True)
            summ["folds"][f"{fname}/ens"] = {k: rec[k] for k in ("mae", "lossless", "lossy")}
        if ok:
            summ["totals"] = {b: {"ens": sum(v[b] for v in summ["folds"].values())} for b in ("lossless", "lossy")}
            (dst / "summary.json").write_text(json.dumps(summ, indent=1))
    print("ALL DONE")


if __name__ == "__main__":
    main()
