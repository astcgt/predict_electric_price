"""080 on hold-out: rebuild the dev-selected strategy combinations (results/84_quant_combo/selection.json) verbatim
from the hold-out member checkpoints (results/80_holdout/*, 3 seeds) and evaluate each on its own battery over the
three hold-out blocks. Nothing is selected or tuned here. Output in the format 81_holdout_analysis.py reads:
results/80_holdout/combo_<role>_<battery>/holdout_{i}_ens.json + summary.json (single-battery records).
usage: python scripts/85_holdout_combo.py [--seeds 0,1,2] [--roles best_single,q7,eq4]
"""
from __future__ import annotations
import argparse, glob, json, site, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.append(site.getusersitepackages())
import numpy as np, torch
torch.set_num_threads(4)
from bess.data import load_market, split
from bess import combo as C

HO = ROOT / "results/80_holdout"
SEL = ROOT / "results/84_quant_combo/selection.json"
# hold-out run names of the dev members used by 84 (hold_name = "<family tag>_<dev name>", see 80_holdout_configs.py)
MEMBER_RUNS = {"tf03": "s1_tf_03", "tlspo_lossless": "s2b_tl_spo_a0", "tlspo_lossy": "s2b_tl_spo_a0.5", "h2": "s5_h2_mse_tf_tl",
               "diff": "s4_diff_resid_mean7_h2_median", "pol_lossless": "s3_pol_lossless_mlp256_h2_w7", "pol_lossy": "s3_pol_lossy_mlp256_h2_w7"}
BATTERIES = ("lossless", "lossy")


def run_dir(key):
    hits = [h for h in glob.glob(str(HO / f"{MEMBER_RUNS[key]}_*")) if Path(h).is_dir() and (Path(h) / "ckpt").exists()]
    hits = [h for h in hits if Path(h).name[len(MEMBER_RUNS[key]) + 1:].isalnum()]      # exclude *_bias025_online etc.
    if len(hits) != 1:
        raise FileNotFoundError(f"{key}: expected one hold-out run {MEMBER_RUNS[key]}_<hash>, found {hits}")
    return hits[0]


class Lazy(dict):
    """dict whose values are loaded on first access (so members a spec does not use are never loaded)."""
    def __init__(self, loaders):
        super().__init__(); self.loaders = loaders

    def __missing__(self, k):
        self[k] = self.loaders[k]()
        return self[k]


class LazyPair:
    def __init__(self, loader):
        self.loader, self.v = loader, None

    def __iter__(self):
        if self.v is None:
            self.v = self.loader()
        return iter(self.v)


def make_context(fname, seeds, vol_thr, stack_W):
    fns = Lazy({"tf03": lambda: C.CachedForecast(C.load_forecast_fn(run_dir("tf03"), fname, seeds)),
                "h2": lambda: C.CachedForecast(C.load_forecast_fn(run_dir("h2"), fname, seeds)),
                "tlspo": lambda: Lazy({b: (lambda b=b: C.CachedForecast(C.load_forecast_fn(run_dir(f"tlspo_{b}"), fname, seeds))) for b in BATTERIES})})
    pol = Lazy({b: (lambda b=b: C.load_policies(run_dir(f"pol_{b}"), fname, seeds)) for b in BATTERIES})
    diff = LazyPair(lambda: C.load_diffusion_fn(run_dir("diff"), fname, seeds))
    return C.Context(fns, pol, diff, hist_days=2, vol_thr=vol_thr, stack_W=stack_W)


def thaw(spec, b, sel):
    """Replace the PER_BATTERY stack marker with the dev-fitted weights of this battery."""
    s = json.loads(json.dumps(spec))

    def rec(x):
        if isinstance(x, dict):
            if x.get("type") == "stack" and x.get("W") == "PER_BATTERY":
                x["W"] = sel["stack_all_dev"][b]["W"]
            for v in x.values():
                rec(v)
        elif isinstance(x, list):
            for v in x:
                rec(v)
    rec(s)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--roles", default="best_single,q7,eq4")
    a = ap.parse_args()
    seeds = tuple(int(s) for s in a.seeds.split(","))
    sel = json.load(open(SEL))
    market = load_market(); sp = split()
    # identity control (not a selection): a single-member spec must reproduce the member run's own holdout_{i}_ens.json
    # for both tf03 and tlspo on every block, else the member loading is wrong and nothing below may be interpreted
    worst = 0.0
    for b in BATTERIES:
        for key, name in (("tf03", "tf03"), (f"tlspo_{b}", "tlspo")):
            for i, block in enumerate(sp["holdout_blocks"]):
                fname = f"holdout_{i}"
                ref = json.loads((Path(run_dir(key)) / f"{fname}_ens.json").read_text())[b]
                ctx = make_context(fname, seeds, sel["vol_thr_all_dev"], {})
                kind, obj = C.build({"type": "member", "name": name}, ctx, b)
                r, _ = C.evaluate(kind, obj, market, block, b)
                worst = max(worst, abs(r["total"] - ref))
                print(f"identity control {name} {b} {fname}: ours {r['total']:.1f} ref {ref:.1f}", flush=True)
    print(f"identity control: max |diff| = {worst:.2f} ->", "pass" if worst < 1.0 else "FAIL (abort)", flush=True)
    if worst >= 1.0:
        sys.exit(2)
    for b in BATTERIES:
        for role, ent in sel["holdout_candidates"][b].items():
            if role not in a.roles.split(","):
                continue
            spec = thaw(ent["spec"], b, sel)
            name = f"combo_{role}_{b}"
            dst = HO / name; dst.mkdir(exist_ok=True)
            summ = {"exp": "80_holdout", "name": name, "hash": "combo", "folds": {},
                    "cfg": {"kind": "combo", "name": name, "role": role, "battery": b, "dev_name": ent["dev_name"],
                            "dev_total": ent["dev_total"], "spec": spec, "seeds": list(seeds)}}
            for i, block in enumerate(sp["holdout_blocks"]):
                fname = f"holdout_{i}"
                fp = dst / f"{fname}_ens.json"
                if fp.exists():
                    rec = json.loads(fp.read_text())
                else:
                    t0 = time.time()
                    ctx = make_context(fname, seeds, sel["vol_thr_all_dev"], {b: sel["stack_all_dev"][b]["W"]})
                    kind, obj = C.build(spec, ctx, b)
                    r, _ = C.evaluate(kind, obj, market, block, b)
                    rec = {"fold": fname, "mae": r["mae"], b: r["total"], b + "_daily": r["daily"], "max_day_s": r["max_day_s"],
                           "throughput_mwh_per_day": r["throughput_mwh_per_day"], **({"counts": r["counts"]} if "counts" in r else {})}
                    fp.write_text(json.dumps(rec))
                    print(f"{name} {fname}: {b} ${r['total']:.0f} max_day {r['max_day_s']:.2f}s ({time.time() - t0:.0f}s)", flush=True)
                summ["folds"][f"{fname}/ens"] = {k: rec[k] for k in ("mae", b)}
            summ["totals"] = {b: {"ens": float(sum(v[b] for v in summ["folds"].values()))}}
            (dst / "summary.json").write_text(json.dumps(summ, indent=1))
            print(f"{name}: hold-out total {summ['totals'][b]['ens']:.0f} (dev {ent['dev_total']:.0f}, {ent['dev_name']})", flush=True)
    print("ALL DONE")


if __name__ == "__main__":
    main()
