"""A5 (090) affine price-level stress test for the SHIPPED phase-2 blends (results/final_build2.json picks), same transforms as
scripts/90a_generalization.py (identity, x0.7, x1.5, +20, +50 applied to the whole price series; models and the daytype anchor see the
transformed history). Dev 10 folds, members = dev-fold checkpoints (seeds 0,1), mean7 baseline under the same transform.
Identity control must reproduce the 90r3_refine table's /ens totals (<= $0.01). Writes results/90a_generalization/a5_shipped.json.
usage: python scripts/95_a5_shipped.py
"""
from __future__ import annotations
import dataclasses, glob, importlib.util, json, re, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import bess.combo as C
from bess.data import load_market, cv_folds
from bess.cv import evaluate_forecaster
TRANSFORMS = {"identity": (1.0, 0.0), "x0.7": (0.7, 0.0), "x1.5": (1.5, 0.0), "+20": (1.0, 20.0), "+50": (1.0, 50.0)}
B = ("lossless", "lossy"); SEEDS = (0, 1)


def rdir(src):
    exp, name = src.split("/", 1)
    hits = [p for p in glob.glob(str(ROOT / "results" / exp / f"{name}_*")) if re.search(r"_[0-9a-f]{8}$", p)]
    assert len(hits) == 1, (src, hits); return hits[0]


def main():
    market = load_market(); folds = cv_folds()
    H = json.load(open(ROOT / "results/91_holdout2/holdout2.json"))["batteries"]
    E = json.load(open(ROOT / "results/91_holdout2/entrants.json"))["entrants"]
    mem = json.load(open(ROOT / "results/90h_combo/table.json"))["members"]
    T3 = json.load(open(ROOT / "results/90r3_refine/table.json"))["table"]
    picks = {b: H[b]["pick"] for b in B}; specs = {b: next(e for e in E[b] if e["name"] == picks[b])["spec"] for b in B}
    mean7_fn = lambda obs: np.stack([o["past_realized_da_prices"].mean(1) for o in obs])[:, None, :, None]
    res = {"picks": picks, "transforms": {}, "note": "dev 10 folds, seeds (0,1) ensemble per member; mean7 under the same transform"}
    for tname, (a, c) in TRANSFORMS.items():
        mk = dataclasses.replace(market, price=a * market.price + c)
        tot = {"pick": {b: 0.0 for b in B}, "mean7": {b: 0.0 for b in B}}
        t0 = time.time()
        for i, (tr, te) in enumerate(folds):
            fname = f"dev_fold_{i}"
            fns = {}
            for b in B:
                for part in specs[b]["parts"]:
                    if part["type"] == "member":
                        al = part["name"]
                        fns.setdefault(al, {})[b] = C.CachedForecast(C.load_forecast_fn(rdir(mem[al][b]), fname, SEEDS))
            ctx = C.Context(fns, hist_days=2)
            for b in B:
                kind, obj = C.build2(specs[b], ctx, b)
                rec, _ = C.evaluate(kind, obj, mk, te, b)
                tot["pick"][b] += rec["total"]
                ev = evaluate_forecaster(mean7_fn, mk, te, (b,), 1, 0.0)
                tot["mean7"][b] += ev[b]["total_revenue"]
        res["transforms"][tname] = {"pick": {b: round(tot["pick"][b], 2) for b in B}, "mean7": {b: round(tot["mean7"][b], 2) for b in B},
                                    "pick_minus_mean7": {b: round(tot["pick"][b] - tot["mean7"][b]) for b in B}}
        print(f"A5 {tname}: pick {tot['pick']['lossless']:.0f}/{tot['pick']['lossy']:.0f} mean7 {tot['mean7']['lossless']:.0f}/{tot['mean7']['lossy']:.0f} "
              f"pick-mean7 {tot['pick']['lossless']-tot['mean7']['lossless']:+.0f}/{tot['pick']['lossy']-tot['mean7']['lossy']:+.0f} ({time.time()-t0:.0f}s)", flush=True)
    ctrl = {}
    for b in B:
        cname = picks[b].split("/", 1)[1]
        expect = sum(v[b] for k, v in T3[cname]["folds"].items() if k.endswith("/ens"))
        ctrl[b] = {"identity_total": res["transforms"]["identity"]["pick"][b], "table_ens_total": round(expect, 2), "diff": round(res["transforms"]["identity"]["pick"][b] - expect, 4)}
    res["identity_control"] = ctrl; res["identity_control_pass"] = all(abs(v["diff"]) <= 0.01 for v in ctrl.values())
    res["min_over_transforms_pick_minus_mean7"] = {b: min(res["transforms"][t]["pick_minus_mean7"][b] for t in TRANSFORMS) for b in B}
    g = json.load(open(ROOT / "results/90a_generalization/generalization.json"))["A5"]
    res["reference_from_90a"] = {t: {"tlspo_minus_mean7": g[t]["tlspo_minus_mean7"], "old_combo_minus_mean7": g[t]["combo_minus_mean7"]} for t in TRANSFORMS}
    (ROOT / "results/90a_generalization/a5_shipped.json").write_text(json.dumps(res, indent=1))
    print("control", ctrl, "PASS" if res["identity_control_pass"] else "FAIL"); print("min over transforms:", res["min_over_transforms_pick_minus_mean7"])


if __name__ == "__main__":
    main()
