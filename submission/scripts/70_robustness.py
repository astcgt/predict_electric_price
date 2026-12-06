"""070 O3 + D: level-shift stress test of the S1 winner and an int8 quantization check (dev folds, CPU).

Preregistration: results/070_FURTHER_OPTIMIZATION_PREREGISTRATION.md
For each affine transform T of the prices (applied to the Market's price array, i.e. to the past-price inputs AND the
realized prices): evaluate mean7, the tf_03 2-seed ensemble and blend_w = w*mean7 + (1-w)*tf_03 (w in {0.25, 0.5})
with the same 10-fold consecutive-day rollout. identity must reproduce 10_s1 (G2).
Quantization: torch quantize_dynamic(nn.Linear -> int8) of each member; dev revenue, MAE and per-day latency.
Outputs: results/70_robustness/robustness.json, results/70_robustness/quant.json
"""
from __future__ import annotations
import dataclasses, glob, json, site, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.append(site.getusersitepackages())
import numpy as np, torch
from torch import nn
torch.set_num_threads(4)
torch.backends.mha.set_fastpath_enabled(False)   # the encoder fast path breaks on dynamically quantized Linear layers
from bess.data import load_market, cv_folds
from bess.models import build_model
from bess.train import ForecastEnsemble
from bess.cv import evaluate_forecaster

SRC = glob.glob(str(ROOT / "results/10_s1/tf_03_*/ckpt"))[0]
SEEDS = (0, 1)
OUT = ROOT / "results/70_robustness"; OUT.mkdir(exist_ok=True)
TRANSFORMS = {"identity": (1.0, 0.0), "x0.7": (0.7, 0.0), "x1.5": (1.5, 0.0), "+20": (1.0, 20.0), "+50": (1.0, 50.0)}


def members(fname, quantize=False):
    out = []
    for s in SEEDS:
        ck = torch.load(f"{SRC}/{fname}_seed{s}.pt.final", map_location="cpu", weights_only=False)
        m = build_model(ck["cfg"]); m.load_state_dict(ck["state"]); m.eval()
        if quantize:
            m = torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)
        out.append((m, ck["norm"], ck["cfg"]))
    return out


def mean7_fn(obs_list):
    return np.stack([np.asarray(o["past_realized_da_prices"], float).mean(1) for o in obs_list])[:, None, :, None]


def blend_fn(ens, w):
    return lambda obs: w * mean7_fn(obs) + (1 - w) * ens(obs)


def main():
    base_market = load_market()
    rp = OUT / "robustness.json"
    res = json.load(open(rp)) if rp.exists() else {}
    res = res.get("per_fold", res)                     # resume from the wrapped final file as well
    for tname, (a, b) in TRANSFORMS.items():
        market = dataclasses.replace(base_market, price=a * base_market.price + b)
        for i, (train_days, test_days) in enumerate(cv_folds()):
            fname = f"dev_fold_{i}"
            ens = ForecastEnsemble(members(fname))
            variants = {"mean7": mean7_fn, "tf03": ens, "blend0.25": blend_fn(ens, 0.25), "blend0.5": blend_fn(ens, 0.5)}
            for vname, fn in variants.items():
                key = f"{tname}|{vname}|{fname}"
                if key in res:
                    continue
                t0 = time.time()
                ev = evaluate_forecaster(fn, market, test_days, ("lossless", "lossy"), 1, 0.0)
                res[key] = {b_: ev[b_]["total_revenue"] for b_ in ("lossless", "lossy")}
                res[key].update({b_ + "_daily": ev[b_]["daily_revenue"].tolist() for b_ in ("lossless", "lossy")})
                res[key]["mae"] = ev["mae"]
                rp.write_text(json.dumps(res))
                print(f"{key}: lossless ${ev['lossless']['total_revenue']:.0f} lossy ${ev['lossy']['total_revenue']:.0f} mae {ev['mae']:.2f} ({time.time()-t0:.0f}s)", flush=True)
    tot = {}
    for key, r in res.items():
        t, v, _ = key.split("|")
        for b_ in ("lossless", "lossy"):
            tot.setdefault(f"{t}|{v}|{b_}", 0.0); tot[f"{t}|{v}|{b_}"] += r[b_]
    # G2 control: identity must reproduce 10_s1 (tf_03 ens 89,899 / 80,563) and 00_headroom (mean7 89,171 / 79,460)
    ref = {"identity|tf03|lossless": 89899, "identity|tf03|lossy": 80563, "identity|mean7|lossless": 89171, "identity|mean7|lossy": 79460}
    g2 = {k: round(tot[k] - v, 1) for k, v in ref.items()}
    g2_pass = all(abs(d) < 1.0 for d in g2.values())
    print("G2 identity control:", "pass" if g2_pass else "VOID (program error; results must not be interpreted)", g2, flush=True)
    json.dump({"per_fold": res, "totals": tot, "G2": {"diff_vs_reference": g2, "pass": g2_pass}}, open(rp, "w"))
    print(json.dumps({k: round(v) for k, v in sorted(tot.items())}, indent=0))
    if not g2_pass:
        sys.exit(2)

    # ---- D: quantization (identity transform only)
    qp = OUT / "quant.json"
    q = json.load(open(qp)) if qp.exists() else {}
    q = q.get("per_fold", q)
    for i, (train_days, test_days) in enumerate(cv_folds()):
        fname = f"dev_fold_{i}"
        for tag, quant in (("float", False), ("int8", True)):
            key = f"{tag}|{fname}"
            if key in q:
                continue
            ens = ForecastEnsemble(members(fname, quantize=quant))
            obs = [base_market.obs(int(d), 5.0, 10) for d in test_days]
            t0 = time.perf_counter(); _ = [ens([o]) for o in obs]; lat = (time.perf_counter() - t0) / len(obs)
            ev = evaluate_forecaster(ens, base_market, test_days, ("lossless", "lossy"), 1, 0.0)
            q[key] = {"lossless": ev["lossless"]["total_revenue"], "lossy": ev["lossy"]["total_revenue"], "mae": ev["mae"],
                      "forecast_latency_s_per_day": lat,
                      "rollout_runtime_s_per_day": {b_: ev[b_]["runtime_s"] / len(test_days) for b_ in ("lossless", "lossy")}}
            qp.write_text(json.dumps(q))
            print(f"{key}: lossless ${q[key]['lossless']:.0f} lossy ${q[key]['lossy']:.0f} mae {ev['mae']:.3f} latency {lat*1000:.1f} ms/day", flush=True)
    qt = {}
    for key, r in q.items():
        tag, _ = key.split("|")
        for b_ in ("lossless", "lossy"):
            qt.setdefault(f"{tag}|{b_}", 0.0); qt[f"{tag}|{b_}"] += r[b_]
    for tag in ("float", "int8"):
        ks = [k for k in q if k.startswith(tag + "|")]
        qt[f"{tag}|mae"] = float(np.mean([q[k]["mae"] for k in ks])); qt[f"{tag}|latency_s"] = float(np.mean([q[k]["forecast_latency_s_per_day"] for k in ks]))
    json.dump({"per_fold": q, "totals": qt}, open(qp, "w"))
    print(json.dumps(qt, indent=0))
    (OUT / "DONE").touch()


if __name__ == "__main__":
    main()
