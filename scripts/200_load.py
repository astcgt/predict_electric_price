"""200 CPU stages (prereg results/200_LOAD_FOURIER_PREREGISTRATION.md).
  diag   A1 spectrum of the net-load forecast curve and the K rule (K_a / K_b = smallest K keeping >= 99 % / 99.9 % of the within-day
         variance, median over dev days), price information in the high-pass residual; A2 accuracy of extrapolating tomorrow's forecast;
         A3 regularity of the forecast error and whether prices follow the forecast or the realised load. Gates GF.
  chain  C: terminal value from the perfect-load tomorrow forecast (130 lag1_fc cells) at lambda 0.6-0.9, next to the persistence chain
         (lag1, must reproduce 190 E1d) -> stop rule for a Fourier load chain.
  infer  D: inference-only changes on the existing members (low-pass K_a / K_b, bias-corrected forecast) on dev and forward folds.
Writes results/200_frame/raw_{diag,chain,infer}.json.   usage: python scripts/200_load.py --stage diag|chain|infer [--procs 16]
"""
from __future__ import annotations
import argparse, json, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from bess.data import cv_folds, load_market, split
from bess.features import lowpass24
from lib200 import FRAME, fourier_extrap, k_rule, lp_obs
B = ("lossless", "lossy"); Y_DEV = {"lossless": 110.8, "lossy": 100.0}; Y_FWD = {"lossless": 260.0, "lossy": 211.0}
LAMS = (0.6, 0.7, 0.8, 0.9); GF_TOL = 1e-9; TOL = 0.01
_G = {}


def cv_r2(X_by_hour, Y, fold_of):
    """Hour-specific OLS (intercept + columns), leave-one-block-out; pooled out-of-fold R^2 against the training-fold hour means."""
    sse = sst = 0.0
    for f in np.unique(fold_of):
        tr, te = fold_of != f, fold_of == f
        for h in range(24):
            A = np.c_[np.ones(tr.sum()), X_by_hour[h][tr]]; beta = np.linalg.lstsq(A, Y[tr, h], rcond=None)[0]
            pred = np.c_[np.ones(te.sum()), X_by_hour[h][te]] @ beta
            sse += float(((Y[te, h] - pred) ** 2).sum()); sst += float(((Y[te, h] - Y[tr, h].mean()) ** 2).sum())
    return 1.0 - sse / sst


def stage_diag():
    mk = load_market(); sp = split(); devb = sp["dev_blocks"]; hold = set(np.concatenate(sp["holdout_blocks"]).tolist())
    days = np.concatenate([np.asarray(b) for b in devb]); fold_of = np.concatenate([np.full(len(b), i) for i, b in enumerate(devb)]); dev = set(days.tolist())
    assert not dev & hold, "GH"
    FC = np.stack([mk.fc[int(d) + 7] for d in days]).astype(float); LD = np.stack([mk.load[int(d) + 7] for d in days]).astype(float); PR = np.stack([mk.price[int(d) + 7] for d in days]).astype(float)
    out = {"n_dev_days": int(len(days)), "gates": {}}
    # ---- gates GF
    o = mk.obs(int(days[40]), 2.5, 0); pl = np.asarray(o["past_realized_net_load"], float)[:, ::-1].T
    gf1 = float(np.abs(np.stack([lowpass24(x, 12) for x in FC]) - FC).max()); gf2 = float(np.abs(fourier_extrap(pl, 12, False) - pl.mean(0)).max())
    gf3 = float(np.abs(fourier_extrap(pl, 5, False) - lowpass24(pl.mean(0), 5)).max())
    out["gates"]["GF"] = {"lowpass_full_max_abs": gf1, "extrap_full_vs_mean_profile": gf2, "extrap_k5_vs_lowpass_mean": gf3, "pass": bool(max(gf1, gf2, gf3) <= GF_TOL * max(1.0, float(np.abs(FC).max())))}
    # ---- A1 spectrum
    tot = ((FC - FC.mean(1, keepdims=True)) ** 2).sum(1); kept = {}
    for k in range(1, 12):
        res = ((FC - np.stack([lowpass24(x, k) for x in FC])) ** 2).sum(1); kept[k] = 1.0 - res / tot
    med = {k: float(np.median(v)) for k, v in kept.items()}; p10 = {k: float(np.quantile(v, 0.1)) for k, v in kept.items()}
    ka = min(k for k in med if med[k] >= 0.99); kb = min(k for k in med if med[k] >= 0.999)
    sd_fc = float(FC.std()); LP = np.stack([lowpass24(x, ka) for x in FC]); HP = FC - LP; Yd = PR - PR.mean(1, keepdims=True)
    r_lp = cv_r2([((LP[:, h] - LP.mean(1)) / sd_fc)[:, None] for h in range(24)], Yd, fold_of)
    r_lphp = cv_r2([np.c_[(LP[:, h] - LP.mean(1)) / sd_fc, HP[:, h] / sd_fc] for h in range(24)], Yd, fold_of)
    r_raw = cv_r2([((FC[:, h] - FC.mean(1)) / sd_fc)[:, None] for h in range(24)], Yd, fold_of)
    out["A1"] = {"kept_variance_median": med, "kept_variance_p10": p10, "K_a": int(ka), "K_b": int(kb), "highpass_rms_mw": float(np.sqrt((HP ** 2).mean())), "curve_sd_mw": float(np.sqrt(tot.mean() / 24)),
                 "cv_r2_price_shape_on_lowpass": r_lp, "cv_r2_price_shape_on_lowpass_plus_highpass": r_lphp, "cv_r2_gain_highpass": r_lphp - r_lp, "cv_r2_price_shape_on_raw": r_raw}
    # ---- A2 extrapolating tomorrow's forecast (pairs d, d+1 both dev days)
    err = {}; trans = []
    for d in days:
        if int(d) + 1 not in dev:
            continue
        o = mk.obs(int(d), 2.5, 0); fc = np.asarray(o["net_load_forecast"], float).reshape(24); pf = np.asarray(o["past_net_load_forecasts"], float); pl = np.asarray(o["past_realized_net_load"], float)
        tgt = mk.fc[int(d) + 8].astype(float); H8 = np.vstack([pf[:, ::-1].T, fc[None]])
        m = {"persistence": fc, "mean7_profile": pf.mean(1), "last_week_same_day": pf[:, 5], "weekly_difference": fc + pf[:, 5] - pf[:, 6],
             "fourier_k3": fourier_extrap(H8, 3, False), "fourier_k5": fourier_extrap(H8, 5, False), "fourier_k3_trend": fourier_extrap(H8, 3, True), "fourier_k5_trend": fourier_extrap(H8, 5, True),
             "fourier_realised_k5": lowpass24(pl.mean(1), 5), "mix_persistence_weekdiff": fc + 0.5 * (pf[:, 5] - pf[:, 6])}
        for k, v in m.items():
            err.setdefault(k, []).append(v - tgt)
        wd, wn = int(o["weekday"]), (int(o["weekday"]) % 7) + 1
        trans.append((wd in (1, 7)) != (wn in (1, 7)))
    trans = np.array(trans); rm = lambda e: float(np.sqrt((np.asarray(e) ** 2).mean()))
    out["A2"] = {"n_pairs": int(len(trans)), "n_daytype_transitions": int(trans.sum()), "rmse_mw": {k: rm(v) for k, v in err.items()},
                 "rmse_ratio_to_persistence": {k: rm(v) / rm(err["persistence"]) for k, v in err.items()},
                 "rmse_mw_daytype_transitions": {k: rm(np.asarray(v)[trans]) for k, v in err.items()}, "rmse_mw_same_daytype": {k: rm(np.asarray(v)[~trans]) for k, v in err.items()}}
    # ---- A3 forecast-error regularity
    E = LD - FC; P7 = []; P7s = []; P1 = []
    for d in days:
        o = mk.obs(int(d), 2.5, 0); e7 = np.asarray(o["past_realized_net_load"], float) - np.asarray(o["past_net_load_forecasts"], float)
        P7.append(e7.mean(1)); P7s.append(lowpass24(e7.mean(1), 2)); P1.append(e7[:, 0])
    r2 = lambda pred: float(1.0 - ((E - np.asarray(pred)) ** 2).sum() / ((E - E.mean()) ** 2).sum())
    sd_e = float(E.std())
    r_fc = cv_r2([(FC[:, h] / sd_fc)[:, None] for h in range(24)], PR, fold_of); r_fce = cv_r2([np.c_[FC[:, h] / sd_fc, E[:, h] / sd_e] for h in range(24)], PR, fold_of)
    r_ld = cv_r2([(LD[:, h] / sd_fc)[:, None] for h in range(24)], PR, fold_of)
    out["A3"] = {"error_rms_mw": float(np.sqrt((E ** 2).mean())), "error_mean_mw": float(E.mean()), "r2_mean7_error": r2(P7), "r2_mean7_error_smooth_k2": r2(P7s), "r2_yesterday_error": r2(P1),
                 "r2_zero": r2(np.zeros_like(E)), "cv_r2_price_on_forecast": r_fc, "cv_r2_price_on_forecast_plus_true_error": r_fce, "cv_r2_gain_true_error": r_fce - r_fc, "cv_r2_price_on_realised": r_ld}
    FRAME.mkdir(parents=True, exist_ok=True); (FRAME / "raw_diag.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["gates"])); print("A1", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["A1"].items() if not isinstance(v, dict)}, {k: round(v, 4) for k, v in med.items()})
    print("A2", {k: (round(v), round(out["A2"]["rmse_ratio_to_persistence"][k], 3)) for k, v in out["A2"]["rmse_mw"].items()}, "transitions", {k: round(v) for k, v in out["A2"]["rmse_mw_daytype_transitions"].items()})
    print("A3", {k: round(v, 4) for k, v in out["A3"].items()})


# ----------------------------------------------------------------------------- C chain
def init_chain():
    from lib100 import Blend
    _G["market"] = load_market(); _G["folds"] = cv_folds(); _G["blend"] = Blend(_G["market"], _G["folds"])


def run_chain(args):
    from lib100 import rollout_custom
    from lib140 import STEP, T100, schedule_pwl, terminal_from_prices, tomorrow_forecasts
    from bess.battery import eta_of
    from bess.solvers import GridDP
    fi, b = args; t0 = time.time(); m = _G["market"]; bl = _G["blend"]; te = _G["folds"][fi][1]; P = bl.pred(b, "ens"); dp = GridDP(eta_of(b), STEP); kidx = T100.knot_idx(dp)
    out = {"fold": fi, "battery": b, "cells": {}}
    roll = lambda fn: rollout_custom(m, te, b, fn)["total"]
    out["cells"]["ctrl"] = roll(lambda o: schedule_pwl(P[bl.row(o)], float(o["initial_energy"]), b, None))
    for src in ("lag1", "lag1_fc"):
        TM = tomorrow_forecasts(bl, b, src)
        for lam in LAMS:
            def fn(o, lam=lam, TM=TM):
                r = bl.row(o); s0 = float(o["initial_energy"])
                if o["days_remaining"] == 0 or np.isnan(TM[r, 0]):
                    return schedule_pwl(P[r], s0, b, None)
                return schedule_pwl(P[r], s0, b, terminal_from_prices(dp, kidx, TM[r], lam))
            out["cells"][f"{src}_l{lam:g}"] = roll(fn)
    out["time_s"] = time.time() - t0; c = out["cells"]
    print(f"[chain fold {fi} {b}] " + " ".join(f"{k}={v - c['ctrl']:+.0f}" for k, v in c.items() if k != "ctrl") + f" ({out['time_s']:.0f}s)", flush=True)
    return out


def stage_chain(procs):
    from lib100 import incumbent_fold_totals
    with Pool(procs, initializer=init_chain) as pool:
        res = pool.map(run_chain, [(fi, b) for b in B for fi in range(10)], chunksize=1)
    stored = incumbent_fold_totals(); e1 = json.load(open(ROOT / "results/190_frame/raw_e1.json"))["summary"]; rec = {"cells": res, "summary": {}}
    for b in B:
        c = sorted([r for r in res if r["battery"] == b], key=lambda r: r["fold"]); ctrl = np.array([r["cells"]["ctrl"] for r in c])
        D = {k: np.array([r["cells"][k] for r in c]) - ctrl for k in c[0]["cells"] if k != "ctrl"}
        g0 = float(max(abs(ctrl[i] - stored[b][f"dev_fold_{i}/ens"]) for i in range(10)))
        gc = float(max(abs(D[f"lag1_l{lam:g}"].sum() - e1[b]["delta"][f"E1d:lag_l{lam:g}"]) for lam in LAMS))
        best = max((k for k in D if k.startswith("lag1_fc")), key=lambda k: D[k].sum())
        rec["summary"][b] = {"GC_ctrl_max_abs": g0, "GC_lag1_vs_190_max_abs": gc, "GC_pass": bool(g0 <= TOL and gc <= TOL), "delta": {k: float(v.sum()) for k, v in D.items()},
                             "per_fold": {k: v.tolist() for k, v in D.items()}, "delta_without_fold0": {k: float(v[1:].sum()) for k, v in D.items()},
                             "best_perfect_load": best, "best_perfect_load_delta": float(D[best].sum()), "Y": Y_DEV[b], "below_Y": bool(D[best].sum() < Y_DEV[b])}
        print(b, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec["summary"][b].items() if k not in ("per_fold",)}))
    rec["stop_rule_fired"] = bool(all(rec["summary"][b]["below_Y"] for b in B))
    (FRAME / "raw_chain.json").write_text(json.dumps(rec)); print("stop rule fired:", rec["stop_rule_fired"])


# ----------------------------------------------------------------------------- D inference-only
def bias_obs(o):
    o2 = dict(o); e7 = np.asarray(o["past_realized_net_load"], float) - np.asarray(o["past_net_load_forecasts"], float)
    o2["net_load_forecast"] = (np.asarray(o["net_load_forecast"], float).reshape(24) + lowpass24(e7.mean(1), 2)).reshape(24, 1)
    return o2


def run_infer(task):
    import torch
    torch.set_num_threads(1)
    from lib150 import FoldSet, blend_fns, day0, oracle_daily, rollout
    kind, fi, b = task; t0 = time.time(); fs = _G.setdefault(f"fs_{kind}", FoldSet(kind)); fid, fname, days = fs.folds[fi]; mk = fs.market; ka, kb = k_rule()
    fn, _ = blend_fns(fs.specs[b], fs.load_members(b, fname), b, cached=False)
    out = {"kind": kind, "fold": int(fid), "battery": b, "cells": {}}
    out["cells"]["W0"] = float(rollout(mk, days, b, lambda o: day0(fn, o))[0]); out["G0_ctrl_minus_stored"] = out["cells"]["W0"] - fs.stored[b][fid]
    out["cells"][f"lp_ka{ka}"] = float(rollout(mk, days, b, lambda o: day0(fn, lp_obs(o, ka)))[0]); out["cells"][f"lp_kb{kb}"] = float(rollout(mk, days, b, lambda o: day0(fn, lp_obs(o, kb)))[0])
    out["cells"]["bias_corrected"] = float(rollout(mk, days, b, lambda o: day0(fn, bias_obs(o)))[0]); out["oracle_daily"] = float(oracle_daily(mk, days, b)); out["time_s"] = time.time() - t0
    print(f"[infer {kind} {fid} {b}] " + " ".join(f"{k}={v - out['cells']['W0']:+.0f}" for k, v in out["cells"].items() if k != "W0"), flush=True)
    return out


def stage_infer(procs):
    tasks = [(kind, fi, b) for kind, n in (("dev", 10), ("fwd", 7)) for fi in range(n) for b in B]
    with Pool(procs) as pool:
        res = pool.map(run_infer, tasks, chunksize=1)
    (FRAME / "raw_infer.json").write_text(json.dumps(res)); print("written raw_infer.json", len(res))
    for kind in ("dev", "fwd"):
        for b in B:
            rs = [r for r in res if r["kind"] == kind and r["battery"] == b]
            print(kind, b, "G0", max(abs(r["G0_ctrl_minus_stored"]) for r in rs), {k: round(sum(r["cells"][k] - r["cells"]["W0"] for r in rs)) for k in rs[0]["cells"] if k != "W0"})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=("diag", "chain", "infer")); ap.add_argument("--procs", type=int, default=16); a = ap.parse_args()
    {"diag": stage_diag, "chain": lambda: stage_chain(a.procs), "infer": lambda: stage_infer(a.procs)}[a.stage]()


if __name__ == "__main__":
    main()
