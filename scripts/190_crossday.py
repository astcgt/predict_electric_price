"""190-E cross-day coupling (prereg results/190_FRAME_SHIFT_COUPLING_PREREGISTRATION.md).
E0: hindsight-best end-of-day energy on top of the incumbent blend's own daily plans. Policy class: every day the exact daily LP/MILP
is solved on the blend forecast with the end-of-day energy pinned to e (0.5 MWh grid, 11 levels; pinned by a steep concave terminal
peak), settled at the realised prices; a DP over the days of a block picks the best e sequence in hindsight (last day free).
UB_E = hindsight-best - myopic (the stored W0). Gate GE: with the true prices as the 'forecast' the same DP must reproduce the block
oracle within 0.2%. Gate G0: the chained unconstrained solves must reproduce the stored /ens fold totals (<= 0.01).
usage: python scripts/190_crossday.py --stage e0 [--procs 10]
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
from lib100 import B, Blend, incumbent_fold_totals
from bess.battery import S_MAX, eta_of, project, validate
from bess.data import load_market, cv_folds
from bess.solvers import solve_lp, solve_milp, solve_exact, oracle_full
OUT = ROOT / "results/190_frame"; GRID = np.round(np.arange(0.0, S_MAX + 1e-9, 0.5), 4); BIGM = 1.0e4
Y_DEV = {"lossless": 110.8, "lossy": 100.0}
_G = {}


def init():
    _G["market"] = load_market(); _G["folds"] = cv_folds(); _G["blend"] = Blend(_G["market"], _G["folds"])


def pinned(p, s0, e, b):
    """Exact daily schedule on prices p from s0 with the end energy pinned to e (None = free, terminal value 0)."""
    eta = eta_of(b)
    if e is None:
        sol = solve_exact(p, s0, b, terminal_value=0.0, time_limit=20.0)
    else:
        if e <= 1e-9:
            pwl = (np.array([0.0, S_MAX]), np.array([0.0, -BIGM * S_MAX]))
        elif e >= S_MAX - 1e-9:
            pwl = (np.array([0.0, S_MAX]), np.array([-BIGM * S_MAX, 0.0]))
        else:
            pwl = (np.array([0.0, e, S_MAX]), np.array([-BIGM * e, 0.0, -BIGM * (S_MAX - e)]))
        sol = solve_lp(p, s0, terminal_pwl=pwl, time_limit=20.0) if b == "lossless" else solve_milp(p, s0, terminal_pwl=pwl)
    a = sol["actions"][:24] if sol.get("actions") is not None else None
    if a is None:
        return None, None
    a = project(np.asarray(a, float), s0, eta); en = validate(a, s0, eta)
    return a, float(en[-1])


def block_dp(P, Yt, b):
    """P (D,24) decision prices, Yt (D,24) settlement prices. Returns hindsight-best total from a full battery, the e path, the myopic
    total (chained free solves), and the table of realised revenues."""
    D = len(P); G = len(GRID); R = np.full((D, G, G), -np.inf); RF = np.full((D, G), -np.inf); EF = np.zeros((D, G))
    for d in range(D):
        for i, s in enumerate(GRID):
            a, e_end = pinned(P[d], float(s), None, b)
            RF[d, i] = float(-(Yt[d] * a).sum()); EF[d, i] = e_end
            if d == D - 1:
                continue
            for j, e in enumerate(GRID):
                a, e_end = pinned(P[d], float(s), float(e), b)
                if a is None or abs(e_end - e) > 1e-3:
                    continue
                R[d, i, j] = float(-(Yt[d] * a).sum())
    W = np.zeros((D + 1, G)); arg = np.zeros((D, G), int)
    W[D - 1] = RF[D - 1]; arg[D - 1] = -1
    for d in range(D - 2, -1, -1):
        Q = R[d] + W[d + 1][None, :]
        arg[d] = Q.argmax(1); W[d] = Q.max(1)
    i = G - 1; path = []
    for d in range(D - 1):
        j = int(arg[d, i]); path.append(float(GRID[j])); i = j
    # myopic: chained free solves from a full battery (off-grid end energies allowed)
    s = S_MAX; my = 0.0; my_end = []
    for d in range(D):
        a, e_end = pinned(P[d], s, None, b); my += float(-(Yt[d] * a).sum()); s = float(np.clip(e_end, 0.0, S_MAX)); my_end.append(s)
    # restricted class: e in {0, 5} only
    idx = [0, G - 1]; W2 = np.zeros((D + 1, G)); W2[D - 1] = RF[D - 1]
    for d in range(D - 2, -1, -1):
        Q = R[d][:, idx] + W2[d + 1][None, idx]; W2[d] = Q.max(1)
    return {"best": float(W[0, G - 1]), "path": path, "myopic": my, "myopic_end": my_end, "best_0_5": float(W2[0, G - 1]),
            "frac_days_e_pos": float(np.mean(np.asarray(path) > 1e-9)) if path else 0.0}


def run_e0(args):
    fi, b = args; t0 = time.time(); m = _G["market"]; bl = _G["blend"]
    rows = np.where(bl.fold_of == fi)[0]; P = bl.pred(b, "ens")[rows]; Yt = bl.Y[rows]
    r = block_dp(P, Yt, b)
    t = block_dp(Yt, Yt, b)                                             # GE: true prices as the forecast
    orc = oracle_full(Yt, b, s0=S_MAX)["revenue"]
    out = {"fold": fi, "battery": b, "n_days": int(len(rows)), "hindsight_best": r["best"], "hindsight_best_e_0_5": r["best_0_5"], "myopic": r["myopic"],
           "ub": r["best"] - r["myopic"], "ub_0_5": r["best_0_5"] - r["myopic"], "path": r["path"], "frac_days_e_pos": r["frac_days_e_pos"],
           "true_best": t["best"], "true_myopic": t["myopic"], "true_path": t["path"], "oracle_block": float(orc),
           "ge_rel_gap": float((orc - t["best"]) / orc), "coupling_true": t["best"] - t["myopic"], "time_s": time.time() - t0}
    print(f"[e0 fold {fi} {b}] ub {out['ub']:+.0f} (0/5 only {out['ub_0_5']:+.0f}) myopic {out['myopic']:.0f} GE gap {100*out['ge_rel_gap']:.3f}% "
          f"true coupling {out['coupling_true']:+.0f} e>0 days {out['frac_days_e_pos']:.2f} ({out['time_s']:.0f}s)", flush=True)
    return out


# ---------------------------------------------------------------- E1 policies (run only when UB_E >= 2Y)
THETAS = (0.5, 0.7, 0.9); MARGINS = (0.0, 1.0, 2.0); LAM_C = (0.5, 0.75, 1.0); LAM_D = (0.6, 0.7, 0.8, 0.9); K_SCEN = 20
WEEKEND = (1, 7)


def feats(o, p_hat):
    """Decision-time features of E1a (prereg): blend forecast hours 21-24, mean7 night minimum (hours 1-6) and hours 21-24,
    tomorrow weekend flag, net-load forecast hours 21-24 (GW), forecast daily max / min."""
    pp = np.asarray(o["past_realized_da_prices"], float); m7 = pp.mean(1); fc = np.asarray(o["net_load_forecast"], float).reshape(24) / 1000.0
    tomorrow_we = float(((o["weekday"] % 7) + 1) in WEEKEND)
    return np.r_[p_hat[20:24], m7[0:6].min(), m7[20:24], tomorrow_we, fc[20:24], p_hat.max(), p_hat.min()]


def fit_logit(X, y, l2=1.0, steps=2000, lr=0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[(X - mu) / sd, np.ones(len(X))]; w = np.zeros(Z.shape[1])
    for _ in range(steps):
        pr = 1.0 / (1.0 + np.exp(-Z @ w)); g = Z.T @ (pr - y) / len(y) + l2 * np.r_[w[:-1], 0.0] / len(y); w -= lr * g
    return lambda x: 1.0 / (1.0 + np.exp(-(np.r_[(x - mu) / sd, 1.0] @ w)))


def overnight_spread(o, eta):
    """Mean over the six adjacent revealed day pairs of (next day's minimum of hours 1-6 x eta^2 - the day's minimum of hours 22-24)."""
    pp = np.asarray(o["past_realized_da_prices"], float)                  # col 0 = yesterday
    return float(np.mean([eta * eta * pp[0:6, j].min() - pp[21:24, j + 1].min() for j in range(6)]))


def tail_precharge(a, p_hat, s0, b):
    """Keep the myopic schedule; after its last discharge (and not before hour 22) charge in the cheapest forecast hours up to full."""
    eta = eta_of(b); a = a.copy(); dis = np.where(a < -1e-9)[0]; start = max(21, (dis[-1] + 1) if len(dis) else 21)
    en = validate(a, s0, eta); s = float(en[-1])
    for h in sorted(range(start, 24), key=lambda h: p_hat[h]):
        if abs(a[h]) > 1e-9:
            continue
        room = (S_MAX - s) / eta; c = min(2.5, room)
        if c <= 1e-9:
            break
        a[h] = c; s += c * eta
    return project(a, s0, eta)


def run_e1(args):
    fi, b = args; t0 = time.time(); m = _G["market"]; bl = _G["blend"]; eta = eta_of(b); e0 = _G["e0"]
    from lib100 import rollout_custom
    from lib140 import STEP, T100, schedule_pwl, terminal_from_prices, tomorrow_forecasts
    from bess.solvers import GridDP
    te = _G["folds"][fi][1]; P = bl.pred(b, "ens"); Yt = bl.Y; dp = GridDP(eta, STEP); kidx = T100.knot_idx(dp)
    row_of = {int(d): r for r, d in enumerate(bl.days)}
    nxt_row = np.array([row_of.get(int(d) + 1, -1) if (row_of.get(int(d) + 1, -1) >= 0 and bl.fold_of[row_of[int(d) + 1]] == bl.fold_of[r]) else -1 for r, d in enumerate(bl.days)])
    # hindsight labels of every dev day (e*_d of its own fold's E0 path); the last day of a block has no label
    lab = np.full(len(bl.days), np.nan)
    for c in e0:
        if c["battery"] == b:
            rows = np.where(bl.fold_of == c["fold"])[0]; lab[rows[:len(c["path"])]] = np.asarray(c["path"])
    X = np.stack([feats(bl.obs[r], P[r]) for r in range(len(bl.days))])
    tr = np.where((bl.fold_of != fi) & ~np.isnan(lab))[0]; y = (lab[tr] >= 2.5).astype(float)
    clf = fit_logit(X[tr], y)
    fcz_mu = np.stack([np.asarray(o["net_load_forecast"], float).reshape(24) for o in bl.obs]); mu, sd = fcz_mu[tr].mean(0), fcz_mu[tr].std(0) + 1e-9
    lib = np.array([r for r in np.where(bl.fold_of != fi)[0] if nxt_row[r] >= 0])                      # library days with a known next day (training folds only)
    lib_we = np.array([float(((bl.obs[r]["weekday"] % 7) + 1) in WEEKEND) for r in lib]); lib_fc = (fcz_mu[lib] - mu) / sd
    TMlag = tomorrow_forecasts(bl, b, "lag1")
    out = {"fold": fi, "battery": b, "cells": {}, "info": {"label_pos_rate_train": float(y.mean())}}

    def free(o):
        r = bl.row(o); return schedule_pwl(P[r], float(o["initial_energy"]), b, None)

    def roll(fn):
        return rollout_custom(m, te, b, fn)["total"]

    out["cells"]["ctrl"] = roll(free)
    # E1a imitation of the hindsight-best end energy
    for th in THETAS:
        def fn(o, th=th):
            r = bl.row(o); s0 = float(o["initial_energy"])
            if o["days_remaining"] == 0 or clf(X[r]) < th:
                return schedule_pwl(P[r], s0, b, None)
            a, _ = pinned(P[r], s0, S_MAX, b); return a
        out["cells"][f"E1a:th{th:g}"] = roll(fn)
    def fn_perf(o):
        r = bl.row(o); s0 = float(o["initial_energy"])
        if o["days_remaining"] == 0 or np.isnan(lab[r]) or lab[r] < 2.5:
            return schedule_pwl(P[r], s0, b, None)
        a, _ = pinned(P[r], s0, S_MAX, b); return a
    out["cells"]["E1a:perfect_label"] = roll(fn_perf)
    # E1b late-tail pre-charge on the overnight-spread persistence
    for mg in MARGINS:
        def fn(o, mg=mg):
            r = bl.row(o); s0 = float(o["initial_energy"]); a = schedule_pwl(P[r], s0, b, None)
            if o["days_remaining"] == 0 or overnight_spread(o, eta) <= mg:
                return a
            return tail_precharge(a, P[r], s0, b)
        out["cells"][f"E1b:m{mg:g}"] = roll(fn)
    def fn_perfb(o):
        r = bl.row(o); s0 = float(o["initial_energy"]); a = schedule_pwl(P[r], s0, b, None)
        if o["days_remaining"] == 0 or nxt_row[r] < 0:
            return a
        true_spread = eta * eta * Yt[nxt_row[r]][0:6].min() - Yt[r][21:24].min()
        return tail_precharge(a, P[r], s0, b) if true_spread > 0 else a
    out["cells"]["E1b:perfect_spread"] = roll(fn_perfb)
    # E1c scenario two-stage terminal (analog tomorrows from the training folds)
    for lam in LAM_C:
        def fn(o, lam=lam):
            r = bl.row(o); s0 = float(o["initial_energy"])
            if o["days_remaining"] == 0:
                return schedule_pwl(P[r], s0, b, None)
            we = float(((o["weekday"] % 7) + 1) in WEEKEND); z = (fcz_mu[r] - mu) / sd
            cand = np.where(lib_we == we)[0]; d = np.linalg.norm(lib_fc[cand] - z, axis=1); nn = lib[cand[np.argsort(d)[:K_SCEN]]]
            Vbar = np.mean([dp.values(Yt[nxt_row[k]])[kidx] for k in nn], 0)
            return schedule_pwl(P[r], s0, b, lam * T100.concave_from_increments(np.diff(Vbar), dp))
        out["cells"][f"E1c:l{lam:g}"] = roll(fn)
    # E1d the terminal weights that were never run
    for src, TM in (("lag", TMlag), ("true", None)):
        for lam in LAM_D:
            def fn(o, lam=lam, src=src, TM=TM):
                r = bl.row(o); s0 = float(o["initial_energy"])
                tm = (Yt[nxt_row[r]] if nxt_row[r] >= 0 else None) if src == "true" else (None if np.isnan(TM[r, 0]) else TM[r])
                if o["days_remaining"] == 0 or tm is None:
                    return schedule_pwl(P[r], s0, b, None)
                return schedule_pwl(P[r], s0, b, terminal_from_prices(dp, kidx, tm, lam))
            out["cells"][f"E1d:{src}_l{lam:g}"] = roll(fn)
    out["time_s"] = time.time() - t0
    c = out["cells"]; print(f"[e1 fold {fi} {b}] " + " ".join(f"{k}={v - c['ctrl']:+.0f}" for k, v in c.items() if k != "ctrl") + f" ({out['time_s']:.0f}s)", flush=True)
    return out


def init_e1():
    init(); _G["e0"] = json.loads((OUT / "raw_e0.json").read_text())["cells"]


def main_e1(procs):
    with Pool(procs, initializer=init_e1) as pool:
        res = pool.map(run_e1, [(fi, b) for b in B for fi in range(10)], chunksize=1)
    stored = incumbent_fold_totals(); rec = {"cells": res, "summary": {}}
    for b in B:
        c = sorted([r for r in res if r["battery"] == b], key=lambda r: r["fold"]); keys = [k for k in c[0]["cells"] if k != "ctrl"]
        ctrl = np.array([r["cells"]["ctrl"] for r in c]); g0 = float(max(abs(ctrl[i] - stored[b][f"dev_fold_{i}/ens"]) for i in range(10)))
        D = {k: np.array([r["cells"][k] for r in c]) - ctrl for k in keys}
        summ = {"G0_max_abs": g0, "G0_pass": bool(g0 <= 0.01), "delta": {k: float(v.sum()) for k, v in D.items()}, "per_fold": {k: v.tolist() for k, v in D.items()},
                "folds_positive": {k: int((v > 0).sum()) for k, v in D.items()}, "delta_without_fold0": {k: float(v[1:].sum()) for k, v in D.items()}, "nested": {}}
        for fam, ks in (("E1a", [k for k in keys if k.startswith("E1a:th")]), ("E1b", [k for k in keys if k.startswith("E1b:m")]),
                        ("E1c", [k for k in keys if k.startswith("E1c")]), ("E1d:lag", [k for k in keys if k.startswith("E1d:lag")])):
            M = np.array([D[k] for k in ks]); nested = [float(M[int(np.delete(M, i, 1).sum(1).argmax()), i]) for i in range(10)]
            summ["nested"][fam] = {"total": float(np.sum(nested)), "per_fold": nested, "picks": [ks[int(np.delete(M, i, 1).sum(1).argmax())] for i in range(10)]}
        rec["summary"][b] = summ; print(b, json.dumps({"delta": {k: round(v) for k, v in summ["delta"].items()}, "nested": {k: round(v["total"]) for k, v in summ["nested"].items()}}))
    (OUT / "raw_e1.json").write_text(json.dumps(rec))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="e0"); ap.add_argument("--procs", type=int, default=10); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "e0":
        with Pool(a.procs, initializer=init) as pool:
            res = pool.map(run_e0, [(fi, b) for b in B for fi in range(10)], chunksize=1)
        stored = incumbent_fold_totals(); rec = {"cells": res, "summary": {}}
        for b in B:
            c = [r for r in res if r["battery"] == b]
            g0 = max(abs(r["myopic"] - stored[b][f"dev_fold_{r['fold']}/ens"]) for r in c)
            ub = sum(r["ub"] for r in c); ge = max(r["ge_rel_gap"] for r in c)
            rec["summary"][b] = {"UB_E": ub, "UB_E_0_5": sum(r["ub_0_5"] for r in c), "myopic": sum(r["myopic"] for r in c), "G0_max_abs": g0, "G0_pass": bool(g0 <= 0.01),
                                 "GE_max_rel_gap": ge, "GE_pass": bool(ge <= 0.002), "coupling_true": sum(r["coupling_true"] for r in c),
                                 "per_fold_ub": [r["ub"] for r in sorted(c, key=lambda r: r["fold"])], "stop_threshold_2Y": 2 * Y_DEV[b], "stop": bool(ub < 2 * Y_DEV[b]),
                                 "frac_days_e_pos": float(np.mean([r["frac_days_e_pos"] for r in c]))}
            print(b, json.dumps(rec["summary"][b]))
        (OUT / "raw_e0.json").write_text(json.dumps(rec))
    elif a.stage == "e1":
        main_e1(a.procs)


if __name__ == "__main__":
    main()
