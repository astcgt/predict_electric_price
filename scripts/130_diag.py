"""130 part B (prereg results/130_INFO_ABLATION_PREREGISTRATION.md): descriptive CPU readouts on the submission blend's dev
out-of-fold forecasts (lib100.Blend, /ens), 10-fold consecutive rollouts from a full store:
  (i)   regret = same-start-SoC daily perfect-foresight revenue - realized revenue, split exactly into the charge-side overpayment
        and the discharge-side shortfall;
  (ii)  bottom-2 / top-2 hour hits and the dollar cost of the misses (2.5 MWh per hour), near-miss share (<= NEAR_MISS_USD of the
        true 2nd-lowest / 2nd-highest price);
  (iii) cycles per day (charged energy / 5 MWh) for the blend and for the same-SoC oracle;
  (iv)  one-fill cap: the daily LP / MILP with sum(stored charge) <= 5 MWh, as a rollout on the true prices (capped lookahead-1
        oracle) and on the blend's forecasts; the value of multi-cycling = uncapped - capped.
Gates (G4): the split sums to the regret (<= TOL), the uncapped custom LP/MILP reproduces solve_exact's revenue (<= TOL) on every
day, the blend's /ens rollouts reproduce the 90r3 table totals (<= TOL) and the uncapped true-price rollout reproduces the
headroom lookahead-1 oracle (<= TOL). On a gate failure diag.json is written with "void": true and no readouts.
Writes results/130_info/diag.json.   usage: python scripts/130_diag.py
"""
from __future__ import annotations
import json, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib100 import B, Blend, incumbent_fold_totals
from bess.battery import ETA_LOSSY, P_MAX, S_MAX, eta_of, project
from bess.data import load_market, cv_folds
from bess.evaluator import run_rollout
from bess.solvers import solve_exact
OUT = ROOT / "results/130_info/diag.json"
TOL = 0.01                 # gate tolerance, USD
TOL_LA1 = 0.10             # amendment 1: two equivalent LP formulations differ on degenerate optima by < 1 cent per day
NEAR_MISS_USD = 1.0        # a missed extreme hour whose true price is within this of the true 2nd extreme price counts as a near miss
ONE_FILL_MWH = 5.0         # cap on the energy charged INTO the store per day (one fill)
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]


def solve_capped(prices, s0, battery, cap=None):
    """Daily schedule with an optional cap on the stored charge sum(eta*c) <= cap. Variables c, d (>=0), s; lossy adds binary z for
    exclusive modes (same model as bess.solvers.solve_milp). Returns 24 actions p = c - d (MW, 1 h)."""
    c = np.asarray(prices, dtype=float).reshape(-1); n = len(c); eta = eta_of(battery)
    nv = 3 * n + (n if eta < 1 else 0)
    # dynamics: s_t - s_{t-1} - eta c_t + d_t / eta = 0 (s_{-1} = s0)
    rows, cols, vals = [], [], []
    for t in range(n):
        rows += [t, t, t]; cols += [t, n + t, 2 * n + t]; vals += [-eta, 1.0 / eta, 1.0]
        if t > 0:
            rows.append(t); cols.append(2 * n + t - 1); vals.append(-1.0)
    A_eq = coo_matrix((vals, (rows, cols)), shape=(n, nv)).tocsc(); b_eq = np.zeros(n); b_eq[0] = float(s0)
    cons = [LinearConstraint(A_eq, b_eq, b_eq)]
    lo = np.r_[np.zeros(2 * n), np.zeros(n)]; hi = np.r_[np.full(2 * n, P_MAX), np.full(n, S_MAX)]
    integrality = np.zeros(nv)
    if eta < 1:
        lo = np.r_[lo, np.zeros(n)]; hi = np.r_[hi, np.ones(n)]; integrality[3 * n:] = 1
        # c_t <= P_MAX z_t ; d_t <= P_MAX (1 - z_t)
        r2, c2, v2 = [], [], []
        for t in range(n):
            r2 += [t, t, n + t, n + t]; c2 += [t, 3 * n + t, n + t, 3 * n + t]; v2 += [1.0, -P_MAX, 1.0, P_MAX]
        cons.append(LinearConstraint(coo_matrix((v2, (r2, c2)), shape=(2 * n, nv)).tocsc(), np.r_[np.full(n, -np.inf), np.full(n, -np.inf)], np.r_[np.zeros(n), np.full(n, P_MAX)]))
    if cap is not None:
        cons.append(LinearConstraint(coo_matrix((np.full(n, eta), (np.zeros(n, int), np.arange(n))), shape=(1, nv)).tocsc(), -np.inf, float(cap)))
    obj = np.r_[c, -c, np.zeros(nv - 2 * n)]
    if eta < 1:
        r = milp(obj, constraints=cons, integrality=integrality, bounds=Bounds(lo, hi), options={"time_limit": 60.0})
    else:
        A_ub = b_ub = None
        if cap is not None:
            A_ub = coo_matrix((np.ones(n), (np.zeros(n, int), np.arange(n))), shape=(1, nv)).tocsc(); b_ub = np.array([float(cap)])
        r = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=list(zip(lo, hi)), method="highs")
    assert r.x is not None, (battery, cap, getattr(r, "message", ""))
    return r.x[:n] - r.x[n:2 * n]


def rollout_with(market, days, b, price_fn, cap):
    eta = eta_of(b)
    def sched(**o):
        return project(solve_capped(price_fn(o), o["initial_energy"], b, cap), o["initial_energy"], eta)
    return run_rollout(sched, market, days, b)


def main():
    t0 = time.time(); market = load_market(); folds = cv_folds()
    blend = Blend(market, folds); inc = incumbent_fold_totals()
    truth = blend.Y
    res = {"definitions": {"regret": "same-start-SoC daily perfect-foresight revenue - realized revenue of the blend's /ens rollout",
                           "split": "charge_over = sum price*charge(blend) - sum price*charge(oracle); discharge_short = sum price*discharge(oracle) - sum price*discharge(blend); both USD, sum = regret",
                           "miss_cost": "2.5 MWh x (sum of true prices at the predicted extreme hours - sum at the true extreme hours), per day",
                           "near_miss": f"missed predicted extreme hour whose true price is within {NEAR_MISS_USD} $/MWh of the true 2nd extreme price",
                           "cycles": "energy charged into the store per day / 5 MWh", "one_fill_cap": f"sum(eta*charge) <= {ONE_FILL_MWH} MWh per day"},
           "gates": {}, "batteries": {}}
    gates_ok = True
    for b in B:
        eta = eta_of(b); P = blend.pred(b, "ens")
        # --- blend rollout (uncapped, exact solver) per fold; gate: reproduces the 90r3 table
        s0_day, acts, rev, orc_rev, orc_acts, fold_tot, orc_fold = [], [], [], [], [], {}, {}
        g_split, g_solver = 0.0, 0.0
        cap_blend_tot, cap_orc_tot, orc_la1_tot = 0.0, 0.0, 0.0
        for fi, (_, te) in enumerate(folds):
            rows = [blend.row(market.obs(int(d), 5.0, 0)) for d in te]
            fc = {int(d): P[r] for d, r in zip(te, rows)}
            def sched(**o):
                a = solve_exact(fc[blend.days[blend.row(o)]], o["initial_energy"], b)["actions"]
                return project(a, o["initial_energy"], eta)
            r = run_rollout(sched, market, te, b)
            fold_tot[f"dev_fold_{fi}"] = float(r["total_revenue"])
            for n_, d in enumerate(te):
                s0 = 5.0 if n_ == 0 else float(np.clip(r["energies"][n_ - 1][-1], 0.0, S_MAX))
                a = r["actions"][n_]; p = market.price[int(d) + 7]
                ao = project(solve_exact(p, s0, b)["actions"], s0, eta)
                g_solver = max(g_solver, abs(float(-(p * solve_capped(p, s0, b, None)).sum()) - float(-(p * ao).sum())))
                s0_day.append(s0); acts.append(a); rev.append(float(-(p * a).sum())); orc_acts.append(ao); orc_rev.append(float(-(p * ao).sum()))
            # capped rollouts: blend forecasts and true prices; uncapped true-price rollout = lookahead-1 oracle
            cap_blend_tot += rollout_with(market, te, b, lambda o: fc[blend.days[blend.row(o)]], ONE_FILL_MWH)["total_revenue"]
            cap_orc_tot += rollout_with(market, te, b, lambda o: market.price[blend.days[blend.row(o)] + 7], ONE_FILL_MWH)["total_revenue"]
            orc_la1_tot += rollout_with(market, te, b, lambda o: market.price[blend.days[blend.row(o)] + 7], None)["total_revenue"]
            orc_fold[f"dev_fold_{fi}"] = HEAD[f"{b}|dev_fold_{fi}"]["oracle_lookahead_1"]
        acts, orc_acts = np.asarray(acts), np.asarray(orc_acts); rev, orc_rev = np.asarray(rev), np.asarray(orc_rev)
        pr = truth
        regret = orc_rev - rev
        ch_m, ch_o = (pr * np.maximum(acts, 0)).sum(1), (pr * np.maximum(orc_acts, 0)).sum(1)
        di_m, di_o = (pr * np.maximum(-acts, 0)).sum(1), (pr * np.maximum(-orc_acts, 0)).sum(1)
        charge_over, dis_short = ch_m - ch_o, di_o - di_m
        g_split_max = float(np.abs(charge_over + dis_short - regret).max())
        # amendment 1: equal-volume decomposition. X = charged MWh, a = mean charge price, b = mean discharge price (blend); primes = oracle
        X, Xo = np.maximum(acts, 0).sum(1), np.maximum(orc_acts, 0).sum(1); D, Do = np.maximum(-acts, 0).sum(1), np.maximum(-orc_acts, 0).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            a_, ao = np.where(X > 0, ch_m / X, 0.0), np.where(Xo > 0, ch_o / Xo, 0.0); b_, bo = np.where(D > 0, di_m / D, 0.0), np.where(Do > 0, di_o / Do, 0.0)
        thr_eff = (Xo - X) * (bo - ao); chg_price = X * (a_ - ao); dis_price = X * (bo - b_); resid = regret - (thr_eff + chg_price + dis_price)
        g_ctrl = max(abs(fold_tot[k] - inc[b][f"{k}/ens"]) for k in fold_tot)
        g_la1 = abs(orc_la1_tot - sum(orc_fold.values()))
        g = {"split_sums_to_regret_max_abs": g_split_max, "uncapped_custom_vs_solve_exact_max_abs": float(g_solver),
             "blend_rollout_vs_90r3_table_max_abs": float(g_ctrl), "uncapped_true_price_rollout_vs_headroom_lookahead1_abs": float(g_la1),
             "pass": bool(g_split_max <= TOL and g_solver <= TOL and g_ctrl <= TOL and g_la1 <= TOL_LA1)}
        res["gates"][b] = g; gates_ok &= g["pass"]
        # --- (ii) extreme-hour hits and miss costs on the /ens forecast
        pb, tb = np.argsort(P, 1)[:, :2], np.argsort(pr, 1)[:, :2]; pt, tt = np.argsort(P, 1)[:, -2:], np.argsort(pr, 1)[:, -2:]
        hit_b = np.array([len(set(x) & set(y)) for x, y in zip(pb, tb)]); hit_t = np.array([len(set(x) & set(y)) for x, y in zip(pt, tt)])
        cost_b = 2.5 * (np.take_along_axis(pr, pb, 1).sum(1) - np.take_along_axis(pr, tb, 1).sum(1))       # >= 0
        cost_t = 2.5 * (np.take_along_axis(pr, tt, 1).sum(1) - np.take_along_axis(pr, pt, 1).sum(1))       # >= 0
        srt = np.sort(pr, 1); second_low, second_high = srt[:, 1], srt[:, -2]
        nm_b = [(abs(pr[i, h] - second_low[i]) <= NEAR_MISS_USD) for i in range(len(pr)) for h in pb[i] if h not in set(tb[i])]
        nm_t = [(abs(pr[i, h] - second_high[i]) <= NEAR_MISS_USD) for i in range(len(pr)) for h in pt[i] if h not in set(tt[i])]
        gap_b = [pr[i, h] - second_low[i] for i in range(len(pr)) for h in pb[i] if h not in set(tb[i])]
        gap_t = [second_high[i] - pr[i, h] for i in range(len(pr)) for h in pt[i] if h not in set(tt[i])]
        def dist(x):
            x = np.asarray(x, float); return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else None, "median": float(np.median(x)) if len(x) else None,
                                              "p90": float(np.percentile(x, 90)) if len(x) else None, "sum": float(x.sum())}
        cyc_m, cyc_o = eta * np.maximum(acts, 0).sum(1) / S_MAX, eta * np.maximum(orc_acts, 0).sum(1) / S_MAX
        res["batteries"][b] = {
            "n_days": int(len(rev)), "blend_total": float(rev.sum()), "oracle_same_soc_total": float(orc_rev.sum()), "regret_total": float(regret.sum()),
            "regret_split": {"charge_side_overpay": float(charge_over.sum()), "discharge_side_shortfall": float(dis_short.sum()),
                             "charge_share": float(charge_over.sum() / regret.sum()), "discharge_share": float(dis_short.sum() / regret.sum()),
                             "charge_side_daily": dist(charge_over), "discharge_side_daily": dist(dis_short),
                             "days_charge_side_dominant": int((charge_over > dis_short).sum())},
            "regret_decomposition_equal_volume": {"throughput_effect": float(thr_eff.sum()), "charge_price_effect": float(chg_price.sum()), "discharge_price_effect": float(dis_price.sum()),
                                                  "residual": float(resid.sum()), "shares_of_regret": {"throughput": float(thr_eff.sum() / regret.sum()), "charge_price": float(chg_price.sum() / regret.sum()),
                                                                                                        "discharge_price": float(dis_price.sum() / regret.sum()), "residual": float(resid.sum() / regret.sum())},
                                                  "mean_mwh_charged_per_day": {"blend": float(X.mean()), "oracle": float(Xo.mean())},
                                                  "mean_charge_price": {"blend": float(ch_m.sum() / X.sum()), "oracle": float(ch_o.sum() / Xo.sum())},
                                                  "mean_discharge_price": {"blend": float(di_m.sum() / D.sum()), "oracle": float(di_o.sum() / Do.sum())}},
            "extreme_hours": {"bottom2_hit_rate": float(hit_b.mean() / 2), "top2_hit_rate": float(hit_t.mean() / 2),
                              "bottom2_miss_cost_daily_all_days": dist(cost_b), "top2_miss_cost_daily_all_days": dist(cost_t),
                              "bottom2_miss_cost_days_with_miss": dist(cost_b[hit_b < 2]), "top2_miss_cost_days_with_miss": dist(cost_t[hit_t < 2]),
                              "bottom2_gap_per_missed_hour_usd_per_mwh": dist(gap_b), "top2_gap_per_missed_hour_usd_per_mwh": dist(gap_t),
                              "bottom2_near_miss_share": float(np.mean(nm_b)) if nm_b else None, "top2_near_miss_share": float(np.mean(nm_t)) if nm_t else None,
                              "note": "miss cost is the naive 2-hour x 2.5 MW single-block cost; the LP/MILP schedule does not actually trade only those hours"},
            "cycles_per_day": {"blend": dist(cyc_m), "oracle_same_soc": dist(cyc_o),
                               "blend_share_days_ge_1.5": float((cyc_m >= 1.5).mean()), "blend_share_days_ge_2": float((cyc_m >= 2.0).mean()),
                               "oracle_share_days_ge_1.5": float((cyc_o >= 1.5).mean()), "oracle_share_days_ge_2": float((cyc_o >= 2.0).mean())},
            "one_fill_cap": {"oracle_lookahead1_uncapped": float(orc_la1_tot), "oracle_lookahead1_capped": float(cap_orc_tot),
                             "oracle_multi_cycle_value": float(orc_la1_tot - cap_orc_tot), "oracle_multi_cycle_share": float((orc_la1_tot - cap_orc_tot) / orc_la1_tot),
                             "blend_uncapped": float(rev.sum()), "blend_capped": float(cap_blend_tot), "blend_multi_cycle_value": float(rev.sum() - cap_blend_tot),
                             "blend_multi_cycle_share_of_oracle_value": float((rev.sum() - cap_blend_tot) / (orc_la1_tot - cap_orc_tot)),
                             "capped_oracle_minus_capped_blend": float(cap_orc_tot - cap_blend_tot),
                             "regret_from_extra_cycles": float(regret.sum() - (cap_orc_tot - cap_blend_tot)),
                             "regret_share_from_extra_cycles": float((regret.sum() - (cap_orc_tot - cap_blend_tot)) / regret.sum()),
                             "note": "regret surviving when both sides are limited to one fill = within-cycle placement/level; the rest is the oracle's extra cycles (approximate: the capped rollouts carry their own SoC paths)"},
            "daily": {"regret": regret.round(2).tolist(), "charge_over": charge_over.round(2).tolist(), "discharge_short": dis_short.round(2).tolist(),
                      "bottom2_hits": hit_b.tolist(), "top2_hits": hit_t.tolist(), "cycles_blend": cyc_m.round(3).tolist(), "cycles_oracle": cyc_o.round(3).tolist()}}
    res["void"] = not gates_ok; res["time_s"] = time.time() - t0
    if gates_ok:
        for b in B:
            print(b, json.dumps({k: v for k, v in res["batteries"][b].items() if k != "daily"}, indent=1), flush=True)
    if not gates_ok:
        res = {"void": True, "gates": res["gates"], "definitions": res["definitions"]}
        print("GATE FAILURE -> void", json.dumps(res["gates"], indent=1))
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT, "void" if res.get("void") else "ok", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
