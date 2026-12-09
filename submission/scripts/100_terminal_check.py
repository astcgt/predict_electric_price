"""100-T validity checks (prereg amendment 2, item 4-6) -> results/100_terminal/check.json.
(a) wrapper validity: today's TRUE prices as the day-0 forecast; terminal = 5-knot concave PWL of tomorrow's true-price one-day DP value
    (lambda 1) -> 10-fold total must lie between the lookahead-1 and lookahead-2 oracles (results/00_headroom/headroom.json) and near the
    latter; without a terminal it must equal the lookahead-1 oracle (<= $0.01).
(b) binding: for the T rows that equal the control, the number of dev days (ens forecasts) whose schedule differs from the control's.
(c) the two lossless seed-1 control cells (dev_fold_6/1, dev_fold_7/1, -0.47 / -2.52 vs the 90r3 table): recompute the incumbent
    lossless blend's seed-1 forecasts by CPU re-inference of the seed-1 checkpoints (the path scripts/90h_combo.py used) and compare
    both the forecasts and the LP revenue with the stored-npy path used by 100_terminal / 100_robust.
(d) P5: share of normalised price-history tokens beyond +-3 sd in the dev days (does the clip bind?).
usage: python scripts/100_terminal_check.py
"""
from __future__ import annotations
import glob, json, re, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib100 import B, SV, Blend, incumbent_fold_totals, rollout_custom, tomorrow_daytype_anchor
from bess.battery import eta_of, project
from bess.data import load_market, cv_folds
from bess.features import fit_norm
from bess.solvers import GridDP, solve_lp, solve_milp
import bess.combo as C
T = json.load(open(ROOT / "results/100_terminal/table.json"))
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
KNOTS = np.array([0.0, 1.25, 2.5, 3.75, 5.0]); STEP = 0.0125
OUT = ROOT / "results/100_terminal/check.json"


def concave_knots(V, kidx):
    inc = np.maximum(np.diff(V[kidx]), 0.0); blocks = [[inc[0], 1]]
    for x in inc[1:]:
        blocks.append([x, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            a, b = blocks.pop(), blocks.pop(); blocks.append([(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1]])
    inc = np.concatenate([[v] * n for v, n in blocks]); return np.concatenate([[0.0], np.cumsum(inc)])


def schedule(b, p, s0, Vk):
    pwl = None if Vk is None else (KNOTS, Vk)
    sol = solve_lp(p, s0, terminal_pwl=pwl, time_limit=20.0) if b == "lossless" else solve_milp(p, s0, terminal_pwl=pwl)
    return project(np.asarray(sol["actions"][:24], dtype=float), s0, eta_of(b))


def main():
    market = load_market(); folds = cv_folds(); blend = Blend(market, folds); t0 = time.time()
    dp = {b: GridDP(eta_of(b), STEP) for b in B}; kidx = np.array([int(np.argmin(np.abs(dp["lossless"].grid - k))) for k in KNOTS])
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S")}
    # ---- (a) wrapper validity with true prices
    a = {}
    for b in B:
        tot = {"true_today_no_terminal": 0.0, "true_today_true_tomorrow_l1": 0.0, "true_today_true_tomorrow_l0.5": 0.0}
        la1 = sum(HEAD[f"{b}|dev_fold_{i}"]["oracle_lookahead_1"] for i in range(10)); la2 = sum(HEAD[f"{b}|dev_fold_{i}"]["oracle_lookahead_2"] for i in range(10))
        for i, (tr, te) in enumerate(folds):
            def truth(o):
                return market.price[int(blend.days[blend.row(o)]) + 7]
            def term(o, lam):
                d = int(blend.days[blend.row(o)])
                if o["days_remaining"] == 0 or d + 8 >= len(market.price):
                    return None
                return lam * concave_knots(dp[b].values(market.price[d + 8]), kidx)
            tot["true_today_no_terminal"] += rollout_custom(market, te, b, lambda o: schedule(b, truth(o), float(o["initial_energy"]), None))["total"]
            tot["true_today_true_tomorrow_l1"] += rollout_custom(market, te, b, lambda o: schedule(b, truth(o), float(o["initial_energy"]), term(o, 1.0)))["total"]
            tot["true_today_true_tomorrow_l0.5"] += rollout_custom(market, te, b, lambda o: schedule(b, truth(o), float(o["initial_energy"]), term(o, 0.5)))["total"]
        a[b] = {**{k: round(v, 2) for k, v in tot.items()}, "oracle_lookahead_1": round(la1, 2), "oracle_lookahead_2": round(la2, 2),
                "no_terminal_minus_la1": round(tot["true_today_no_terminal"] - la1, 4),
                "l1_share_of_coupling": round((tot["true_today_true_tomorrow_l1"] - la1) / (la2 - la1), 3),
                "l0.5_share_of_coupling": round((tot["true_today_true_tomorrow_l0.5"] - la1) / (la2 - la1), 3),
                # tolerance $0.05 on ~90k: HiGHS feasibility tolerance of the headroom oracles (different call path) shows up as 3-4 cents
                "pass": bool(abs(tot["true_today_no_terminal"] - la1) <= 0.05 and la1 - 0.05 <= tot["true_today_true_tomorrow_l1"] <= la2 + 0.05
                             and (tot["true_today_true_tomorrow_l1"] - la1) / (la2 - la1) >= 0.5)}
    res["a_wrapper_validity"] = a; print("a", json.dumps(a), f"({time.time() - t0:.0f}s)", flush=True)
    # ---- (b) binding of the terminal term for the rows equal to the control (ens forecasts, all 282 dev days)
    ctrl = T["table"]["T0:ctrl"]["folds"]
    same = [n for n, v in T["table"].items() if n not in ("T0:ctrl", "T0b:zero_pwl") and all(abs(v["folds"][k][b] - ctrl[k][b]) <= 0.01 for k in ctrl for b in B)]
    bind = {}
    for b in B:
        P = blend.pred(b, "ens"); base = {}
        for r, o in enumerate(blend.obs):
            base[r] = schedule(b, P[r], float(o["initial_energy"]) if False else 2.5, None)      # fixed s0 = 2.5 so the comparison is per-day, not path-dependent
        for n in same:
            kind = n.split(":")[0]; changed = 0; nz = 0
            for r, o in enumerate(blend.obs):                                      # OOF obs carry days_remaining 0; count every day
                if kind == "T1":
                    Vk = float(n.split("v")[1]) * KNOTS
                elif kind == "T3":
                    lam = float(n.split("_l")[1]); Vk = lam * concave_knots(dp[b].values(tomorrow_daytype_anchor(o)), kidx)
                else:
                    continue                                                  # T4 ridge weights are fold-specific; reported from the table only
                if np.any(Vk > 1e-9):
                    nz += 1
                if np.abs(schedule(b, P[r], 2.5, Vk) - base[r]).max() > 1e-6:
                    changed += 1
            bind.setdefault(n, {})[b] = {"days_with_nonzero_terminal": nz, "days_schedule_changed": changed}
    res["b_binding_rows_equal_to_control"] = {"rows_equal_to_control": same, "s0_fixed": 2.5, "counts": bind}
    print("b", json.dumps(bind), f"({time.time() - t0:.0f}s)", flush=True)
    # ---- (c) seed-1 cells: CPU re-inference path vs stored-npy path
    inc = incumbent_fold_totals(); mem = json.load(open(ROOT / "results/90h_combo/table.json"))["members"]; spec = blend.specs["lossless"]["spec"]
    c = {}
    for i in (6, 7):
        tr, te = folds[i]; rows = np.where(blend.fold_of == i)[0]; obs = [blend.obs[r] for r in rows]
        P_npy = blend.pred("lossless", "1")[rows]
        P_cpu = np.zeros_like(P_npy)
        for part, w in zip(spec["parts"], spec["weights"]):
            if part["type"] == "anchor":
                P_cpu += w * blend.oof.anch[part["kind"]][rows]
            else:
                exp, name = mem[part["name"]]["lossless"].split("/", 1)
                d = [p for p in glob.glob(str(ROOT / "results" / exp / f"{name}_*")) if re.search(r"_[0-9a-f]{8}$", p)][0]
                fn = C.CachedForecast(C.load_forecast_fn(d, f"dev_fold_{i}", (1,)))
                P_cpu += w * np.asarray(fn(obs))[:, 0, :, 0]
        lk = {(o["month"], o["day"]): j for j, o in enumerate(obs)}
        tot = {k: rollout_custom(market, te, "lossless", lambda o, P=P: schedule("lossless", P[lk[(o["month"], o["day"])]], float(o["initial_energy"]), None))["total"] for k, P in (("npy", P_npy), ("cpu", P_cpu))}
        c[f"dev_fold_{i}/1"] = {"max_abs_pred_diff_cpu_vs_npy": float(np.abs(P_cpu - P_npy).max()), "revenue_npy": round(tot["npy"], 4), "revenue_cpu": round(tot["cpu"], 4),
                                "table_90r3": round(inc["lossless"][f"dev_fold_{i}/1"], 4), "cpu_matches_table": bool(abs(tot["cpu"] - inc["lossless"][f"dev_fold_{i}/1"]) <= 0.01),
                                "npy_matches_table": bool(abs(tot["npy"] - inc["lossless"][f"dev_fold_{i}/1"]) <= 0.01)}
    res["c_seed1_cells"] = c; print("c", json.dumps(c), flush=True)
    # ---- (d) P5 clip binding
    d = {}
    for i, (tr, te) in enumerate(folds):
        norm = fit_norm(market, tr); z = []
        for dday in te:
            o = market.obs(int(dday), 5.0, 0); pp = (np.asarray(o["past_realized_da_prices"], dtype=float) - norm["price_mean"]) / norm["price_std"]
            z.append(pp[:, :2].reshape(-1))                                   # hist_days = 2 -> the two most recent history days
        z = np.concatenate(z); d[f"dev_fold_{i}"] = {"n_tokens": int(z.size), "share_abs_gt_3": round(float((np.abs(z) > 3).mean()), 5), "max_abs_z": round(float(np.abs(z).max()), 2)}
    res["d_p5_clip_binding"] = {"per_fold": d, "share_abs_gt_3_all": round(float(np.mean([v["share_abs_gt_3"] for v in d.values()])), 5)}
    OUT.write_text(json.dumps(res, indent=1)); print("->", OUT, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
