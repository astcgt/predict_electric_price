"""Headroom table: perfect-foresight oracles, naive floors, on dev folds and hold-out.

CPU only. Writes results/00_headroom/headroom.json and ledger rows.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bess.data import load_market, split, cv_folds
from bess.evaluator import run_rollout, append_ledger
from bess.solvers import oracle_full, oracle_lookahead, solve_exact, GridDP
from bess.battery import eta_of, validate, project

OUT = Path(__file__).resolve().parents[1] / "results" / "00_headroom"
OUT.mkdir(parents=True, exist_ok=True)
m = load_market()
sp = split()
P = m.trading_prices()


def sched_from_prices(pred_fn, battery):
    def f(**o):
        pr = pred_fn(o)
        r = solve_exact(pr, o["initial_energy"], battery, time_limit=20)
        return r["actions"]
    return f


def yesterday(o):
    return o["past_realized_da_prices"][:, 0]


def same_weekday_lastweek(o):
    return o["past_realized_da_prices"][:, 6]


def mean7(o):
    return o["past_realized_da_prices"].mean(1)


def median7(o):
    return np.median(o["past_realized_da_prices"], 1)


# fixed hour-of-day rule fitted on dev days only: charge cheapest 2 mean hours, discharge priciest 2
dev_mean_profile = P[sp["dev_days"]].mean(0)
def fixed_rule_factory(battery):
    eta = eta_of(battery)
    prof = dev_mean_profile
    def f(**o):
        return solve_exact(prof, o["initial_energy"], battery, time_limit=20)["actions"]
    return f


def gate_checks():
    """G1/G2: every-day LP/MILP feasibility and DP==LP for lossless."""
    dp = GridDP(1.0, step=0.5)
    worst = 0.0
    for d in range(366):
        for s0 in (0.0, 2.5, 5.0):
            r = solve_exact(P[d], s0, "lossless")
            validate(r["actions"], s0, 1.0)
            g = dp.solve(P[d], s0)
            worst = max(worst, abs(g["revenue"] - r["revenue"]))
            rl = solve_exact(P[d], s0, "lossy")
            validate(rl["actions"], s0, 0.95)
    return {"G1_all_days_feasible": True, "G2_dp_vs_lp_max_abs_diff_usd": worst}


def main():
    t0 = time.time()
    res = {"gates": gate_checks()}
    print("gates", res["gates"], flush=True)
    segments = {"dev_fold_%d" % i: test for i, (_, test) in enumerate(cv_folds())}
    segments.update({"holdout_%d" % i: b for i, b in enumerate(sp["holdout_blocks"])})
    table = {}
    for battery in ("lossless", "lossy"):
        for name, days in segments.items():
            row = {}
            blockP = P[days]
            full = oracle_full(blockP, battery, time_limit=300)
            row["oracle_full"] = full["revenue"]; row["oracle_full_status"] = full["status"]
            for la in (1, 2, 7):
                row["oracle_lookahead_%d" % la] = oracle_lookahead(blockP, battery, la)["revenue"]
            for fname, fn in (("yesterday", yesterday), ("same_weekday_lastweek", same_weekday_lastweek),
                              ("mean7", mean7), ("median7", median7)):
                rr = run_rollout(sched_from_prices(fn, battery), m, days, battery)
                row[fname] = rr["total_revenue"]
            rr = run_rollout(fixed_rule_factory(battery), m, days, battery)
            row["fixed_profile_rule"] = rr["total_revenue"]
            table[(battery, name)] = row
            print(battery, name, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            for k, v in row.items():
                if isinstance(v, float):
                    append_ledger({"exp": "00_headroom", "strategy": k, "config": "none", "seed": 0,
                                   "segment": name, "battery": battery, "n_days": int(len(days)),
                                   "total_revenue": v})
    res["table"] = {f"{b}|{n}": r for (b, n), r in table.items()}
    res["elapsed_s"] = time.time() - t0
    (OUT / "headroom.json").write_text(json.dumps(res, indent=1))
    print("done", res["elapsed_s"])


if __name__ == "__main__":
    main()
