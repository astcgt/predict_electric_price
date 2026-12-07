"""110 round-1 CPU candidates (prereg results/110_SUPPLY_CONFIDENCE_PREREGISTRATION.md):
  M   supply-curve members (bess/supply.py, 8 variants) + ctrl:mean7            -> results/110_supply/table.json
  MB  MB1 (1-a)*incumbent + a*M (a in 1/8..1/2); MB2 daytype anchor -> M     -> results/110_mb/table.json
  C   C1 confidence-gated daytype blend, C1b no-extrapolation supply blend, C2 position sizing; C0 diagnostic (per-day signals,
      same-SoC daily oracle regret) on the incumbent /ens rollout                -> results/110_conf/table.json, diagnostic.json
All forecasts are day-0 OOF forecasts over the 282 dev days (lib100.Blend); scheduler = solve_exact (LP / exact MILP) as in 100_combo.
Thresholds for C use the other 9 folds' days only (67th percentile). Controls: ctrl:incumbent (must reproduce the 90r3 /ens table),
ctrl:C1_a0 and ctrl:C2_c1 (same code path, neutral parameter), ctrl:mean7 (must reproduce results/00_headroom mean7).
usage: python scripts/110_cpu.py [--procs 12]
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
from lib100 import B, SV, Blend, incumbent_fold_totals, rollout_custom, write_table
from bess.battery import eta_of, project
from bess.data import load_market, cv_folds
from bess.solvers import solve_exact
from bess.supply import VARIANTS, supply_forecast, extrapolation_gw
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
A_MB = (0.125, 0.25, 0.375, 0.5)
SIGS = ("s1", "s2", "s4", "s5")
_G = {}


def init():
    if _G:
        return
    market = load_market(); folds = cv_folds(); blend = Blend(market, folds)
    M = {n: np.stack([supply_forecast(o, **kw) for o in blend.obs]) for n, kw in VARIANTS.items()}
    _G.update(market=market, folds=folds, blend=blend, M=M)


def parts_pred(b, sv, anchor_override=None):
    """Incumbent blend (282,24), its parts (list of (282,24)) and weights; anchor_override replaces the daytype anchor."""
    blend = _G["blend"]; spec = blend.specs[b]["spec"]; P = np.zeros((len(blend.days), 24)); parts = []
    for part, w in zip(spec["parts"], spec["weights"]):
        if part["type"] == "anchor":
            X = anchor_override if anchor_override is not None else blend.oof.anch[part["kind"]]
        else:
            X = blend.oof.pred(part["name"], b, sv)
        P += w * X; parts.append(X)
    return P, parts


def signals(b, sv):
    """{sig: (282,)} decision-time confidence signals for the incumbent blend (see prereg C0)."""
    blend = _G["blend"]; P, parts = parts_pred(b, sv)
    P0, _ = parts_pred(b, "0"); P1, _ = parts_pred(b, "1")
    return {"s1": np.std(np.stack(parts), 0).mean(1), "s2": np.abs(P0 - P1).mean(1),
            "s4": np.array([extrapolation_gw(o) for o in blend.obs]), "s5": np.abs(P - _G["M"]["sc_iso"]).mean(1)}


def run_fold(i):
    init(); market, folds, blend, M = _G["market"], _G["folds"], _G["blend"], _G["M"]
    te = folds[i][1]; fold_rows = blend.fold_of == i; res = {}; diag = {}; t0 = time.time()

    def rollout(b, P, scale=None, log=None):
        eta = eta_of(b)
        def day_fn(o):
            row = blend.row(o)
            r = solve_exact(P[row], o["initial_energy"], b, terminal_value=0.0, time_limit=20.0)
            a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
            if scale is not None and scale[row] != 1.0:
                a = scale[row] * a
            if log is not None:
                ro = solve_exact(blend.Y[row], o["initial_energy"], b, terminal_value=0.0, time_limit=20.0)
                log.append({"row": int(row), "s0": float(o["initial_energy"]), "oracle_day": float(ro["revenue"])})
            return project(a, o["initial_energy"], eta)
        return rollout_custom(market, te, b, day_fn)

    for b in B:
        # deterministic members: one rollout, copied to every seed level
        r = rollout(b, blend.oof.anch["mean7"])["total"]
        for sv in SV:
            res[f"110_supply|ctrl:mean7|{b}|{sv}"] = r
        for n in VARIANTS:
            r = rollout(b, M[n])["total"]
            for sv in SV:
                res[f"110_supply|{n}|{b}|{sv}"] = r
        for sv in SV:
            P_inc, _ = parts_pred(b, sv)
            log = [] if sv == "ens" else None
            ro = rollout(b, P_inc, log=log)
            res[f"110_mb|ctrl:incumbent|{b}|{sv}"] = ro["total"]
            if log is not None:
                for rec, rev in zip(log, ro["daily"]):
                    rec["realized"] = rev
                diag[b] = log
            for n in VARIANTS:
                for a in A_MB:
                    res[f"110_mb|MB1:{n}:a{a:g}|{b}|{sv}"] = rollout(b, (1 - a) * P_inc + a * M[n])["total"]
                res[f"110_mb|MB2:{n}|{b}|{sv}"] = rollout(b, parts_pred(b, sv, anchor_override=M[n])[0])["total"]
            # confidence wrappers; thresholds from the other nine folds
            S = signals(b, sv); hi = {}
            for s in SIGS:
                thr = float(np.percentile(S[s][~fold_rows], 67)); hi[s] = S[s] >= thr
            dt = blend.oof.anch["daytype"]
            res[f"110_conf|ctrl:C1_a0|{b}|{sv}"] = rollout(b, np.where(hi["s1"][:, None], P_inc, P_inc))["total"]
            for s in SIGS:
                for a in (0.25, 0.5):
                    res[f"110_conf|C1:{s}:a{a:g}|{b}|{sv}"] = rollout(b, np.where(hi[s][:, None], (1 - a) * P_inc + a * dt, P_inc))["total"]
            inside = S["s4"] == 0.0
            for a in (0.25, 0.5):
                res[f"110_conf|C1b:a{a:g}|{b}|{sv}"] = rollout(b, np.where(inside[:, None], (1 - a) * P_inc + a * M["sc_iso"], P_inc))["total"]
            res[f"110_conf|ctrl:C2_c1|{b}|{sv}"] = rollout(b, P_inc, scale=np.where(hi["s1"], 1.0, 1.0))["total"]
            for s in ("s1", "s5"):
                for c in (0.5, 0.75):
                    res[f"110_conf|C2:{s}:c{c:g}|{b}|{sv}"] = rollout(b, P_inc, scale=np.where(hi[s], c, 1.0))["total"]
    print(f"[fold {i}] {len(res)} rollouts in {time.time() - t0:.0f}s", flush=True)
    return i, res, diag


def auc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return None
    from scipy.stats import rankdata
    r = rankdata(np.r_[pos, neg]); return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=12); a = ap.parse_args()
    parts = ROOT / "results/110_conf/parts"; parts.mkdir(parents=True, exist_ok=True)
    todo = [i for i in range(10) if not (parts / f"fold_{i}.json").exists()]
    if todo:
        with Pool(min(a.procs, len(todo))) as pool:
            for i, res, diag in pool.imap_unordered(run_fold, todo):
                (parts / f"fold_{i}.json").write_text(json.dumps({"res": res, "diag": diag}))
    allp = {i: json.load(open(parts / f"fold_{i}.json")) for i in range(10)}
    tables = {}
    for i, p in allp.items():
        for key, tot in p["res"].items():
            exp, name, b, sv = key.split("|")
            tables.setdefault(exp, {}).setdefault(name, {"folds": {}})["folds"].setdefault(f"dev_fold_{i}/{sv}", {})[b] = tot
    inc = incumbent_fold_totals()
    def maxdiff(tab, name, ref):
        return max(abs(tab[name]["folds"][f"dev_fold_{i}/ens"][b] - ref(b, i)) for i in range(10) for b in B)
    d_inc = maxdiff(tables["110_mb"], "ctrl:incumbent", lambda b, i: inc[b][f"dev_fold_{i}/ens"])
    d_m7 = maxdiff(tables["110_supply"], "ctrl:mean7", lambda b, i: HEAD[f"{b}|dev_fold_{i}"]["mean7"])
    d_c1 = maxdiff(tables["110_conf"], "ctrl:C1_a0", lambda b, i: inc[b][f"dev_fold_{i}/ens"])
    d_c2 = maxdiff(tables["110_conf"], "ctrl:C2_c1", lambda b, i: inc[b][f"dev_fold_{i}/ens"])
    over = [(e, n, k, b) for e, T in tables.items() for n in T for k, v in T[n]["folds"].items() for b in B
            if b in v and v[b] > HEAD[f"{b}|{k.split('/')[0]}"]["oracle_full"] + 0.01]
    tests = json.load(open(ROOT / "results/110_supply/tests.json"))
    common = {"complete": len(allp) == 10, "oracle_ge_all": not over}
    write_table(ROOT / "results/110_supply", tables["110_supply"], {**common, "ctrl_mean7_repro": d_m7 <= 0.01, "g3_legality_tests": tests["pass"]},
                {"ctrl_mean7_max_abs_diff": d_m7, "control_names": ["ctrl:mean7"]})
    write_table(ROOT / "results/110_mb", tables["110_mb"], {**common, "ctrl_repro": d_inc <= 0.01},
                {"ctrl_max_abs_diff": d_inc, "control_names": ["ctrl:incumbent"]})
    write_table(ROOT / "results/110_conf", tables["110_conf"], {**common, "ctrl_C1_a0_repro": d_c1 <= 0.01, "ctrl_C2_c1_repro": d_c2 <= 0.01},
                {"ctrl_C1_max_abs_diff": d_c1, "ctrl_C2_max_abs_diff": d_c2, "control_names": ["ctrl:C1_a0", "ctrl:C2_c1"]})
    print(f"ctrl incumbent {d_inc:.4g}  mean7 {d_m7:.4g}  C1_a0 {d_c1:.4g}  C2_c1 {d_c2:.4g}  over-oracle {len(over)}")
    # ---- C0 diagnostic
    init(); blend = _G["blend"]; from scipy.stats import spearmanr
    diag_out = {"definition": "regret = same-SoC daily perfect-foresight revenue - realized revenue of the incumbent /ens rollout; loss day = realized < 0",
                "informative_rule": "both batteries rho >= 0.2 and AUC >= 0.6", "batteries": {}}
    for b in B:
        recs = sorted([r for i in range(10) for r in allp[i]["diag"][b]], key=lambda r: r["row"])
        rows = np.array([r["row"] for r in recs]); realized = np.array([r["realized"] for r in recs]); orc = np.array([r["oracle_day"] for r in recs])
        regret = orc - realized; loss = realized < 0; S = signals(b, "ens")
        out = {"n_days": len(rows), "n_loss_days": int(loss.sum()), "loss_total": float(realized[loss].sum()), "regret_total": float(regret.sum()),
               "regret_min": float(regret.min()), "signals": {}}
        for s in SIGS:
            x = S[s][rows]; rho = float(spearmanr(x, regret).correlation)
            top = x >= np.percentile(x, 67)
            out["signals"][s] = {"spearman_regret": round(rho, 3), "auc_loss_day": None if auc(x, loss) is None else round(auc(x, loss), 3),
                                 "top_third_mean_regret": round(float(regret[top].mean()), 1), "rest_mean_regret": round(float(regret[~top].mean()), 1),
                                 "top_third_loss_rate": round(float(loss[top].mean()), 3), "rest_loss_rate": round(float(loss[~top].mean()), 3)}
        diag_out["batteries"][b] = out
    diag_out["informative"] = {s: all(diag_out["batteries"][b]["signals"][s]["spearman_regret"] >= 0.2 and
                                      (diag_out["batteries"][b]["signals"][s]["auc_loss_day"] or 0) >= 0.6 for b in B) for s in SIGS}
    (ROOT / "results/110_conf/diagnostic.json").write_text(json.dumps(diag_out, indent=1))
    print(json.dumps(diag_out["informative"]), {b: {s: (v["spearman_regret"], v["auc_loss_day"]) for s, v in diag_out["batteries"][b]["signals"].items()} for b in B})
    for exp, T in tables.items():
        base = {b: sum(T[n]["folds"][f"dev_fold_{i}/ens"][b] for i in range(10)) for n in T if n.startswith("ctrl:") for b in B} if False else None
        tot = {n: {b: sum(T[n]["folds"][f"dev_fold_{i}/ens"][b] for i in range(10)) for b in B} for n in T}
        ref = {b: sum(inc[b][f"dev_fold_{i}/ens"] for i in range(10)) for b in B}
        print(f"== {exp} (/ens, vs incumbent)")
        for n in sorted(tot, key=lambda n: -sum(tot[n][b] - ref[b] for b in B))[:14]:
            print(f"  {n:<26}", {b: f"{tot[n][b]:.0f} ({tot[n][b] - ref[b]:+.0f})" for b in B})


if __name__ == "__main__":
    main()
