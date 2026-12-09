"""130 part A scoring (prereg results/130_INFO_ABLATION_PREREGISTRATION.md): reads the 15 dev runs in results/130_info, drops trading
day 0 from every cell (the lag cells fall back to lag 0 there), and writes results/130_info/table.json with per-cell revenue
(seed-mean and /ens, 281 days), MAE and top-2 / bottom-2 hit rates (/ens forecasts), deltas against the same backbone's __ctrl rerun,
the noise ruler Y = max(Y_MIN, 2 x median |seed0 - seed1|) over the 15 configs, the freshness / load-forecast decomposition, verdicts,
and the gates: G0 __ctrl vs the stored dev run (|d revenue| <= Y, |d MAE| <= G0_MAE_TOL; 282 days, seeds 0 and 1), G1 completeness,
G2 no fold reading above the fold oracle. A G0 failure voids that backbone's cells; G1/G2 failures void the table.
usage: python scripts/130_score.py
"""
from __future__ import annotations
import glob, json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from bess.data import load_market, cv_folds
EXP = ROOT / "results/130_info"; OUT = EXP / "table.json"
B = ("lossless", "lossy"); SEEDS = ("0", "1"); CELLS = ("ctrl", "nofc", "lag1", "lag1_fc", "y7")
BACKBONES = {"dfl_44": "90c_hpsearch", "e5fourier_dfl": "90e_embed", "e1full_mse": "90e_embed"}
Y_MIN = 100.0            # noise-ruler floor (USD), as in 090/100/110
G0_MAE_TOL = 0.3         # USD/MWh
DROP_DAY = 0             # trading day without an eighth prior day
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]


def rdir(exp, name):
    hits = [p for p in glob.glob(str(ROOT / "results" / exp / f"{name}_*")) if re.search(rf"/{re.escape(name)}_[0-9a-f]{{8}}$", p) and (Path(p) / "summary.json").exists()]
    assert len(hits) == 1, (exp, name, hits); return Path(hits[0])


def load_run(d, folds, truth_of, drop_day):
    """Per-seed and /ens revenue (sum of daily, drop_day removed), MAE and hit rates from pred.npy; also 282-day totals."""
    out = {"complete": True, "rev281": {b: {} for b in B}, "rev282": {b: {} for b in B}, "mae281": {}, "hits": {}, "preds": {}, "daily_rev": {b: {} for b in B}}
    preds = {s: [] for s in SEEDS}; truth = []
    for i, (_, te) in enumerate(folds):
        keep = np.asarray([int(x) != drop_day for x in te])
        truth.append(np.stack([truth_of(int(x)) for x in te]))
        for s in list(SEEDS) + ["ens"]:
            f = d / f"dev_fold_{i}_{'seed' + s if s != 'ens' else 'ens'}.json"
            pf = d / f"dev_fold_{i}_seed{s}_pred.npy"
            if not f.exists() or (s != "ens" and not pf.exists()):
                out["complete"] = False; continue
            rec = json.loads(f.read_text())
            for b in B:
                dl = np.asarray(rec[b + "_daily"], float)
                out["rev281"][b].setdefault(s, 0.0); out["rev282"][b].setdefault(s, 0.0)
                out["rev281"][b][s] += float(dl[keep].sum()); out["rev282"][b][s] += float(dl.sum())
                out["daily_rev"][b].setdefault(s, []).append(dl)
            if s != "ens":
                preds[s].append(np.load(pf))
    if not out["complete"]:
        return out
    truth = np.concatenate(truth); keep = np.concatenate([[int(x) != drop_day for x in te] for _, te in folds])
    P = {s: np.concatenate(preds[s]) for s in SEEDS}; P["ens"] = np.mean([P[s] for s in SEEDS], 0)
    for s, p in P.items():
        out["mae281"][s] = float(np.abs(p[keep] - truth[keep]).mean())
    pe, tr = P["ens"][keep], truth[keep]
    out["hits"] = {"top2": float(np.mean([len(set(np.argsort(pe[i])[-2:]) & set(np.argsort(tr[i])[-2:])) / 2 for i in range(len(tr))])),
                   "bottom2": float(np.mean([len(set(np.argsort(pe[i])[:2]) & set(np.argsort(tr[i])[:2])) / 2 for i in range(len(tr))]))}
    out["preds"] = P
    return out


def main():
    market = load_market(); folds = cv_folds(); truth_of = lambda d: market.price[d + 7]
    dirs = json.load(open(EXP / "configs/dirs.json"))
    runs = {n: load_run(ROOT / d, folds, truth_of, DROP_DAY) for n, d in dirs.items()}
    gates = {"G1_complete": all(r["complete"] for r in runs.values()), "G1_missing": [n for n, r in runs.items() if not r["complete"]]}
    if not gates["G1_complete"]:
        OUT.write_text(json.dumps({"void": True, "gates": gates}, indent=1)); print("G1 incomplete", gates["G1_missing"]); return
    # noise ruler from the 15 configs (281-day totals)
    Y = {b: float(max(Y_MIN, 2 * np.median([abs(r["rev281"][b]["0"] - r["rev281"][b]["1"]) for r in runs.values()]))) for b in B}
    seed_diffs = {b: {n: float(abs(r["rev281"][b]["0"] - r["rev281"][b]["1"])) for n, r in runs.items()} for b in B}
    # G2: no 282-day fold reading above the fold oracle
    g2 = True
    for n, r in runs.items():
        for b in B:
            for s, dls in r["daily_rev"][b].items():
                for i, dl in enumerate(dls):
                    g2 &= float(dl.sum()) <= HEAD[f"{b}|dev_fold_{i}"]["oracle_full"] + 0.01
    gates["G2_below_oracle"] = bool(g2)
    # G0: ctrl rerun vs stored dev run (282 days, seeds 0/1)
    g0 = {}
    for bb, exp in BACKBONES.items():
        d = rdir(exp, bb); st = load_run(d, folds, truth_of, drop_day=-1)      # drop nothing -> 282 days
        rr = runs[f"{bb}__ctrl"]
        ent = {"stored_dir": str(d.relative_to(ROOT))}
        for b in B:
            sm_new = np.mean([rr["rev282"][b][s] for s in SEEDS]); sm_old = np.mean([st["rev282"][b][s] for s in SEEDS])
            ent[b] = {"ctrl_seed_mean_282": float(sm_new), "stored_seed_mean_282": float(sm_old), "delta": float(sm_new - sm_old), "within_Y": bool(abs(sm_new - sm_old) <= Y[b])}
        mae_new = np.mean([np.abs(rr["preds"][s] - st["preds"][s]).mean() * 0 + 0 for s in SEEDS])  # placeholder (pred diff below)
        full_truth = np.concatenate([np.stack([truth_of(int(x)) for x in te]) for _, te in folds])
        mae_n = np.mean([np.abs(rr["preds"][s] - full_truth).mean() for s in SEEDS]); mae_o = np.mean([np.abs(st["preds"][s] - full_truth).mean() for s in SEEDS])
        ent["mae_282"] = {"ctrl": float(mae_n), "stored": float(mae_o), "delta": float(mae_n - mae_o), "within_tol": bool(abs(mae_n - mae_o) <= G0_MAE_TOL)}
        ent["pred_max_abs_diff_usd_per_mwh"] = float(max(np.abs(rr["preds"][s] - st["preds"][s]).max() for s in SEEDS))
        ent["pred_mean_abs_diff_usd_per_mwh"] = float(np.mean([np.abs(rr["preds"][s] - st["preds"][s]).mean() for s in SEEDS]))
        ent["pass"] = bool(all(ent[b]["within_Y"] for b in B) and ent["mae_282"]["within_tol"])
        g0[bb] = ent
    gates["G0"] = g0
    # per-cell table (281 days)
    table, deltas = {}, {}
    for bb in BACKBONES:
        ctrl = runs[f"{bb}__ctrl"]
        for cell in CELLS:
            n = f"{bb}__{cell}"; r = runs[n]
            row = {"void": not g0[bb]["pass"], "mae_seed_mean": float(np.mean([r["mae281"][s] for s in SEEDS])), "mae_ens": r["mae281"]["ens"], **r["hits"]}
            for b in B:
                sm = float(np.mean([r["rev281"][b][s] for s in SEEDS]))
                row[b] = {"seed0": r["rev281"][b]["0"], "seed1": r["rev281"][b]["1"], "seed_mean": sm, "ens": r["rev281"][b]["ens"]}
                if cell != "ctrl":
                    csm = float(np.mean([ctrl["rev281"][b][s] for s in SEEDS]))
                    pf = []
                    for i in range(len(folds)):
                        keep = np.asarray([int(x) != DROP_DAY for x in folds[i][1]])
                        a = np.mean([r["daily_rev"][b][s][i][keep].sum() for s in SEEDS]); c = np.mean([ctrl["daily_rev"][b][s][i][keep].sum() for s in SEEDS])
                        pf.append(float(a - c))
                    d = sm - csm
                    row[b]["delta_vs_ctrl_seed_mean"] = float(d); row[b]["delta_vs_ctrl_ens"] = float(r["rev281"][b]["ens"] - ctrl["rev281"][b]["ens"])
                    row[b]["per_fold_delta"] = pf; row[b]["per_fold_sd"] = float(np.std(pf, ddof=1)); row[b]["folds_positive"] = int(sum(x > 0 for x in pf))
                    row[b]["verdict"] = "無差異" if abs(d) <= Y[b] else ("低於對照（該資訊有價值）" if d < 0 else "高於對照（改動有效）")
            if cell != "ctrl":
                row["mae_delta_vs_ctrl"] = float(row["mae_seed_mean"] - np.mean([ctrl["mae281"][s] for s in SEEDS]))
                row["top2_delta"] = float(row["top2"] - ctrl["hits"]["top2"]); row["bottom2_delta"] = float(row["bottom2"] - ctrl["hits"]["bottom2"])
            table[n] = row
    # decomposition: G = ctrl - lag1; freshness = ctrl - lag1_fc; forecast = lag1_fc - lag1; full-freshness forecast value = ctrl - nofc
    dec = {}
    for bb in BACKBONES:
        c, l1, l1f, nf = (table[f"{bb}__{x}"] for x in ("ctrl", "lag1", "lag1_fc", "nofc"))
        e = {"mae": {"G_ctrl_minus_lag1": float(l1["mae_seed_mean"] - c["mae_seed_mean"]), "freshness": float(l1f["mae_seed_mean"] - c["mae_seed_mean"]),
                     "forecast": float(l1["mae_seed_mean"] - l1f["mae_seed_mean"]), "forecast_at_full_freshness": float(nf["mae_seed_mean"] - c["mae_seed_mean"])}}
        e["mae"]["freshness_share"] = float(e["mae"]["freshness"] / e["mae"]["G_ctrl_minus_lag1"]) if e["mae"]["G_ctrl_minus_lag1"] else None
        for b in B:
            G = c[b]["seed_mean"] - l1[b]["seed_mean"]
            e[b] = {"G_ctrl_minus_lag1": float(G), "freshness": float(c[b]["seed_mean"] - l1f[b]["seed_mean"]), "forecast": float(l1f[b]["seed_mean"] - l1[b]["seed_mean"]),
                    "forecast_at_full_freshness": float(c[b]["seed_mean"] - nf[b]["seed_mean"]), "G_exceeds_Y": bool(abs(G) >= Y[b])}
            e[b]["freshness_share"] = float(e[b]["freshness"] / G) if abs(G) >= Y[b] else None
        dec[bb] = e
    avg = {"mae": {k: float(np.mean([dec[bb]["mae"][k] for bb in BACKBONES])) for k in ("G_ctrl_minus_lag1", "freshness", "forecast", "forecast_at_full_freshness")}}
    avg["mae"]["freshness_share"] = float(avg["mae"]["freshness"] / avg["mae"]["G_ctrl_minus_lag1"])
    for b in B:
        avg[b] = {k: float(np.mean([dec[bb][b][k] for bb in BACKBONES])) for k in ("G_ctrl_minus_lag1", "freshness", "forecast", "forecast_at_full_freshness")}
        avg[b]["freshness_share"] = float(avg[b]["freshness"] / avg[b]["G_ctrl_minus_lag1"]) if abs(avg[b]["G_ctrl_minus_lag1"]) >= Y[b] else None
    dec["average_over_backbones"] = avg
    base = {b: {k: float(sum(HEAD[f"{b}|dev_fold_{i}"][k] for i in range(10))) for k in ("mean7", "same_weekday_lastweek", "yesterday", "oracle_full", "oracle_lookahead_1")} for b in B}
    fallback = {n: json.loads((ROOT / d / "info_fallback_days.json").read_text()) for n, d in dirs.items() if (ROOT / d / "info_fallback_days.json").exists()}
    rec = {"void": not (gates["G1_complete"] and gates["G2_below_oracle"]), "n_days_scored": 281, "dropped_day": DROP_DAY, "Y": Y, "seed_abs_diffs": seed_diffs,
           "gates": gates, "table": table, "decomposition": dec, "stored_baselines_282": base, "info_fallback_days": fallback}
    OUT.write_text(json.dumps(rec, indent=1))
    print("Y", Y, "G0", {bb: g0[bb]["pass"] for bb in BACKBONES}, "G1", gates["G1_complete"], "G2", gates["G2_below_oracle"])
    for n, row in table.items():
        print(f"{n:26s} mae {row['mae_seed_mean']:6.2f} top2 {row['top2']:.3f} bot2 {row['bottom2']:.3f} " +
              " ".join(f"{b} {row[b]['seed_mean']:9.0f} ({row[b].get('delta_vs_ctrl_seed_mean', 0):+7.0f}) ens {row[b]['ens']:9.0f}" for b in B))
    print(json.dumps(dec["average_over_backbones"], indent=1))


if __name__ == "__main__":
    main()
