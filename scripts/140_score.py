"""140 GPU scoring (prereg results/140_CHAIN_PE_CYCLES_PREREGISTRATION.md): B positional variants and C2 extreme-weighted loss in
results/140_pe (282 days, 2 seeds x 10 folds). Control per backbone = __ctrl rerun in this batch (dfl_44, e5fourier_dfl) or the 130 ctrl
(e1full_mse, bit-for-bit reproduction in 130). Noise ruler Y_B = max(Y_MIN, 2 x median |seed0 - seed1|) over the 12 B cells and the 2
ctrl reruns (C2 excluded). Gates: G0 ctrl rerun vs the 130 ctrl seed-mean <= Y_B; G1 completeness; G2 no fold above its oracle.
Verdicts: |d| < Y 無差異; d <= -Y 低於對照; d >= Y 值得補種子; d >= 2Y and >= 7 folds positive 高於對照. Writes results/140_pe/table.json.
usage: python scripts/140_score.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from bess.data import cv_folds, load_market
EXP = ROOT / "results/140_pe"; OUT = EXP / "table.json"
B = ("lossless", "lossy"); SEEDS = ("0", "1"); Y_MIN = 100.0
BACKBONES = ("dfl_44", "e5fourier_dfl", "e1full_mse"); POS = ("noday", "t2v", "rope", "relday"); CELLS = POS + ("xw2",)
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]


def load_run(d, folds, truth):
    out = {"complete": True, "rev": {b: {} for b in B}, "daily": {b: {} for b in B}, "mae": {}, "hits": {}}
    preds = {s: [] for s in SEEDS}
    for i in range(len(folds)):
        for s in list(SEEDS) + ["ens"]:
            f = d / (f"dev_fold_{i}_seed{s}.json" if s != "ens" else f"dev_fold_{i}_ens.json"); pf = d / f"dev_fold_{i}_seed{s}_pred.npy"
            if not f.exists() or (s != "ens" and not pf.exists()):
                out["complete"] = False; continue
            rec = json.loads(f.read_text())
            for b in B:
                dl = np.asarray(rec[b + "_daily"], float); out["rev"][b][s] = out["rev"][b].get(s, 0.0) + float(dl.sum()); out["daily"][b].setdefault(s, []).append(dl)
            if s != "ens":
                preds[s].append(np.load(pf))
    if not out["complete"]:
        return out
    P = {s: np.concatenate(preds[s]) for s in SEEDS}; P["ens"] = np.mean([P[s] for s in SEEDS], 0)
    out["mae"] = {s: float(np.abs(p - truth).mean()) for s, p in P.items()}
    pe = P["ens"]
    out["hits"] = {"top2": float(np.mean([len(set(np.argsort(pe[i])[-2:]) & set(np.argsort(truth[i])[-2:])) / 2 for i in range(len(truth))])),
                   "bottom2": float(np.mean([len(set(np.argsort(pe[i])[:2]) & set(np.argsort(truth[i])[:2])) / 2 for i in range(len(truth))]))}
    out["preds"] = P
    return out


def main():
    market = load_market(); folds = cv_folds()
    truth = np.concatenate([np.stack([market.price[int(d) + 7] for d in te]) for _, te in folds])
    dirs = json.load(open(EXP / "configs/dirs.json")); d130 = json.load(open(ROOT / "results/130_info/configs/dirs.json"))
    runs = {n: load_run(ROOT / d, folds, truth) for n, d in dirs.items()}
    ctrl130 = {bb: load_run(ROOT / d130[f"{bb}__ctrl"], folds, truth) for bb in BACKBONES}
    gates = {"G1_complete": all(r["complete"] for r in runs.values()), "G1_missing": [n for n, r in runs.items() if not r["complete"]]}
    if not gates["G1_complete"]:
        OUT.write_text(json.dumps({"void": True, "gates": gates}, indent=1)); print("G1 incomplete", gates["G1_missing"]); return
    ruler_cells = [n for n in runs if n.split("__")[1] in POS or n.endswith("__ctrl")]
    Y = {b: float(max(Y_MIN, 2 * np.median([abs(runs[n]["rev"][b]["0"] - runs[n]["rev"][b]["1"]) for n in ruler_cells]))) for b in B}
    g2 = all(float(dl.sum()) <= HEAD[f"{b}|dev_fold_{i}"]["oracle_full"] + 0.01 for r in runs.values() for b in B for s, dls in r["daily"][b].items() for i, dl in enumerate(dls))
    gates["G2_below_oracle"] = bool(g2)
    ctrl = {}; g0 = {}
    for bb in BACKBONES:
        c = runs.get(f"{bb}__ctrl", ctrl130[bb]); ctrl[bb] = c
        e = {"source": "140 rerun" if f"{bb}__ctrl" in runs else "130 ctrl"}
        for b in B:
            sm, so = np.mean([c["rev"][b][s] for s in SEEDS]), np.mean([ctrl130[bb]["rev"][b][s] for s in SEEDS])
            e[b] = {"ctrl_seed_mean": float(sm), "ctrl130_seed_mean": float(so), "delta": float(sm - so), "within_Y": bool(abs(sm - so) <= Y[b])}
        e["pred_max_abs_diff_vs_130"] = float(max(np.abs(c["preds"][s] - ctrl130[bb]["preds"][s]).max() for s in SEEDS))
        e["pass"] = all(e[b]["within_Y"] for b in B); g0[bb] = e
    gates["G0"] = g0
    table = {}
    for bb in BACKBONES:
        c = ctrl[bb]
        for cell in ("ctrl",) + CELLS:
            n = f"{bb}__{cell}"
            r = c if cell == "ctrl" else runs[n]
            row = {"void": not g0[bb]["pass"], "mae_seed_mean": float(np.mean([r["mae"][s] for s in SEEDS])), "mae_ens": r["mae"]["ens"], **r["hits"]}
            for b in B:
                sm = float(np.mean([r["rev"][b][s] for s in SEEDS])); row[b] = {"seed0": r["rev"][b]["0"], "seed1": r["rev"][b]["1"], "seed_mean": sm, "ens": r["rev"][b]["ens"]}
                if cell != "ctrl":
                    csm = float(np.mean([c["rev"][b][s] for s in SEEDS])); d = sm - csm
                    pf = [float(np.mean([r["daily"][b][s][i].sum() for s in SEEDS]) - np.mean([c["daily"][b][s][i].sum() for s in SEEDS])) for i in range(10)]
                    npos = int(sum(x > 0 for x in pf))
                    worst = int(np.argmax(np.abs(pf)))
                    row[b].update({"delta_vs_ctrl_seed_mean": float(d), "delta_vs_ctrl_ens": float(r["rev"][b]["ens"] - c["rev"][b]["ens"]), "per_fold_delta": pf,
                                   "per_fold_sd": float(np.std(pf, ddof=1)), "folds_positive": npos,
                                   "largest_abs_fold": worst, "delta_excluding_largest_abs_fold": float(sum(pf) - pf[worst]),
                                   "per_fold_delta_seed0": [float(r["daily"][b]["0"][i].sum() - c["daily"][b]["0"][i].sum()) for i in range(10)],
                                   "per_fold_delta_seed1": [float(r["daily"][b]["1"][i].sum() - c["daily"][b]["1"][i].sum()) for i in range(10)],
                                   "verdict": "無差異" if abs(d) < Y[b] else ("低於對照" if d < 0 else ("高於對照" if (d >= 2 * Y[b] and npos >= 7) else "值得補種子"))})
            if cell != "ctrl":
                row["mae_delta_vs_ctrl"] = float(row["mae_seed_mean"] - np.mean([c["mae"][s] for s in SEEDS]))
                row["top2_delta"] = float(row["top2"] - c["hits"]["top2"]); row["bottom2_delta"] = float(row["bottom2"] - c["hits"]["bottom2"])
            table[n] = row
    rec = {"void": not gates["G2_below_oracle"], "n_days": 282, "Y_B": Y, "ruler_cells": ruler_cells, "gates": gates, "table": table,
           "seed_abs_diffs": {b: {n: float(abs(runs[n]["rev"][b]["0"] - runs[n]["rev"][b]["1"])) for n in runs} for b in B}}
    OUT.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print("Y_B", Y, "G0", {bb: g0[bb]["pass"] for bb in BACKBONES}, {bb: round(g0[bb]["pred_max_abs_diff_vs_130"], 2) for bb in BACKBONES}, "G2", gates["G2_below_oracle"])
    for n, row in table.items():
        print(f"{n:24s} mae {row['mae_seed_mean']:6.2f} top2 {row['top2']:.3f} bot2 {row['bottom2']:.3f} " +
              " ".join(f"{b} {row[b]['seed_mean']:9.0f} ({row[b].get('delta_vs_ctrl_seed_mean', 0):+6.0f} {row[b].get('folds_positive', '-')}/10 {row[b].get('verdict', 'ctrl')})" for b in B))


if __name__ == "__main__":
    main()
