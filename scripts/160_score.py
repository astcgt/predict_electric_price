"""160 scoring (prereg results/160_FOURIER_COMBOS_PREREGISTRATION.md): per (fold set, transform, battery, candidate) totals, deltas vs
W0, per-fold deltas, folds positive, verdicts; for combinations the delta against the best component in the same cell; for the
Fourier experts the deltas against mean7 and lag7 and the accuracy grid; the GF / G0 / G2 gates, the packaging rule (150 rule plus
the identity branch) and the GPU trigger. Reads results/160_fourier/raw_{dev,fwd}.json, writes results/160_fourier/table.json.
usage: python scripts/160_score.py"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
D = ROOT / "results/160_fourier"
B = ("lossless", "lossy"); T = ("identity", "x0.7", "x1.5", "+20", "+50"); TOL = 0.01
MIN_AGREE = {"dev": 7, "fwd": 5}


def verdict(d, npos, Y, n_agree):
    if abs(d) < Y:
        return "無差異"
    if d < 0:
        return "低於對照"
    return "高於對照" if (d >= 2 * Y and npos >= n_agree) else "值得補種子"


def score(kind, raw):
    Y = raw["Y"]; folds = raw["folds"]; fids = sorted(folds, key=int); n = len(fids); na = MIN_AGREE[kind]
    gates = {"GF": raw["GF"], "n_folds": n,
             "G0_ctrl_minus_stored_max_abs": {b: float(max(abs(folds[f]["gates"][f"{b}|G0_ctrl_minus_stored"]) for f in fids)) for b in B}}
    gates["G0_pass"] = all(v <= TOL for v in gates["G0_ctrl_minus_stored_max_abs"].values())
    names = sorted({k.split("|")[2] for f in fids for k in folds[f]["cells"]})
    over = []; table = {}
    for t in T:
        for b in B:
            cell = lambda w, f: folds[f]["cells"].get(f"{t}|{b}|{w}")
            ctrl = [cell("W0", f)["total"] for f in fids]; orc = [folds[f]["gates"][f"{t}|{b}|oracle_daily"] for f in fids]
            row = {"W0": {"total": float(sum(ctrl)), "per_fold": ctrl, "oracle_daily_total": float(sum(orc))}}
            for w in names:
                if w == "W0" or any(cell(w, f) is None for f in fids):
                    continue
                tot = [cell(w, f)["total"] for f in fids]
                over += [(t, b, w, f) for f, x, o in zip(fids, tot, orc) if x > o + TOL]
                pf = [x - c for x, c in zip(tot, ctrl)]; d = float(sum(pf)); npos = int(sum(x > 0 for x in pf))
                row[w] = {"total": float(sum(tot)), "per_fold": tot, "delta": d, "per_fold_delta": pf, "folds_positive": npos,
                          "verdict": verdict(d, npos, Y[b], na), "pct_oracle": float(100 * sum(tot) / sum(orc))}
                if "components" in cell(w, fids[0]):
                    row[w]["components"] = cell(w, fids[0])["components"]
            # combinations: against the best component (by total in this cell)
            for w, r in row.items():
                if "components" in r:
                    comps = [c for c in r["components"] if c in row]; r["components_present"] = comps
                    best = max(comps, key=lambda c: row[c]["total"]); r["best_component"] = best
                    pfb = [x - y for x, y in zip(r["per_fold"], row[best]["per_fold"])]; db = float(sum(pfb)); npb = int(sum(x > 0 for x in pfb))
                    r.update(delta_best=db, per_fold_delta_best=pfb, folds_positive_best=npb, verdict_best=verdict(db, npb, Y[b], na),
                             breakthrough=bool(db >= 2 * Y[b] and npb >= na))
            # Fourier standalone experts: against mean7 and lag7
            for w, r in row.items():
                if w.startswith(("F1:", "F1s:")) and "mean7" in row and "lag7" in row:
                    for ref in ("mean7", "lag7"):
                        pfr = [x - y for x, y in zip(r["per_fold"], row[ref]["per_fold"])]; dr = float(sum(pfr))
                        r[f"delta_vs_{ref}"] = dr; r[f"verdict_vs_{ref}"] = verdict(dr, int(sum(x > 0 for x in pfr)), Y[b], na)
            table[f"{t}|{b}"] = row
    gates["G2_over_oracle"] = over; gates["G2_pass"] = not over
    # accuracy grid (MAE over all folds' days, equal fold weights)
    mae = {t: {k: float(np.mean([raw["mae"][t][f][k] for f in fids])) for k in raw["mae"][t][fids[0]]} for t in T}
    return {"Y": Y, "gates": gates, "table": table, "mae": mae, "f1_pick": raw["f1_pick"]}


def main():
    out = {}
    for kind in ("dev", "fwd"):
        p = D / f"raw_{kind}.json"
        if p.exists():
            out[kind] = score(kind, json.load(open(p)))
    # packaging: 150 rule (identity >= -Y on both fold sets and both batteries; lossy >= 2Y in >= 2 of +20/+50/x1.5 on both) + identity branch
    pk = {"rule150": [], "identity_branch": []}
    if "dev" in out and "fwd" in out:
        names = [w for w in out["dev"]["table"]["identity|lossy"] if w != "W0" and w in out["fwd"]["table"]["identity|lossy"]]
        for w in names:
            ok_id = all(out[k]["table"][f"identity|{b}"][w]["delta"] >= -out[k]["Y"][b] for k in ("dev", "fwd") for b in B)
            shift = all(sum(out[k]["table"][f"{t}|lossy"][w]["delta"] >= 2 * out[k]["Y"]["lossy"] for t in ("+20", "+50", "x1.5")) >= 2 for k in ("dev", "fwd"))
            if ok_id and shift:
                pk["rule150"].append(w)
            for b in B:
                if all(out[k]["table"][f"identity|{b}"][w]["delta"] >= 2 * out[k]["Y"][b] and
                       out[k]["table"][f"identity|{b}"][w]["folds_positive"] >= MIN_AGREE[k] for k in ("dev", "fwd")):
                    pk["identity_branch"].append(f"{w}|{b}")
    # GPU trigger: F1 or F1s standalone revenue on forward identity >= Y_fwd above both mean7 and lag7 (either battery)
    trig = []
    if "fwd" in out:
        for b in B:
            row = out["fwd"]["table"][f"identity|{b}"]
            for w, r in row.items():
                if w.startswith(("F1:", "F1s:")) and r.get("delta_vs_mean7", -1e9) >= out["fwd"]["Y"][b] and r.get("delta_vs_lag7", -1e9) >= out["fwd"]["Y"][b]:
                    trig.append(f"{w}|{b}")
    out["packaging"] = pk; out["gpu_trigger"] = {"fired": bool(trig), "cells": trig}
    (D / "table.json").write_text(json.dumps(out, indent=1))
    for kind in ("dev", "fwd"):
        if kind in out:
            g = out[kind]["gates"]; print(kind, "GF", g["GF"]["pass"], "G0", g["G0_pass"], g["G0_ctrl_minus_stored_max_abs"], "G2", g["G2_pass"])
    print("packaging", pk, "gpu_trigger", out["gpu_trigger"])


if __name__ == "__main__":
    main()
