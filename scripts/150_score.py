"""150 scoring (prereg results/150_LOSSY_GAP_PREREGISTRATION.md): per (fold set, transform, battery, wrapper) totals and deltas vs W0,
per-fold deltas, folds positive, verdicts, nested selection per family, the packaging rule, and the gates G0/G1/G2.
Reads results/150_online/raw_{dev,fwd}.json; writes results/150_online/table.json. usage: python scripts/150_score.py
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results/150_online"; OUT = D / "table.json"
B = ("lossless", "lossy"); T = ("identity", "x0.7", "x1.5", "+20", "+50"); TOL = 0.01
FAMILY = lambda w: w.split(":")[0]
MIN_AGREE = {"dev": 7, "fwd": 5}


def verdict(d, npos, Y, n_agree):
    if abs(d) < Y:
        return "無差異"
    if d < 0:
        return "低於對照"
    return "高於對照" if (d >= 2 * Y and npos >= n_agree) else "值得補種子"


def score(kind, raw):
    Y = raw["Y"]; folds = raw["folds"]; fids = sorted(folds, key=int); n = len(fids)
    gates = {"G0_ctrl_minus_stored_max_abs": {b: float(max(abs(folds[f]["gates"][f"{b}|G0_ctrl_minus_stored"]) for f in fids)) for b in B},
             "n_folds": n}
    gates["G0_pass"] = all(v <= TOL for v in gates["G0_ctrl_minus_stored_max_abs"].values())
    wrappers = sorted({k.split("|")[2] for f in fids for k in folds[f]["cells"]}, key=lambda w: (FAMILY(w), w))
    over = []
    table = {}
    for t in T:
        for b in B:
            ctrl = [folds[f]["cells"][f"{t}|{b}|W0"]["total"] for f in fids]
            orc = [folds[f]["gates"][f"{t}|{b}|oracle_daily"] for f in fids]
            row = {"W0": {"total": float(sum(ctrl)), "per_fold": ctrl, "oracle_daily_total": float(sum(orc))}}
            for w in wrappers:
                if w == "W0" or any(f"{t}|{b}|{w}" not in folds[f]["cells"] for f in fids):
                    continue
                tot = [folds[f]["cells"][f"{t}|{b}|{w}"]["total"] for f in fids]
                over += [(t, b, w, f) for f, x, o in zip(fids, tot, orc) if x > o + TOL]
                pf = [x - c for x, c in zip(tot, ctrl)]; d = float(sum(pf)); npos = int(sum(x > 0 for x in pf))
                row[w] = {"total": float(sum(tot)), "delta": d, "per_fold_delta": pf, "folds_positive": npos,
                          "verdict": verdict(d, npos, Y[b], MIN_AGREE[kind]), "pct_oracle": float(100 * sum(tot) / sum(orc))}
                extra = {k: v for k, v in folds[fids[0]]["cells"][f"{t}|{b}|{w}"].items() if k not in ("total", "daily")}
                if extra:
                    row[w]["fold0_extra"] = extra
            # nested selection inside each family with >1 setting: choose per fold the setting with the best sum on the other folds
            fams = {}
            for w in row:
                if w != "W0":
                    fams.setdefault(FAMILY(w), []).append(w)
            for fam, ws in fams.items():
                if len(ws) < 2:
                    continue
                picks, nested = [], []
                for i, f in enumerate(fids):
                    best = max(ws, key=lambda w: sum(row[w]["per_fold_delta"][j] for j in range(n) if j != i))
                    picks.append(best); nested.append(row[best]["per_fold_delta"][i])
                row[f"{fam}:nested"] = {"delta": float(sum(nested)), "per_fold_delta": nested, "picks": picks,
                                        "folds_positive": int(sum(x > 0 for x in nested)),
                                        "verdict": verdict(float(sum(nested)), int(sum(x > 0 for x in nested)), Y[b], MIN_AGREE[kind])}
            table[f"{t}|{b}"] = row
    gates["G2_over_oracle"] = [f"{t}|{b}|{w}|fold{f}" for t, b, w, f in over]
    gates["G2_pass"] = not over
    return {"Y": Y, "gates": gates, "table": table, "wrappers": wrappers}


def main():
    out = {}
    for kind in ("dev", "fwd"):
        p = D / f"raw_{kind}.json"
        if p.exists():
            out[kind] = score(kind, json.load(open(p)))
    # packaging rule: identity >= -Y on dev and fwd (lossy and lossless) AND lossy delta >= 2Y in at least two of +20, +50, x1.5 (both fold sets)
    pack = {}
    if "dev" in out and "fwd" in out:
        for w in out["dev"]["wrappers"]:
            if w == "W0":
                continue
            ok_id = all(out[k]["table"][f"identity|{b}"].get(w, {}).get("delta", -1e9) >= -out[k]["Y"][b] for k in ("dev", "fwd") for b in B)
            shift = {k: sum(out[k]["table"][f"{t}|lossy"].get(w, {}).get("delta", -1e9) >= 2 * out[k]["Y"]["lossy"] for t in ("+20", "+50", "x1.5")) for k in ("dev", "fwd")}
            pack[w] = {"not_harmful_identity": ok_id, "shift_cells_ge_2Y": shift, "candidate": bool(ok_id and all(v >= 2 for v in shift.values()))}
    out["packaging_rule"] = pack
    out["void"] = not all(out[k]["gates"]["G0_pass"] and out[k]["gates"]["G2_pass"] for k in out if k in ("dev", "fwd"))
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for kind in ("dev", "fwd"):
        if kind not in out:
            continue
        o = out[kind]; print(f"== {kind} Y {o['Y']} gates G0 {o['gates']['G0_pass']} {o['gates']['G0_ctrl_minus_stored_max_abs']} G2 {o['gates']['G2_pass']}")
        for t in T:
            print(f"-- {t}: ctrl " + "  ".join(f"{b} {o['table'][f'{t}|{b}']['W0']['total']:9.0f} ({100*o['table'][f'{t}|{b}']['W0']['total']/o['table'][f'{t}|{b}']['W0']['oracle_daily_total']:.2f}% orc)" for b in B))
            for w in sorted(o["table"][f"{t}|lossy"], key=lambda w: (FAMILY(w), w)):
                if w == "W0":
                    continue
                print(f"   {w:12s} " + "  ".join(f"{b} {o['table'][f'{t}|{b}'][w]['delta']:+8.1f} ({o['table'][f'{t}|{b}'][w]['folds_positive']}/{o['gates']['n_folds']}) {o['table'][f'{t}|{b}'][w]['verdict']}" if w in o["table"][f"{t}|{b}"] else f"{b} {'-':>8s}" for b in B))
    print("packaging candidates:", [w for w, v in pack.items() if v["candidate"]])


if __name__ == "__main__":
    main()
