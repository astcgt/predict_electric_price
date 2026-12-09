"""180 scoring (prereg results/180_RL_ONLINE_PREREGISTRATION.md; derived from 170_score): single-block cells (dev / fwd) as in 150 plus the best-component
delta for G1/G2; long runs: per-run and summed deltas vs the run's W0 against Y_long; gates G0, G0L, G2; the post-hoc no-harm
branch and the lossless W1 check. Reads results/170_online/raw_*.json, writes results/170_online/table.json.
usage: python scripts/180_rl_score.py"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "results/180_rl"
B = ("lossless", "lossy"); T = ("identity", "x0.7", "x1.5", "+20", "+50"); TOL = 0.01
MIN_AGREE = {"dev": 7, "fwd": 5, "long": 3}


def verdict(d, npos, Y, n_agree):
    if abs(d) < Y:
        return "無差異"
    if d < 0:
        return "低於對照"
    return "高於對照" if (d >= 2 * Y and npos >= n_agree) else "值得補種子"


def score_single(kind, raw):
    Y = raw["Y"]; folds = raw["folds"]; fids = sorted(folds, key=int); na = MIN_AGREE[kind]
    gates = {"G0_ctrl_minus_stored_max_abs": {b: float(max(abs(folds[f]["gates"][f"{b}|G0_ctrl_minus_stored"]) for f in fids)) for b in B}, "n_folds": len(fids)}
    gates["G0_pass"] = all(v <= TOL for v in gates["G0_ctrl_minus_stored_max_abs"].values())
    gates["GS_lr0_max_abs_daily"] = float(max(folds[f]["gates"][f"identity|{b}|GS"]["lr0_max_abs_daily"] for f in fids for b in B))
    gates["GS_perfect_grad_max_abs"] = float(max(folds[f]["gates"][f"identity|{b}|GS"]["perfect_grad_max_abs"] for f in fids for b in B))
    gates["GS_pass"] = gates["GS_lr0_max_abs_daily"] <= TOL and gates["GS_perfect_grad_max_abs"] <= 1e-6
    names = sorted({k.split("|")[2] for f in fids for k in folds[f]["cells"]}); over = []; table = {}
    for t in T:
        for b in B:
            cell = lambda w, f: folds[f]["cells"][f"{t}|{b}|{w}"]
            ctrl = [cell("W0", f)["total"] for f in fids]; orc = [folds[f]["gates"][f"{t}|{b}|oracle_daily"] for f in fids]
            row = {"W0": {"total": float(sum(ctrl)), "per_fold": ctrl, "oracle_daily_total": float(sum(orc))}}
            for w in names:
                if w == "W0" or any(f"{t}|{b}|{w}" not in folds[f]["cells"] for f in fids):
                    continue
                tot = [cell(w, f)["total"] for f in fids]; over += [(t, b, w, f) for f, x, o in zip(fids, tot, orc) if x > o + TOL]
                pf = [x - c for x, c in zip(tot, ctrl)]; d = float(sum(pf)); npos = int(sum(x > 0 for x in pf))
                row[w] = {"total": float(sum(tot)), "per_fold": tot, "delta": d, "per_fold_delta": pf, "folds_positive": npos,
                          "verdict": verdict(d, npos, Y[b], na), "pct_oracle": float(100 * sum(tot) / sum(orc))}
                c0 = cell(w, fids[0])
                if "components" in c0:
                    row[w]["components"] = c0["components"]
                for ex in ("beta_final_absmax", "n_updates", "n_skipped"):
                    if ex in c0:
                        row[w][ex + "_mean"] = float(np.mean([cell(w, f)[ex] for f in fids]))
                if "picks" in c0:
                    row[w]["picks_total"] = {k: int(sum(cell(w, f)["picks"][k] for f in fids)) for k in c0["picks"]}
            for w, r in row.items():
                if "components" in r:
                    comps = [c for c in r["components"] if c in row] + ["W0"]
                    best = max(comps, key=lambda c: row[c]["total"]); r["best_component"] = best
                    pfb = [x - y for x, y in zip(r["per_fold"], row[best]["per_fold"])]; db = float(sum(pfb)); npb = int(sum(x > 0 for x in pfb))
                    r.update(delta_best=db, per_fold_delta_best=pfb, folds_positive_best=npb, verdict_best=verdict(db, npb, Y[b], na))
            table[f"{t}|{b}"] = row
    gates["G2_over_oracle"] = over; gates["G2_pass"] = not over
    return {"Y": Y, "gates": gates, "table": table}


def score_long(raw):
    Y = raw["Y_long"]; runs = raw["runs"]; names_r = list(runs); table = {}; over = []
    g0l = {b: float(max(runs[r]["gates"][f"identity|{b}|G0L_max_abs_daily"] for r in names_r)) for b in B}
    gates = {"G0L_max_abs_daily": g0l, "G0L_pass": all(v <= TOL for v in g0l.values()), "n_runs": len(names_r), "n_days": {r: runs[r]["n_days"] for r in names_r}}
    names = sorted({k.split("|")[2] for r in names_r for k in runs[r]["cells"]})
    for t in T:
        for b in B:
            cell = lambda w, r: runs[r]["cells"][f"{t}|{b}|{w}"]
            ctrl = {r: cell("W0", r)["total"] for r in names_r}; orc = {r: runs[r]["gates"][f"{t}|{b}|oracle_daily"] for r in names_r}
            row = {"W0": {"total": float(sum(ctrl.values())), "per_run": ctrl, "oracle_daily_total": float(sum(orc.values()))}}
            for w in names:
                if w == "W0" or any(f"{t}|{b}|{w}" not in runs[r]["cells"] for r in names_r):
                    continue
                tot = {r: cell(w, r)["total"] for r in names_r}; over += [(t, b, w, r) for r in names_r if tot[r] > orc[r] + TOL]
                pr = {r: tot[r] - ctrl[r] for r in names_r}; d = float(sum(pr.values())); npos = int(sum(x > 0 for x in pr.values()))
                row[w] = {"total": float(sum(tot.values())), "per_run": tot, "delta": d, "per_run_delta": pr, "runs_positive": npos,
                          "verdict": verdict(d, npos, Y[b], MIN_AGREE["long"]),
                          "first_block_delta": {r: float(sum(cell(w, r)["daily"][:28]) - sum(cell("W0", r)["daily"][:28])) for r in names_r},
                          "later_blocks_delta": {r: float(sum(cell(w, r)["daily"][28:]) - sum(cell("W0", r)["daily"][28:])) for r in names_r}}
                c0 = cell(w, names_r[0])
                for ex in ("beta_final_absmax", "n_updates", "picks"):
                    if ex in c0:
                        row[w][ex] = {r: cell(w, r)[ex] for r in names_r}
                if "components" in c0:
                    row[w]["components"] = c0["components"]
            for w, r_ in row.items():
                if "components" in r_:
                    comps = [c for c in r_["components"] if c in row] + ["W0"]; best = max(comps, key=lambda c: row[c]["total"])
                    r_["best_component"] = best; r_["delta_best"] = float(row[w]["total"] - row[best]["total"])
            table[f"{t}|{b}"] = row
    gates["G2_over_oracle"] = over; gates["G2_pass"] = not over
    return {"Y_long": Y, "gates": gates, "table": table}


def main():
    out = {}
    for kind in ("dev", "fwd"):
        p = D / f"raw_{kind}.json"
        if p.exists():
            out[kind] = score_single(kind, json.load(open(p)))
    if (D / "raw_long.json").exists():
        out["long"] = score_long(json.load(open(D / "raw_long.json")))
    # post-hoc no-harm branch: >= -Y vs W0 in all five transforms on dev and fwd, long sum >= -Y_long, and +50 >= 2Y on dev and fwd (per battery)
    br = {}
    if all(k in out for k in ("dev", "fwd", "long")):
        names = [w for w in out["dev"]["table"]["identity|lossy"] if w != "W0"]
        for b in B:
            br[b] = []
            for w in names:
                if any(w not in out[k]["table"][f"{t}|{b}"] for k in ("dev", "fwd") for t in T) or w not in out["long"]["table"][f"identity|{b}"]:
                    continue
                ok = all(out[k]["table"][f"{t}|{b}"][w]["delta"] >= -out[k]["Y"][b] for k in ("dev", "fwd") for t in T)
                ok = ok and out["long"]["table"][f"identity|{b}"][w]["delta"] >= -out["long"]["Y_long"][b]
                ok = ok and all(out[k]["table"][f"+50|{b}"][w]["delta"] >= 2 * out[k]["Y"][b] for k in ("dev", "fwd"))
                if ok:
                    br[b].append(w)
    out["no_harm_branch_posthoc"] = br
    (D / "table.json").write_text(json.dumps(out, indent=1))
    for k in ("dev", "fwd", "long"):
        if k in out:
            print(k, {g: v for g, v in out[k]["gates"].items() if g.endswith("pass") or g.startswith("G0")})
    print("no-harm branch", br)


if __name__ == "__main__":
    main()
