"""170 scoring (prereg results/170_ONLINE_SCREEN_PREREGISTRATION.md): single-block cells (dev / fwd) as in 150 plus the best-component
delta for G1/G2; long runs: per-run and summed deltas vs the run's W0 against Y_long; gates G0, G0L, G2; the post-hoc no-harm
branch and the lossless W1 check. Reads results/170_online/raw_*.json, writes results/170_online/table.json.
usage: python scripts/170_score.py"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "results/170_online"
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
    names = sorted({k.split("|")[2] for f in fids for k in folds[f]["cells"]}); over = []; table = {}
    for t in T:
        for b in B:
            cell = lambda w, f: folds[f]["cells"][f"{t}|{b}|{w}"]
            ctrl = [cell("W0", f)["total"] for f in fids]; orc = [folds[f]["gates"][f"{t}|{b}|oracle_daily"] for f in fids]
            row = {"W0": {"total": float(sum(ctrl)), "per_fold": ctrl, "oracle_daily_total": float(sum(orc))}}
            for w in names:
                if w == "W0":
                    continue
                tot = [cell(w, f)["total"] for f in fids]; over += [(t, b, w, f) for f, x, o in zip(fids, tot, orc) if x > o + TOL]
                pf = [x - c for x, c in zip(tot, ctrl)]; d = float(sum(pf)); npos = int(sum(x > 0 for x in pf))
                row[w] = {"total": float(sum(tot)), "per_fold": tot, "delta": d, "per_fold_delta": pf, "folds_positive": npos,
                          "verdict": verdict(d, npos, Y[b], na), "pct_oracle": float(100 * sum(tot) / sum(orc))}
                c0 = cell(w, fids[0])
                if "components" in c0:
                    row[w]["components"] = c0["components"]
                if "open_frac" in c0:
                    row[w]["open_frac_mean"] = float(np.mean([cell(w, f)["open_frac"] for f in fids]))
                if "mean_weights" in c0:
                    row[w]["mean_weights"] = {k: float(np.mean([cell(w, f)["mean_weights"][k] for f in fids])) for k in c0["mean_weights"]}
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
    g0l = {b: float(max(runs[r]["gates"][f"{t}|{b}|G0L_max_abs_daily"] for r in names_r for t in T)) for b in B}
    gates = {"G0L_max_abs_daily": g0l, "G0L_pass": all(v <= TOL for v in g0l.values()), "n_runs": len(names_r), "n_days": {r: runs[r]["n_days"] for r in names_r}}
    names = sorted({k.split("|")[2] for r in names_r for k in runs[r]["cells"]})
    for t in T:
        for b in B:
            cell = lambda w, r: runs[r]["cells"][f"{t}|{b}|{w}"]
            ctrl = {r: cell("W0", r)["total"] for r in names_r}; orc = {r: runs[r]["gates"][f"{t}|{b}|oracle_daily"] for r in names_r}
            row = {"W0": {"total": float(sum(ctrl.values())), "per_run": ctrl, "oracle_daily_total": float(sum(orc.values()))}}
            for w in names:
                if w == "W0":
                    continue
                tot = {r: cell(w, r)["total"] for r in names_r}; over += [(t, b, w, r) for r in names_r if tot[r] > orc[r] + TOL]
                pr = {r: tot[r] - ctrl[r] for r in names_r}; d = float(sum(pr.values())); npos = int(sum(x > 0 for x in pr.values()))
                row[w] = {"total": float(sum(tot.values())), "per_run": tot, "delta": d, "per_run_delta": pr, "runs_positive": npos,
                          "verdict": verdict(d, npos, Y[b], MIN_AGREE["long"]),
                          "first_block_delta": {r: float(sum(cell(w, r)["daily"][:28]) - sum(cell("W0", r)["daily"][:28])) for r in names_r},
                          "later_blocks_delta": {r: float(sum(cell(w, r)["daily"][28:]) - sum(cell("W0", r)["daily"][28:])) for r in names_r}}
                c0 = cell(w, names_r[0])
                if "open_frac" in c0:
                    row[w]["open_frac"] = {r: cell(w, r)["open_frac"] for r in names_r}
                if "mean_weights" in c0:
                    row[w]["mean_weights"] = {r: cell(w, r)["mean_weights"] for r in names_r}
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
                ok = all(out[k]["table"][f"{t}|{b}"][w]["delta"] >= -out[k]["Y"][b] for k in ("dev", "fwd") for t in T)
                ok = ok and out["long"]["table"][f"identity|{b}"][w]["delta"] >= -out["long"]["Y_long"][b]
                ok = ok and all(out[k]["table"][f"+50|{b}"][w]["delta"] >= 2 * out[k]["Y"][b] for k in ("dev", "fwd"))
                if ok:
                    br[b].append(w)
        w1 = {"lossless_all_cells_nonneg": all(out[k]["table"][f"{t}|lossless"]["W1:s0.25"]["delta"] >= 0 for k in ("dev", "fwd") for t in T),
              "lossless_long_identity_delta": out["long"]["table"]["identity|lossless"]["W1:s0.25"]["delta"],
              "lossless_long_ok": out["long"]["table"]["identity|lossless"]["W1:s0.25"]["delta"] >= -out["long"]["Y_long"]["lossless"]}
        out["w1_lossless_check"] = w1
    out["no_harm_branch_posthoc"] = br
    (D / "table.json").write_text(json.dumps(out, indent=1))
    for k in ("dev", "fwd", "long"):
        if k in out:
            print(k, {g: v for g, v in out[k]["gates"].items() if g.endswith("pass") or g.startswith("G0")})
    print("no-harm branch", br, "w1 check", out.get("w1_lossless_check"))


if __name__ == "__main__":
    main()
