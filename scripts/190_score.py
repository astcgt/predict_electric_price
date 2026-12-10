"""190 scoring (prereg results/190_FRAME_SHIFT_COUPLING_PREREGISTRATION.md): gates, S shift cost against the noise ruler, F deltas and
recovery on the testbed runs, no-shift reference (dev / forward folds at identity and x0.7), staleness table, E and D summaries and the
upload-list odds. Reads results/190_frame/raw_{inrun,e0,e1,split}.json, writes results/190_frame/table.json.
usage: python scripts/190_score.py
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results/190_frame"
B = ("lossless", "lossy")
Y_DEV = {"lossless": 110.8, "lossy": 100.0}; Y_FWD = {"lossless": 260.0, "lossy": 211.0}
GAP = {"lossless": 84738.91 - 84434.28, "lossy": 73618.79 - 73447.50}
TEST_DAYS, TEST_SPREAD = 367, 0.70
FAMILY_SETS = {"REV": ("REV",), "LONG3": ("LONG3",), "B678": ("STL", "STALE4", "STALE5")}     # independent day-sets (STL/STALE4/STALE5 share blocks 6-8)
DEPLOYABLE = ("W1:s0.25", "G2:hedge", "W3:h14", "H:all_l100", "N:load_a0.5", "L:win", "A:grow_K15")   # closed-form wrappers; no training inside the evaluator
SKIP = ("W0", "W0:seed0", "W0:seed1", "matched", "matched_lobo", "mean7")


def verdict(d, y):
    return "高於對照" if d >= 2 * y else "值得補種子" if d >= y else "低於對照" if d <= -y else "無差異"


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def odds(blocks, b, scale):
    """Predictive odds at test scale from 28-day block deltas measured at a price scale `scale` (1 = identity, 0.7 = x0.7 cells)."""
    d = np.asarray(blocks, float) * (TEST_SPREAD / scale); n = len(d); nb = TEST_DAYS / 28.2
    m, s = d.mean(), d.std(ddof=1); mu = nb * m; sd = math.sqrt(nb * s ** 2 + nb ** 2 * s ** 2 / n)
    return {"n_blocks": n, "mean_test": mu, "sd_test": sd, "p_gt_0": phi(mu / sd) if sd > 0 else float(mu > 0), "p_gt_gap": phi((mu - GAP[b]) / sd) if sd > 0 else float(mu > GAP[b]),
            "pos": int((d > 0).sum())}


def main():
    R = json.load(open(OUT / "raw_inrun.json")); T = {"gates": {}, "S": {}, "F_runs": {}, "I": {}, "staleness": {}, "E": {}, "D": {}, "odds": {}}
    S = {(r["run"], r["battery"]): r for r in R if r["task"] == "S"}; I = [r for r in R if r["task"] == "I"]; TT = [r for r in R if r["task"] == "T"]
    # ---- gates
    g0 = max(abs(r["G0_ctrl_minus_stored"]) for r in I if r["transform"] == "identity")
    gh = max(max(abs(a - c) for a, c in zip(r["cells"]["H:gate_noupdate"]["per_block"], r["cells"]["W0"]["per_block"])) for r in S.values())
    gn = max(max(abs(a - c) for a, c in zip(r["cells"]["N:gate_a0"]["per_block"], r["cells"]["W0"]["per_block"])) for r in S.values())
    g2s = max(max(c["total"] for c in r["cells"].values()) - r["info"]["oracle_daily"] for r in S.values())
    g2i = max(max(r["cells"].values()) - r["oracle_daily"] for r in I)
    g2t = max(r["total"] - r["oracle_daily"] for r in TT)
    jit = {f"{k[0]}|{k[1]}|{n}": r["cells"][n + "_rep"]["total"] - r["cells"][n]["total"] for k, r in S.items() for n in ("R1:spo_lr1e-4",) if n + "_rep" in r["cells"]}
    T["gates"] = {"G0_max_abs": g0, "G0_pass": g0 <= 0.01, "GH_max_abs": gh, "GH_pass": gh <= 1e-6, "GN_max_abs": gn, "GN_pass": gn <= 1e-6,
                  "G2_max_excess": max(g2s, g2i, g2t), "G2_pass": max(g2s, g2i, g2t) <= 1e-6, "finetune_repeat_delta": jit,
                  "GS_static_below_oracle": all(S[("REV", b)]["cells"]["W0"]["total"] <= S[("REV", b)]["info"]["oracle_daily"] for b in B)}
    # ---- S and F on the testbed runs
    for (run, b), r in sorted(S.items()):
        c = r["cells"]; w0 = c["W0"]["total"]; n = r["n_days"]
        ys = max(Y_DEV[b] * math.sqrt(n / 282), 2 * abs(c["W0:seed0"]["total"] - c["W0:seed1"]["total"])); C = c["matched"]["total"] - w0
        T["S"][f"{run}|{b}"] = {"n_days": n, "W0": w0, "matched": c["matched"]["total"], "C": C, "seed_gap": c["W0:seed0"]["total"] - c["W0:seed1"]["total"], "Y_S": ys,
                                "shift_detectable": bool(C >= 2 * ys), "C_per_block": [a - d for a, d in zip(c["matched"]["per_block"], c["W0"]["per_block"])],
                                "matched_lobo_minus_W0": (c["matched_lobo"]["total"] - w0) if "matched_lobo" in c else None,
                                "pct_of_oracle_W0": 100 * w0 / r["info"]["oracle_daily"], "mean7_minus_W0": c["mean7"]["total"] - w0}
        rows = {}
        for name, v in c.items():
            if name in SKIP or name.endswith("_alone"):
                continue
            d = v["total"] - w0
            rows[name] = {"delta": d, "verdict_Y_S": verdict(d, ys), "recovery": (d / C) if C >= 2 * ys else None, "per_block": [a - e for a, e in zip(v["per_block"], c["W0"]["per_block"])]}
        alone = {name: v["total"] - c["mean7"]["total"] for name, v in c.items() if name.endswith("_alone")}
        T["F_runs"][f"{run}|{b}"] = {"cells": rows, "alone_minus_mean7": alone}
    # ---- no-shift reference
    for kind, Y in (("dev", Y_DEV), ("fwd", Y_FWD)):
        for b in B:
            for tn in ("identity", "x0.7"):
                rs = sorted([r for r in I if r["kind"] == kind and r["battery"] == b and r["transform"] == tn], key=lambda r: r["fold"])
                y = Y[b] * (0.7 if tn == "x0.7" else 1.0); need = 7 if kind == "dev" else 5
                for name in rs[0]["cells"]:
                    if name == "W0":
                        continue
                    d = [r["cells"][name] - r["cells"]["W0"] for r in rs]; tot = float(sum(d)); v = verdict(tot, y)
                    if v == "高於對照" and sum(x > 0 for x in d) < need:
                        v = "值得補種子"
                    T["I"][f"{kind}|{b}|{tn}|{name}"] = {"delta": tot, "Y": y, "verdict": v, "pos": int(sum(x > 0 for x in d)), "n": len(d), "per_fold": d}
    # ---- staleness table: C(k, t) = matched (k = t) - stale
    for b in B:
        tot = {(r["k"], r["t"]): r["total"] for r in TT if r["battery"] == b}; cells = {f"k{k}_t{t}": tot[(t, t)] - v for (k, t), v in sorted(tot.items()) if k != t}
        by_age = {}
        for (k, t), v in tot.items():
            if k != t:
                by_age.setdefault(t - k, []).append(tot[(t, t)] - v)
        T["staleness"][b] = {"C": cells, "by_age_mean": {str(a): float(np.mean(v)) for a, v in sorted(by_age.items())}, "by_age_n": {str(a): len(v) for a, v in sorted(by_age.items())},
                             "Y_block": Y_DEV[b] * math.sqrt(28 / 282), "total_all_cells": float(sum(cells.values())), "n_cells": len(cells)}
    # ---- E, D
    e0 = json.load(open(OUT / "raw_e0.json"))["summary"]; e1 = json.load(open(OUT / "raw_e1.json"))["summary"]; sp = json.load(open(OUT / "raw_split.json"))["summary"]
    for b in B:
        ub = e0[b]["per_fold_ub"]
        T["E"][b] = {"UB_E": e0[b]["UB_E"], "UB_E_without_fold0": float(sum(ub[1:])), "fold0_share": ub[0] / e0[b]["UB_E"], "stop": e0[b]["stop"], "GE_pass": e0[b]["GE_pass"], "G0_pass": e0[b]["G0_pass"],
                     "coupling_true": e0[b]["coupling_true"], "frac_days_e_pos": e0[b]["frac_days_e_pos"],
                     "E1": {k: {"delta": v, "verdict": verdict(v, Y_DEV[b]), "delta_without_fold0": float(sum(e1[b]["per_fold"][k][1:]))} for k, v in e1[b]["delta"].items()},
                     "E1_nested": {k: v for k, v in e1[b].items() if k.startswith("nested")}}
        T["D"][b] = {"nested_delta": sp[b]["nested_delta_vs_ctrl"], "picks": sp[b]["picks"], "GD_same_source_max_abs": sp[b]["GD_same_source_max_abs"],
                     "best_mixed": max(((k, v) for k, v in sp[b]["table_delta_vs_ctrl"].items() if k.split("|")[0] != k.split("|")[1]), key=lambda kv: kv[1]),
                     "verdict": verdict(sp[b]["nested_delta_vs_ctrl"], Y_DEV[b])}
    # ---- upload-list odds (not an effectiveness claim): 28-day block deltas pooled over the independent day-sets
    for b in B:
        names = sorted({n for (run, bb), r in S.items() if bb == b for n in T["F_runs"][f"{run}|{b}"]["cells"]})
        for name in names:
            blocks = []
            for fam, runs in FAMILY_SETS.items():
                have = [T["F_runs"][f"{run}|{b}"]["cells"][name]["per_block"] for run in runs if name in T["F_runs"][f"{run}|{b}"]["cells"]]
                if have:
                    blocks += list(np.mean(have, 0))
            if len(blocks) >= 6:
                T["odds"][f"runs|{b}|{name}"] = odds(blocks, b, 1.0)
        for name in ("H:all_l100", "N:load_a0.5", "L:win", "A:grow_K15"):
            blocks = [x for kind in ("dev", "fwd") for x in T["I"][f"{kind}|{b}|x0.7|{name}"]["per_fold"]]
            T["odds"][f"x0.7_folds|{b}|{name}"] = odds(blocks, b, 0.7)
    # ---- pooled odds over every readable cell (identity scale), ONE value per 28-day dev block (n = 10): dev fold k, forward fold k and
    # the run blocks all test the same days of block k, so they are averaged (first within a source type, then across the source types
    # present) instead of being counted as separate blocks. Existing wrappers and the fine-tune take their fold readings from the
    # stored 170 / 180 raw files (same harness, same folds).
    r170 = {k: json.load(open(ROOT / f"results/170_online/raw_{k}.json")) for k in ("dev", "fwd")}
    r180 = {k: json.load(open(ROOT / f"results/180_rl/raw_{k}.json")) for k in ("dev", "fwd")}
    RUN_BLOCKS = {"REV": (0, 1, 2), "LONG3": (3, 4, 5), "STL": (6, 7, 8), "STALE4": (6, 7, 8), "STALE5": (6, 7, 8)}

    def stored_folds(raws, b, w):
        return {k: {int(f): v["cells"][f"identity|{b}|{w}"]["total"] - v["cells"][f"identity|{b}|W0"]["total"] for f, v in raws[k]["folds"].items()} for k in ("dev", "fwd")}

    def own_folds(b, w):
        return {k: {r["fold"]: r["cells"][w] - r["cells"]["W0"] for r in I if r["kind"] == k and r["battery"] == b and r["transform"] == "identity"} for k in ("dev", "fwd")}

    def by_day_block(b, name, folds):
        out = []
        for blk in range(10):
            src = [folds[k][blk] for k in ("dev", "fwd") if blk in folds[k]]
            rb = [T["F_runs"][f"{run}|{b}"]["cells"][name]["per_block"][bl.index(blk)] for run, bl in RUN_BLOCKS.items() if blk in bl and name in T["F_runs"][f"{run}|{b}"]["cells"]]
            if rb:
                src.append(float(np.mean(rb)))
            out.append(float(np.mean(src)))
        return out
    T["upload_list"] = {}; T["pooled_blocks"] = {}
    for b in B:
        pooled = {}
        for name, raws in (("W1:s0.25", r170), ("G2:hedge", r170), ("W3:h14", r170), ("R1:spo_lr1e-4", r180)):
            pooled[name] = by_day_block(b, name, stored_folds(raws, b, name))
        for name in ("H:all_l100", "N:load_a0.5", "L:win", "A:grow_K15"):
            pooled[name] = by_day_block(b, name, own_folds(b, name))
        for name, blocks in pooled.items():
            T["pooled_blocks"][f"{b}|{name}"] = blocks
            if max(abs(x) for x in blocks) > 1e-9:
                T["odds"][f"pooled|{b}|{name}"] = odds(blocks, b, 1.0)
        # deployable = closed-form wrappers; the fine-tune needs torch training inside the evaluator and is listed for reference only
        dep = {k: v for k, v in T["odds"].items() if k.startswith(f"pooled|{b}|") and k.split("|")[2] in DEPLOYABLE}
        mild = max(dep, key=lambda k: dep[k]["p_gt_0"]); aggr = max(dep, key=lambda k: dep[k]["p_gt_gap"])
        T["upload_list"][b] = {"mild": mild.split("|")[2], "mild_p_gt_0": dep[mild]["p_gt_0"], "aggressive": aggr.split("|")[2], "aggressive_p_gt_gap": dep[aggr]["p_gt_gap"],
                               "candidates": {k.split("|")[2]: {x: dep[k][x] for x in ("mean_test", "sd_test", "p_gt_0", "p_gt_gap", "pos", "n_blocks")} for k in dep},
                               "note": "selection rule for the upload list only; not an effectiveness claim"}
    chk = OUT / "raw_a15_scale_check.json"
    if chk.exists():                                        # packaging check of the analog member under its deploy condition (library at the training-data scale)
        rs = json.load(open(chk)); T["a15_scale_check"] = {}
        for b in B:
            for tn in ("x0.7", "identity"):
                sel = [r for r in rs if r["battery"] == b and r["transform"] == tn]
                T["a15_scale_check"][f"{b}|{tn}"] = {k: {"dev": float(sum(r[k] - r["W0"] for r in sel if r["kind"] == "dev")), "fwd": float(sum(r[k] - r["W0"] for r in sel if r["kind"] == "fwd")),
                                                         "pos": int(sum(r[k] > r["W0"] for r in sel)), "n": len(sel)} for k in ("A_fixed_library", "A_scaled_library", "W1", "G2")}
    (OUT / "table.json").write_text(json.dumps(T, indent=1, ensure_ascii=False))
    # ---- print
    print("gates", {k: v for k, v in T["gates"].items()})
    for k, v in T["S"].items():
        print(f"S {k:16s} W0 {v['W0']:8.0f} ({v['pct_of_oracle_W0']:.1f}%) C {v['C']:+5.0f} Y_S {v['Y_S']:5.1f} detectable {v['shift_detectable']} lobo {v['matched_lobo_minus_W0']}")
    for b in B:
        print(f"\nF on runs, {b}: " + " ".join(f"{run}(Y_S {T['S'][f'{run}|{b}']['Y_S']:.0f})" for run in ("REV", "STL", "STALE4", "STALE5", "LONG3")))
        names = list(T["F_runs"][f"STL|{b}"]["cells"])
        for n in names:
            row = [T["F_runs"][f"{run}|{b}"]["cells"].get(n) for run in ("REV", "STL", "STALE4", "STALE5", "LONG3")]
            o = T["odds"].get(f"runs|{b}|{n}")
            print(f"  {n:18s} " + " ".join(f"{r['delta']:+6.0f}{'*' if abs(r['delta']) >= T['S'][f'{run}|{b}']['Y_S'] else ' '}" if r else "     . " for r, run in zip(row, ("REV", "STL", "STALE4", "STALE5", "LONG3"))) +
                  (f"  | test mean {o['mean_test']:+5.0f} sd {o['sd_test']:4.0f} P>0 {o['p_gt_0']:.2f} P>G {o['p_gt_gap']:.2f} pos {o['pos']}/{o['n_blocks']}" if o else ""))
    print()
    for k, v in T["I"].items():
        print(f"I {k:36s} {v['delta']:+7.0f} (Y {v['Y']:.0f}) {v['verdict']} pos {v['pos']}/{v['n']}" + (f"  | P>0 {T['odds'][f'x0.7_folds|{k.split(chr(124))[1]}|{k.split(chr(124))[3]}']['p_gt_0']:.2f} P>G {T['odds'][f'x0.7_folds|{k.split(chr(124))[1]}|{k.split(chr(124))[3]}']['p_gt_gap']:.2f}" if k.startswith("dev") and "x0.7" in k else ""))
    for b in B:
        st = T["staleness"][b]; print(f"\nstaleness {b}: by age {dict((a, round(v)) for a, v in st['by_age_mean'].items())} n {st['by_age_n']} Y_block {st['Y_block']:.0f} total {st['total_all_cells']:+.0f} over {st['n_cells']} cells")
        e = T["E"][b]; print(f"E {b}: UB_E {e['UB_E']:.0f} (without fold 0: {e['UB_E_without_fold0']:.0f}, fold-0 share {e['fold0_share']:.2f}) nested {e['E1_nested']}")
        d = T["D"][b]; print(f"D {b}: nested {d['nested_delta']:+.0f} best mixed {d['best_mixed']}")
    for b in B:
        u = T["upload_list"][b]; print(f"\nupload list {b}: mild {u['mild']} (P>0 {u['mild_p_gt_0']:.2f}) aggressive {u['aggressive']} (P>G {u['aggressive_p_gt_gap']:.2f})")
        for k in ("W1:s0.25", "G2:hedge", "W3:h14", "R1:spo_lr1e-4", "H:all_l100", "N:load_a0.5", "L:win", "A:grow_K15"):
            o = T["odds"].get(f"pooled|{b}|{k}")
            if o:
                print(f"  pooled {k:14s} mean {o['mean_test']:+5.0f} sd {o['sd_test']:4.0f} P>0 {o['p_gt_0']:.2f} P>G {o['p_gt_gap']:.2f} pos {o['pos']}/{o['n_blocks']}")


if __name__ == "__main__":
    main()
