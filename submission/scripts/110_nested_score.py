"""110 (phase 4) nested-dev scoring, copied from scripts/100_nested_score.py (prereg results/110_SUPPLY_CONFIDENCE_PREREGISTRATION.md).
Old pool = 090 OLD_EXPS + the six 100 experiments; rounds P4R1 (110_supply, 110_mb, 110_conf, 110_sc) and P4R2 (110_combo).
Single-model readings: M members (sc_*) vs ctrl:mean7 of 110_supply; N variants (<bb>__sc) vs their stored backbone.
Writes/updates results/110_rounds.json. Original 100 docstring follows. Same procedure as scripts/90_nested_score.py
(prereg 090 definitions), with the phase-3 settings fixed in results/100_TERMINAL_ROBUST_RETRAIN_PREREGISTRATION.md:
  * incumbent = the 090 shipped blends (90r3_refine table rows; seed-mean of /0 and /1 = 90,424 / 81,241)
  * old pool  = every stored dev config of phases 1-2 (090's OLD_EXPS + the 090 experiments incl. 90r3_refine)
  * rounds    = P3R1 (T, R1, R2, P, H) and P3R2 (D, combinations); candidate 有效 = nested({inc, cand}) - inc_raw >= Y_round
  * excluded from candidate pools: control rows (names listed in a table's control_names or starting with T0/R0/ctrl), T2 upper
    bounds (G4), '+ens' rows; D2 rows are scored but flagged not_submittable (daily 30 s CPU limit, prereg).
usage: python scripts/100_nested_score.py --round P3R1 [--round P3R2]
"""
from __future__ import annotations
import argparse, glob, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/110_rounds.json"
B = ("lossless", "lossy")
OLD_EXPS = ("10_s1", "11_s1b", "12_s1c", "20_s2", "21_s2b", "30_s3", "31_s3b", "40_s4", "50_s5",
            "90c_hpsearch", "90d_moe", "90e_embed", "90g_lit", "90f_rl", "90h_combo", "90i_cnn", "90r3_refine",
            "100_terminal", "100_robust", "100_prep", "100_head", "100_retrain", "100_combo")
ROUNDS = {"P4R1": ("110_supply", "110_mb", "110_conf", "110_sc"),
          "P4R2": ("110_combo",)}
INCUMBENT = {"lossless": "90r3_refine/r3h3:cbest+ebest+daytype:0.375_0.5_0.125",
             "lossy": "90r3_refine/r3h4:tlspo+cbest+ebest+daytype:0.125_0.25_0.375_0.25"}
NOT_SUBMITTABLE_PREFIX = ("100_retrain/D2:",)
# amendment 2 item 1: single-model variants (name "<backbone>__<variant>") are also read against their own backbone
BACKBONE = {"tf_03": "10_s1/tf_03", "dfl_44": "90c_hpsearch/dfl_44", "e1full_mse": "90e_embed/e1full_mse", "e5fourier_dfl": "90e_embed/e5fourier_dfl",
            "tl_spo_a0.5": "21_s2b/tl_spo_a0.5"}
MEAN7 = "110_supply/ctrl:mean7"


def backbone_of(name):
    short = name.split("/", 1)[1]
    if name.startswith("110_supply/sc_"):
        return MEAN7
    return BACKBONE.get(short.split("__")[0]) if "__" in short else None


def mean7_table():
    T = json.load(open(ROOT / "results/110_supply/table.json"))["table"]["ctrl:mean7"]["folds"]
    return {b: [float(T[f"dev_fold_{i}/ens"][b]) for i in range(10)] for b in B}
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
ORACLE = {b: sum(HEAD[f"{b}|dev_fold_{i}"]["oracle_full"] for i in range(10)) for b in B}


def is_control(exp, name, tab_meta):
    if name in set(tab_meta.get("control_names", [])) or name in set(tab_meta.get("upper_bound_names", [])):
        return True
    return name.startswith(("ctrl:", "T0", "R0", "T2:")) or ":ctrl" in name or name.endswith("_static")


def load_pool(exps):
    """name -> {b: {"folds": [10 seed-mean values], "seeds": {s: total}, "n_seeds": k}} for complete configs."""
    pool = {}
    for exp in exps:
        entries = [(json.load(open(f)), {}) for f in sorted(glob.glob(str(ROOT / "results" / exp / "*" / "summary.json")))]
        tpath = ROOT / "results" / exp / "table.json"          # CPU experiments write one table instead of per-run dirs
        if tpath.exists():
            T = json.load(open(tpath)); meta = {k: v for k, v in T.items() if k != "table"}
            entries += [({"name": n, "folds": v["folds"]}, meta) for n, v in T["table"].items()]
        for s, meta in entries:
            if not s.get("folds") or is_control(exp, s["name"], meta):
                continue
            name = f"{exp}/{s['name']}"
            rec = {}
            for b in B:
                per_seed = {}
                for key, r in s["folds"].items():
                    fname, sd = key.split("/")
                    if sd == "ens" or b not in r or not fname.startswith("dev_fold_"):
                        continue
                    per_seed.setdefault(sd, {})[int(fname.split("_")[-1])] = float(r[b])
                per_seed = {sd: v for sd, v in per_seed.items() if len(v) == 10}
                if not per_seed:
                    continue
                M = np.array([[per_seed[sd][i] for i in range(10)] for sd in sorted(per_seed)])
                rec[b] = {"folds": M.mean(0).tolist(), "seeds": {sd: float(sum(per_seed[sd].values())) for sd in sorted(per_seed)},
                          "n_seeds": len(per_seed)}
            if rec:
                pool[name] = rec
    return pool


def nested(table):
    names = list(table); M = np.array([table[n] for n in names])
    picks, total = [], 0.0
    for j in range(10):
        others = M.sum(1) - M[:, j]
        k = int(np.argmax(others)); picks.append(names[k]); total += float(M[k, j])
    return total, picks


def tab(pool, b):
    return {n: r[b]["folds"] for n, r in pool.items() if b in r}


def score_round(rname, old, rounds_done):
    rpool = load_pool(ROUNDS[rname])
    prev = dict(old)
    for r in rounds_done:
        prev.update(load_pool(ROUNDS[r]))
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "exps": list(ROUNDS[rname]), "n_configs": len(rpool), "Y_round": {}, "batteries": {}}
    for b in B:
        T_old, T_prev, T_r = tab(old, b), tab(prev, b), tab(rpool, b)
        inc = INCUMBENT[b]; inc_raw = float(sum(T_old[inc]))
        diffs = [abs(r[b]["seeds"]["0"] - r[b]["seeds"]["1"]) for nm, r in rpool.items() if b in r and {"0", "1"} <= set(r[b]["seeds"])
                 and not nm.startswith("110_supply/")]                     # prereg V2: deterministic M members do not enter the seed-noise median
        Y = max(100.0, 2 * float(np.median(diffs))) if diffs else 100.0
        out["Y_round"][b] = {"value": round(Y, 1), "median_seed_absdiff": round(float(np.median(diffs)), 1) if diffs else None, "n_with_2_seeds": len(diffs)}
        cands = {}
        for n, vals in T_r.items():
            raw = float(sum(vals))
            pair_total, pair_picks = nested({inc: T_old[inc], n: vals})
            cands[n] = {"raw_total": round(raw), "gain_raw": round(raw - inc_raw), "gain_nested_pair": round(pair_total - inc_raw),
                        "picked_in_folds": sum(p == n for p in pair_picks), "n_seeds": rpool[n][b]["n_seeds"],
                        "seed_absdiff": round(abs(rpool[n][b]["seeds"]["0"] - rpool[n][b]["seeds"]["1"]), 1) if {"0", "1"} <= set(rpool[n][b]["seeds"]) else None,
                        "effective": bool(pair_total - inc_raw >= Y), "pct_oracle_raw": round(100 * raw / ORACLE[b], 2),
                        "not_submittable": n.startswith(NOT_SUBMITTABLE_PREFIX)}
            bb = backbone_of(n)
            T_bb = {**T_old, MEAN7: mean7_table()[b]} if bb == MEAN7 else T_old     # mean7 is a reference only, never added to the pool
            if bb and bb in T_bb:
                bb_raw = float(sum(T_bb[bb])); bb_pair, bb_picks = nested({bb: T_bb[bb], n: vals})
                cands[n].update({"backbone": bb, "backbone_raw": round(bb_raw), "gain_raw_vs_backbone": round(raw - bb_raw),
                                 "gain_nested_pair_vs_backbone": round(bb_pair - bb_raw), "picked_vs_backbone_in_folds": sum(p == n for p in bb_picks),
                                 "effective_vs_backbone": bool(bb_pair - bb_raw >= Y)})
        old_total, old_picks = nested(T_old)
        prev_total, _ = nested(T_prev)
        all_total, all_picks = nested({**T_prev, **T_r})
        best_raw = max(T_r, key=lambda n: sum(T_r[n])) if T_r else None
        eff = sorted([n for n, c in cands.items() if c["effective"]], key=lambda n: -cands[n]["gain_nested_pair"])
        out["batteries"][b] = {
            "incumbent": inc, "incumbent_raw": round(inc_raw), "oracle": round(ORACLE[b]), "target_99": round(0.99 * ORACLE[b]),
            "nested_old_pool": round(old_total), "nested_old_pool_picks": old_picks, "n_old": len(T_old),
            "nested_before_round": round(prev_total), "nested_after_round": round(all_total), "round_pool_gain": round(all_total - prev_total),
            "round_effective": bool(all_total - prev_total >= Y), "picks_after_round": all_picks,
            "pct_oracle_nested_after": round(100 * all_total / ORACLE[b], 2), "distance_to_99": round(0.99 * ORACLE[b] - all_total),
            "reached_99": bool(all_total >= 0.99 * ORACLE[b]),
            "sanity_nested_le_rawbest_old": bool(old_total <= max(sum(v) for v in T_old.values()) + 1e-6),
            "best_raw_candidate": best_raw, "best_raw_total": round(sum(T_r[best_raw])) if best_raw else None,
            "n_effective": len(eff), "effective": eff, "effective_submittable": [n for n in eff if not cands[n]["not_submittable"]],
            "effective_vs_backbone": sorted([n for n, c in cands.items() if c.get("effective_vs_backbone")], key=lambda n: -cands[n]["gain_nested_pair_vs_backbone"]),
            "best_vs_backbone": sorted([n for n in cands if "gain_nested_pair_vs_backbone" in cands[n]], key=lambda n: -cands[n]["gain_nested_pair_vs_backbone"])[:8],
            "top10_raw": sorted(cands, key=lambda n: -cands[n]["raw_total"])[:10], "candidates": cands}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--round", action="append", required=True); a = ap.parse_args()
    rounds = json.load(open(OUT)) if OUT.exists() else {"oracle_dev": {b: round(ORACLE[b]) for b in B}, "incumbent": INCUMBENT, "rounds": {}}
    old = load_pool(OLD_EXPS)
    for b in B:
        assert INCUMBENT[b] in tab(old, b), INCUMBENT[b]
    order = [r for r in ROUNDS if r in a.round]
    for r in order:
        done = [q for q in ROUNDS if q < r]
        rounds["rounds"][r] = score_round(r, old, done)
        res = rounds["rounds"][r]
        print(f"== {r}: {res['n_configs']} configs")
        for b in B:
            x = res["batteries"][b]
            print(f"  {b}: Y={res['Y_round'][b]['value']} incumbent {x['incumbent_raw']} | nested old {x['nested_old_pool']} -> after round {x['nested_after_round']} "
                  f"(gain {x['round_pool_gain']}, {x['pct_oracle_nested_after']}% oracle, {x['distance_to_99']} to 99%) | effective {x['n_effective']}: {x['effective'][:6]} | best raw {x['best_raw_candidate']} {x['best_raw_total']}")
            print(f"    vs own backbone: effective {len(x['effective_vs_backbone'])}: {x['effective_vs_backbone'][:6]}; best: " +
                  ", ".join(f"{n.split('/')[1]} {x['candidates'][n]['gain_nested_pair_vs_backbone']:+d}" for n in x['best_vs_backbone'][:5]))
    seq = [any(rounds["rounds"][r]["batteries"][b]["n_effective"] > 0 for b in B) for r in ROUNDS if r in rounds["rounds"]]
    rounds["stop"] = {"rounds_scored": len(seq), "effective_by_round": seq,
                      "two_futile_in_a_row": any(not seq[i] and not seq[i + 1] for i in range(len(seq) - 1)),
                      "reached_99": {b: any(rounds["rounds"][r]["batteries"][b]["reached_99"] for r in rounds["rounds"]) for b in B}}
    OUT.write_text(json.dumps(rounds, indent=1)); print("->", OUT, rounds["stop"])


if __name__ == "__main__":
    main()
