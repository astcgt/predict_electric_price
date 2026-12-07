"""090 nested-dev scoring (CPU, seconds). Writes/updates results/90_rounds.json.

Pool = every stored dev config with complete 10-fold results (seed-mean per fold). Nested procedure (prereg 090): for each
dev fold j choose, among the pool, the config with the highest seed-mean total over the OTHER nine folds; score it on fold j;
sum over the ten folds = nested total. Definitions written down before any round-1 result was scored in full:
  * Y_round(b)            = max(100, 2 x median over the round's configs of |seed0 total - seed1 total|)
  * candidate gain        = nested({incumbent, candidate}) - incumbent raw total   (prereg wording: 相對現任，同一套巢狀程序)
  * candidate 有效        = candidate gain >= Y_round
  * round (pool) gain     = nested(old pool U round pool) - nested(old pool)   (reported alongside; 'round effective' if >= Y_round)
  * 99% reached           = nested(old U all rounds so far) >= 0.99 x dev oracle, per battery
Incumbents: lossless 21_s2b/tl_spo_a0, lossy 21_s2b/tl_spo_a0.5. Configs with a single battery (S3 policies) enter only that
battery's pool. Entries whose name ends in '+ens' are not candidates (the pool is seed-mean level; ensembles are reported apart).
usage: python scripts/90_nested_score.py --round R1 [--round R2 ...]
"""
from __future__ import annotations
import argparse, glob, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/90_rounds.json"
B = ("lossless", "lossy")
OLD_EXPS = ("10_s1", "11_s1b", "12_s1c", "20_s2", "21_s2b", "30_s3", "31_s3b", "40_s4", "50_s5")
ROUNDS = {"R1": ("90c_hpsearch", "90d_moe", "90e_embed", "90g_lit"),
          "R2": ("90f_rl", "90h_combo", "90i_cnn"),
          "R3": ("90r3_refine",)}
INCUMBENT = {"lossless": "21_s2b/tl_spo_a0", "lossy": "21_s2b/tl_spo_a0.5"}
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
ORACLE = {b: sum(HEAD[f"{b}|dev_fold_{i}"]["oracle_full"] for i in range(10)) for b in B}


def load_pool(exps):
    """name -> {b: {"folds": [10 seed-mean values], "seeds": {s: total}, "n_seeds": k}} for complete configs."""
    pool = {}
    for exp in exps:
        entries = [json.load(open(f)) for f in sorted(glob.glob(str(ROOT / "results" / exp / "*" / "summary.json")))]
        tpath = ROOT / "results" / exp / "table.json"          # CPU experiments (90h) write one table instead of per-run dirs
        if tpath.exists():
            entries += [{"name": n, "folds": v["folds"]} for n, v in json.load(open(tpath))["table"].items()]
        for s in entries:
            if not s.get("folds"):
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
            if rec and not s["name"].startswith("ctrl:"):
                pool[name] = rec
    return pool


def nested(table):
    """table: name -> 10 fold values. Returns (total, picks)."""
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
        diffs = [abs(r[b]["seeds"]["0"] - r[b]["seeds"]["1"]) for r in rpool.values() if b in r and {"0", "1"} <= set(r[b]["seeds"])]
        Y = max(100.0, 2 * float(np.median(diffs))) if diffs else 100.0
        out["Y_round"][b] = {"value": round(Y, 1), "median_seed_absdiff": round(float(np.median(diffs)), 1) if diffs else None, "n_with_2_seeds": len(diffs)}
        cands = {}
        for n, vals in T_r.items():
            raw = float(sum(vals))
            pair_total, pair_picks = nested({inc: T_old[inc], n: vals})
            cands[n] = {"raw_total": round(raw), "gain_raw": round(raw - inc_raw), "gain_nested_pair": round(pair_total - inc_raw),
                        "picked_in_folds": sum(p == n for p in pair_picks), "n_seeds": rpool[n][b]["n_seeds"],
                        "seed_absdiff": round(abs(rpool[n][b]["seeds"]["0"] - rpool[n][b]["seeds"]["1"]), 1) if {"0", "1"} <= set(rpool[n][b]["seeds"]) else None,
                        "effective": bool(pair_total - inc_raw >= Y), "pct_oracle_raw": round(100 * raw / ORACLE[b], 2)}
        old_total, old_picks = nested(T_old)
        prev_total, _ = nested(T_prev)
        all_total, all_picks = nested({**T_prev, **T_r})
        best_raw = max(T_r, key=lambda n: sum(T_r[n])) if T_r else None
        out["batteries"][b] = {
            "incumbent": inc, "incumbent_raw": round(inc_raw), "oracle": round(ORACLE[b]), "target_99": round(0.99 * ORACLE[b]),
            "nested_old_pool": round(old_total), "nested_old_pool_picks": old_picks, "n_old": len(T_old),
            "nested_before_round": round(prev_total), "nested_after_round": round(all_total), "round_pool_gain": round(all_total - prev_total),
            "round_effective": bool(all_total - prev_total >= Y), "picks_after_round": all_picks,
            "pct_oracle_nested_after": round(100 * all_total / ORACLE[b], 2), "distance_to_99": round(0.99 * ORACLE[b] - all_total),
            "reached_99": bool(all_total >= 0.99 * ORACLE[b]),
            "sanity_nested_le_rawbest_old": bool(old_total <= max(sum(v) for v in T_old.values()) + 1e-6),
            "best_raw_candidate": best_raw, "best_raw_total": round(sum(T_r[best_raw])) if best_raw else None,
            "n_effective": sum(c["effective"] for c in cands.values()),
            "effective": sorted([n for n, c in cands.items() if c["effective"]], key=lambda n: -cands[n]["gain_nested_pair"]),
            "top10_raw": sorted(cands, key=lambda n: -cands[n]["raw_total"])[:10], "candidates": cands}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--round", action="append", required=True); a = ap.parse_args()
    rounds = json.load(open(OUT)) if OUT.exists() else {"oracle_dev": {b: round(ORACLE[b]) for b in B}, "rounds": {}}
    old = load_pool(OLD_EXPS)
    order = [r for r in ("R1", "R2", "R3") if r in a.round]
    for r in order:
        done = [q for q in ("R1", "R2", "R3") if q < r]
        rounds["rounds"][r] = score_round(r, old, done)
        res = rounds["rounds"][r]
        print(f"== {r}: {res['n_configs']} configs")
        for b in B:
            x = res["batteries"][b]
            print(f"  {b}: Y={res['Y_round'][b]['value']} incumbent {x['incumbent_raw']} | nested old {x['nested_old_pool']} -> after round {x['nested_after_round']} "
                  f"(gain {x['round_pool_gain']}, {x['pct_oracle_nested_after']}% oracle, {x['distance_to_99']} to 99%) | effective {x['n_effective']}: {x['effective'][:5]} | best raw {x['best_raw_candidate']} {x['best_raw_total']}")
    # stopping rule bookkeeping: two consecutive rounds without any effective candidate (either battery) -> stop
    seq = [any(rounds["rounds"][r]["batteries"][b]["n_effective"] > 0 for b in B) for r in ("R1", "R2", "R3") if r in rounds["rounds"]]
    rounds["stop"] = {"rounds_scored": len(seq), "effective_by_round": seq,
                      "two_futile_in_a_row": any(not seq[i] and not seq[i + 1] for i in range(len(seq) - 1)),
                      "reached_99": {b: any(rounds["rounds"][r]["batteries"][b]["reached_99"] for r in rounds["rounds"]) for b in B}}
    OUT.write_text(json.dumps(rounds, indent=1)); print("->", OUT, rounds["stop"])


if __name__ == "__main__":
    main()
