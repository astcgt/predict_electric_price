"""110 round 2 (prereg results/110_SUPPLY_CONFIDENCE_PREREGISTRATION.md): "combine with everything".
  N-swap : the incumbent blend with one neural member replaced by its __sc version (same weights), and all of them at once.
  Caruana: greedy forward ensemble selection with replacement (8 steps, weights in 1/8, start empty) over the member pool
           S = {tlspo, cbest, ebest, tf03, mean7, daytype, 8 supply members, 4 __sc members, 3 R2 price-augmented members};
           NESTED: for outer fold k the weights are chosen on the other nine folds' rollout revenue (seed ensemble forecasts) and scored
           on fold k (seed 0 / 1 / ens), so the 10-fold total is itself a nested score. 'all' = the same procedure on all ten folds
           (deployment weights). caruana_noR2 = same without the R2 members.
Control: ctrl:incumbent through the same code (must reproduce the 90r3 /ens table). Writes results/110_combo/table.json (+ caruana.json).
usage: python scripts/110_combo.py [--procs 12]
"""
from __future__ import annotations
import argparse, glob, json, re, site, sys, time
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
from bess.supply import VARIANTS, supply_forecast
OUT = ROOT / "results/110_combo"
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
SC = {"dfl_44": "110_sc/dfl_44__sc", "e5fourier_dfl": "110_sc/e5fourier_dfl__sc", "e1full_mse": "110_sc/e1full_mse__sc", "tl_spo_a0.5": "110_sc/tl_spo_a0.5__sc"}
R2 = ("100_robust/dfl_44__r2_aug", "100_robust/e5fourier_dfl__r2_aug", "100_robust/e1full_mse__r2_aug")
STEPS = 8
_G = {}


def rdir(full):
    exp, name = full.split("/", 1)
    hits = [p for p in glob.glob(str(ROOT / "results" / exp / f"{name}_*")) if re.search(rf"/{re.escape(name)}_[0-9a-f]{{8}}$", p)]
    assert len(hits) == 1, (full, hits)
    return Path(hits[0])


def load_runs(names):
    out = {}
    for n in names:
        d = rdir(n)
        out[n] = {sv: np.concatenate([np.mean([np.load(d / f"dev_fold_{i}_seed{s}_pred.npy") for s in SV[sv]], 0) for i in range(10)]) for sv in SV}
        out[n] = {sv: (v[:, 0, :, 0] if v.ndim == 4 else v) for sv, v in out[n].items()}
    return out


def init():
    if _G:
        return
    market = load_market(); folds = cv_folds(); blend = Blend(market, folds)
    mem = json.load(open(ROOT / "results/90h_combo/table.json"))["members"]
    M = {n: np.stack([supply_forecast(o, **kw) for o in blend.obs]) for n, kw in VARIANTS.items()}
    V = load_runs(list(SC.values()) + list(R2))
    _G.update(market=market, folds=folds, blend=blend, mem=mem, M=M, V=V)


def pool_names(b, with_r2=True):
    names = ["tlspo", "cbest", "ebest", "tf03", "mean7", "daytype"] + list(VARIANTS) + list(SC.values())
    return names + (list(R2) if with_r2 else [])


def member_pred(name, b, sv):
    blend = _G["blend"]
    if name in ("mean7", "daytype"):
        return blend.oof.anch[name]
    if name in VARIANTS:
        return _G["M"][name]
    if name in _G["V"]:
        return _G["V"][name][sv]
    return blend.oof.pred(name, b, sv)


def blend_pred(b, sv, swap=None):
    blend, mem = _G["blend"], _G["mem"]; spec = blend.specs[b]["spec"]; P = np.zeros((len(blend.days), 24)); used = False
    for part, w in zip(spec["parts"], spec["weights"]):
        if part["type"] == "anchor":
            P += w * blend.oof.anch[part["kind"]]; continue
        bb = mem[part["name"]][b].split("/")[1]
        if swap is not None and bb in SC and (swap == "all" or swap == bb):
            P += w * _G["V"][SC[bb]][sv]; used = True
        else:
            P += w * blend.oof.pred(part["name"], b, sv)
    return P, used


def rollout(b, P, i):
    init(); market, blend = _G["market"], _G["blend"]; eta = eta_of(b)
    def day_fn(o):
        r = solve_exact(P[blend.row(o)], o["initial_energy"], b, terminal_value=0.0, time_limit=20.0)
        a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
        return project(a, o["initial_energy"], eta)
    return rollout_custom(market, _G["folds"][i][1], b, day_fn)["total"]


def task_weights(args):
    b, names, counts, i, sv = args; init()
    t = sum(counts); P = sum(c * member_pred(n, b, sv) for n, c in zip(names, counts) if c) / t
    return args, rollout(b, P, i)


def task_simple(args):
    kind, b, sv, i = args; init()
    if kind == "ctrl:incumbent":
        P, _ = blend_pred(b, sv)
    else:
        P, used = blend_pred(b, sv, swap=kind.split(":", 1)[1])
        if not used:
            return args, None
    return args, rollout(b, P, i)


def caruana(pool, b, names, label):
    """Lockstep nested Caruana. Returns per-outer-fold counts, 'all' counts, the per-step log, and the evaluation cache."""
    states = {k: [0] * len(names) for k in list(range(10)) + ["all"]}; cache = {}; log = []
    for step in range(STEPS):
        need = set()
        for c in states.values():
            for m in range(len(names)):
                w = list(c); w[m] += 1; need.add(tuple(w))
        todo = [(b, tuple(names), w, i, "ens") for w in need for i in range(10) if (w, i) not in cache]
        for args, tot in pool.imap_unordered(task_weights, todo, chunksize=4):
            cache[(args[2], args[3])] = tot
        for k, c in states.items():
            train = [i for i in range(10) if i != k]
            best, best_v = None, -np.inf
            for m in range(len(names)):
                w = list(c); w[m] += 1; v = sum(cache[(tuple(w), i)] for i in train)
                if v > best_v + 1e-9:
                    best, best_v = m, v
            c[best] += 1
        log.append({"step": step + 1, "n_evals": len(todo), "all": {names[m]: c for m, c in enumerate(states["all"]) if c}})
        print(f"[{label} {b}] step {step + 1}: {len(todo)} rollouts; all-fold weights {log[-1]['all']}", flush=True)
    return states, log


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=12); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); table = {}; extra = {"caruana": {}}; t0 = time.time()
    with Pool(a.procs, initializer=init) as pool:
        simple = [(k, b, sv, i) for k in ["ctrl:incumbent", "swap:all"] + [f"swap:{bb}" for bb in SC] for b in B for sv in SV for i in range(10)]
        for (k, b, sv, i), tot in pool.imap_unordered(task_simple, simple, chunksize=4):
            if tot is not None:
                table.setdefault(k, {"folds": {}})["folds"].setdefault(f"dev_fold_{i}/{sv}", {})[b] = tot
        print(f"simple rows done in {time.time() - t0:.0f}s", flush=True)
        for label, with_r2 in (("caruana", True), ("caruana_noR2", False)):
            extra["caruana"][label] = {}
            for b in B:
                names = pool_names(b, with_r2)
                states, log = caruana(pool, b, names, label)
                todo = [(b, tuple(names), tuple(states[k]), k, sv) for k in range(10) for sv in SV]
                for args, tot in pool.imap_unordered(task_weights, todo):
                    table.setdefault(label, {"folds": {}})["folds"].setdefault(f"dev_fold_{args[3]}/{args[4]}", {})[b] = tot
                extra["caruana"][label][b] = {"names": names, "outer_fold_weights": {str(k): {names[m]: c / STEPS for m, c in enumerate(states[k]) if c} for k in range(10)},
                                              "all_fold_weights": {names[m]: c / STEPS for m, c in enumerate(states["all"]) if c}, "log": log}
    inc = incumbent_fold_totals()
    d_inc = max(abs(table["ctrl:incumbent"]["folds"][f"dev_fold_{i}/ens"][b] - inc[b][f"dev_fold_{i}/ens"]) for i in range(10) for b in B)
    over = [(n, k, b) for n in table for k, v in table[n]["folds"].items() for b in B if b in v and v[b] > HEAD[f"{b}|{k.split('/')[0]}"]["oracle_full"] + 0.01]
    gates = {"ctrl_repro": d_inc <= 0.01, "oracle_ge_all": not over, "nested_by_construction": True,
             "complete": all(len(v["folds"]) >= 30 for n, v in table.items() if not n.startswith("swap:"))}
    write_table(OUT, table, gates, {"ctrl_max_abs_diff": d_inc, "control_names": ["ctrl:incumbent"], "over_oracle": over[:10],
                                    "note": "caruana rows are nested by construction (weights chosen without the scored fold)"})
    (OUT / "caruana.json").write_text(json.dumps(extra, indent=1))
    ref = {b: sum(inc[b][f"dev_fold_{i}/ens"] for i in range(10)) for b in B}
    print(f"ctrl max|diff| {d_inc:.3g}; gates {gates}; {time.time() - t0:.0f}s")
    for n in table:
        print(f"  {n:<22}", {b: f"{sum(table[n]['folds'][f'dev_fold_{i}/ens'][b] for i in range(10)):.0f} ({sum(table[n]['folds'][f'dev_fold_{i}/ens'][b] for i in range(10)) - ref[b]:+.0f})"
                             for b in B if all(f'dev_fold_{i}/ens' in table[n]['folds'] and b in table[n]['folds'][f'dev_fold_{i}/ens'] for i in range(10))})


if __name__ == "__main__":
    main()
