"""100 round-2 combinations (prereg + amendment 2, item 2): the incumbent blends with one member swapped for a phase-3 single-model
variant (same weights), and 2-way prediction blends (step 0.25) between the incumbent blend and a backbone-effective variant.
Candidates: variants listed as effective_vs_backbone in results/100_rounds.json (round P3R1) [swap where the backbone is a member of
that battery's blend, plus 2-way mixes], and the three R2 price-augmentation members [swap only]. Control: the unswapped incumbent
recomputed through the same code must reproduce the 90r3 /ens table (<= $0.01). Scheduler = bess.cv.pto_scheduler's solve_exact call.
Writes results/100_combo/table.json (+ DONE when gates pass).
usage: python scripts/100_combo.py [--procs 10]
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
OUT = ROOT / "results/100_combo"
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
R2 = ("100_robust/dfl_44__r2_aug", "100_robust/e5fourier_dfl__r2_aug", "100_robust/e1full_mse__r2_aug")
MIX = (0.25, 0.5, 0.75)
_G = {}


def rdir(full):
    exp, name = full.split("/", 1)
    hits = [p for p in glob.glob(str(ROOT / "results" / exp / f"{name}_*")) if re.search(rf"/{re.escape(name)}_[0-9a-f]{{8}}$", p)]
    assert len(hits) == 1, (full, hits)
    return Path(hits[0])


def candidates():
    R = json.load(open(ROOT / "results/100_rounds.json"))["rounds"]["P3R1"]["batteries"]
    eff = sorted({n for b in B for n in R[b]["effective_vs_backbone"]})
    return eff, [n for n in R2 if n not in eff]


def init():
    market = load_market(); folds = cv_folds(); blend = Blend(market, folds)
    mem = json.load(open(ROOT / "results/90h_combo/table.json"))["members"]
    eff, r2 = candidates(); names = eff + r2
    V = {}
    for n in names:
        d = rdir(n)
        V[n] = {sv: np.concatenate([np.mean([np.load(d / f"dev_fold_{i}_seed{s}_pred.npy") for s in SV[sv]], 0) for i in range(10)]) for sv in SV}
    _G.update(market=market, folds=folds, blend=blend, mem=mem, eff=eff, r2=r2, V=V)


def blend_pred(b, sv, swap=None):
    """Incumbent blend forecast (282,24); swap = (backbone_short, variant_name) replaces that member's forecast."""
    blend, mem, V = _G["blend"], _G["mem"], _G["V"]; spec = blend.specs[b]["spec"]; P = np.zeros((len(blend.days), 24)); used = False
    for part, w in zip(spec["parts"], spec["weights"]):
        if part["type"] == "anchor":
            P += w * blend.oof.anch[part["kind"]]
        else:
            member = mem[part["name"]][b].split("/")[1]
            if swap and member == swap[0]:
                P += w * V[swap[1]][sv]; used = True
            else:
                P += w * blend.oof.pred(part["name"], b, sv)
    return P, used


def run_fold(i):
    init(); market, folds, blend = _G["market"], _G["folds"], _G["blend"]; te = folds[i][1]; res = {}; t0 = time.time()
    def rollout(b, P):
        eta = eta_of(b)
        def day_fn(o):
            r = solve_exact(P[blend.row(o)], o["initial_energy"], b, terminal_value=0.0, time_limit=20.0)
            a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
            return project(a, o["initial_energy"], eta)
        return rollout_custom(market, te, b, day_fn)["total"]
    for b in B:
        for sv in SV:
            P_inc, _ = blend_pred(b, sv); res[f"ctrl:incumbent|{b}|{sv}"] = rollout(b, P_inc)
            for n in _G["eff"] + _G["r2"]:
                short = n.split("/", 1)[1]; bb = short.split("__")[0]
                P_sw, used = blend_pred(b, sv, (bb, n))
                if used:
                    res[f"swap:{short}|{b}|{sv}"] = rollout(b, P_sw)
                if n in _G["eff"]:
                    for lam in MIX:
                        res[f"mix{lam:g}:{short}|{b}|{sv}"] = rollout(b, (1 - lam) * P_inc + lam * _G["V"][n][sv])
    print(f"[fold {i}] {len(res)} rollouts in {time.time() - t0:.0f}s", flush=True)
    return i, res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=10); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); parts = OUT / "parts"; parts.mkdir(exist_ok=True)
    eff, r2 = candidates(); print("effective-vs-backbone candidates:", eff, "| R2 swap-only:", r2, flush=True)
    todo = [i for i in range(10) if not (parts / f"fold_{i}.json").exists()]
    with Pool(min(a.procs, max(1, len(todo)))) as pool:
        for i, res in pool.imap_unordered(run_fold, todo):
            (parts / f"fold_{i}.json").write_text(json.dumps(res))
    table = {}; allres = {i: json.load(open(parts / f"fold_{i}.json")) for i in range(10) if (parts / f"fold_{i}.json").exists()}
    for i, res in allres.items():
        for key, tot in res.items():
            name, b, sv = key.split("|"); table.setdefault(name, {"folds": {}})["folds"].setdefault(f"dev_fold_{i}/{sv}", {})[b] = tot
    inc = incumbent_fold_totals()
    ens = [abs(table["ctrl:incumbent"]["folds"][f"dev_fold_{i}/ens"][b] - inc[b][f"dev_fold_{i}/ens"]) for i in allres for b in B]
    allc = [abs(table["ctrl:incumbent"]["folds"][k][b] - inc[b][k]) for k in table["ctrl:incumbent"]["folds"] for b in B]
    over = [(n, k, b) for n in table for k, v in table[n]["folds"].items() for b in B if b in v and v[b] > HEAD[f"{b}|{k.split('/')[0]}"]["oracle_full"] + 0.01]
    gates = {"ctrl_repro": bool(ens) and max(ens) <= 0.01, "complete": len(allres) == 10, "oracle_ge_all": not over}
    rec = write_table(OUT, table, gates, {"ctrl_max_abs_diff": max(ens) if ens else None, "ctrl_max_abs_diff_all_cells": max(allc) if allc else None,
                                          "candidates_effective_vs_backbone": eff, "r2_swap_only": r2, "control_names": ["ctrl:incumbent"], "over_oracle": over[:10]})
    tot = {n: {b: sum(v[b] for k, v in table[n]["folds"].items() if k.endswith("/ens") and b in v) for b in B} for n in table}; base = tot["ctrl:incumbent"]
    print(f"ctrl max|diff| /ens {rec['ctrl_max_abs_diff']} (all cells {rec['ctrl_max_abs_diff_all_cells']}): {'PASS' if gates['ctrl_repro'] else 'FAIL'}")
    for n in sorted(tot, key=lambda n: -sum(tot[n][b] - base[b] for b in B if tot[n][b])):
        print(f"  {n:<40}", {b: f"{tot[n][b]:.0f} ({tot[n][b] - base[b]:+.0f})" for b in B if tot[n][b]})


if __name__ == "__main__":
    main()
