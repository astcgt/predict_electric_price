"""120 forward-chaining readout of the price-augmentation (R2) blend (prereg results/120_R2_FORWARD_PREREGISTRATION.md).
Same 7 forward folds, scheduler and anchors as scripts/100_forward.py (its Fwd class is reused unchanged). The R2 blend = the incumbent
weights with dfl_44 / e5fourier_dfl / e1full_mse replaced by their __r2_aug forward runs (results/120_r2_forward); lossy tl_spo_a0.5
stays the original. Gates: G1 incumbent /ens reproduces 100's forward totals and every original member reproduces its stored summary;
G2 every R2 member reproduces its own stored summary; G3 completeness; G4 no reading above the fold oracle. On a gate failure the
result is written with "void": true and no verdict. Writes results/120_r2_forward/forward.json.
usage: python scripts/120_r2_forward.py
"""
from __future__ import annotations
import importlib.util, json, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib100 import B, SV
from bess.battery import eta_of
from bess.solvers import solve_exact

_spec = importlib.util.spec_from_file_location("fwd100", ROOT / "scripts/100_forward.py"); F100 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(F100)
OUT = ROOT / "results/120_r2_forward"
EXP_R2 = "120_r2_forward"
R2_OF = {"dfl_44": "dfl_44__r2_aug", "e5fourier_dfl": "e5fourier_dfl__r2_aug", "e1full_mse": "e1full_mse__r2_aug"}
INC_FWD_ENS = {"lossless": 59502.4363645015, "lossy": 53845.531399457344}       # results/100_forward/forward.json totals.incumbent.*.ens
_HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
ORACLE_FWD = {b: sum(_HEAD[f"{b}|dev_fold_{i}"]["oracle_full"] for i in range(3, 10)) for b in B}   # forward test folds = dev folds 3..9 (61,917 / 55,770, REPORT Exp35)
CTRL_TOL = 0.01
Y_MIN = 100.0
T_FOLDS = F100.T_FOLDS


def r2_spec(inc):
    out = {"name": "r2_version"}
    for b in B:
        parts = []
        for p in inc[b]["parts"]:
            if p["type"] == "member" and p["name"] in R2_OF:
                parts.append({"type": "member", "name": R2_OF[p["name"]], "exp": EXP_R2})
            else:
                parts.append(dict(p))
        out[b] = {"parts": parts, "weights": list(inc[b]["weights"])}
    return out


def main():
    t0 = time.time(); F = F100.Fwd(); inc = F100.incumbent_fwd_spec(); r2 = r2_spec(inc); rows = {}
    def put(name, t, sv, b, v):
        rows.setdefault(name, {})[f"fwd_{t}/{sv}/{b}"] = float(v)
    # G3 completeness
    missing = []
    for n in R2_OF.values():
        try:
            d = F100.rdir(n, EXP_R2)
        except AssertionError:
            missing.append(n); continue
        if not (d / "DONE_forward_0-1").exists():
            missing.append(f"{n}/DONE")
        missing += [f"{n}/fwd_{t}_seed{s}" for t in T_FOLDS for s in (0, 1) if not (d / f"fwd_{t}_seed{s}_pred.npy").exists()]
    if missing:
        res = {"void": True, "reason": "G3 incomplete", "missing": missing}
        OUT.mkdir(parents=True, exist_ok=True); (OUT / "forward.json").write_text(json.dumps(res, indent=1)); print("VOID", res); sys.exit(1)
    for sp in (inc, r2):
        for b in B:
            for sv in SV:
                for t in T_FOLDS:
                    put(sp["name"], t, sv, b, F.rollout(t, b, F.blend(sp[b], t, sv)))
    for k in ("mean7", "daytype"):
        for b in B:
            for t in T_FOLDS:
                put(k, t, "0", b, F.rollout(t, b, F.anch[k][t]))
    ctrl_orig, ctrl_r2 = [], []
    members = [(n, "100_forward", ctrl_orig) for n in ("dfl_44", "e5fourier_dfl", "e1full_mse", "tl_spo_a0.5")] + [(n, EXP_R2, ctrl_r2) for n in R2_OF.values()]
    for name, exp, bucket in members:
        d = F100.rdir(name, exp)
        for b in B:
            for sv in SV:
                for t in T_FOLDS:
                    v = F.rollout(t, b, F.member(name, exp, t, sv)); put(name, t, sv, b, v)
                    stored = json.load(open(d / (f"fwd_{t}_ens.json" if sv == "ens" else f"fwd_{t}_seed{sv}.json")))[b]
                    bucket.append(abs(v - stored))
    tot = {n: {b: {sv: sum(v for k, v in r.items() if k.endswith(f"/{sv}/{b}")) for sv in SV if any(k.endswith(f"/{sv}/{b}") for k in r)} for b in B} for n, r in rows.items()}
    g1_inc = {b: abs(tot["incumbent"][b]["ens"] - INC_FWD_ENS[b]) for b in B}
    over = [(n, b, sv) for n in tot for b in B for sv in tot[n][b] if tot[n][b][sv] > ORACLE_FWD[b] + CTRL_TOL]
    gates = {"G1_incumbent_repro": max(g1_inc.values()) <= CTRL_TOL, "G1_member_repro": max(ctrl_orig) <= CTRL_TOL,
             "G2_r2_member_repro": max(ctrl_r2) <= CTRL_TOL, "G3_complete": True, "G4_le_oracle": not over}
    void = not all(gates.values())
    Y = {b: max(Y_MIN, 2 * abs(tot["incumbent"][b]["0"] - tot["incumbent"][b]["1"])) for b in B}
    summary = {}
    for b in B:
        d = np.array([rows["r2_version"][f"fwd_{t}/ens/{b}"] - rows["incumbent"][f"fwd_{t}/ens/{b}"] for t in T_FOLDS])
        delta = float(d.sum())
        verdict = None if void else ("無差異" if abs(delta) <= Y[b] else ("前向較好" if delta > 0 else "前向較差"))
        summary[b] = {"r2_ens": tot["r2_version"][b]["ens"], "inc_ens": tot["incumbent"][b]["ens"], "delta_ens": delta, "Y_fwd": Y[b], "verdict": verdict,
                      "delta_seed0": tot["r2_version"][b]["0"] - tot["incumbent"][b]["0"], "delta_seed1": tot["r2_version"][b]["1"] - tot["incumbent"][b]["1"],
                      "per_fold_delta": [round(float(x), 2) for x in d], "fold_sd": float(d.std(ddof=1)), "n_pos": int((d > 0).sum()), "n_folds": len(d),
                      "pct_oracle_r2": 100 * tot["r2_version"][b]["ens"] / ORACLE_FWD[b], "pct_oracle_inc": 100 * tot["incumbent"][b]["ens"] / ORACLE_FWD[b],
                      "r2_minus_mean7": tot["r2_version"][b]["ens"] - tot["mean7"][b]["0"], "inc_minus_mean7": tot["incumbent"][b]["ens"] - tot["mean7"][b]["0"],
                      "member_r2_minus_orig_ens": {o: tot[r][b]["ens"] - tot[o][b]["ens"] for o, r in R2_OF.items()}}
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "void": void, "gates": gates, "g1_incumbent_abs_diff": g1_inc,
           "ctrl_orig_max_abs_diff": max(ctrl_orig), "ctrl_r2_max_abs_diff": max(ctrl_r2), "over_oracle": over,
           "folds": [f"fwd_{t}" for t in T_FOLDS], "n_days": int(sum(len(F.te[t]) for t in T_FOLDS)), "oracle_fwd": ORACLE_FWD,
           "incumbent_spec": inc, "r2_spec": r2, "summary": summary, "totals": tot, "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "forward.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"gates {gates} void={void} ({time.time() - t0:.0f}s)")
    for b in B:
        s = summary[b]
        print(f"  {b}: R2 {s['r2_ens']:.0f} ({s['pct_oracle_r2']:.2f}%) vs inc {s['inc_ens']:.0f} ({s['pct_oracle_inc']:.2f}%) delta {s['delta_ens']:+.0f} "
              f"Y {s['Y_fwd']:.0f} -> {s['verdict']}; folds+ {s['n_pos']}/7 sd {s['fold_sd']:.0f}; vs mean7 R2 {s['r2_minus_mean7']:+.0f} inc {s['inc_minus_mean7']:+.0f}; "
              f"members {({k: round(v) for k, v in s['member_r2_minus_orig_ens'].items()})}")
    sys.exit(1 if void else 0)


if __name__ == "__main__":
    main()
