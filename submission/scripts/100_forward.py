"""100 forward-chaining gate (ii) (prereg results/100_TERMINAL_ROBUST_RETRAIN_PREREGISTRATION.md): the 7 forward folds of 090-A6
(test = dev blocks 3..9 in time order, training = the dev blocks before; bess.cv Runner mode 'forward'). Daily exact LP/MILP scheduler
(same solve_exact call as bess.cv.pto_scheduler) on: the incumbent blends built from the members' forward runs (results/100_forward),
each member alone, the mean7 / daytype anchors, the 090 references (results/90a_forward: tf_03, tl_spo_a0, s1c_09) and any candidate
spec passed with --spec (JSON file: {"name":..., "lossless": {"parts":[{"type":"member","exp":..,"name":..}|{"type":"anchor","kind":..}],
"weights":[..]}, "lossy": {...}}). Control: a member alone recomputed from its stored fwd_*_pred.npy must equal its stored fwd_* json
revenue (<= $0.01). Writes results/100_forward/forward.json.
usage: python scripts/100_forward.py [--spec cand.json ...]
"""
from __future__ import annotations
import argparse, glob, json, re, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib100 import B, SV, incumbent_specs
from bess.battery import eta_of, project
from bess.data import load_market, split
from bess.solvers import solve_exact
import bess.combo as C
OUT = ROOT / "results/100_forward"
MEMBERS = {"dfl_44": "100_forward", "e5fourier_dfl": "100_forward", "e1full_mse": "100_forward", "tl_spo_a0.5": "100_forward",
           "tf_03": "90a_forward", "tl_spo_a0": "90a_forward", "s1c_09": "90a_forward"}
ALIAS = {"cbest": {"lossless": "dfl_44", "lossy": "dfl_44"}, "ebest": {"lossless": "e5fourier_dfl", "lossy": "e1full_mse"},
         "tlspo": {"lossless": "tl_spo_a0", "lossy": "tl_spo_a0.5"}}
T_FOLDS = tuple(range(3, 10))


def rdir(name, exp):
    hits = [p for p in glob.glob(str(ROOT / "results" / exp / f"{name}_*")) if re.search(rf"/{re.escape(name)}_[0-9a-f]{{8}}$", p)]
    assert len(hits) == 1, (name, exp, hits)
    return Path(hits[0])


class Fwd:
    def __init__(self):
        self.market = load_market(); self.devb = split()["dev_blocks"]
        self.te = {t: np.asarray(self.devb[t]) for t in T_FOLDS}
        self.obs = {t: [self.market.obs(int(d), 5.0, 0) for d in self.te[t]] for t in T_FOLDS}
        self.lk = {t: {(o["month"], o["day"]): j for j, o in enumerate(self.obs[t])} for t in T_FOLDS}
        self.anch = {k: {t: fn(self.obs[t])[:, 0, :, 0] for t in T_FOLDS} for k, fn in (("mean7", C.mean7_fn), ("daytype", C.daytype_fn))}
        self.cache = {}

    def member(self, name, exp, t, sv):
        key = (name, exp, t, sv)
        if key not in self.cache:
            d = rdir(name, exp)
            self.cache[key] = np.mean([np.load(d / f"fwd_{t}_seed{s}_pred.npy") for s in SV[sv]], 0)
        return self.cache[key]

    def rollout(self, t, b, P):
        from lib100 import rollout_custom
        eta = eta_of(b); lk = self.lk[t]
        def day_fn(o):
            r = solve_exact(P[lk[(o["month"], o["day"])]], o["initial_energy"], b, terminal_value=0.0, time_limit=20.0)
            a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
            return project(a, o["initial_energy"], eta)
        return rollout_custom(self.market, self.te[t], b, day_fn)["total"]

    def blend(self, spec_b, t, sv):
        P = np.zeros((len(self.te[t]), 24))
        for part, w in zip(spec_b["parts"], spec_b["weights"]):
            P += w * (self.anch[part["kind"]][t] if part["type"] == "anchor" else self.member(part["name"], part["exp"], t, sv))
        return P


def incumbent_fwd_spec():
    """The shipped blends' specs with aliases resolved to forward-run members."""
    out = {}
    for b, s in incumbent_specs().items():
        parts = [({"type": "anchor", "kind": p["kind"]} if p["type"] == "anchor" else {"type": "member", "name": ALIAS[p["name"]][b], "exp": MEMBERS[ALIAS[p["name"]][b]]}) for p in s["spec"]["parts"]]
        out[b] = {"parts": parts, "weights": list(s["spec"]["weights"])}
    return {"name": "incumbent", **out}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--spec", action="append", default=[]); a = ap.parse_args()
    F = Fwd(); rows = {}; t0 = time.time()
    def put(name, t, sv, b, v):
        rows.setdefault(name, {})[f"fwd_{t}/{sv}/{b}"] = float(v)
    specs = [incumbent_fwd_spec()] + [json.load(open(p)) for p in a.spec]
    for sp in specs:
        for b in B:
            for sv in SV:
                for t in T_FOLDS:
                    put(sp["name"], t, sv, b, F.rollout(t, b, F.blend(sp[b], t, sv)))
    for k in ("mean7", "daytype"):
        for b in B:
            for t in T_FOLDS:
                put(k, t, "0", b, F.rollout(t, b, F.anch[k][t]))
    ctrl = []
    for name, exp in MEMBERS.items():
        d = rdir(name, exp)
        for b in B:
            for sv in SV:
                for t in T_FOLDS:
                    v = F.rollout(t, b, F.member(name, exp, t, sv)); put(name, t, sv, b, v)
                    stored = json.load(open(d / (f"fwd_{t}_ens.json" if sv == "ens" else f"fwd_{t}_seed{sv}.json")))[b]
                    ctrl.append(abs(v - stored))
    tot = {n: {b: {sv: sum(v for k, v in r.items() if k.endswith(f"/{sv}/{b}")) for sv in SV if any(k.endswith(f"/{sv}/{b}") for k in r)} for b in B} for n, r in rows.items()}
    inc = tot["incumbent"]
    gain = {n: {b: {sv: round(tot[n][b][sv] - inc[b][sv]) for sv in tot[n][b]} for b in B} for n in tot}
    paired = {}
    for n in rows:
        if n == "incumbent":
            continue
        paired[n] = {}
        for b in B:
            sv = "ens" if "ens" in tot[n][b] else "0"; isv = "ens"
            d = np.array([rows[n][f"fwd_{t}/{sv}/{b}"] - rows["incumbent"][f"fwd_{t}/{isv}/{b}"] for t in T_FOLDS])
            paired[n][b] = {"sum": round(float(d.sum())), "mean": round(float(d.mean()), 1), "sd": round(float(d.std(ddof=1)), 1), "n_pos": int((d > 0).sum()), "n": len(d)}
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "folds": [f"fwd_{t}" for t in T_FOLDS], "n_days": int(sum(len(F.te[t]) for t in T_FOLDS)),
           "incumbent_spec": specs[0], "candidate_specs": specs[1:], "totals": tot, "gain_vs_incumbent": gain, "paired_vs_incumbent_ens": paired,
           "member_ctrl_max_abs_diff": max(ctrl), "ctrl_pass": max(ctrl) <= 0.01, "rows": rows,
           "note": "7 forward folds (test blocks 4-10 of dev, 196 days), training only on earlier dev blocks (84-252 days); exact LP/MILP daily scheduler"}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "forward.json").write_text(json.dumps(res, indent=1))
    print(f"member ctrl max|diff| {max(ctrl):.4f} {'PASS' if res['ctrl_pass'] else 'FAIL'} ({time.time() - t0:.0f}s)")
    for n in tot:
        print(f"  {n:<16}", {b: {sv: f"{tot[n][b][sv]:.0f} ({gain[n][b][sv]:+.0f})" for sv in tot[n][b]} for b in B})


if __name__ == "__main__":
    main()
