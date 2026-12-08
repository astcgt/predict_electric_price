"""120 descriptive diagnostic (not a criterion): how far the R2 blend forecast is from the incumbent blend forecast on the forward folds
(per fold: mean |diff|, mean signed offset, and the mean |diff| after removing each day's mean = shape difference), plus the
postflight shape readings of the per-fold revenue deltas, and how far the two blends' daily actions are apart (each blend's own rollout:
share of hours whose charge/discharge differs by more than 0.01 MWh, mean |action difference| in MWh, share of days with an identical schedule). Writes results/120_r2_forward/diag.json.
usage: python scripts/120_r2_diag.py
"""
from __future__ import annotations
import importlib.util, json, site, subprocess, sys
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from bess.battery import eta_of, project
from bess.solvers import solve_exact
from lib100 import rollout_custom
_s = importlib.util.spec_from_file_location("r2f", ROOT / "scripts/120_r2_forward.py"); M = importlib.util.module_from_spec(_s); _s.loader.exec_module(M)


def main():
    r = json.load(open(M.OUT / "forward.json")); F = M.F100.Fwd(); out = {"blend_forecast_diff": {}, "shape_check": {}}
    for b in M.B:
        rows = []
        for t in M.T_FOLDS:
            A = F.blend(r["incumbent_spec"][b], t, "ens"); R = F.blend(r["r2_spec"][b], t, "ens")
            dA = A - A.mean(1, keepdims=True); dR = R - R.mean(1, keepdims=True)
            rows.append({"fold": f"fwd_{t}", "mad": round(float(np.abs(A - R).mean()), 2), "offset": round(float((R - A).mean()), 2), "shape_mad": round(float(np.abs(dA - dR).mean()), 2)})
        out["blend_forecast_diff"][b] = rows
        acts = {}
        for name, spec in (("inc", r["incumbent_spec"][b]), ("r2", r["r2_spec"][b])):
            acts[name] = []
            for t in M.T_FOLDS:
                P = F.blend(spec, t, "ens"); lk = F.lk[t]; eta = eta_of(b)
                def day_fn(o, P=P, lk=lk, eta=eta, store=acts[name]):
                    rr = solve_exact(P[lk[(o["month"], o["day"])]], o["initial_energy"], b, terminal_value=0.0, time_limit=20.0)
                    a = project(rr["actions"][:24] if rr.get("actions") is not None else np.zeros(24), o["initial_energy"], eta); store.append(np.asarray(a, float)); return a
                rollout_custom(F.market, F.te[t], b, day_fn)
        A = np.array(acts["inc"]); R = np.array(acts["r2"]); d = np.abs(A - R)
        out.setdefault("action_diff", {})[b] = {"n_days": int(len(A)), "share_hours_differ": round(float((d > 0.01).mean()), 4),
                                                "mean_abs_action_diff_mwh": round(float(d.mean()), 4), "share_days_identical": round(float((d.max(1) <= 0.01).mean()), 4)}
        vals = ",".join(str(x) for x in r["summary"][b]["per_fold_delta"])
        out["shape_check"][b] = subprocess.run(["postflight", "shape", f"--values={vals}"], capture_output=True, text=True).stdout.strip().splitlines()[:2]
    (M.OUT / "diag.json").write_text(json.dumps(out, indent=1, ensure_ascii=False)); print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
