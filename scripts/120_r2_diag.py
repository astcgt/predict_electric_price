"""120 descriptive diagnostic (not a criterion): how far the R2 blend forecast is from the incumbent blend forecast on the forward folds
(per fold: mean |diff|, mean signed offset, and the mean |diff| after removing each day's mean = shape difference), plus the
postflight shape readings of the per-fold revenue deltas. Writes results/120_r2_forward/diag.json.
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
        vals = ",".join(str(x) for x in r["summary"][b]["per_fold_delta"])
        out["shape_check"][b] = subprocess.run(["postflight", "shape", f"--values={vals}"], capture_output=True, text=True).stdout.strip().splitlines()[:2]
    (M.OUT / "diag.json").write_text(json.dumps(out, indent=1, ensure_ascii=False)); print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
