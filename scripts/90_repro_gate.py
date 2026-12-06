"""090 gate G0: after any feature/model code change, stored checkpoints of tf_03 (10_s1) and tl_spo_a0 (21_s2b) must give the
same dev-fold forecasts (max |diff| vs the stored *_pred.npy) and the same fold revenues (<= $0.01 vs the stored json) through
the current code. Writes results/90_repro_gate.json; exit 2 on failure.  usage: python scripts/90_repro_gate.py [--folds 0,5,9] [--save ref.npz | --compare ref.npz]
Stored *_pred.npy were produced on the GPU, so CPU re-inference differs by float rounding (~1e-2 $). The strict check is
therefore code-vs-code on the same device: run with --save from a git worktree of the pre-change code, then --compare here
(max |diff| must be 0 to 1e-6); revenues are always checked against the stored json (<= $0.01).
"""
from __future__ import annotations
import argparse, glob, json, sys, site, time
from pathlib import Path
import numpy as np
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from bess.data import load_market, cv_folds
from bess.cv import evaluate_forecaster
from bess.models import build_model
from bess.train import ForecastEnsemble
SRC = {"tf_03": "results/10_s1/tf_03_*", "tl_spo_a0": "results/21_s2b/tl_spo_a0_*"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--folds", default="0,5,9"); ap.add_argument("--save"); ap.add_argument("--compare"); a = ap.parse_args()
    market = load_market(); folds = cv_folds(); out = {"ok": True, "checks": []}
    ref = dict(np.load(a.compare)) if a.compare else None; saved = {}
    for name, pat in SRC.items():
        d = [p for p in glob.glob(str(ROOT / pat)) if Path(p).is_dir()][0]
        for i in [int(x) for x in a.folds.split(",")]:
            tr, te = folds[i]
            for s in (0, 1):
                ck = torch.load(f"{d}/ckpt/dev_fold_{i}_seed{s}.pt.final", map_location="cpu", weights_only=False)
                m = build_model(ck["cfg"]); m.load_state_dict(ck["state"]); m.eval()
                fn = ForecastEnsemble([(m, ck["norm"], ck["cfg"])])
                ev = evaluate_forecaster(fn, market, te, ("lossless", "lossy"), 1, 0.0)
                stored = json.load(open(f"{d}/dev_fold_{i}_seed{s}.json")); sp = np.load(f"{d}/dev_fold_{i}_seed{s}_pred.npy")
                key = f"{name}|{i}|{s}"; saved[key] = ev["pred_day0"]
                c = {"config": name, "fold": i, "seed": s, "pred_max_abs_diff_vs_stored_gpu": float(np.abs(ev["pred_day0"] - sp).max()),
                     "rev_diff": {b: round(ev[b]["total_revenue"] - stored[b], 4) for b in ("lossless", "lossy")}}
                if ref is not None:
                    c["pred_max_abs_diff_vs_ref_code"] = float(np.abs(ev["pred_day0"] - ref[key]).max())
                c["pass"] = all(abs(v) <= 0.01 for v in c["rev_diff"].values()) and c["pred_max_abs_diff_vs_stored_gpu"] < 0.1 and (ref is None or c["pred_max_abs_diff_vs_ref_code"] <= 1e-6)
                out["ok"] &= c["pass"]; out["checks"].append(c)
                print(f"{name} fold {i} seed {s}: pred diff vs stored(gpu) {c['pred_max_abs_diff_vs_stored_gpu']:.2e}" + (f" vs ref code {c['pred_max_abs_diff_vs_ref_code']:.2e}" if ref is not None else "") + f" rev diff {c['rev_diff']} {'OK' if c['pass'] else 'FAIL'}", flush=True)
    if a.save:
        np.savez(a.save, **saved); print("saved reference predictions ->", a.save)
    out["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); out["ref"] = a.compare
    (ROOT / "results/90_repro_gate.json").write_text(json.dumps(out, indent=1))
    print("G0", "PASS" if out["ok"] else "FAIL")
    sys.exit(0 if out["ok"] else 2)


if __name__ == "__main__":
    main()
