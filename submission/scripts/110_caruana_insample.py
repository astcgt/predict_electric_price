"""110 R2 descriptive: in-sample (all ten folds, the folds the weights were chosen on) revenue of the deployment ('all') Caruana weights vs the
incumbent, next to the nested score. The gap = selection optimism of 'combine with everything'.
usage: python scripts/110_caruana_insample.py -> results/110_combo/insample.json"""
from __future__ import annotations
import importlib.util, json, site, sys
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("c110", ROOT / "scripts/110_combo.py"); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
from lib100 import B, incumbent_fold_totals

c.init(); C = json.load(open(ROOT / "results/110_combo/caruana.json"))["caruana"]; T = json.load(open(ROOT / "results/110_combo/table.json"))["table"]
inc = incumbent_fold_totals(); out = {}
for lab, v in C.items():
    out[lab] = {}
    for b in B:
        names = v[b]["names"]; w = v[b]["all_fold_weights"]
        P = sum(wt * c.member_pred(n, b, "ens") for n, wt in w.items())
        ins = sum(c.rollout(b, P, i) for i in range(10)); ref = sum(inc[b][f"dev_fold_{i}/ens"] for i in range(10))
        nst = sum(T[lab]["folds"][f"dev_fold_{i}/ens"][b] for i in range(10))
        out[lab][b] = {"insample_total": round(ins, 1), "insample_gain_vs_incumbent": round(ins - ref, 1), "nested_total": round(nst, 1),
                       "nested_gain_vs_incumbent": round(nst - ref, 1), "optimism": round(ins - nst, 1), "weights": w}
(ROOT / "results/110_combo/insample.json").write_text(json.dumps(out, indent=1)); print(json.dumps({l: {b: {k: x[k] for k in x if k != 'weights'} for b, x in v.items()} for l, v in out.items()}, indent=1))
