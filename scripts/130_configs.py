"""130 information-ablation GPU configs (prereg results/130_INFO_ABLATION_PREREGISTRATION.md). For each shipped neural backbone
(dfl_44, e5fourier_dfl, e1full_mse; configs read from the stored dev runs via scripts/100_configs.backbone) five cells:
  __ctrl     identity wrapper (lag 0, target-day forecast)            -> G0 control against the stored dev run
  __nofc     lag 0, target-day forecast replaced by the 7-day mean forecast profile (also zeroes the fca channel)
  __lag1     history one day staler, forecast of the decision day      -> "predicting tomorrow"
  __lag1_fc  history one day staler but the target day's forecast      -> hypothetical: isolates freshness vs forecast
  __y7       today channel "y7" (price 7 days ago) added               -> weekly periodicity as an explicit input
One config per file so gpusched spreads the jobs; prints name -> result dir for the --done checks.
usage: python scripts/130_configs.py
"""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from bess.cv import cfg_hash
spec = importlib.util.spec_from_file_location("c100", ROOT / "scripts/100_configs.py"); c100 = importlib.util.module_from_spec(spec); spec.loader.exec_module(c100)
BACKBONES = ("dfl_44", "e5fourier_dfl", "e1full_mse")
CELLS = {"ctrl": {"lag": 0, "fc": "target"}, "nofc": {"lag": 0, "fc": "none"},
         "lag1": {"lag": 1, "fc": "decision"}, "lag1_fc": {"lag": 1, "fc": "target"}}


def main():
    out = []
    for bb in BACKBONES:
        base = c100.backbone(bb)
        for cell, info in CELLS.items():
            out.append({**base, "name": f"{bb}__{cell}", "info": info})
        out.append({**base, "name": f"{bb}__y7", "today_channels": list(base.get("today_channels") or []) + ["y7"]})
    c100.write("130_info", out)
    dirs = {c["name"]: f"results/130_info/{c['name']}_{cfg_hash(c)}" for c in out}
    (ROOT / "results/130_info/configs/dirs.json").write_text(json.dumps(dirs, indent=1))
    for n, d in dirs.items():
        print(n, d)


if __name__ == "__main__":
    main()
