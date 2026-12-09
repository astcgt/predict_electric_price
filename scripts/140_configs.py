"""140 GPU configs (prereg results/140_CHAIN_PE_CYCLES_PREREGISTRATION.md). Backbones dfl_44, e5fourier_dfl, e1full_mse
(scripts/100_configs.backbone). B: positional variants __noday / __t2v / __rope / __relday; controls __ctrl for dfl_44 and
e5fourier_dfl (e1full_mse reproduced bit-for-bit in 130). C2: __xw2 extreme-hour weighted MSE (beta 2). One config per file.
Optional C3 (--seeds-extra): plain backbone configs for extra seeds, written to results/140_seeds/configs.
usage: python scripts/140_configs.py [--seeds-extra]
"""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from bess.cv import cfg_hash
spec = importlib.util.spec_from_file_location("c100", ROOT / "scripts/100_configs.py"); c100 = importlib.util.module_from_spec(spec); spec.loader.exec_module(c100)
BACKBONES = ("dfl_44", "e5fourier_dfl", "e1full_mse")
POS = ("noday", "t2v", "rope", "relday")


def main():
    if "--seeds-extra" in sys.argv:
        out = [{**c100.backbone(bb), "name": bb} for bb in BACKBONES]
        c100.write("140_seeds", out)
        (ROOT / "results/140_seeds/configs/dirs.json").write_text(json.dumps({c["name"]: f"results/140_seeds/{c['name']}_{cfg_hash(c)}" for c in out}, indent=1))
        return
    out = []
    for bb in BACKBONES:
        base = c100.backbone(bb)
        if bb != "e1full_mse":
            out.append({**base, "name": f"{bb}__ctrl"})
        for pos in POS:
            out.append({**base, "name": f"{bb}__{pos}", "pos": pos})
        out.append({**base, "name": f"{bb}__xw2", "extreme_w": 2.0})
    c100.write("140_pe", out)
    dirs = {c["name"]: f"results/140_pe/{c['name']}_{cfg_hash(c)}" for c in out}
    (ROOT / "results/140_pe/configs/dirs.json").write_text(json.dumps(dirs, indent=1))
    for n, d in dirs.items():
        print(n, d)


if __name__ == "__main__":
    main()
