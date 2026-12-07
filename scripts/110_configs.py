"""110-N GPU configs: the four incumbent neural members with the supply-curve today channel "sc" (bess/supply.py sc_iso) added.
Backbone configs are read from the stored dev runs (scripts/100_configs.backbone), everything else unchanged.
usage: python scripts/110_configs.py  -> results/110_sc/configs/<name>.json (one config per file)"""
from __future__ import annotations
import importlib.util, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("c100", ROOT / "scripts/100_configs.py"); c100 = importlib.util.module_from_spec(spec); spec.loader.exec_module(c100)


def main():
    out = []
    for bb in ("dfl_44", "e5fourier_dfl", "e1full_mse", "tl_spo_a0.5"):
        cfg = c100.backbone(bb)
        cfg["today_channels"] = list(cfg.get("today_channels") or []) + ["sc"]
        cfg["name"] = f"{bb}__sc"
        out.append(cfg)
    c100.write("110_sc", out)


if __name__ == "__main__":
    main()
