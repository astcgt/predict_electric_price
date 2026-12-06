"""Preregistered S5 (horizon-2 MPC) config list. See results/050_S5_MPC_ONLINE_PREREGISTRATION.md"""
import json
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "results" / "50_s5" / "configs"; OUT.mkdir(parents=True, exist_ok=True)
base = {"target_mode": "resid_mean7", "zero_init": True, "wd": 1e-2, "dropout": 0.1, "batch": 32, "horizon": 2, "horizon_used": 2}
cfgs = [
    {"name": "h2_mse_mlp", **base, "model": "mlp", "hidden": 256, "layers": 2, "hist_days": 1, "loss": "mse", "lr": 3e-4, "epochs": 200},
    {"name": "h2_mse_tf", **base, "model": "transformer", "d_model": 64, "nhead": 4, "layers": 2, "head": "decoder", "hist_days": 1, "loss": "mse", "lr": 3e-4, "epochs": 200},
    {"name": "h1_mse_mlp_ctrl", **{**base, "horizon": 1, "horizon_used": 1}, "model": "mlp", "hidden": 256, "layers": 2, "hist_days": 1, "loss": "mse", "lr": 3e-4, "epochs": 200},
    {"name": "h2_mse_mlp_tv10", **base, "model": "mlp", "hidden": 256, "layers": 2, "hist_days": 1, "loss": "mse", "lr": 3e-4, "epochs": 200, "terminal_value": 10.0},
]
(OUT / "chunk_00.json").write_text(json.dumps(cfgs, indent=1))
print(len(cfgs), "S5 configs")
