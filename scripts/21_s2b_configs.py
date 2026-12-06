"""S2 appendix A: DFL on the today_linear Transformer backbone (from scratch and fine-tuned from tf_03)."""
import json
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "results" / "21_s2b" / "configs"; OUT.mkdir(parents=True, exist_ok=True)
tf03 = {"model": "transformer", "nhead": 4, "head": "today_linear", "hist_days": 2, "d_model": 128, "layers": 3,
        "dropout": 0.1, "wd": 1e-2, "batch": 32, "dec_layers": 1}
cfgs = []
for loss in ("dfl:spo", "dfl:pfyl", "dfl:softdp"):
    for alpha in (0.0, 0.5):
        cfgs.append({"name": f"tl_{loss[4:]}_a{alpha:g}", **tf03, "loss": loss, "dfl_alpha": alpha, "lr": 3e-4, "epochs": 100, "dfl_tau": 5.0})
for loss in ("dfl:pfyl", "dfl:spo"):
    for lr in (3e-5, 1e-4):
        for ep in (30, 100):
            cfgs.append({"name": f"ft_{loss[4:]}_lr{lr:g}_e{ep}", **tf03, "loss": loss, "lr": lr, "epochs": ep,
                         "init_from": {"exp": "10_s1", "name": "tf_03"}})
cfgs.append({"name": "ft_pfyl_lr1e-4_e100_eta95", **tf03, "loss": "dfl:pfyl", "lr": 1e-4, "epochs": 100, "dfl_eta": 0.95,
             "init_from": {"exp": "10_s1", "name": "tf_03"}})
cfgs.append({"name": "ft_mse_lr1e-4_e100_ctrl", **tf03, "loss": "mse", "lr": 1e-4, "epochs": 100,
             "init_from": {"exp": "10_s1", "name": "tf_03"}})
for c in range(4):
    (OUT / f"chunk_{c:02d}.json").write_text(json.dumps(cfgs[c::4], indent=1))
print(len(cfgs), "S2b configs")
