"""S3 appendix A: today_linear Transformer policies."""
import json
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "results" / "31_s3b" / "configs"; OUT.mkdir(parents=True, exist_ok=True)
cfgs = []
for bat in ("lossless", "lossy"):
    for h in (1, 2):
        for lr in (1e-3, 3e-4):
            cfgs.append({"name": f"pol_{bat}_tf_tl_h{h}_lr{lr:g}", "kind": "policy", "model": "transformer", "d_model": 128, "nhead": 4,
                         "layers": 3, "head": "today_linear", "hist_days": h, "battery": bat, "batteries": [bat], "window": 5,
                         "epochs": 150, "batch": 64, "lr": lr, "wd": 1e-2, "dropout": 0.1, "input_noise": 0.05})
for c in range(2):
    (OUT / f"chunk_{c:02d}.json").write_text(json.dumps(cfgs[c::2], indent=1))
print(len(cfgs), "S3b configs")
