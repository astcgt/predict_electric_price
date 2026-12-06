"""Preregistered S2 (decision-focused) config list -> JSON chunks. See results/020_S2_DFL_PREREGISTRATION.md"""
import json
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "results" / "20_s2" / "configs"; OUT.mkdir(parents=True, exist_ok=True)
base = {"target_mode": "resid_mean7", "zero_init": True, "wd": 1e-2, "dropout": 0.1, "batch": 32}
mlp = {"model": "mlp", "hidden": 256, "layers": 2}
tf = {"model": "transformer", "d_model": 64, "nhead": 4, "layers": 2, "head": "decoder", "dec_layers": 1}
cfgs = []
def add(name, **kw):
    cfgs.append({"name": name, **base, **kw})
# controls: same parametrisation, accuracy losses
for h in (1, 2):
    add(f"mse_mlp_h{h}", **mlp, hist_days=h, loss="mse", lr=3e-4, epochs=200)
add("mse_tf_h1", **tf, hist_days=1, loss="mse", lr=3e-4, epochs=200)
add("huber_mlp_h1", **mlp, hist_days=1, loss="huber1", lr=3e-4, epochs=200)
# SPO+
for h in (1, 2):
    for lr in (1e-4, 3e-4):
        add(f"spo_mlp_h{h}_lr{lr:g}", **mlp, hist_days=h, loss="dfl:spo", lr=lr, epochs=200)
add("spo_mlp_h1_a0.5", **mlp, hist_days=1, loss="dfl:spo", dfl_alpha=0.5, lr=3e-4, epochs=200)
add("spo_tf_h1", **tf, hist_days=1, loss="dfl:spo", lr=1e-4, epochs=200)
add("spo_mlp_h1_eta95", **mlp, hist_days=1, loss="dfl:spo", dfl_eta=0.95, lr=1e-4, epochs=200)
add("spo_mlp_h1_e100", **mlp, hist_days=1, loss="dfl:spo", lr=1e-4, epochs=100)
# PFYL
for h in (1, 2):
    for lr in (1e-4, 3e-4):
        add(f"pfyl_mlp_h{h}_lr{lr:g}", **mlp, hist_days=h, loss="dfl:pfyl", lr=lr, epochs=200)
add("pfyl_mlp_h1_a0.5", **mlp, hist_days=1, loss="dfl:pfyl", dfl_alpha=0.5, lr=3e-4, epochs=200)
add("pfyl_tf_h1", **tf, hist_days=1, loss="dfl:pfyl", lr=1e-4, epochs=200)
add("pfyl_mlp_h1_eta95", **mlp, hist_days=1, loss="dfl:pfyl", dfl_eta=0.95, lr=1e-4, epochs=200)
add("pfyl_mlp_h1_sig2", **mlp, hist_days=1, loss="dfl:pfyl", dfl_sigma=2.0, lr=1e-4, epochs=200)
add("pfyl_mlp_h1_e300", **mlp, hist_days=1, loss="dfl:pfyl", lr=1e-4, epochs=300)
# soft-DP regret
for tau in (2.0, 5.0):
    add(f"softdp_mlp_h1_tau{tau:g}", **mlp, hist_days=1, loss="dfl:softdp", dfl_tau=tau, lr=1e-4, epochs=200)
add("softdp_mlp_h1_a0.5", **mlp, hist_days=1, loss="dfl:softdp", dfl_tau=5.0, dfl_alpha=0.5, lr=3e-4, epochs=200)
add("softdp_tf_h1", **tf, hist_days=1, loss="dfl:softdp", dfl_tau=5.0, lr=1e-4, epochs=200)
add("softdp_mlp_h1_eta95", **mlp, hist_days=1, loss="dfl:softdp", dfl_tau=5.0, dfl_eta=0.95, lr=1e-4, epochs=200)
n = 5
for c in range(n):
    (OUT / f"chunk_{c:02d}.json").write_text(json.dumps(cfgs[c::n], indent=1))
print(len(cfgs), "S2 configs in", n, "chunks")
