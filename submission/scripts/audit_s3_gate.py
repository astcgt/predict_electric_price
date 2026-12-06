"""030 gate G2 evidence: training-window revenue must rise over epochs for every policy fold/seed.
Reads the train_rev_log stored in each policy .final checkpoint; writes results/<exp>/g2_train_rev.json.
usage: python scripts/audit_s3_gate.py 30_s3 31_s3b"""
import glob, json, sys, site
sys.path.append(site.getusersitepackages())
import numpy as np, torch
for exp in sys.argv[1:]:
    out = {}
    for f in sorted(glob.glob(f"results/{exp}/*/ckpt/*.pt.final")):
        ck = torch.load(f, map_location="cpu", weights_only=False)
        log = ck.get("train_rev_log")
        if not log:
            continue
        log = [float(x) for x in log]
        k = max(1, len(log) // 10)
        name = f.split("/")[2]; fs = f.split("/")[-1].replace(".pt.final", "")
        out[f"{name}/{fs}"] = {"first": round(float(np.mean(log[:k])), 1), "last": round(float(np.mean(log[-k:])), 1), "max": round(max(log), 1), "n_epochs": len(log),
                               "rises": bool(np.mean(log[-k:]) > np.mean(log[:k])), "last_positive": bool(np.mean(log[-k:]) > 0)}
    n = len(out); rises = sum(v["rises"] for v in out.values()); pos = sum(v["last_positive"] for v in out.values())
    summary = {"n_fold_seeds": n, "n_rising": rises, "n_last_positive": pos, "G2_pass": n > 0 and rises == n and pos == n, "per_run": out}
    json.dump(summary, open(f"results/{exp}/g2_train_rev.json", "w"), indent=1)
    print(exp, {k: v for k, v in summary.items() if k != "per_run"})
