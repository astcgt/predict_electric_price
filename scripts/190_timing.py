"""190 deploy timing (no conclusions; decides only whether a candidate can be packaged). Single thread, fixed seed.
  finetune: per-day cost of the SPO+ / MSE online fine-tune (all shipped member files of a battery, 3 steps on the full replay buffer)
            at several buffer sizes, integrated over a 367-day run;
  refit:    CPU time to train each of the four shipped member configs from scratch on 366 days (one seed).
Budget: 30 s x D per run; packaging condition = total <= 50 % of it and bit-identical reruns. Writes results/190_frame/timing.json.
usage: python scripts/190_timing.py [--part finetune|refit|all]
"""
from __future__ import annotations
import argparse, glob, json, re, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results/190_frame"; D_TEST = 367; BUDGET = 30.0 * D_TEST
MEMBERS = ("dfl_44", "e5fourier_dfl", "e1full_mse", "tl_spo_a0.5")


def shipped_members(b):
    man = json.load(open(ROOT / "submission/saved_models/manifest.json")); out = {}
    from bess.models import build_model
    for alias, paths in man["combo"][b]["members"].items():
        mem = []
        for p in paths:
            st = torch.load(ROOT / "submission" / p, map_location="cpu", weights_only=False); m = build_model(st["cfg"]); m.load_state_dict(st["state"]); m.eval()
            mem.append((m, st["norm"], st["cfg"]))
        out[alias] = mem
    return out


def part_finetune():
    from bess.data import load_market
    from bess.online import GuardedFineTune
    from lib180 import OnlineSPOFineTune
    mk = load_market(); res = {}
    for b in ("lossless", "lossy"):
        base = shipped_members(b); n_nets = sum(len(v) for v in base.values())
        for kind in ("spo", "mse"):
            torch.manual_seed(0)
            fts = {a: (OnlineSPOFineTune(mem, b, lr=1e-4) if kind == "spo" else GuardedFineTune(mem, lr=1e-4)) for a, mem in base.items()}
            pts = {}
            for n in (10, 50, 100, 200, 366):
                t0 = time.time()
                for ft in fts.values():
                    ft.buffer = [(mk.obs(d, 2.5, 0), mk.price[d + 7].astype(float)) for d in range(n)]
                    if kind == "spo":
                        ft.s0s = [0.0] * n
                    ft.pending = mk.obs(min(n, mk.n_days - 1), 0.0, 0)
                t1 = time.time()
                for ft in fts.values():
                    ft._update()
                pts[n] = time.time() - t1
            ns = np.array(sorted(pts)); ts = np.array([pts[n] for n in ns]); total = float(np.interp(np.arange(1, D_TEST), ns, ts).sum())
            res[f"{kind}|{b}"] = {"n_nets": n_nets, "update_s_at_buffer": {str(n): pts[n] for n in ns}, "run_total_s_est": total, "share_of_budget": total / BUDGET,
                                  "max_day_s": float(ts.max()), "packagable_by_time": bool(total <= 0.5 * BUDGET)}
            print(kind, b, res[f"{kind}|{b}"], flush=True)
    return res


def part_refit():
    from bess.data import load_market
    from bess.dfl import make_dfl_loss
    from bess.features import fit_norm
    from bess.train import train_forecaster
    mk = load_market(); days = np.arange(mk.n_days); res = {}
    for name in MEMBERS:
        hits = [p for p in glob.glob(str(ROOT / "results/100_forward" / f"{name}_*" / "config.json")) if re.search(rf"/{re.escape(name)}_[0-9a-f]{{8}}/config\.json$", p)]
        cfg = json.load(open(hits[0])); dev = torch.device("cpu")
        loss_fn = make_dfl_loss({**cfg, "seed": 0}, fit_norm(mk, days), dev) if str(cfg.get("loss", "")).startswith("dfl:") else None
        t0 = time.time(); train_forecaster(cfg, mk, days, "cpu", 0, None, loss_fn=loss_fn); res[name] = time.time() - t0
        print("refit", name, f"{res[name]:.0f}s", flush=True)
    per = {"lossless": 3 * (res["dfl_44"] + res["e5fourier_dfl"]), "lossy": 3 * (res["dfl_44"] + res["e1full_mse"] + res["tl_spo_a0.5"])}
    out = {"train_s_one_seed": res, "one_refit_s_three_seeds": per, "refits_per_run": D_TEST // 28,
           "run_total_s_est": {b: per[b] * (D_TEST // 28) for b in per}, "share_of_budget": {b: per[b] * (D_TEST // 28) / BUDGET for b in per}}
    out["packagable_by_time"] = {b: bool(out["share_of_budget"][b] <= 0.5) for b in per}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", default="all"); a = ap.parse_args()
    torch.set_num_threads(1); torch.manual_seed(0)
    path = OUT / "timing.json"; T = json.load(open(path)) if path.exists() else {}
    T["threads"] = 1; T["budget_s"] = BUDGET
    if a.part in ("finetune", "all"):
        T["finetune"] = part_finetune()
    if a.part in ("refit", "all"):
        T["refit"] = part_refit()
    path.write_text(json.dumps(T, indent=1)); print("written timing.json")


if __name__ == "__main__":
    main()
