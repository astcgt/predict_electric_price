"""Cross-validation / hold-out runner: train -> forecast -> schedule -> rollout -> ledger."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
import numpy as np

from .data import ROOT, cv_folds, load_market, split
from .evaluator import append_ledger, run_rollout
from .solvers import solve_exact
from .battery import project, eta_of

RESULTS = ROOT / "results"


def cfg_hash(cfg):
    s = json.dumps({k: v for k, v in sorted(cfg.items()) if k not in ("name",)}, sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:8]


def pto_scheduler(forecast_fn, battery, horizon=1, terminal_value=0.0, time_limit=20.0):
    """forecast_fn(obs_list)->(B,H,24,n_out). Uses the point forecast (n_out index 0 or median)."""
    eta = eta_of(battery)
    def f(**o):
        pred = forecast_fn([o])[0]                       # (H,24,n_out)
        p = pred[..., pred.shape[-1] // 2] if pred.shape[-1] > 1 else pred[..., 0]
        h = min(horizon, p.shape[0])
        if o["days_remaining"] == 0:
            h = 1
        prices = p[:h].reshape(-1)
        tv = terminal_value if (h > 1 or o["days_remaining"] > 0) else 0.0
        if h == 1:
            tv = terminal_value if o["days_remaining"] > 0 else 0.0
        r = solve_exact(prices, o["initial_energy"], battery, terminal_value=tv, time_limit=time_limit)
        a = r["actions"][:24] if r["actions"] is not None else np.zeros(24)
        return project(a, o["initial_energy"], eta)
    return f


def evaluate_forecaster(forecast_fn, market, days, batteries=("lossless", "lossy"), horizon=1,
                        terminal_value=0.0):
    """Rollout on consecutive days with PTO schedulers; return per-battery results + MAE."""
    out = {}
    obs = [market.obs(int(d), 5.0, 0) for d in days]
    pred = forecast_fn(obs)                              # (B,H,24,n_out)
    p0 = pred[:, 0, :, pred.shape[-1] // 2] if pred.shape[-1] > 1 else pred[:, 0, :, 0]
    truth = np.stack([market.price[int(d) + 7] for d in days])
    out["mae"] = float(np.abs(p0 - truth).mean())
    out["pred_day0"] = p0
    for b in batteries:
        rr = run_rollout(pto_scheduler(forecast_fn, b, horizon, terminal_value), market, days, b)
        out[b] = rr
    return out


class Runner:
    """Runs one config over folds x seeds with resume, then seed-ensemble; logs everything."""

    def __init__(self, exp, cfg, seeds=(0,), device="cuda", batteries=("lossless", "lossy"),
                 mode="dev", log=print):
        self.exp, self.cfg, self.seeds, self.device, self.batteries = exp, dict(cfg), list(seeds), device, batteries
        self.market = load_market()
        self.mode = mode
        if mode == "dev":
            self.folds = [(tr, te, f"dev_fold_{i}") for i, (tr, te) in enumerate(cv_folds())]
        elif mode == "holdout":
            sp = split()
            self.folds = [(sp["dev_days"], b, f"holdout_{i}") for i, b in enumerate(sp["holdout_blocks"])]
        else:
            raise ValueError(mode)
        self.h = cfg_hash(self.cfg)
        self.name = self.cfg.get("name", f"{self.cfg['model']}_{self.h}")
        self.dir = RESULTS / exp / f"{self.name}_{self.h}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(self.cfg, indent=1))
        self.log = log

    # ---- one fold/seed
    def fit_forecaster(self, train_days, seed, ckpt):
        cfg = self.cfg
        if cfg["model"] in ("ridge", "lgbm"):
            from .classical import ClassicalForecaster
            m = ClassicalForecaster(cfg).fit(self.market, train_days, seed)
            return m.predict_obs, None
        from .train import train_forecaster, predict_obs
        import torch
        model, norm, info = train_forecaster(cfg, self.market, train_days, self.device, seed, ckpt)
        if cfg.get("save_weights"):
            torch.save({"state": model.state_dict(), "norm": norm, "cfg": cfg}, str(ckpt) + ".final")
        return (lambda obs: predict_obs(model, norm, cfg, obs)), info

    def run(self):
        summary = {"exp": self.exp, "name": self.name, "hash": self.h, "cfg": self.cfg, "folds": {}}
        for train_days, test_days, fname in self.folds:
            preds = []
            for seed in self.seeds:
                fpath = self.dir / f"{fname}_seed{seed}.json"
                if fpath.exists():
                    rec = json.loads(fpath.read_text())
                    preds.append(np.load(self.dir / f"{fname}_seed{seed}_pred.npy"))
                    summary["folds"][f"{fname}/{seed}"] = {k: rec[k] for k in ("mae", "lossless", "lossy", "train_time_s") if k in rec}
                    continue
                t0 = time.time()
                ckpt = self.dir / "ckpt" / f"{fname}_seed{seed}.pt"
                fc, info = self.fit_forecaster(train_days, seed, ckpt)
                ev = evaluate_forecaster(fc, self.market, test_days, self.batteries, self.cfg.get("horizon_used", 1),
                                         self.cfg.get("terminal_value", 0.0))
                rec = {"exp": self.exp, "name": self.name, "hash": self.h, "fold": fname, "seed": seed,
                       "mae": ev["mae"], "train_time_s": time.time() - t0, "n_days": int(len(test_days))}
                for b in self.batteries:
                    rec[b] = ev[b]["total_revenue"]
                    rec[b + "_daily"] = ev[b]["daily_revenue"].tolist()
                    rec[b + "_runtime_s"] = ev[b]["runtime_s"]
                np.save(self.dir / f"{fname}_seed{seed}_pred.npy", ev["pred_day0"])
                fpath.write_text(json.dumps(rec))
                preds.append(ev["pred_day0"])
                append_ledger({"exp": self.exp, "strategy": self.name, "config": self.h, "seed": seed, "segment": fname,
                               "battery": "both", "n_days": int(len(test_days)), "mae": ev["mae"],
                               **{b: ev[b]["total_revenue"] for b in self.batteries}})
                summary["folds"][f"{fname}/{seed}"] = {k: rec[k] for k in ("mae", "lossless", "lossy", "train_time_s") if k in rec}
                self.log(f"[{self.exp}/{self.name}] {fname} seed{seed} " +
                         " ".join(f"{b}=${ev[b]['total_revenue']:.0f}" for b in self.batteries) +
                         f" mae={ev['mae']:.2f} ({time.time()-t0:.0f}s)")
            # seed ensemble (mean of day-0 forecasts) evaluated with the same schedulers
            if len(self.seeds) > 1:
                epath = self.dir / f"{fname}_ens.json"
                if not epath.exists():
                    P = np.mean(preds, 0)
                    lookup = {int(d): i for i, d in enumerate(test_days)}
                    fc = lambda obs: np.stack([P[lookup[self._day_of(o)]] for o in obs])[:, None, :, None]
                    ev = evaluate_forecaster(fc, self.market, test_days, self.batteries)
                    rec = {"fold": fname, "mae": ev["mae"], **{b: ev[b]["total_revenue"] for b in self.batteries},
                           **{b + "_daily": ev[b]["daily_revenue"].tolist() for b in self.batteries}}
                    epath.write_text(json.dumps(rec))
                    append_ledger({"exp": self.exp, "strategy": self.name + "+ens", "config": self.h, "seed": -1,
                                   "segment": fname, "battery": "both", "n_days": int(len(test_days)), "mae": ev["mae"],
                                   **{b: ev[b]["total_revenue"] for b in self.batteries}})
                rec = json.loads(epath.read_text())
                summary["folds"][f"{fname}/ens"] = {k: rec[k] for k in ("mae", "lossless", "lossy")}
        summary["totals"] = self.totals(summary["folds"])
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=1))
        self.log(f"[{self.exp}/{self.name}] TOTAL {json.dumps(summary['totals'])}")
        return summary

    def _day_of(self, o):
        # recover the trading-day index from the calendar (unique within one year)
        m = self.market
        k = np.where((m.month == o["month"]) & (m.dom == o["day"]))[0]
        k = [i for i in k if i >= 7]
        return int(k[0]) - 7

    def totals(self, folds):
        out = {}
        for b in list(self.batteries) + ["mae"]:
            per_seed = {}
            for key, rec in folds.items():
                fname, s = key.split("/")
                per_seed.setdefault(s, []).append(rec[b])
            vals = {s: (float(np.sum(v)) if b != "mae" else float(np.mean(v))) for s, v in per_seed.items() if len(v) == len(self.folds)}
            seed_vals = [v for s, v in vals.items() if s != "ens"]
            out[b] = {"seed_mean": float(np.mean(seed_vals)) if seed_vals else None,
                      "seed_sd": float(np.std(seed_vals)) if len(seed_vals) > 1 else None,
                      "ens": vals.get("ens")}
        return out
