"""Cross-validation / hold-out runner: train -> forecast/policy -> rollout -> ledger."""
from __future__ import annotations

import glob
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


def point_from_pred(pred, kind="point"):
    """pred (H,24,n_out) -> (H,24) point forecast: median of quantiles, mean of samples, else [...,0]."""
    if pred.shape[-1] == 1:
        return pred[..., 0]
    if kind == "samples":
        return pred.mean(-1)
    return pred[..., pred.shape[-1] // 2]


def pto_scheduler(forecast_fn, battery, horizon=1, terminal_value=0.0, time_limit=20.0, kind="point"):
    """forecast_fn(obs_list)->(B,H,24,n_out). Solve LP/MILP on the point forecast; project; return 24 actions."""
    eta = eta_of(battery)
    def f(**o):
        p = point_from_pred(forecast_fn([o])[0], kind)       # (H,24)
        h = 1 if o["days_remaining"] == 0 else min(horizon, p.shape[0])
        tv = terminal_value if o["days_remaining"] > 0 else 0.0
        r = solve_exact(p[:h].reshape(-1), o["initial_energy"], battery, terminal_value=tv, time_limit=time_limit)
        a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
        return project(a, o["initial_energy"], eta)
    return f


def evaluate_forecaster(forecast_fn, market, days, batteries=("lossless", "lossy"), horizon=1,
                        terminal_value=0.0, kind="point", scheduler_factory=None):
    out = {}
    obs = [market.obs(int(d), 5.0, 0) for d in days]
    pred = forecast_fn(obs)                                # (B,H,24,n_out)
    p0 = np.stack([point_from_pred(pr, kind)[0] for pr in pred])
    truth = np.stack([market.price[int(d) + 7] for d in days])
    out["mae"] = float(np.abs(p0 - truth).mean())
    out["pred_day0"] = p0
    for b in batteries:
        sched = (scheduler_factory(forecast_fn, b) if scheduler_factory else
                 pto_scheduler(forecast_fn, b, horizon, terminal_value, kind=kind))
        out[b] = run_rollout(sched, market, days, b)
    return out


def evaluate_policy(policy_members, market, days, batteries):
    """policy_members: list of objects with .raw_actions(obs, battery)->(24,) unprojected."""
    out = {"mae": float("nan"), "pred_day0": np.zeros((len(days), 24))}
    for b in batteries:
        eta = eta_of(b)
        def sched(**o):
            raw = np.mean([m.raw_actions(o, b) for m in policy_members], 0)
            return project(raw, o["initial_energy"], eta)
        out[b] = run_rollout(sched, market, days, b)
    return out


class Runner:
    """Runs one config over folds x seeds with resume, then seed-ensemble; logs everything."""

    def __init__(self, exp, cfg, seeds=(0,), device="cuda", batteries=("lossless", "lossy"),
                 mode="dev", log=print):
        self.exp, self.cfg, self.seeds, self.device = exp, dict(cfg), list(seeds), device
        self.batteries = tuple(cfg.get("batteries", batteries))
        self.market = load_market()
        self.mode = mode
        if mode == "dev":
            self.folds = [(tr, te, f"dev_fold_{i}") for i, (tr, te) in enumerate(cv_folds())]
        elif mode == "holdout":
            sp = split()
            self.folds = [(sp["dev_days"], b, f"holdout_{i}") for i, b in enumerate(sp["holdout_blocks"])]
        elif mode == "full":
            self.folds = [(np.arange(self.market.n_days), np.arange(0), "full")]
        elif mode == "forward":
            # 090-A6 forward chaining: train only on dev blocks that come BEFORE the test block (>= 3 training blocks)
            sp = split()
            devb = sp["dev_blocks"]
            self.folds = [(np.concatenate(devb[:t]), devb[t], f"fwd_{t}") for t in range(3, len(devb))]
        else:
            raise ValueError(mode)
        self.h = cfg_hash(self.cfg)
        self.name = self.cfg.get("name", f"{self.cfg.get('model', self.cfg.get('kind', 'cfg'))}_{self.h}")
        self.dir = RESULTS / exp / f"{self.name}_{self.h}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(self.cfg, indent=1))
        self.log = log
        self.kind = self.cfg.get("kind", "forecast")

    # ---- warm start support
    def init_state(self, fname, seed):
        src = self.cfg.get("init_from")
        if not src:
            return None
        import torch
        pat = str(RESULTS / src["exp"] / f"{src['name']}_*" / "ckpt" / f"{fname}_seed{seed}.pt")
        hits = glob.glob(pat)
        if not hits:
            raise FileNotFoundError(pat)
        return torch.load(hits[0], map_location="cpu", weights_only=False)["model"]

    # ---- one fold/seed -> (predict_fn or policy member, info)
    def fit(self, train_days, seed, ckpt, fname):
        cfg = self.cfg
        if self.kind == "policy":
            from .policy import train_policy
            return train_policy(cfg, self.market, train_days, self.device, seed, ckpt), None
        if self.kind == "ppo":
            from .rl import train_ppo
            return train_ppo(cfg, self.market, train_days, self.device, seed, ckpt), None
        if self.kind == "diffusion":
            from .diffusion import train_diffusion
            return train_diffusion(cfg, self.market, train_days, self.device, seed, ckpt), None
        if cfg["model"] in ("ridge", "lgbm"):
            from .classical import ClassicalForecaster
            m = ClassicalForecaster(cfg).fit(self.market, train_days, seed)
            return m.predict_obs, None
        from .train import train_forecaster, predict_obs
        loss_fn = None
        if str(cfg.get("loss", "")).startswith("dfl:"):
            from .dfl import make_dfl_loss
            from .features import fit_norm
            import torch
            dev = torch.device(self.device if torch.cuda.is_available() else "cpu")
            loss_fn = make_dfl_loss({**cfg, "seed": seed}, fit_norm(self.market, train_days), dev)
        model, norm, info = train_forecaster(cfg, self.market, train_days, self.device, seed, ckpt,
                                             loss_fn=loss_fn, init_state=self.init_state(fname, seed))
        import torch
        torch.save({"state": model.state_dict(), "norm": norm, "cfg": cfg}, str(ckpt) + ".final")
        return (lambda obs: predict_obs(model, norm, cfg, obs)), info

    def pred_kind(self):
        return "samples" if self.kind == "diffusion" else "point"

    def scheduler_factory(self):
        if self.kind == "diffusion" and self.cfg.get("rule", "mean") != "mean":
            from .diffusion import scenario_scheduler_factory
            return scenario_scheduler_factory(self.cfg)
        return None

    def run(self):
        summary = {"exp": self.exp, "name": self.name, "hash": self.h, "cfg": self.cfg, "folds": {}}
        for train_days, test_days, fname in self.folds:
            preds, members = [], []
            for seed in self.seeds:
                fpath = self.dir / f"{fname}_seed{seed}.json"
                ckpt = self.dir / "ckpt" / f"{fname}_seed{seed}.pt"
                if fpath.exists() and self.mode != "full":
                    rec = json.loads(fpath.read_text())
                    if self.kind not in ("policy", "ppo"):
                        preds.append(np.load(self.dir / f"{fname}_seed{seed}_pred.npy"))
                    elif self.kind == "ppo":
                        from .rl import load_ppo_policy
                        members.append(load_ppo_policy(str(ckpt) + ".final", self.device))
                    else:
                        from .policy import load_policy
                        members.append(load_policy(str(ckpt) + ".final", self.device))
                    summary["folds"][f"{fname}/{seed}"] = {k: rec[k] for k in ("mae", "lossless", "lossy", "train_time_s") if k in rec}
                    continue
                t0 = time.time()
                obj, info = self.fit(train_days, seed, ckpt, fname)
                if self.mode == "full":
                    continue
                if self.kind in ("policy", "ppo"):
                    members.append(obj)
                    ev = evaluate_policy([obj], self.market, test_days, self.batteries)
                else:
                    ev = evaluate_forecaster(obj, self.market, test_days, self.batteries, self.cfg.get("horizon_used", 1),
                                             self.cfg.get("terminal_value", 0.0), self.pred_kind(), self.scheduler_factory())
                    np.save(self.dir / f"{fname}_seed{seed}_pred.npy", ev["pred_day0"])
                    preds.append(ev["pred_day0"])
                rec = {"exp": self.exp, "name": self.name, "hash": self.h, "fold": fname, "seed": seed,
                       "mae": ev["mae"], "train_time_s": time.time() - t0, "n_days": int(len(test_days))}
                for b in self.batteries:
                    rec[b] = ev[b]["total_revenue"]
                    rec[b + "_daily"] = ev[b]["daily_revenue"].tolist()
                    rec[b + "_runtime_s"] = ev[b]["runtime_s"]
                fpath.write_text(json.dumps(rec))
                append_ledger({"exp": self.exp, "strategy": self.name, "config": self.h, "seed": seed, "segment": fname,
                               "battery": "both", "n_days": int(len(test_days)), "mae": ev["mae"],
                               **{b: ev[b]["total_revenue"] for b in self.batteries}})
                summary["folds"][f"{fname}/{seed}"] = {k: rec[k] for k in ("mae", "lossless", "lossy", "train_time_s") if k in rec}
                self.log(f"[{self.exp}/{self.name}] {fname} seed{seed} " +
                         " ".join(f"{b}=${ev[b]['total_revenue']:.0f}" for b in self.batteries) +
                         f" mae={ev['mae']:.2f} ({time.time()-t0:.0f}s)", flush=True)
            if self.mode == "full":
                continue
            if len(self.seeds) > 1:
                epath = self.dir / f"{fname}_ens.json"
                if not epath.exists():
                    if self.kind in ("policy", "ppo"):
                        ev = evaluate_policy(members, self.market, test_days, self.batteries)
                    else:
                        P = np.mean(preds, 0)
                        lookup = {int(d): i for i, d in enumerate(test_days)}
                        fc = lambda obs: np.stack([P[lookup[self._day_of(o)]] for o in obs])[:, None, :, None]
                        ev = evaluate_forecaster(fc, self.market, test_days, self.batteries, 1,
                                                 self.cfg.get("terminal_value", 0.0))
                    rec = {"fold": fname, "mae": ev["mae"], **{b: ev[b]["total_revenue"] for b in self.batteries},
                           **{b + "_daily": ev[b]["daily_revenue"].tolist() for b in self.batteries}}
                    epath.write_text(json.dumps(rec))
                    append_ledger({"exp": self.exp, "strategy": self.name + "+ens", "config": self.h, "seed": -1,
                                   "segment": fname, "battery": "both", "n_days": int(len(test_days)), "mae": ev["mae"],
                                   **{b: ev[b]["total_revenue"] for b in self.batteries}})
                rec = json.loads(epath.read_text())
                summary["folds"][f"{fname}/ens"] = {k: rec[k] for k in ("mae", "lossless", "lossy") if k in rec}
        if self.mode != "full":
            summary["totals"] = self.totals(summary["folds"])
            self.log(f"[{self.exp}/{self.name}] TOTAL {json.dumps(summary['totals'])}", flush=True)
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=1))
        return summary

    def _day_of(self, o):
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
                if b in rec:
                    per_seed.setdefault(s, []).append(rec[b])
            vals = {s: (float(np.nansum(v)) if b != "mae" else float(np.nanmean(v))) for s, v in per_seed.items() if len(v) == len(self.folds)}
            seed_vals = [v for s, v in vals.items() if s != "ens"]
            out[b] = {"seed_mean": float(np.mean(seed_vals)) if seed_vals else None,
                      "seed_sd": float(np.std(seed_vals)) if len(seed_vals) > 1 else None,
                      "ens": vals.get("ens")}
        return out
