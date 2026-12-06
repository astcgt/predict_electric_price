"""080: quant-trading-style combinations of the strategies, shared by scripts/84 (dev) and scripts/85 (hold-out).

Q1 forecast combination (equal / fixed / per-hour ridge stacking), Q2 decision-level portfolio (average the
schedules of several strategies, then project), Q3 spread margin (charge costed at p+m, discharge credited at p-m;
fixed m or m = k * recent MAE), Q4 trailing-performance allocation (counterfactual s0=0 revenue over the
reconstructable past days), Q5 volatility-regime blend weight, Q6 alternative anchors (EWMA, day-type mean).

Every wrapper uses only the nine legal inputs of the current day plus saved models. Past days are reconstructed from
today's inputs with bess.online.past_day_obs, so a reconstructed day d-j carries only 7-j history columns (its
"mean7" is the mean of those columns). Combinations are JSON specs so the dev-selected ones can be rebuilt verbatim
on the hold-out models (build()).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix

from .battery import P_MAX, S_MAX, eta_of, project
from .cv import evaluate_forecaster, point_from_pred, pto_scheduler
from .evaluator import run_rollout
from .models import build_model
from .online import BiasCorrected, past_day_obs
from .solvers import solve_exact
from .train import ForecastEnsemble

WEEKEND = (1, 7)        # data convention: 1 = Sunday ... 7 = Saturday (2024-01-01, a Monday, is coded 2)


# --------------------------------------------------------------------------- member loading
def load_members(result_dir, fname, seeds=(0, 1)):
    out = []
    for s in seeds:
        ck = torch.load(f"{result_dir}/ckpt/{fname}_seed{s}.pt.final", map_location="cpu", weights_only=False)
        m = build_model(ck["cfg"]); m.load_state_dict(ck["state"]); m.eval()
        out.append((m, ck["norm"], ck["cfg"]))
    return out


def load_forecast_fn(result_dir, fname, seeds=(0, 1)):
    return ForecastEnsemble(load_members(result_dir, fname, seeds))


def load_policies(result_dir, fname, seeds=(0, 1)):
    from .policy import load_policy
    return [load_policy(f"{result_dir}/ckpt/{fname}_seed{s}.pt.final", "cpu") for s in seeds]


def load_diffusion_fn(result_dir, fname, seeds=(0, 1)):
    """Returns (fn, cfg); fn(obs_list) -> (B,1,24,K*len(seeds)) $ scenarios (seed samples concatenated)."""
    from .diffusion import Diffuser, EpsNet
    diffs, cfg = [], None
    for s in seeds:
        ck = torch.load(f"{result_dir}/ckpt/{fname}_seed{s}.pt.final", map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        net = EpsNet(cfg["hist_days"], cfg.get("hidden", 256), cfg.get("cond_dim", 128), cfg.get("layers", 3),
                     cfg.get("dropout", 0.1))
        net.load_state_dict(ck["state"]); net.eval()
        diffs.append(Diffuser(net, ck["norm"], cfg, torch.device("cpu")))

    def fn(obs_list):
        return np.concatenate([d.predict_obs(obs_list) for d in diffs], -1)
    return fn, cfg


# --------------------------------------------------------------------------- anchors (Q6) and caching
def _pp(o):
    return np.asarray(o["past_realized_da_prices"], dtype=float)       # (24, ncols), column 0 = yesterday


def mean7_fn(obs_list):
    return np.stack([_pp(o).mean(1) for o in obs_list])[:, None, :, None]


def ewma_fn(half_life):
    def fn(obs_list):
        out = []
        for o in obs_list:
            pp = _pp(o)
            w = 0.5 ** (np.arange(pp.shape[1]) / float(half_life)); w = w / w.sum()
            out.append(pp @ w)
        return np.stack(out)[:, None, :, None]
    return fn


def past_weekday(wd, j):
    """Weekday code (1..7) of day d-j given today's code wd."""
    return (wd - 1 - j) % 7 + 1


def daytype_fn(obs_list):
    """Mean of the history days that share today's type (weekend / weekday); mean of all if none."""
    out = []
    for o in obs_list:
        pp = _pp(o)
        today_we = o["weekday"] in WEEKEND
        same = [j for j in range(pp.shape[1]) if (past_weekday(o["weekday"], j + 1) in WEEKEND) == today_we]
        out.append(pp[:, same].mean(1) if same else pp.mean(1))
    return np.stack(out)[:, None, :, None]


class CachedForecast:
    """Memoises a state-independent forecaster per (month, day, n_history_columns); misses are filled in one batch.
    The column count is part of the key because a day reconstructed from a later day carries a shorter history."""
    def __init__(self, fn):
        self.fn, self.cache = fn, {}

    @staticmethod
    def key(o):
        return (int(o["month"]), int(o["day"]), int(np.asarray(o["past_realized_da_prices"]).shape[1]))

    def __call__(self, obs_list):
        miss = {}
        for o in obs_list:
            k = self.key(o)
            if k not in self.cache:
                miss.setdefault(k, o)
        if miss:
            ks = list(miss)
            preds = self.fn([miss[k] for k in ks])
            for k, p in zip(ks, preds):
                self.cache[k] = p
        return np.stack([self.cache[self.key(o)] for o in obs_list])


# --------------------------------------------------------------------------- Q1 forecast-level combinations
def _day0(pred):
    return pred[:, :1, :, :1]


class Weighted:
    def __init__(self, fns, weights):
        self.fns, self.w = list(fns), np.asarray(weights, dtype=float)

    def __call__(self, obs_list):
        return sum(w * _day0(f(obs_list)) for w, f in zip(self.w, self.fns))


class HourlyStack:
    """Per-hour linear stacking: pred[h] = sum_m W[h,m] * f_m[h]."""
    def __init__(self, fns, W):
        self.fns, self.W = list(fns), np.asarray(W, dtype=float)

    def __call__(self, obs_list):
        P = np.stack([f(obs_list)[:, 0, :, 0] for f in self.fns], -1)            # (B,24,M)
        return np.einsum("bhm,hm->bh", P, self.W)[:, None, :, None]


def fit_hourly_stack(F, y, lam):
    """F (M,N,24) member forecasts, y (N,24) truth -> W (24,M): ridge shrunk toward equal weights 1/M."""
    M = F.shape[0]
    W = np.zeros((24, M))
    for h in range(24):
        X = F[:, :, h].T
        W[h] = np.linalg.solve(X.T @ X + lam * np.eye(M), X.T @ y[:, h] + lam / M)
    return W


def select_stack_lambda(F_groups, y_groups, lams=(1e2, 1e3, 1e4, 1e5, 1e6, 1e7)):
    """Leave-one-group-out squared error over the groups (folds) -> (best lambda, errors)."""
    errs = {}
    for lam in lams:
        err = 0.0
        for g in range(len(F_groups)):
            Ftr = np.concatenate([F for i, F in enumerate(F_groups) if i != g], 1)
            ytr = np.concatenate([y for i, y in enumerate(y_groups) if i != g], 0)
            W = fit_hourly_stack(Ftr, ytr, lam)
            err += float(((np.einsum("mnh,hm->nh", F_groups[g], W) - y_groups[g]) ** 2).sum())
        errs[lam] = err
    return min(errs, key=errs.get), errs


# --------------------------------------------------------------------------- Q5 volatility regime
def vol_stat(o):
    """Mean over the history days of the within-day hourly price sd."""
    return float(_pp(o).std(0).mean())


class VolRegimeBlend:
    def __init__(self, anchor, model, thr, w_hi=0.75, w_lo=0.25):
        self.anchor, self.model, self.thr, self.w_hi, self.w_lo = anchor, model, float(thr), w_hi, w_lo
        self.counts = {"hi": 0, "lo": 0}

    def __call__(self, obs_list):
        a, m = _day0(self.anchor(obs_list)), _day0(self.model(obs_list))
        ws = []
        for o in obs_list:
            hi = vol_stat(o) > self.thr
            self.counts["hi" if hi else "lo"] += 1
            ws.append(self.w_hi if hi else self.w_lo)
        w = np.asarray(ws)[:, None, None, None]
        return w * a + (1 - w) * m


# --------------------------------------------------------------------------- Q4 trailing-performance allocation
def reconstructable(hist_days, m=None):
    """Lags j whose reconstructed observation still has >= hist_days history columns (j + hist_days <= 7)."""
    return list(range(1, min(m or 7, 7 - hist_days) + 1))


class TrailingSelect:
    """Score each candidate by the realized revenue its forecast would have earned on the reconstructable past
    days (single-day schedule from s0 = 0, battery-specific solver); pick the best (argmax) or weight by
    softmax(score / tau)."""
    def __init__(self, cands, battery, mode="argmax", tau=100.0, hist_days=2, m=5):
        self.cands, self.b, self.mode, self.tau = dict(cands), battery, mode, float(tau)
        self.js = reconstructable(hist_days, m)
        self.counts = {k: 0.0 for k in self.cands}

    def scores(self, o):
        past = [past_day_obs(o, j) for j in self.js]
        R = {}
        for name, f in self.cands.items():
            preds = f([po for po, _ in past])[:, 0, :, 0]
            tot = 0.0
            for p, (_, truth) in zip(preds, past):
                r = solve_exact(p, 0.0, self.b, time_limit=5.0)
                if r.get("actions") is not None:
                    tot += float(-(np.asarray(truth) * r["actions"][:24]).sum())
            R[name] = tot
        return R

    def __call__(self, obs_list):
        out = []
        for o in obs_list:
            R = self.scores(o)
            names = list(R)
            if self.mode == "argmax":
                k = max(names, key=lambda n: R[n])
                self.counts[k] += 1
                out.append(_day0(self.cands[k]([o]))[0])
            else:
                r = np.array([R[n] for n in names])
                w = np.exp((r - r.max()) / self.tau); w = w / w.sum()
                for n, wi in zip(names, w):
                    self.counts[n] += float(wi)
                out.append(sum(wi * _day0(self.cands[n]([o]))[0] for n, wi in zip(names, w)))
        return np.stack(out)


# --------------------------------------------------------------------------- Q3 spread margin
def solve_margin(prices, s0, battery, m, time_limit=10.0):
    """Exact single-day schedule with a spread margin: charging is costed at p+m, discharging credited at p-m
    (m scalar or per-hour). Split charge/discharge formulation: LP for lossless, MILP with exclusive modes for
    lossy (identical to solvers.solve_milp at m = 0). Returns dict(actions, energies, revenue, status)."""
    c = np.asarray(prices, dtype=float).reshape(-1)
    n = len(c)
    mm = np.broadcast_to(np.asarray(m, dtype=float), (n,))
    cc, cd = c + mm, c - mm
    eta = eta_of(battery)
    i = np.arange(n)
    if battery == "lossless":
        # variables: charge[0:n], discharge[n:2n], energy_after[2n:3n]; e_t - e_{t-1} - c_t + d_t = 0
        rows = np.r_[i, i, i, i[1:]]
        cols = np.r_[i, n + i, 2 * n + i, 2 * n + i[:-1]]
        vals = np.r_[-np.ones(n), np.ones(n), np.ones(n), -np.ones(n - 1)]
        A = coo_matrix((vals, (rows, cols)), shape=(n, 3 * n)).tocsc()
        b = np.zeros(n); b[0] = float(s0)
        r = linprog(np.r_[cc, -cd, np.zeros(n)], A_eq=A, b_eq=b,
                    bounds=[(0.0, P_MAX)] * (2 * n) + [(0.0, S_MAX)] * n, method="highs",
                    options={"presolve": True, "time_limit": float(time_limit)})
        if r.x is None:
            return {"status": "failed", "actions": None}
        acts = r.x[:n] - r.x[n:2 * n]
        return {"status": "optimal" if r.status == 0 else "feasible", "actions": acts,
                "energies": np.r_[s0, r.x[2 * n:]], "revenue": float(-(c * acts).sum())}
    # lossy: same structure as solvers.solve_milp (charge, discharge, energy, binary mode)
    rows = np.r_[i, i, i, i[1:], n + i, n + i, 2 * n + i, 2 * n + i]
    cols = np.r_[i, n + i, 2 * n + i, 2 * n + i[:-1], i, 3 * n + i, n + i, 3 * n + i]
    vals = np.r_[-eta * np.ones(n), np.ones(n) / eta, np.ones(n), -np.ones(n - 1),
                 np.ones(n), -P_MAX * np.ones(n), np.ones(n), P_MAX * np.ones(n)]
    A = coo_matrix((vals, (rows, cols)), shape=(3 * n, 4 * n)).tocsc()
    rhs = np.zeros(n); rhs[0] = float(s0)
    cons = LinearConstraint(A, np.r_[rhs, np.full(2 * n, -np.inf)], np.r_[rhs, np.zeros(n), np.full(n, P_MAX)])
    r = milp(c=np.r_[cc, -cd, np.zeros(2 * n)], integrality=np.r_[np.zeros(3 * n), np.ones(n)],
             bounds=Bounds(np.zeros(4 * n), np.r_[np.full(2 * n, P_MAX), np.full(n, S_MAX), np.ones(n)]),
             constraints=cons, options={"time_limit": float(time_limit), "mip_rel_gap": 0.0, "presolve": True})
    if r.x is None:
        return {"status": "failed", "actions": None}
    acts = r.x[:n] - r.x[n:2 * n]
    return {"status": "optimal" if r.status == 0 else "feasible", "actions": acts,
            "energies": np.r_[s0, r.x[2 * n:3 * n]], "revenue": float(-(c * acts).sum())}


class UncertaintyMargin:
    """m = k * mean absolute error of the forecaster over the reconstructable past days."""
    def __init__(self, fn, k, hist_days=2, m=5):
        self.fn, self.k, self.js = fn, float(k), reconstructable(hist_days, m)

    def __call__(self, o):
        past = [past_day_obs(o, j) for j in self.js]
        preds = self.fn([po for po, _ in past])[:, 0, :, 0]
        return self.k * float(np.mean([np.abs(p - t).mean() for p, (_, t) in zip(preds, past)]))


def margin_scheduler(forecast_fn, battery, margin, time_limit=10.0):
    eta = eta_of(battery)

    def f(**o):
        p = point_from_pred(forecast_fn([o])[0])[0]
        m = margin(o) if callable(margin) else margin
        r = solve_margin(p, o["initial_energy"], battery, m, time_limit)
        a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
        return project(a, o["initial_energy"], eta)
    return f


# --------------------------------------------------------------------------- Q2 decision-level portfolio
def policy_scheduler(policies, battery):
    eta = eta_of(battery)

    def f(**o):
        return project(np.mean([p.raw_actions(o, battery) for p in policies], 0), o["initial_energy"], eta)
    return f


def decision_ensemble(schedulers, battery):
    eta = eta_of(battery)

    def f(**o):
        return project(np.mean([s(**o) for s in schedulers], 0), o["initial_energy"], eta)
    return f


# --------------------------------------------------------------------------- specs -> callables
class Context:
    """Member pool for one fold (dev) or one hold-out block.
    fns: name -> forecast fn, or {battery: fn} when the member differs per battery (e.g. the DFL model);
    policies: {battery: [Policy, ...]}; diffusion: (fn, cfg); vol_thr: regime threshold; stack_W: {battery: W}."""
    def __init__(self, fns, policies=None, diffusion=None, hist_days=2, vol_thr=None, stack_W=None):
        self.fns, self.policies, self.diffusion = fns, policies or {}, diffusion
        self.hist_days, self.vol_thr, self.stack_W = hist_days, vol_thr, stack_W or {}

    def fn(self, name, b):
        v = self.fns[name]
        return v[b] if isinstance(v, dict) else v


def build(spec, ctx, b):
    """Spec dict -> ("forecast", fn(obs_list)) or ("scheduler", f(**obs))."""
    t = spec["type"]
    if t == "member":
        return "forecast", ctx.fn(spec["name"], b)
    if t == "anchor":
        if spec["kind"] == "ewma":
            return "forecast", ewma_fn(spec["hl"])
        return "forecast", {"mean7": mean7_fn, "daytype": daytype_fn}[spec["kind"]]
    if t == "bias":
        return "forecast", BiasCorrected(build(spec["base"], ctx, b)[1], ctx.hist_days, shrink=spec["shrink"])
    if t == "weighted":
        return "forecast", Weighted([build(s, ctx, b)[1] for s in spec["parts"]], spec["weights"])
    if t == "stack":
        W = spec.get("W")
        return "forecast", HourlyStack([build(s, ctx, b)[1] for s in spec["parts"]], W if W is not None else ctx.stack_W[b])
    if t == "vol":
        thr = spec.get("thr")
        return "forecast", VolRegimeBlend(build(spec["anchor"], ctx, b)[1], build(spec["model"], ctx, b)[1],
                                          ctx.vol_thr if thr is None else thr, spec.get("w_hi", 0.75), spec.get("w_lo", 0.25))
    if t == "trail":
        return "forecast", TrailingSelect({k: build(s, ctx, b)[1] for k, s in spec["cands"].items()}, b,
                                          spec.get("mode", "argmax"), spec.get("tau", 100.0), ctx.hist_days)
    if t == "margin":
        kind, base = build(spec["base"], ctx, b)
        assert kind == "forecast", "margin needs a forecast-level base"
        margin = spec["m"] if "m" in spec else UncertaintyMargin(base, spec["k"], ctx.hist_days)
        return "scheduler", margin_scheduler(base, b, margin)
    if t == "decision":
        scheds = []
        for name in spec["members"]:
            if name.startswith("pto:"):
                scheds.append(pto_scheduler(ctx.fn(name[4:], b), b))
            elif name == "s3":
                scheds.append(policy_scheduler(ctx.policies[b], b))
            elif name == "s4":
                from .diffusion import scenario_scheduler_factory
                fn, cfg = ctx.diffusion
                scheds.append(scenario_scheduler_factory(cfg)(fn, b))
            elif name == "s5":
                scheds.append(pto_scheduler(ctx.fn("h2", b), b, horizon=2, terminal_value=0.0))
            else:
                raise ValueError(name)
        return "scheduler", decision_ensemble(scheds, b)
    raise ValueError(t)


def evaluate(kind, obj, market, days, b):
    """Consecutive-day rollout of a built variant on one battery -> JSON-able record."""
    if kind == "forecast":
        ev = evaluate_forecaster(obj, market, days, (b,), 1, 0.0)
        r, mae, pred = ev[b], ev["mae"], ev["pred_day0"]
    else:
        r, mae, pred = run_rollout(obj, market, days, b), float("nan"), None
    rec = {"total": r["total_revenue"], "daily": r["daily_revenue"].tolist(), "mae": mae,
           "throughput_mwh_per_day": float(np.abs(r["actions"]).sum() / (2 * len(days))),
           "trade_hours_per_day": float((np.abs(r["actions"]) > 1e-6).sum() / len(days)),
           "runtime_s": r["runtime_s"], "max_day_s": r["max_day_s"], "n_days": int(len(days))}
    counts = getattr(obj, "counts", None)
    if counts:
        rec["counts"] = dict(counts)
    return rec, pred


# --------------------------------------------------------------------------- 090 round-2 wrappers (G3, G4, D2, F3)
class AffineRecal:
    """090-G3: per-hour affine recalibration p'_h = a_h + b_h p_h fitted by ridge (shrunk toward a=0, b=1) on the last m
    reconstructable days (Lago et al. 2021 daily recalibration, 7-day-window version); then shrunk toward the raw forecast."""
    def __init__(self, forecast_fn, hist_days, lam=10.0, shrink=0.5, m=None):
        self.f, self.k, self.lam, self.shrink = forecast_fn, hist_days, float(lam), float(shrink)
        self.m = m or max(1, 7 - hist_days)

    def __call__(self, obs_list):
        out = []
        for o in obs_list:
            pairs = [past_day_obs(o, j) for j in range(1, self.m + 1) if j + self.k <= 7]
            P = self.f([p for p, _ in pairs])[:, 0, :, 0]                                   # (m,24) past forecasts
            Y = np.stack([t for _, t in pairs])                                               # (m,24) realised
            pred = self.f([o]).copy(); p = pred[0, 0, :, 0]
            adj = np.empty(24)
            for h in range(24):
                X = np.stack([np.ones(len(P)), P[:, h]], 1)
                # ridge toward (0,1): minimise |Xw - y|^2 + lam |w - (0,1)|^2
                w = np.linalg.solve(X.T @ X + self.lam * np.eye(2), X.T @ Y[:, h] + self.lam * np.array([0.0, 1.0]))
                adj[h] = w[0] + w[1] * p[h]
            pred[0, 0, :, 0] = (1 - self.shrink) * p + self.shrink * adj
            out.append(pred[0])
        return np.stack(out)


class Adjust:
    """090-F3: p' = scale * wd_scale[weekday] * p + offset[hour] on a base forecast (parameters fitted outside)."""
    def __init__(self, forecast_fn, offset, wd_scale, scale):
        self.f, self.offset, self.wd, self.scale = forecast_fn, np.asarray(offset, float), np.asarray(wd_scale, float), float(scale)

    def __call__(self, obs_list):
        pred = self.f(obs_list).copy()
        for i, o in enumerate(obs_list):
            pred[i, 0, :, 0] = self.scale * self.wd[o["weekday"] - 1] * pred[i, 0, :, 0] + self.offset
        return pred


def gate_features(o, norm):
    """Calendar (13) + extra (50) + volatility (1) + bias (1) -> (65,) gate input (all from the nine inputs)."""
    from .features import obs_to_inputs
    x = obs_to_inputs(o, 1, norm)
    return np.concatenate([x["cal"], x["extra"], [vol_stat(o) / 20.0, 1.0]]).astype(np.float32)


class Gate:
    """090-D2: softmax gate over member forecasts, weights = softmax(W^T phi(o)); W (65, M) fitted outside (SPO+)."""
    def __init__(self, fns, W, norm):
        self.fns, self.W, self.norm = list(fns), np.asarray(W, float), dict(norm)
        self.counts = {f"w{m}": 0.0 for m in range(len(self.fns))}

    def __call__(self, obs_list):
        P = np.stack([_day0(f(obs_list))[:, 0, :, 0] for f in self.fns], -1)                 # (B,24,M)
        Phi = np.stack([gate_features(o, self.norm) for o in obs_list])                       # (B,65)
        z = Phi @ self.W; z -= z.max(1, keepdims=True); w = np.exp(z); w /= w.sum(1, keepdims=True)
        for m in range(w.shape[1]):
            self.counts[f"w{m}"] += float(w[:, m].sum())
        return np.einsum("bhm,bm->bh", P, w)[:, None, :, None]


def saa_scheduler(forecast_fn, battery, K=16, hist_days=2, seed=0, time_limit=20.0):
    """090-G4: sample-average MILP. Scenarios c_k = forecast + bootstrapped per-hour residual vectors of the forecaster over
    the reconstructable past days (K draws with replacement). One schedule w is committed for all scenarios, and the
    objective is linear in prices, so max_w (1/K) sum_k c_k.w == max_w c_bar.w: the SAA MILP IS the point MILP on the
    scenario mean c_bar (checked numerically below). It is therefore a noisy bias correction, not stochastic programming."""
    eta = eta_of(battery); js = reconstructable(hist_days, 5); rng = np.random.default_rng(seed)
    stats = {"max_saa_vs_mean_gap": 0.0}

    def f(**o):
        past = [past_day_obs(o, j) for j in js]
        preds = forecast_fn([po for po, _ in past])[:, 0, :, 0]
        resid = np.stack([t - p for p, (_, t) in zip(preds, past)])                          # (m,24) realised - forecast
        p = point_from_pred(forecast_fn([o])[0])[0]
        scen = p[None, :] + resid[rng.integers(0, len(resid), K)]                              # (K,24)
        c_bar = scen.mean(0)
        r = solve_exact(c_bar, o["initial_energy"], battery, time_limit=time_limit)
        a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
        # numerical check of the identity: mean_k(c_k . a) == c_bar . a
        stats["max_saa_vs_mean_gap"] = max(stats["max_saa_vs_mean_gap"], float(abs((scen @ a).mean() - c_bar @ a)))
        return project(a, o["initial_energy"], eta)
    f.stats = stats
    return f


def build2(spec, ctx, b):
    """build() extension for the 090 spec types; falls back to build()."""
    t = spec["type"]
    if t == "recal":
        return "forecast", AffineRecal(build2(spec["base"], ctx, b)[1], ctx.hist_days, spec.get("lam", 10.0), spec.get("shrink", 0.5))
    if t == "adjust":
        return "forecast", Adjust(build2(spec["base"], ctx, b)[1], spec["offset"], spec["wd_scale"], spec["scale"])
    if t == "gate":
        return "forecast", Gate([build2(s, ctx, b)[1] for s in spec["parts"]], spec["W"], spec["norm"])
    if t == "saa":
        kind, base = build2(spec["base"], ctx, b)
        assert kind == "forecast"
        return "scheduler", saa_scheduler(base, b, spec.get("K", 16), ctx.hist_days, spec.get("seed", 0))
    if t == "weighted":
        return "forecast", Weighted([build2(s, ctx, b)[1] for s in spec["parts"]], spec["weights"])
    return build(spec, ctx, b)
