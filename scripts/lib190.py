"""190 harness additions (prereg results/190_FRAME_SHIFT_COUPLING_PREREGISTRATION.md): member sets of the seasonal-shift testbed,
runs whose member set can change at block boundaries (periodic-refit simulation), and the in-run learning candidates:
H  frozen backbone + online ridge re-estimation of the final linear layer (prior = trained weights),
N  input-side re-normalisation (running statistics of the run replace the training constants),
L  rolling per-hour ridge (LEAR-like) on a library of training days plus the revealed days of the run,
A  analog-day library (nearest net-load-forecast shapes; deviation from the 7-day mean transferred to today).
Wrapper protocol as in 150: wrapper(o, p_hat) -> adjusted forecast; one fresh object per rollout."""
from __future__ import annotations
import copy
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
import bess.combo as C
from bess.data import cv_folds, split
from bess.features import obs_to_inputs
from bess.train import stack_inputs, to_torch
from lib150 import DEV_DIRS, FWD_DIRS, SEEDS, blend_fns, day0, rdir

SETS_DIRS = {"cbest": {"lossless": "190_sets/dfl_44", "lossy": "190_sets/dfl_44"},
             "ebest": {"lossless": "190_sets/e5fourier_dfl", "lossy": "190_sets/e1full_mse"},
             "tlspo": {"lossy": "190_sets/tl_spo_a0.5"}}
SRC_DIRS = {"dev": DEV_DIRS, "fwd": FWD_DIRS, "sets": SETS_DIRS}
SET_TRAIN = {"rev": (3, 4, 5, 6, 7, 8, 9), "rev_p0": (3, 4, 5, 6, 7, 8, 9, 0), "rev_p01": (3, 4, 5, 6, 7, 8, 9, 0, 1),
             "rev_p0w3": (3, 4, 5, 6, 7, 8, 9, 0), "rev_p01w3": (3, 4, 5, 6, 7, 8, 9, 0, 1),
             "stl_p6": (0, 1, 2, 6), "stl_p67": (0, 1, 2, 6, 7), "stl_p6w3": (0, 1, 2, 6), "stl_p67w3": (0, 1, 2, 6, 7)}
# run name -> blocks, static member set (source, fname), matched reference per block, refit schedules per block
RUNS = {
    "REV": {"blocks": (0, 1, 2), "static": ("sets", "rev"), "matched": [("dev", "dev_fold_0"), ("dev", "dev_fold_1"), ("dev", "dev_fold_2")],
            "refit": {"r28": [("sets", "rev"), ("sets", "rev_p0"), ("sets", "rev_p01")], "r28w3": [("sets", "rev"), ("sets", "rev_p0w3"), ("sets", "rev_p01w3")]}},
    "STL": {"blocks": (6, 7, 8), "static": ("fwd", "fwd_3"), "matched": [("fwd", "fwd_6"), ("fwd", "fwd_7"), ("fwd", "fwd_8")],
            "matched2": [("dev", "dev_fold_6"), ("dev", "dev_fold_7"), ("dev", "dev_fold_8")],
            "refit": {"r28": [("fwd", "fwd_3"), ("sets", "stl_p6"), ("sets", "stl_p67")], "r28w3": [("fwd", "fwd_3"), ("sets", "stl_p6w3"), ("sets", "stl_p67w3")]}},
    "STALE4": {"blocks": (6, 7, 8), "static": ("fwd", "fwd_4"), "matched": [("fwd", "fwd_6"), ("fwd", "fwd_7"), ("fwd", "fwd_8")], "refit": {}},
    "STALE5": {"blocks": (6, 7, 8), "static": ("fwd", "fwd_5"), "matched": [("fwd", "fwd_6"), ("fwd", "fwd_7"), ("fwd", "fwd_8")], "refit": {}},
    "LONG3": {"blocks": (3, 4, 5), "static": ("fwd", "fwd_3"), "matched": [("fwd", "fwd_3"), ("fwd", "fwd_4"), ("fwd", "fwd_5")],
              "matched2": [("dev", "dev_fold_3"), ("dev", "dev_fold_4"), ("dev", "dev_fold_5")], "refit": {}},
}


def library_days(source, fname):
    """Training days of a member set (no duplicates) = the library of L and A."""
    devb = split()["dev_blocks"]
    if source == "dev":
        return np.asarray(cv_folds()[int(fname.rsplit("_", 1)[1])][0])
    if source == "fwd":
        return np.concatenate([np.asarray(devb[k]) for k in range(int(fname.rsplit("_", 1)[1]))])
    return np.concatenate([np.asarray(devb[k]) for k in SET_TRAIN[fname]])


def load_set(spec, b, source, fname, seeds=SEEDS):
    aliases = [p["name"] for p in spec["parts"] if p["type"] == "member"]
    return {a: C.load_members(rdir(SRC_DIRS[source][a][b]), fname, seeds) for a in aliases}


def day_index(market, o):
    return int(np.where((market.month == o["month"]) & (market.dom == o["day"]))[0][-1]) - 7


class Segmented:
    """Raw day-0 forecast whose member set depends on the block of the day (static = the same set everywhere)."""
    def __init__(self, market, spec, b, blocks, sets, seeds=SEEDS):
        devb = split()["dev_blocks"]; self.market = market; self.block_of = {}
        for k in blocks:
            for d in np.asarray(devb[k]):
                self.block_of[int(d)] = k
        self.fn = {}; cache = {}
        for k, (source, fname) in zip(blocks, sets):
            if (source, fname) not in cache:
                cache[(source, fname)] = blend_fns(spec, load_set(spec, b, source, fname, seeds), b)[0]
            self.fn[k] = cache[(source, fname)]

    def __call__(self, o):
        return day0(self.fn[self.block_of[day_index(self.market, o)]], o)


# ----------------------------------------------------------------------------- member-level adapters (H, N)
class _Adaptive:
    """Base of the member-level candidates: holds private copies of the members, exposes .members for bess.combo and a wrapper call."""
    pairs = []; pending = None

    def bind(self, spec, b):
        self.fn = blend_fns(spec, {a: ad for a, ad in self.members.items()}, b, cached=False)[0]; return self

    def reset(self):
        assert not self.started, "one adapter object per rollout"

    def __call__(self, o, p_hat):
        self.started = True; self.observe(o)
        return day0(self.fn, o)


class HeadRidge(_Adaptive):
    """H: per member, theta = [w; b] of the final nn.Linear re-estimated each day by ridge around the trained theta0 on the revealed
    days' (hour-token features, normalised price): theta = theta0 + (Z'Z + lam*d*I)^-1 Z'(t - Z theta0). lam = None never updates."""
    def __init__(self, members_by_alias, lam, only_mse=False):
        self.started = False; self.lam = lam; self.members = {}; self.state = []
        for a, mem in members_by_alias.items():
            out = []
            for m, n, c in mem:
                adapt = (lam is not None) and (not only_mse or c.get("loss", "mse") == "mse")
                m2 = copy.deepcopy(m) if adapt else m
                out.append((m2, n, c))
                if adapt:
                    assert c.get("head", "decoder") == "today_linear" and c.get("target_mode", "mean") == "mean" and m2.out.out_features == 1
                    d = m2.out.in_features
                    th0 = np.r_[m2.out.weight.detach().numpy().reshape(-1), m2.out.bias.detach().numpy().reshape(-1)].astype(np.float64)
                    self.state.append({"m": m2, "n": n, "c": c, "th0": th0, "A": np.zeros((d + 1, d + 1)), "g": np.zeros(d + 1), "Z": None, "d": d})
            self.members[a] = out
        self.n_updates = 0; self.max_rel_change = 0.0

    def _features(self, st, o):
        box = {}
        h = st["m"].out.register_forward_hook(lambda mod, inp, out: box.__setitem__("z", inp[0].detach().numpy()[0].astype(np.float64)))
        X = stack_inputs([obs_to_inputs(o, st["c"]["hist_days"], st["n"], today_channels=st["c"].get("today_channels"), hist_clip=st["c"].get("hist_clip"))])
        with torch.no_grad():
            st["m"](to_torch(X, "cpu"))
        h.remove(); z = box["z"]; assert z.shape == (24, st["d"])
        return np.c_[z, np.ones(24)]

    def observe(self, o):
        y = np.asarray(o["past_realized_da_prices"], float)[:, 0]
        for st in self.state:
            if st["Z"] is not None:
                t = (y - st["n"]["price_mean"]) / st["n"]["price_std"]; Z = st["Z"]
                st["A"] += Z.T @ Z; st["g"] += Z.T @ (t - Z @ st["th0"])
                dth = np.linalg.solve(st["A"] + self.lam * st["d"] * np.eye(st["d"] + 1), st["g"]); th = st["th0"] + dth
                with torch.no_grad():
                    st["m"].out.weight.copy_(torch.as_tensor(th[:-1], dtype=torch.float32).reshape(1, -1)); st["m"].out.bias.copy_(torch.as_tensor(th[-1:], dtype=torch.float32))
                self.max_rel_change = max(self.max_rel_change, float(np.linalg.norm(dth) / (np.linalg.norm(st["th0"]) + 1e-12)))
            st["Z"] = self._features(st, o)
        self.n_updates += 1


class Renorm(_Adaptive):
    """N: normalisation constants replaced by (1-a) x training value + a x running value over the run (initial 7-day history +
    revealed days, equal weights). kind 'load' = fc_mean/fc_std/load_mean/load_std; 'price' = price_mean/price_std. a = 0 never changes."""
    KEYS = {"load": (("fc_mean", "fc_std", "fc"), ("load_mean", "load_std", "load")), "price": (("price_mean", "price_std", "price"),)}

    def __init__(self, members_by_alias, kind, a):
        self.started = False; self.kind = kind; self.a = float(a); self.members = {}; self.norms = []
        for al, mem in members_by_alias.items():
            out = []
            for m, n, c in mem:
                n2 = dict(n); out.append((m, n2, c)); self.norms.append((n, n2))
            self.members[al] = out
        self.pool = {"fc": [], "load": [], "price": []}; self.first = True

    def observe(self, o):
        pf = np.asarray(o["past_net_load_forecasts"], float); pl = np.asarray(o["past_realized_net_load"], float); pp = np.asarray(o["past_realized_da_prices"], float)
        cols = range(pf.shape[1]) if self.first else [0]
        for j in cols:
            self.pool["fc"].append(pf[:, j]); self.pool["load"].append(pl[:, j]); self.pool["price"].append(pp[:, j])
        self.first = False
        if self.a == 0.0:
            return
        fc_now = np.concatenate(self.pool["fc"] + [np.asarray(o["net_load_forecast"], float).reshape(24)])
        stats = {"fc": (fc_now.mean(), fc_now.std()), "load": (np.concatenate(self.pool["load"]).mean(), np.concatenate(self.pool["load"]).std()),
                 "price": (np.concatenate(self.pool["price"]).mean(), np.concatenate(self.pool["price"]).std())}
        for n0, n2 in self.norms:
            for km, ks, src in self.KEYS[self.kind]:
                n2[km] = (1 - self.a) * n0[km] + self.a * float(stats[src][0]); n2[ks] = max((1 - self.a) * n0[ks] + self.a * float(stats[src][1]), 1e-3)


# ----------------------------------------------------------------------------- library models (L, A)
WEEKEND = (1, 7)


def lear_x(o):
    pp = np.asarray(o["past_realized_da_prices"], float); pf = np.asarray(o["past_net_load_forecasts"], float); fc = np.asarray(o["net_load_forecast"], float).reshape(24)
    wd = np.zeros(7); wd[int(o["weekday"]) - 1] = 1.0
    X = np.empty((24, 17))
    for h in range(24):
        X[h] = np.r_[pp[h, 0], pp[h, 1], pp[h, 2], pp[h, 6], pp[:, 0].min(), pp[:, 0].max(), pp[23, 0], fc[h] / 1000.0, pf[h, 0] / 1000.0, pf[h, 6] / 1000.0, wd]
    return X


class _Library:
    """Shared plumbing: library = training days of the member set (features from market.obs) + revealed days of the run."""
    pairs = []; pending = None

    def __init__(self, market, lib_days, run_days, mix=0.15, standalone=False, grow=True):
        assert not set(np.asarray(lib_days).tolist()) & set(np.asarray(run_days).tolist()), "GL: library must not contain run days"
        self.market, self.mix, self.standalone, self.grow = market, mix, standalone, grow
        self.lib = [(market.obs(int(d), 5.0, 0), market.price[int(d) + 7].astype(float)) for d in lib_days]
        self.revealed = []; self.pend = None; self.started = False

    def reset(self):
        assert not self.started

    def __call__(self, o, p_hat):
        self.started = True
        if self.pend is not None:
            self.revealed.append((self.pend, np.asarray(o["past_realized_da_prices"], float)[:, 0].copy()))
        x = self.predict(o); self.pend = o
        return x if self.standalone else (1 - self.mix) * np.asarray(p_hat, float) + self.mix * x


class RollingRidge(_Library):
    """L: 24 per-hour ridge models (alpha 1 on standardised features). mode glob = equal weights, w5 = revealed days x 5,
    win = mean of glob and a model on the last 28 revealed days only (once 14 are revealed)."""
    def __init__(self, *a, mode="glob", alpha=1.0, **k):
        super().__init__(*a, **k); self.mode, self.alpha = mode, alpha
        self.Xl = np.stack([lear_x(o) for o, _ in self.lib]); self.Yl = np.stack([y for _, y in self.lib])       # (n,24,17), (n,24)
        self.Xr = []; self.n_seen = 0

    @staticmethod
    def _fit_predict(X, Y, w, x, alpha):
        out = np.empty(24)
        for h in range(24):
            Xh, yh = X[:, h, :], Y[:, h]; ws = w / w.sum()
            mu = (ws[:, None] * Xh).sum(0); sd = np.sqrt((ws[:, None] * (Xh - mu) ** 2).sum(0)) + 1e-9; Z = (Xh - mu) / sd; ym = float((ws * yh).sum())
            beta = np.linalg.solve(Z.T @ (w[:, None] * Z) + alpha * np.eye(Z.shape[1]), Z.T @ (w * (yh - ym)))
            out[h] = ym + ((x[h] - mu) / sd) @ beta
        return out

    def predict(self, o):
        while self.n_seen < len(self.revealed):
            self.Xr.append(lear_x(self.revealed[self.n_seen][0])); self.n_seen += 1
        x = lear_x(o); use = self.grow and len(self.revealed) > 0
        X = np.concatenate([self.Xl, np.stack(self.Xr)]) if use else self.Xl
        Y = np.concatenate([self.Yl, np.stack([y for _, y in self.revealed])]) if use else self.Yl
        w = np.ones(len(X))
        if use and self.mode == "w5":
            w[len(self.Xl):] = 5.0
        p = self._fit_predict(X, Y, w, x, self.alpha)
        if self.mode == "win" and len(self.revealed) >= 14:
            Xw = np.stack(self.Xr[-28:]); Yw = np.stack([y for _, y in self.revealed[-28:]])
            p = 0.5 * p + 0.5 * self._fit_predict(Xw, Yw, np.ones(len(Xw)), x, self.alpha)
        return p


class Analog(_Library):
    """A: K nearest days by the standardised 24-h net-load-forecast shape (RMS distance in sd units, +1 if the weekend/weekday type
    differs); forecast = today's 7-day mean + weighted mean of the neighbours' (price - their own 7-day mean), w ~ 1/(d + 0.1)."""
    def __init__(self, *a, K=15, **k):
        super().__init__(*a, **k); self.K = K
        F = np.stack([np.asarray(o["net_load_forecast"], float).reshape(24) for o, _ in self.lib]); self.mu, self.sd = F.mean(0), F.std(0) + 1e-9
        self.items = [self._item(o, y) for o, y in self.lib]; self.n_seen = 0

    def _item(self, o, y):
        z = (np.asarray(o["net_load_forecast"], float).reshape(24) - self.mu) / self.sd
        return z, float(int(o["weekday"]) in WEEKEND), y - np.asarray(o["past_realized_da_prices"], float).mean(1)

    def predict(self, o):
        if self.grow:
            while self.n_seen < len(self.revealed):
                self.items.append(self._item(*self.revealed[self.n_seen])); self.n_seen += 1
        z = (np.asarray(o["net_load_forecast"], float).reshape(24) - self.mu) / self.sd; we = float(int(o["weekday"]) in WEEKEND)
        Zs = np.stack([it[0] for it in self.items]); d = np.sqrt(((Zs - z) ** 2).mean(1)) + np.array([0.0 if it[1] == we else 1.0 for it in self.items])
        nn = np.argsort(d)[:self.K]; w = 1.0 / (d[nn] + 0.1); w /= w.sum()
        return np.asarray(o["past_realized_da_prices"], float).mean(1) + sum(wi * self.items[i][2] for wi, i in zip(w, nn))
