"""220 A / B (prereg results/220_SPIKE_BLACK_SWAN_PREREGISTRATION.md): price-spike days on the shipped blend's dev out-of-fold forecasts.
  diag   A1 within-day revenue / same-start-SoC daily oracle / regret on spike days and the rest, for W0 (blend), W1 (blend + hour bias)
            and mean7; per event
         A2 decision-time scores ranking the spike days (AUC), predicted / realised peak, first day of each event
         A3 the 190-E0 hindsight end-of-day-energy path replayed day by day; share of the cross-day ceiling inside spike neighbourhoods
         A4 perfect knowledge of the spike hours (>= 150 $/MWh) and their height on spike days, everything else unchanged
         A5 the ceilings at the test scale against the gap to first place
  cpu    B1 cluster following (yesterday's realised peak >= theta_q -> mix yesterday's price curve into the forecast)
         B2 hour-bias correction with clipped residuals (control: W1)
         B3 day-type anchor switched from the mean to the per-hour median when the 7-day window holds a spike
  carry  (amendment 1) A3b hindsight ceiling of the end-of-day energy when it may be chosen only on gate days (yesterday's realised peak
            >= theta_q); C1 terminal value lambda x yesterday's hours 1-9 maximum price on gate days
  score  verdict table and per-fold series for postflight shape
Thresholds of every candidate are estimated on the training days of the fold only. Hold-out days never appear (assert).
usage: python scripts/220_spike.py --stage diag|cpu|carry|score [--procs 10]
"""
from __future__ import annotations
import argparse, importlib.util, json, site, sys, time
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from lib100 import Blend, incumbent_fold_totals
from lib150 import schedule
from lib220 import B, FRAME, GAP_FIRST, SPIKE_SENS, SPIKE_USD, TEST_SCALE, Y_DEV, events, spike_days
from bess.battery import S_MAX, eta_of, project
from bess.data import cv_folds, load_market, split
from bess.evaluator import run_rollout
from bess.online import HourBias
from bess.solvers import solve_exact
TOL = 0.01; WEEKEND = (1, 7)
B1_Q = (0.90, 0.95); B1_W = (0.25, 0.5, 1.0); B2_Q = (0.95, 0.99); B3_Q = (0.90, 0.95)
_G = {}


def init():
    mk = load_market(); folds = cv_folds(); hold = set(np.concatenate(split()["holdout_blocks"]).tolist())
    for tr, te in folds:
        assert not (set(np.asarray(tr).tolist()) | set(np.asarray(te).tolist())) & hold, "GH: hold-out days must not appear"
    _G.update(market=mk, folds=folds, blend=Blend(mk, folds))


def roll(days, b, fc_of, wrapper=None, tv_of=None):
    """Consecutive rollout from a full battery. fc_of(o) -> (24,) forecast; wrapper(o, p) -> adjusted forecast. Returns daily revenue,
    the start energy of every day, the actions and the forecasts handed to the solver."""
    mk = _G["market"]; sent = []
    if wrapper is not None and hasattr(wrapper, "reset"):
        wrapper.reset()

    def sched(**o):
        p = np.asarray(fc_of(o), float); q = p if wrapper is None else np.asarray(wrapper(o, p), float)
        sent.append(q.copy())
        if tv_of is not None and tv_of(o) > 0.0:             # terminal value (USD per MWh of end-of-day stored energy) on gate days only
            s = float(o["initial_energy"]); return project(np.asarray(solve_exact(q, s, b, terminal_value=float(tv_of(o)))["actions"][:24], float), s, eta_of(b))
        return schedule(q, float(o["initial_energy"]), b)
    r = run_rollout(sched, mk, days, b)
    s0 = np.r_[S_MAX, [float(np.clip(e[-1], 0.0, S_MAX)) for e in r["energies"][:-1]]]
    return {"daily": np.asarray(r["daily_revenue"], float), "s0": s0, "actions": np.asarray(r["actions"], float), "sent": np.asarray(sent)}


def oracle_same_soc(days, b, s0):
    mk = _G["market"]; eta = eta_of(b); out = []
    for d, s in zip(days, s0):
        p = mk.price[int(d) + 7]; a = project(solve_exact(p, float(s), b)["actions"], float(s), eta); out.append(float(-(p * a).sum()))
    return np.asarray(out)


def blend_fc(b):
    bl = _G["blend"]; P = bl.pred(b, "ens")
    return lambda o: P[bl.row(o)]


def mean7_fc(o):
    return np.asarray(o["past_realized_da_prices"], float).mean(1)


def auc(score, label):
    s = np.asarray(score, float); y = np.asarray(label, bool); r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0
    for v in np.unique(s):                                    # mid-ranks for ties
        m = s == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)) if n1 and n0 else float("nan")


# ----------------------------------------------------------------------------- diag
def diag_fold(task):
    """One fold, one battery: W0 / W1 / mean7 rollouts with the same-start-SoC oracle, A3 replay, A4 spike-hour oracle."""
    fi, b = task; mk = _G["market"]; te = np.asarray(_G["folds"][fi][1]); Y = mk.price[te + 7]; fc = blend_fc(b); out = {"fold": fi, "battery": b, "days": te.tolist()}
    for name, f, w in (("W0", fc, None), ("W1", fc, HourBias(0.25, m=5)), ("mean7", mean7_fc, None)):
        r = roll(te, b, f, w); orc = oracle_same_soc(te, b, r["s0"])
        out[name] = {"daily": r["daily"].tolist(), "oracle": orc.tolist(), "end_soc_pos": int((np.r_[r["s0"][1:], 0.0] > 1e-6).sum())}
        if name == "W0":
            w0 = r
    # A4: on spike days the hours whose true price is at or above the label threshold carry the true price
    lab = spike_days(mk, te); row_of = {(int(mk.month[d + 7]), int(mk.dom[d + 7])): i for i, d in enumerate(te)}

    def fc_spk(o):
        p = np.asarray(fc(o), float).copy(); i = row_of[(o["month"], o["day"])]
        if lab[i]:
            m = Y[i] >= SPIKE_USD; p[m] = Y[i][m]
        return p
    r4 = roll(te, b, fc_spk); out["A4"] = {"daily": r4["daily"].tolist(), "changed_days": int((np.abs(r4["sent"] - w0["sent"]).max(1) > 0).sum()),
                                           "schedule_changed_days": int((np.abs(r4["actions"] - w0["actions"]).max(1) > 1e-9).sum())}
    # A3: replay of the stored hindsight-best end-of-day-energy path (190-E0) on the blend's own daily plans
    spec = importlib.util.spec_from_file_location("x190", ROOT / "scripts/190_crossday.py"); x190 = importlib.util.module_from_spec(spec); spec.loader.exec_module(x190)
    cell = next(c for c in json.load(open(ROOT / "results/190_frame/raw_e0.json"))["cells"] if c["fold"] == fi and c["battery"] == b)
    path = list(cell["path"]) + [None]; s = S_MAX; hd = []; ends = []
    for i, d in enumerate(te):
        a, e_end = x190.pinned(w0["sent"][i], float(s), path[i], b); hd.append(float(-(Y[i] * a).sum())); s = float(path[i]) if path[i] is not None else float(np.clip(e_end, 0.0, S_MAX)); ends.append(s)   # the DP chains on the grid value
    out["A3"] = {"hindsight_daily": hd, "end_energy": ends, "ub_stored": cell["ub"], "myopic_stored": cell["myopic"]}
    return out


def stage_diag(procs):
    init(); mk = _G["market"]; folds = _G["folds"]; bl = _G["blend"]; t0 = time.time()
    with Pool(procs, initializer=init) as pool:
        cells = pool.map(diag_fold, [(fi, b) for b in B for fi in range(len(folds))], chunksize=1)
    days = np.concatenate([np.asarray(te) for _, te in folds]); fold_of = np.concatenate([np.full(len(te), i) for i, (_, te) in enumerate(folds)])
    Ymax = mk.price[days + 7].max(1); res = {"definitions": {"spike_day": f"realised daily maximum price >= {SPIKE_USD} $/MWh (sensitivity {SPIKE_SENS})",
           "event": "spike days at most 2 days apart", "neighbourhood": "every spike day with the day before and the day after, inside the same fold",
           "regret": "same-start-SoC daily perfect-foresight revenue - realised revenue", "test_scale": TEST_SCALE}, "gates": {}, "batteries": {}}
    lab = Ymax >= SPIKE_USD; ev = events(days, lab); inc = incumbent_fold_totals(); t150 = json.load(open(ROOT / "results/150_online/table.json"))["dev"]["table"]
    res["days"] = days.tolist(); res["fold_of"] = fold_of.tolist(); res["daily_max"] = Ymax.tolist(); res["events"] = ev
    res["event_dates"] = [[f"{int(mk.month[d + 7]):02d}-{int(mk.dom[d + 7]):02d}" for d in e] for e in ev]
    # neighbourhood mask (same fold only)
    pos = {int(d): i for i, d in enumerate(days)}; nb = np.zeros(len(days), bool)
    for d in days[lab]:
        for x in (d - 1, d, d + 1):
            if int(x) in pos and fold_of[pos[int(x)]] == fold_of[pos[int(d)]]:
                nb[pos[int(x)]] = True
    # A2 scores (battery-independent ones first)
    obs = [mk.obs(int(d), 5.0, 0) for d in days]
    s2 = np.array([np.asarray(o["past_realized_da_prices"], float).mean(1).max() for o in obs]); s3 = np.array([np.asarray(o["past_realized_da_prices"], float)[:, 0].max() for o in obs])
    s4 = np.array([np.asarray(o["net_load_forecast"], float).max() - np.asarray(o["past_net_load_forecasts"], float).max() for o in obs])
    ok = True
    for b in B:
        cs = sorted([c for c in cells if c["battery"] == b], key=lambda c: c["fold"]); R = {}
        cat = lambda name, key: np.concatenate([np.asarray(c[name][key], float) for c in cs])
        # gates
        g0 = max(abs(float(np.sum(c["W0"]["daily"])) - inc[b][f"dev_fold_{c['fold']}/ens"]) for c in cs)
        g0w1 = abs(float(cat("W1", "daily").sum()) - t150[f"identity|{b}"]["W1:s0.25"]["total"])
        hd = cat("A3", "hindsight_daily"); w0 = cat("W0", "daily"); g = hd - w0
        ga3 = max(abs(float(np.sum(c["A3"]["hindsight_daily"]) - np.sum(c["W0"]["daily"])) - c["A3"]["ub_stored"]) for c in cs)
        g2 = bool(all(np.sum(c[n]["daily"]) <= np.sum(c[n]["oracle"]) + 1e-6 for c in cs for n in ("W0", "W1", "mean7")))
        res["gates"][b] = {"G0_W0_max_abs": g0, "G0_W1_abs": g0w1, "GA3_max_abs": ga3, "G2": g2, "pass": bool(g0 <= TOL and g0w1 <= TOL and ga3 <= TOL and g2)}
        ok &= res["gates"][b]["pass"]
        # A1
        a1 = {}
        for name in ("W0", "W1", "mean7"):
            rev, orc = cat(name, "daily"), cat(name, "oracle"); reg = orc - rev; a1[name] = {"total": float(rev.sum()), "oracle": float(orc.sum()), "regret": float(reg.sum())}
            for thr in SPIKE_SENS:
                m = Ymax >= thr
                a1[name][f"ge{thr:g}"] = {"n_days": int(m.sum()), "rev": float(rev[m].sum()), "oracle": float(orc[m].sum()), "capture": float(rev[m].sum() / orc[m].sum()), "regret": float(reg[m].sum()),
                                          "regret_share": float(reg[m].sum() / reg.sum()), "rev_share": float(rev[m].sum() / rev.sum()), "capture_other": float(rev[~m].sum() / orc[~m].sum()),
                                          "regret_other": float(reg[~m].sum())}
            a1[name]["per_event"] = [{"dates": res["event_dates"][k], "n": len(e), "rev": float(sum(rev[pos[d]] for d in e)), "oracle": float(sum(orc[pos[d]] for d in e)),
                                      "regret": float(sum(reg[pos[d]] for d in e))} for k, e in enumerate(ev)]
            a1[name]["per_day_regret_spike"] = {f"{int(mk.month[d + 7]):02d}-{int(mk.dom[d + 7]):02d}": float(reg[pos[int(d)]]) for d in days[lab]}
        a1["W1_minus_W0"] = {"all": float(cat("W1", "daily").sum() - w0.sum()), "spike_days": float((cat("W1", "daily") - w0)[lab].sum()), "other_days": float((cat("W1", "daily") - w0)[~lab].sum())}
        R["A1"] = a1
        # A2
        P = bl.pred(b, "ens"); rows = np.array([bl.row(o) for o in obs]); s1 = P[rows].max(1); ratio = s1[lab] / Ymax[lab]
        p90 = float(np.percentile(s1[~lab], 90)); first = [int(e[0]) for e in ev]
        R["A2"] = {"auc": {f"ge{thr:g}": {"s1_blend_peak": auc(s1, Ymax >= thr), "s2_mean7_peak": auc(s2, Ymax >= thr), "s3_yesterday_peak": auc(s3, Ymax >= thr), "s4_load_fc_excess": auc(s4, Ymax >= thr)} for thr in SPIKE_SENS},
                   "peak_ratio_median": float(np.median(ratio)), "peak_ratio_min": float(ratio.min()), "peak_ratio_max": float(ratio.max()),
                   "peak_hour_hit": float(np.mean(P[rows][lab].argmax(1) == mk.price[days[lab] + 7].argmax(1))),
                   "s1_p90_non_spike": p90, "first_day_of_event": [{"date": res["event_dates"][k][0], "s1": float(s1[pos[d]]), "realised_peak": float(Ymax[pos[d]]), "above_p90": bool(s1[pos[d]] > p90),
                                                                     "s3_yesterday_peak": float(s3[pos[d]])} for k, d in enumerate(first)]}
        # A3
        R["A3"] = {"ub_e": float(g.sum()), "neighbourhood_days": int(nb.sum()), "neighbourhood_sum": float(g[nb].sum()), "neighbourhood_share": float(g[nb].sum() / g.sum()), "other_sum": float(g[~nb].sum()),
                   "per_fold_ub": [float(g[fold_of == i].sum()) for i in range(len(folds))], "per_fold_neighbourhood": [float(g[(fold_of == i) & nb].sum()) for i in range(len(folds))],
                   "per_event": [{"dates": res["event_dates"][k], "sum": float(sum(g[pos[x]] for x in sorted({y for d in e for y in (d - 1, d, d + 1) if y in pos and fold_of[pos[y]] == fold_of[pos[d]]})))} for k, e in enumerate(ev)],
                   "trigger_2Y": bool(g[nb].sum() >= 2 * Y_DEV[b]), "daily_gain": g.tolist(), "end_energy": cat("A3", "end_energy").tolist()}
        # A4
        d4 = cat("A4", "daily") - w0
        R["A4"] = {"delta": float(d4.sum()), "delta_spike_days": float(d4[lab].sum()), "delta_other_days": float(d4[~lab].sum()), "changed_days": int(sum(c["A4"]["changed_days"] for c in cs)),
                   "schedule_changed_days": int(sum(c["A4"]["schedule_changed_days"] for c in cs)), "per_fold": [float(d4[fold_of == i].sum()) for i in range(len(folds))]}
        # A5
        reg0 = cat("W0", "oracle") - w0
        R["A5"] = {"scale": TEST_SCALE, "gap_first": GAP_FIRST[b], "within_day_ceiling_dev": float(reg0[lab].sum()), "within_day_ceiling_test": float(reg0[lab].sum() * TEST_SCALE),
                   "spike_hour_oracle_test": float(d4.sum() * TEST_SCALE), "cross_day_neighbourhood_test": float(g[nb].sum() * TEST_SCALE)}
        res["batteries"][b] = R
    res["void"] = not ok; res["time_s"] = time.time() - t0
    if not ok:
        res["batteries"] = {}
    FRAME.mkdir(parents=True, exist_ok=True); (FRAME / "diag.json").write_text(json.dumps(res, indent=1))
    print("gates", json.dumps(res["gates"]), "void", res["void"], flush=True)


# ----------------------------------------------------------------------------- B candidates
class ClusterFollow:
    """B1: yesterday's realised peak >= theta -> p' = (1 - w) p_hat + w * yesterday's price curve."""
    def __init__(self, theta, w):
        self.theta, self.w = float(theta), float(w); self.fired = []

    def reset(self):
        self.fired = []

    def __call__(self, o, p):
        y1 = np.asarray(o["past_realized_da_prices"], float)[:, 0]; f = bool(y1.max() >= self.theta); self.fired.append(f)
        return (1.0 - self.w) * p + self.w * y1 if f else p


class HourBiasClip(HourBias):
    """B2: the hour-bias correction with every revealed residual clipped to [-c, c] before averaging."""
    def __init__(self, c):
        self.c = float(c); super().__init__(0.25, m=5)

    def adjust(self, p):
        if not self.pairs:
            return p
        r = np.mean([np.clip(ph - y, -self.c, self.c) for ph, y in self.pairs[-self.m:]], 0)
        return p - self.shrink * r


class AnchorMedian:
    """B3: when the 7-day window holds a price >= theta (theta None = always), the day-type anchor inside the blend is the per-hour median of
    the same-day-type history days instead of their mean. w_anchor is the anchor's weight in the blend."""
    def __init__(self, theta, w_anchor):
        self.theta, self.wa = theta, float(w_anchor); self.fired = []

    def reset(self):
        self.fired = []

    def __call__(self, o, p):
        pp = np.asarray(o["past_realized_da_prices"], float); f = bool(self.theta is None or pp.max() >= self.theta); self.fired.append(f)
        if not f:
            return p
        we = o["weekday"] in WEEKEND; same = [j for j in range(pp.shape[1]) if (((o["weekday"] - 1 - (j + 1)) % 7 + 1) in WEEKEND) == we]
        h = pp[:, same] if same else pp
        return p + self.wa * (np.median(h, 1) - h.mean(1))


class Chain:
    """candidate first, then the hour-bias correction on the candidate's output."""
    def __init__(self, cand, w1):
        self.cand, self.w1 = cand, w1

    def reset(self):
        self.cand.reset(); self.w1.reset()

    def __call__(self, o, p):
        return self.w1(o, self.cand(o, p))


def cpu_fold(task):
    fi, b = task; mk = _G["market"]; bl = _G["blend"]; tr, te = (np.asarray(x) for x in _G["folds"][fi]); fc = blend_fc(b); lab = spike_days(mk, te)
    dmax_tr = mk.price[tr + 7].max(1); P = bl.pred(b, "ens"); pos = {int(d): i for i, d in enumerate(bl.days)}; rows_tr = np.array([pos[int(d)] for d in tr])
    absres = np.abs(P[rows_tr] - bl.Y[rows_tr]).reshape(-1); wa = dict(zip([p.get("kind", p.get("name")) for p in bl.specs[b]["spec"]["parts"]], bl.specs[b]["spec"]["weights"]))["daytype"]
    out = {"fold": fi, "battery": b, "cells": {}, "thresholds": {}}; base = {"W0": roll(te, b, fc), "W1": roll(te, b, fc, HourBias(0.25, m=5))}
    out["ctl"] = {k: v["daily"].tolist() for k, v in base.items()}; out["oracle"] = float(oracle_same_soc(te, b, base["W0"]["s0"]).sum())

    def run(name, make, ctl="both"):
        c = {}
        for cn in (("W0", "W1") if ctl == "both" else (ctl,)):
            w = make(); r = roll(te, b, fc, w if cn == "W0" or ctl == "W1" else Chain(w, HourBias(0.25, m=5)))
            c[f"daily_vs_{cn}"] = r["daily"].tolist()
            if hasattr(w, "fired"):
                f = np.asarray(w.fired, bool); c["fired"] = int(f.sum()); c["hits"] = int((f & lab).sum()); c["false_alarms"] = int((f & ~lab).sum())
                if cn == "W0":                               # GB: gate-off days hand the solver the control forecast, bit for bit
                    c["gb_off_max_abs"] = float(np.abs(r["sent"][~f] - base["W0"]["sent"][~f]).max()) if (~f).any() else 0.0
                    c["on_changed"] = int((np.abs(r["sent"][f] - base["W0"]["sent"][f]).max(1) > 0).sum()) if f.any() else 0
        out["cells"][name] = c
    for q in B1_Q:
        th = float(np.quantile(dmax_tr, q)); out["thresholds"][f"theta_q{q:g}"] = th
        for w in B1_W:
            run(f"B1:q{q:g}_w{w:g}", lambda th=th, w=w: ClusterFollow(th, w))
    for q in B2_Q:
        c = float(np.quantile(absres, q)); out["thresholds"][f"clip_q{q:g}"] = c
        run(f"B2:q{q:g}", lambda c=c: HourBiasClip(c), ctl="W1")
    r_inf = roll(te, b, fc, HourBiasClip(np.inf)); out["gb_b2_inf_max_abs"] = float(np.abs(r_inf["sent"] - base["W1"]["sent"]).max())
    for q in B3_Q:
        run(f"B3:q{q:g}", lambda th=out["thresholds"][f"theta_q{q:g}"]: AnchorMedian(th, wa))
    run("B3:always", lambda: AnchorMedian(None, wa))
    return out


def stage_cpu(procs):
    init(); t0 = time.time()
    with Pool(procs, initializer=init) as pool:
        cells = pool.map(cpu_fold, [(fi, b) for b in B for fi in range(len(_G["folds"]))], chunksize=1)
    FRAME.mkdir(parents=True, exist_ok=True); (FRAME / "cpu.json").write_text(json.dumps({"cells": cells, "time_s": time.time() - t0}))
    print("written cpu.json", len(cells), f"{time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- amendment 1: gate-restricted ceiling and the carry candidate
C1_Q = (0.90, 0.95); C1_LAM = (0.75, 1.0)


def carry_fold(task):
    fi, b = task; mk = _G["market"]; tr, te = (np.asarray(x) for x in _G["folds"][fi]); fc = blend_fc(b); Y = mk.price[te + 7]; lab = spike_days(mk, te); D = len(te)
    spec = importlib.util.spec_from_file_location("x190", ROOT / "scripts/190_crossday.py"); x190 = importlib.util.module_from_spec(spec); spec.loader.exec_module(x190)
    base = {"W0": roll(te, b, fc), "W1": roll(te, b, fc, HourBias(0.25, m=5))}; P = base["W0"]["sent"]; dmax_tr = mk.price[tr + 7].max(1)
    y1max = np.array([np.asarray(mk.obs(int(d), 5.0, 0)["past_realized_da_prices"], float)[:, 0].max() for d in te])
    out = {"fold": fi, "battery": b, "ctl": {k: v["daily"].tolist() for k, v in base.items()}, "oracle": float(oracle_same_soc(te, b, base["W0"]["s0"]).sum()), "cells": {}, "A3b": {}}
    for q in C1_Q:
        th = float(np.quantile(dmax_tr, q)); gate = y1max >= th; memo = {}

        def best(d, s):
            """Hindsight-best revenue from day d with start energy s when the end energy may be pinned only on gate days (never on the last day)."""
            if d == D:
                return 0.0, []
            k = (d, round(s, 4))
            if k not in memo:
                a, e_end = x190.pinned(P[d], s, None, b); v, path = best(d + 1, float(np.clip(e_end, 0.0, S_MAX))); cand = (float(-(Y[d] * a).sum()) + v, [None] + path)
                if gate[d] and d < D - 1:
                    for e in x190.GRID:
                        a, e_end = x190.pinned(P[d], s, float(e), b)
                        if a is None or abs(e_end - e) > 1e-3:
                            continue
                        v, path = best(d + 1, float(e)); r = float(-(Y[d] * a).sum()) + v
                        if r > cand[0] + 1e-9:
                            cand = (r, [float(e)] + path)
                memo[k] = cand
            return memo[k]
        hb, path = best(0, S_MAX); my = float(base["W0"]["daily"].sum())
        out["A3b"][f"q{q:g}"] = {"theta": th, "gate_days": int(gate.sum()), "gate_dates": [f"{int(mk.month[d + 7]):02d}-{int(mk.dom[d + 7]):02d}" for d in te[gate]], "ub_gate": hb - my,
                                 "carry_dates": [f"{int(mk.month[te[i] + 7]):02d}-{int(mk.dom[te[i] + 7]):02d}:{e:g}" for i, e in enumerate(path) if e is not None and e > 1e-9]}
        gate_of = {(int(mk.month[d + 7]), int(mk.dom[d + 7])): bool(g) for d, g in zip(te, gate)}
        for lam in C1_LAM:
            def tv(o, lam=lam, gate_of=gate_of):
                return lam * float(np.asarray(o["past_realized_da_prices"], float)[:9, 0].max()) if gate_of[(o["month"], o["day"])] else 0.0
            c = {"fired": int(gate.sum()), "hits": int((gate & lab).sum()), "false_alarms": int((gate & ~lab).sum())}
            for cn, w in (("W0", None), ("W1", HourBias(0.25, m=5))):
                r = roll(te, b, fc, w, tv_of=tv); c[f"daily_vs_{cn}"] = r["daily"].tolist()
                if cn == "W0":
                    first = int(np.argmax(gate)) if gate.any() else D          # before the first gate day the run is the control, bit for bit
                    c["gb_off_max_abs"] = float(np.abs(r["sent"] - base["W0"]["sent"]).max()) + float(np.abs(r["actions"][:first] - base["W0"]["actions"][:first]).max() if first else 0.0)
                    c["held_days"] = int((np.r_[r["s0"][1:], 0.0][gate] > 1e-6).sum())
            out["cells"][f"C1:q{q:g}_l{lam:g}"] = c
    return out


def stage_carry(procs):
    init(); t0 = time.time()
    with Pool(procs, initializer=init) as pool:
        cells = pool.map(carry_fold, [(fi, b) for b in B for fi in range(len(_G["folds"]))], chunksize=1)
    (FRAME / "carry.json").write_text(json.dumps({"cells": cells, "time_s": time.time() - t0}))
    for b in B:
        cs = sorted([c for c in cells if c["battery"] == b], key=lambda c: c["fold"])
        for q in C1_Q:
            print(b, f"A3b q{q:g}: UB_gate {sum(c['A3b'][f'q{q:g}']['ub_gate'] for c in cs):+.1f} per fold {[round(c['A3b'][f'q{q:g}']['ub_gate']) for c in cs]} gate days {sum(c['A3b'][f'q{q:g}']['gate_days'] for c in cs)}")
            print("   fold 0 gate dates", cs[0]["A3b"][f"q{q:g}"]["gate_dates"], "theta", round(cs[0]["A3b"][f"q{q:g}"]["theta"], 1), "carry", cs[0]["A3b"][f"q{q:g}"]["carry_dates"])
    print(f"written carry.json {time.time() - t0:.0f}s", flush=True)


def verdict_b(d, no_best, neg, y, nested=None):
    if d > 2 * y:
        return "採用候選" if no_best > y and neg <= 1 and (nested is None or nested > y) else "無法判定"
    return "無法判定" if d > y else "不採用" if d < -y else "無差異"


def stage_score():
    init(); mk = _G["market"]; folds = _G["folds"]; R = json.load(open(FRAME / "cpu.json"))["cells"]
    if (FRAME / "carry.json").exists():                       # amendment 1: merge the carry cells into the same per-fold records
        CR = {(c["fold"], c["battery"]): c for c in json.load(open(FRAME / "carry.json"))["cells"]}
        for c in R:
            x = CR[(c["fold"], c["battery"])]; assert max(abs(np.asarray(x["ctl"][k]) - np.asarray(c["ctl"][k])).max() for k in ("W0", "W1")) == 0.0
            c["cells"].update(x["cells"]); c["A3b"] = x["A3b"]
    T = {"gates": {}, "cells": {}, "nested": {}}; nf = len(folds)
    lab = [spike_days(mk, np.asarray(te)) for _, te in folds]; inc = incumbent_fold_totals(); series = {}
    for b in B:
        cs = sorted([c for c in R if c["battery"] == b], key=lambda c: c["fold"]); y = Y_DEV[b]
        g0 = max(abs(float(np.sum(c["ctl"]["W0"])) - inc[b][f"dev_fold_{c['fold']}/ens"]) for c in cs); gb = 0.0; g2 = True
        for name in cs[0]["cells"]:
            fam = name.split(":")[0]
            for cn in ("W0", "W1"):
                if f"daily_vs_{cn}" not in cs[0]["cells"][name]:
                    continue
                dd = [np.asarray(c["cells"][name][f"daily_vs_{cn}"]) - np.asarray(c["ctl"][cn]) for c in cs]; pf = [float(x.sum()) for x in dd]; d = float(sum(pf))
                g2 &= all(np.sum(c["cells"][name][f"daily_vs_{cn}"]) <= c["oracle"] + 1e-6 for c in cs) if cn == "W0" else True
                rec = {"delta": d, "per_fold": pf, "neg": int(sum(x < -1e-9 for x in pf)), "pos": int(sum(x > 1e-9 for x in pf)), "zero": int(sum(abs(x) <= 1e-9 for x in pf)),
                       "delta_without_best_fold": float(d - max(pf)), "delta_spike_days": float(sum(x[l].sum() for x, l in zip(dd, lab))), "delta_other_days": float(sum(x[~l].sum() for x, l in zip(dd, lab)))}
                if "fired" in cs[0]["cells"][name]:
                    rec.update(fired=int(sum(c["cells"][name]["fired"] for c in cs)), hits=int(sum(c["cells"][name]["hits"] for c in cs)), false_alarms=int(sum(c["cells"][name]["false_alarms"] for c in cs)))
                    if cn == "W0":
                        gb = max(gb, max(c["cells"][name]["gb_off_max_abs"] for c in cs))
                rec["verdict"] = verdict_b(d, rec["delta_without_best_fold"], rec["neg"], y) if fam != "B1" else None
                if fam == "C1" and rec["verdict"] == "採用候選":       # amendment 1: one event, no forward fold holds a January -> never a packaging candidate
                    rec["verdict"] = "無法判定"
                T["cells"][f"{b}|{name}|vs_{cn}"] = rec; series[f"{b}|{name}|vs_{cn}"] = pf
        # B1 nested choice (incl. off) by the total of the other nine folds, W0 chain
        b1 = [n for n in cs[0]["cells"] if n.startswith("B1:")]; tot = {n: np.array(T["cells"][f"{b}|{n}|vs_W0"]["per_fold"]) for n in b1}; tot["off"] = np.zeros(nf); pick = []; nd = 0.0
        for k in range(nf):
            best = max(tot, key=lambda n: (tot[n].sum() - tot[n][k], n == "off")); pick.append(best); nd += float(tot[best][k])
        T["nested"][f"{b}|B1"] = {"delta": nd, "picks": pick}
        for n in b1:
            for cn in ("W0", "W1"):
                r = T["cells"][f"{b}|{n}|vs_{cn}"]; r["verdict"] = verdict_b(r["delta"], r["delta_without_best_fold"], r["neg"], y, nested=nd)
        if "A3b" in cs[0]:
            T.setdefault("A3b", {})[b] = {k: {"ub_gate": float(sum(c["A3b"][k]["ub_gate"] for c in cs)), "per_fold": [float(c["A3b"][k]["ub_gate"]) for c in cs], "gate_days": int(sum(c["A3b"][k]["gate_days"] for c in cs)),
                                              "fold0_theta": cs[0]["A3b"][k]["theta"], "fold0_gate_dates": cs[0]["A3b"][k]["gate_dates"], "fold0_carry": cs[0]["A3b"][k]["carry_dates"],
                                              "below_2Y": bool(sum(c["A3b"][k]["ub_gate"] for c in cs) < 2 * y)} for k in cs[0]["A3b"]}
        T["gates"][b] = {"G0_W0_max_abs": g0, "GB_off_max_abs": gb, "GB_B2_inf_max_abs": max(c["gb_b2_inf_max_abs"] for c in cs), "G2": bool(g2),
                         "thresholds_fold0": cs[0]["thresholds"], "pass": bool(g0 <= TOL and gb == 0.0 and max(c["gb_b2_inf_max_abs"] for c in cs) == 0.0 and g2)}
    T["void"] = not all(T["gates"][b]["pass"] for b in B); T["series"] = series
    (FRAME / "table.json").write_text(json.dumps(T, indent=1, ensure_ascii=False))
    print("gates", json.dumps({b: T["gates"][b]["pass"] for b in B}), "void", T["void"])
    for k, v in T["cells"].items():
        print(f"{k:32s} {v['delta']:+7.0f} no-best {v['delta_without_best_fold']:+6.0f} neg {v['neg']} pos {v['pos']} spike {v['delta_spike_days']:+6.0f} other {v['delta_other_days']:+6.0f} "
              f"fired {v.get('fired', '-')} hits {v.get('hits', '-')} fa {v.get('false_alarms', '-')}  {v['verdict']}")
    print("nested", json.dumps(T["nested"], ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=("diag", "cpu", "carry", "score")); ap.add_argument("--procs", type=int, default=10); a = ap.parse_args()
    {"diag": lambda: stage_diag(a.procs), "cpu": lambda: stage_cpu(a.procs), "carry": lambda: stage_carry(a.procs), "score": stage_score}[a.stage]()


if __name__ == "__main__":
    main()
