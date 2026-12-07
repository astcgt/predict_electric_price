"""090 round 2 (CPU): G3 recalibration, G4 sample-average MILP, D2 member gate, F3 CMA-ES adjustment, H multi-way combos.
Preregistration results/090_TOWARD_99_PREREGISTRATION.md. Members = saved dev-fold checkpoints (nothing retrained):
10_s1/tf_03, 21_s2b/tl_spo_a0 (lossless) / tl_spo_a0.5 (lossy), the anchors mean7 / daytype, plus the round-1 bests listed in
results/90h_combo/members.json ({alias: {"lossless": "exp/name", "lossy": "exp/name"}}), when that file exists.

Nesting: every fitted layer (D2 gate, revenue-trained stack weights, F3 offsets) is fitted on the OUT-OF-FOLD predictions of
the other nine folds and applied to fold j; it never sees fold j. Seed levels: everything is evaluated for seed 0 alone, seed 1
alone (-> Y_round) and the 2-seed ensemble (reported apart). Specs are JSON (bess.combo.build2) so the selected ones can be
rebuilt verbatim on hold-out / full models. Gates: G1 feasibility (strict rollout), G3 oracle >= candidate per fold, control
reproduction (ctrl members vs stored ens json <= $0.01 for the 2-seed level).
Deviation recorded before scoring: at step 0.25 a 5-way simplex has no all-positive grid point, so '5-way' = equal weights only.
Resumable: results/90h_combo/parts/fold_i.json. Output table: results/90h_combo/table.json (read by 90_nested_score.py).
usage: python scripts/90h_combo.py [--folds 0,1,...] [--procs 10] [--groups ctrl,g3,g4,d2,h,stack,f3] [--quick]
"""
from __future__ import annotations
import argparse, glob, itertools, json, os, site, sys, time
from pathlib import Path
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
torch.set_num_threads(1)
from bess.data import load_market, cv_folds, split
from bess import combo as C
from bess.dfl import TorchGridDP, spo_plus

OUT = ROOT / "results/90h_combo"; (OUT / "parts").mkdir(parents=True, exist_ok=True); (OUT / "specs").mkdir(exist_ok=True)
B = ("lossless", "lossy")
SV = {"0": (0,), "1": (1,), "ens": (0, 1)}
BASE = {"tf03": {"lossless": "10_s1/tf_03", "lossy": "10_s1/tf_03"},
        "tlspo": {"lossless": "21_s2b/tl_spo_a0", "lossy": "21_s2b/tl_spo_a0.5"}}
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
MEM = lambda n: {"type": "member", "name": n}
M7 = {"type": "anchor", "kind": "mean7"}; DT = {"type": "anchor", "kind": "daytype"}
ANCHORS = {"mean7": M7, "daytype": DT}


def members_table():
    mp = ROOT / "results/90h_combo/members.json"
    extra = json.load(open(mp)) if mp.exists() else {}
    return {**BASE, **extra}


def rdir(exp_name):
    exp, name = exp_name.split("/")
    hits = [p for p in glob.glob(str(ROOT / "results" / exp / f"{name}_*")) if Path(p).name[len(name) + 1:].isalnum()
            and len(Path(p).name) == len(name) + 9 and (Path(p) / "summary.json").exists()]
    assert len(hits) == 1, (exp_name, hits)
    return Path(hits[0])


def simplex_grid(k, step):
    n = int(round(1 / step))
    for c in itertools.product(range(1, n + 1), repeat=k):
        if sum(c) == n:
            yield tuple(ci * step for ci in c)


# ----------------------------------------------------------------------------- OOF arrays for fitting
class OOF:
    """Out-of-fold day-0 point forecasts of every member over the 282 dev days, per battery and seed level."""
    def __init__(self, market, folds, mem):
        self.market, self.folds, self.mem = market, folds, mem
        self.days = np.concatenate([te for _, te in folds])
        self.fold_of = np.concatenate([np.full(len(te), i) for i, (_, te) in enumerate(folds)])
        self.Y = np.stack([market.price[int(d) + 7] for d in self.days])
        self.obs = [market.obs(int(d), 5.0, 0) for d in self.days]
        self.anch = {k: fn(self.obs)[:, 0, :, 0] for k, fn in (("mean7", C.mean7_fn), ("daytype", C.daytype_fn))}
        self.cache = {}

    def pred(self, alias, b, sv):
        if alias in self.anch:
            return self.anch[alias]
        key = (alias, b, sv)
        if key not in self.cache:
            d = rdir(self.mem[alias][b])
            P = np.concatenate([np.mean([np.load(d / f"dev_fold_{i}_seed{s}_pred.npy") for s in SV[sv]], 0) for i in range(len(self.folds))])
            self.cache[key] = P
        return self.cache[key]


def fit_spo_weights(P, Y, Phi, b, ridge, steps=300, lr=0.05, seed=0):
    """P (N,24,M) member OOF forecasts, Y (N,24) truth, Phi (N,F) gate features -> W (F,M) minimising SPO+ regret of the
    gated forecast on the battery's DP (eta 1 / 0.95), ridge on W. Phi = ones(N,1) gives plain revenue-trained stack weights."""
    torch.manual_seed(seed)
    dev = torch.device("cpu"); eta = 1.0 if b == "lossless" else 0.95
    dp = TorchGridDP(eta, 0.5 if eta == 1.0 else 0.0625, dev)
    P_t, Y_t, Phi_t = (torch.as_tensor(x, dtype=torch.float32) for x in (P, Y, Phi))
    W = torch.zeros(Phi.shape[1], P.shape[2], requires_grad=True)
    opt = torch.optim.Adam([W], lr=lr)
    gen = torch.Generator().manual_seed(seed)
    s0_all = torch.as_tensor(np.tile([0.0, 0.0, 0.0, 2.5, 5.0], len(P) // 5 + 1)[:len(P)], dtype=torch.float32)
    scale = float(Y.std() * 5)
    hist = []
    for it in range(steps):
        w = torch.softmax(Phi_t @ W, 1)                                   # (N,M)
        c_hat = torch.einsum("nhm,nm->nh", P_t, w)
        loss = spo_plus(c_hat, Y_t, s0_all, dp).mean() / scale + ridge * (W ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step(); hist.append(float(loss))
    return W.detach().numpy(), hist


def cmaes(f, x0, sigma0, iters, popsize, rng):
    """Minimal CMA-ES (Hansen's purecma recipe, numpy; the `cma` package is not installed). f(X (lam,N)) -> fitness (lam,) to
    minimise. Returns best-ever x and its fitness."""
    N = len(x0); mean = np.array(x0, float); sigma = float(sigma0)
    lam = popsize; mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); mueff = 1.0 / np.sum(w ** 2)
    cc = (4 + mueff / N) / (N + 4 + 2 * mueff / N); cs = (mueff + 2) / (N + mueff + 5)
    c1 = 2 / ((N + 1.3) ** 2 + mueff); cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((N + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (N + 1)) - 1) + cs; chiN = N ** 0.5 * (1 - 1 / (4 * N) + 1 / (21 * N ** 2))
    pc = np.zeros(N); ps = np.zeros(N); Cm = np.eye(N); Bm = np.eye(N); D = np.ones(N)
    best_x, best_f, log = mean.copy(), np.inf, []
    for it in range(iters):
        Z = rng.standard_normal((lam, N)); Yv = (Bm @ (D[:, None] * Z.T)).T                 # (lam,N)
        X = mean + sigma * Yv
        fit = np.asarray(f(X)); idx = np.argsort(fit)
        if fit[idx[0]] < best_f:
            best_f, best_x = float(fit[idx[0]]), X[idx[0]].copy()
        log.append(float(fit[idx[0]]))
        ysel = Yv[idx[:mu]]; y_w = w @ ysel
        mean = mean + sigma * y_w
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (Bm @ ((Bm.T @ y_w) / D))
        hsig = float(np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (it + 1))) / chiN < 1.4 + 2 / (N + 1))
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * y_w
        Cm = (1 - c1 - cmu) * Cm + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * Cm) + cmu * (ysel.T * w) @ ysel
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
        Cm = np.triu(Cm) + np.triu(Cm, 1).T
        D2, Bm = np.linalg.eigh(Cm); D = np.sqrt(np.maximum(D2, 1e-20))
    return best_x, best_f, log


def theta_to_params(th):
    return {"offset": (5.0 * th[:24]).tolist(), "wd_scale": (1 + 0.1 * th[24:31]).tolist(), "scale": float(1 + 0.1 * th[31])}


def fit_adjust(P, Y, wd, b, rng, iters=60, popsize=16):
    """F3: CMA-ES over 32 parameters (24 hourly offsets, 7 weekday scales, 1 global scale) applied to the base OOF forecasts
    P (N,24); fitness = -revenue of the batched DP schedule under the true prices Y with a fixed s0 pattern."""
    eta = 1.0 if b == "lossless" else 0.95
    dp = TorchGridDP(eta, 0.5 if eta == 1.0 else 0.0625, torch.device("cpu"))
    Y_t = torch.as_tensor(Y, dtype=torch.float32); P_t = torch.as_tensor(P, dtype=torch.float32)
    wd_idx = torch.as_tensor(np.asarray(wd) - 1)
    s0 = torch.as_tensor(np.tile([0.0, 0.0, 0.0, 2.5, 5.0], len(P) // 5 + 1)[:len(P)], dtype=torch.float32)

    def fitness(X):
        out = []
        with torch.no_grad():
            for th in X:
                th_t = torch.as_tensor(th, dtype=torch.float32)
                off, wds, g = 5.0 * th_t[:24], 1 + 0.1 * th_t[24:31], 1 + 0.1 * th_t[31]
                c_hat = g * wds[wd_idx][:, None] * P_t + off[None, :]
                a = dp.solve(c_hat, s0)
                out.append(float((Y_t * a).sum()))                # cost = -revenue
        return np.array(out)
    base = float(fitness(np.zeros((1, 32)))[0])
    x, fx, log = cmaes(fitness, np.zeros(32), 0.2, iters, popsize, rng)
    if fx >= base:                      # nothing better than the identity was found on the training folds -> keep identity
        x, fx = np.zeros(32), base
    return x, {"fitness_base": -base, "fitness_best": -fx, "identity_kept": bool(fx == base), "log": [-v for v in log]}


# ----------------------------------------------------------------------------- per-fold worker
def make_context(fname, seeds, mem):
    fns = {}
    for alias, m in mem.items():
        if m["lossless"] == m["lossy"]:
            fns[alias] = C.CachedForecast(C.load_forecast_fn(str(rdir(m["lossless"])), fname, seeds))
        else:
            fns[alias] = {b: C.CachedForecast(C.load_forecast_fn(str(rdir(m[b])), fname, seeds)) for b in B}
    return C.Context(fns, hist_days=2)


def norm_of(alias_dir, fname):
    ck = torch.load(f"{alias_dir}/ckpt/{fname}_seed0.pt.final", map_location="cpu", weights_only=False)
    return {k: float(v) for k, v in ck["norm"].items()}


def static_specs(mem, groups):
    """Specs that need no fitting. Returns name -> spec."""
    names = list(mem) + list(ANCHORS)
    part = lambda n: ANCHORS[n] if n in ANCHORS else MEM(n)
    S = {}
    if "ctrl" in groups:
        for n in names:
            S[f"ctrl:{n}"] = part(n)
    if "g3" in groups:
        for base in ("tf03", "tlspo"):
            for lam in (1.0, 10.0):
                for sh in (0.5, 1.0):
                    S[f"g3:recal_{base}_lam{lam:g}_s{sh:g}"] = {"type": "recal", "base": MEM(base), "lam": lam, "shrink": sh}
    if "g4" in groups:
        for base in ("tf03", "tlspo"):
            S[f"g4:saa_{base}_K16"] = {"type": "saa", "base": MEM(base), "K": 16, "seed": 0}
    if "r3" in groups:
        # R3 (prereg 090): refine ONLY the member sets of the R2-effective candidates: simplex step 0.125, excluding the
        # step-0.25 points already scored in R2 (both batteries get the same grid; scoring is per battery).
        R = json.load(open(ROOT / "results/90_rounds.json"))["rounds"]["R2"]["batteries"]
        sets = {}                                   # member set -> batteries in which it was R2-effective
        for b in B:
            for n in R[b]["effective"]:
                cname = n.split("/", 1)[1]
                if cname.startswith("h") and ":" in cname:
                    sets.setdefault(tuple(cname.split(":")[1].split("+")), set()).add(b)
        for combo in sorted(sets):
            suffix = "" if len(sets[combo]) == len(B) else "@" + next(iter(sets[combo]))   # score only where the set was effective
            for w in simplex_grid(len(combo), 0.125):
                if all(abs(x * 4 - round(x * 4)) < 1e-9 for x in w):
                    continue
                S[f"r3h{len(combo)}:" + "+".join(combo) + ":" + "_".join(f"{x:g}" for x in w) + suffix] = {"type": "weighted", "parts": [part(n) for n in combo], "weights": list(w)}
    if "h" in groups:
        for k in (2, 3, 4):
            for combo in itertools.combinations(names, k):
                for w in simplex_grid(k, 0.25):
                    if k == 2 and set(combo) == {"tf03", "tlspo"} and w == (0.5, 0.5):
                        pass
                    S[f"h{k}:" + "+".join(combo) + ":" + "_".join(f"{x:g}" for x in w)] = {"type": "weighted", "parts": [part(n) for n in combo], "weights": list(w)}
        if len(names) >= 5:
            for combo in itertools.combinations(names, 5):
                S["h5:" + "+".join(combo) + ":eq"] = {"type": "weighted", "parts": [part(n) for n in combo], "weights": [0.2] * 5}
    return S


def run_fold(i, groups, quick):
    market = load_market(); folds = cv_folds(); tr, te = folds[i]; fname = f"dev_fold_{i}"
    mem = members_table(); oof = OOF(market, folds, mem)
    part_path = OUT / "parts" / f"fold_{i}.json"
    res = json.loads(part_path.read_text()) if part_path.exists() else {}
    names = list(mem) + list(ANCHORS)
    part = lambda n: ANCHORS[n] if n in ANCHORS else MEM(n)
    oracle = {b: HEAD[f"{b}|{fname}"]["oracle_full"] for b in B}
    trn = oof.fold_of != i
    static = static_specs(mem, groups)
    if quick:
        static = {k: v for k, v in list(static.items())[:3]} | {k: v for k, v in static.items() if k.startswith(("g3:recal_tf03_lam10_s0.5", "g4:saa_tf03"))}
    for sv, seeds in SV.items():
        ctx = None
        specs = dict(static)
        # ---- fitted layers (nested: other 9 folds' OOF only)
        if "d2" in groups or "stack" in groups:
            norm = norm_of(rdir(mem["tf03"]["lossless"]), fname)
            Phi = np.stack([C.gate_features(o, norm) for o in oof.obs])
            for b in B:
                P = np.stack([oof.pred(n, b, sv) for n in names], -1)                      # (282,24,M)
                for ridge, tag in ((1e-2, "r1e-2"), (1e-1, "r1e-1")):
                    if "d2" in groups:
                        key = f"d2:gate_{tag}_M{len(names)}"
                        if any(f"{key}|{b}|{sv}" == k for k in res):
                            continue
                        W, hist = fit_spo_weights(P[trn], oof.Y[trn], Phi[trn], b, ridge, steps=60 if quick else 300)
                        spec = {"type": "gate", "parts": [part(n) for n in names], "W": W.tolist(), "norm": norm, "fit_loss": [hist[0], hist[-1]]}
                        specs[f"{key}@{b}"] = spec
                if "stack" in groups:
                    key = f"stack:spo_M{len(names)}"
                    if not any(f"{key}|{b}|{sv}" == k for k in res):
                        W, hist = fit_spo_weights(P[trn], oof.Y[trn], np.ones((len(P), 1), np.float32)[trn], b, 1e-3, steps=60 if quick else 300)
                        wts = np.exp(W[0] - W[0].max()); wts /= wts.sum()
                        specs[f"{key}@{b}"] = {"type": "weighted", "parts": [part(n) for n in names], "weights": wts.tolist(), "fit_loss": [hist[0], hist[-1]]}
        if "f3" in groups:
            for b in B:
                key = "f3:adjust_tlspo"
                if any(f"{key}|{b}|{sv}" == k for k in res):
                    continue
                P = oof.pred("tlspo", b, sv); wd = np.array([o["weekday"] for o in oof.obs])
                x, info = fit_adjust(P[trn], oof.Y[trn], wd[trn], b, np.random.default_rng(1000 * i + len(sv)), iters=5 if quick else 60)
                specs[f"{key}@{b}"] = {"type": "adjust", "base": MEM("tlspo"), **theta_to_params(x), "fit": {k: v for k, v in info.items() if k != "log"}, "fit_log": info["log"]}
        # ---- evaluate
        for name, spec in specs.items():
            bats = B
            if "@" in name:
                name, bsel = name.split("@"); bats = (bsel,)
            for b in bats:
                key = f"{name}|{b}|{sv}"
                if key in res:
                    continue
                if ctx is None:
                    ctx = make_context(fname, seeds, mem)
                t0 = time.time()
                kind, obj = C.build2(spec, ctx, b)
                rec, _ = C.evaluate(kind, obj, market, te, b)
                rec["gate_oracle_ge"] = bool(oracle[b] + 1e-6 >= rec["total"])
                if hasattr(obj, "stats"):
                    rec["stats"] = obj.stats
                if name.startswith(("d2:", "stack:", "f3:")):
                    (OUT / "specs" / f"{name.replace(':', '_')}__{fname}__{b}__{sv}.json").write_text(json.dumps(spec))
                    rec["fit"] = spec.get("fit") or spec.get("fit_loss")
                res[key] = rec
                print(f"[fold {i}] {name} {b} sv={sv}: {rec['total']:.0f} ({time.time() - t0:.1f}s)", flush=True)
            part_path.write_text(json.dumps(res))
    return i


def aggregate():
    folds = cv_folds(); table = {}; gates = {"feasible": True, "oracle_ge": True, "ctrl_repro": {}}
    parts = {i: json.loads((OUT / "parts" / f"fold_{i}.json").read_text()) for i in range(10) if (OUT / "parts" / f"fold_{i}.json").exists()}
    mem = members_table()
    for i, res in parts.items():
        for key, rec in res.items():
            name, b, sv = key.split("|")
            table.setdefault(name, {"folds": {}})["folds"].setdefault(f"dev_fold_{i}/{sv}", {})[b] = rec["total"]
            gates["oracle_ge"] &= rec["gate_oracle_ge"]
    # control reproduction at the ensemble level (ctrl members vs their stored dev_fold_i_ens.json)
    for alias, m in mem.items():
        for b in B:
            d = rdir(m[b]); diffs = []
            for i in parts:
                rec = parts[i].get(f"ctrl:{alias}|{b}|ens")
                if rec:
                    diffs.append(abs(rec["total"] - json.load(open(d / f"dev_fold_{i}_ens.json"))[b]))
            if diffs:
                gates["ctrl_repro"][f"{alias}|{b}"] = {"max_abs_diff": round(max(diffs), 4), "n": len(diffs), "ok": max(diffs) <= 0.01}
    gates["ctrl_repro_ok"] = all(v["ok"] for v in gates["ctrl_repro"].values()) if gates["ctrl_repro"] else None
    (OUT / "table.json").write_text(json.dumps({"table": table, "gates": gates, "members": mem, "n_folds_done": len(parts),
                                                "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=0))
    done = all(len(set(k.split("/")[0] for k in v["folds"])) == 10 for v in table.values())
    print(f"table: {len(table)} names, folds done {len(parts)}, gates {gates['oracle_ge']} ctrl_repro_ok={gates['ctrl_repro_ok']}, all complete: {done}")
    return done, gates


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9"); ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--groups", default="ctrl,g3,g4,d2,stack,f3,h"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--out", default=None, help="output directory (default results/90h_combo); e.g. results/90r3_refine for R3")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = ROOT / a.out; (OUT / "parts").mkdir(parents=True, exist_ok=True); (OUT / "specs").mkdir(exist_ok=True)
    groups = set(a.groups.split(","))
    if not a.aggregate_only:
        fl = [int(x) for x in a.folds.split(",")]
        if a.procs > 1 and len(fl) > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(min(a.procs, len(fl))) as pool:
                pool.starmap(run_fold, [(i, groups, a.quick) for i in fl])
        else:
            for i in fl:
                run_fold(i, groups, a.quick)
    done, gates = aggregate()
    if done and gates["oracle_ge"] and gates["ctrl_repro_ok"] is not False and not a.quick:     # R3 runs have no ctrl rows (None)
        (OUT / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
