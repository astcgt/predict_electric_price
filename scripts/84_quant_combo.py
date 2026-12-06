"""080 (dev): quant-trading-style combinations of the five strategies on the 10 dev folds, CPU only.

Preregistration: results/080_QUANT_COMBO_PREREGISTRATION.md. Members are the saved fold checkpoints (2 seeds,
ensemble level): 10_s1/tf_03, 21_s2b/tl_spo_a0 (lossless) / tl_spo_a0.5 (lossy), 50_s5/h2_mse_tf_tl,
40_s4/diff_resid_mean7_h2_median, 30_s3/pol_{lossless,lossy}_mlp256_h2_w7. Nothing is retrained.
Stage 1: controls (G2) and the m=0 margin control (G3) on all folds -> gates; VOID (exit 2) if a gate fails.
Stage 2: Q1-Q6 variants. Stage 3: Q7 final stack built from the dev-best layers, selection of the hold-out
candidates (fixed specs, results/84_quant_combo/selection.json). Resumable: results/84_quant_combo/combo.json.
"""
from __future__ import annotations
import argparse, glob, itertools, json, os, site, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.append(site.getusersitepackages())
import numpy as np, torch
torch.set_num_threads(4)
from bess.data import load_market, cv_folds
from bess import combo as C

OUT = ROOT / "results/84_quant_combo"
SEEDS = (0, 1)
BATTERIES = ("lossless", "lossy")
SRC = {"tf03": "results/10_s1/tf_03_*", "tlspo_lossless": "results/21_s2b/tl_spo_a0_*",
       "tlspo_lossy": "results/21_s2b/tl_spo_a0.5_*", "h2": "results/50_s5/h2_mse_tf_tl_*",
       "diff": "results/40_s4/diff_resid_mean7_h2_median_*",
       "pol_lossless": "results/30_s3/pol_lossless_mlp256_h2_w7_*", "pol_lossy": "results/30_s3/pol_lossy_mlp256_h2_w7_*"}
# G2 references: dev ensemble totals of the member runs (read from their summary.json) and mean7 (00_headroom)
MEAN7_REF = {"lossless": 89171.0, "lossy": 79460.0}

MEM = lambda n: {"type": "member", "name": n}
M7 = {"type": "anchor", "kind": "mean7"}
BIAS = {"type": "bias", "base": MEM("tf03"), "shrink": 0.25}
Q1_PARTS = [M7, MEM("tf03"), MEM("tlspo"), BIAS]
Q1_PART_NAMES = ["mean7", "tf03", "tlspo", "bias025"]
W = lambda parts, w: {"type": "weighted", "parts": parts, "weights": list(w)}


def simplex_grid(k, step):
    n = int(round(1 / step))
    for c in itertools.product(range(n + 1), repeat=k):
        if sum(c) == n:
            yield tuple(ci * step for ci in c)


def control_specs():
    return {"ctrl:mean7": M7, "ctrl:tf03": MEM("tf03"), "ctrl:tlspo": MEM("tlspo"), "ctrl:bias025": BIAS,
            "ctrl:blend05_m7_tf03": W([M7, MEM("tf03")], [0.5, 0.5]),
            "q3:tf03_m0": {"type": "margin", "base": MEM("tf03"), "m": 0.0},
            "q3:tlspo_m0": {"type": "margin", "base": MEM("tlspo"), "m": 0.0}}


def variant_specs():
    V = {}
    V["q1a:eq4"] = W(Q1_PARTS, [0.25] * 4)
    V["q1a:eq3"] = W(Q1_PARTS[:3], [1 / 3] * 3)
    V["q1a:eq2"] = W([MEM("tf03"), MEM("tlspo")], [0.5, 0.5])
    for w in simplex_grid(4, 0.25):
        if max(w) == 1.0 or w == (0.25,) * 4:          # vertices are the controls; (0.25,)*4 is q1a:eq4
            continue
        V["q1b:w" + "_".join(f"{x:.2f}" for x in w)] = W(Q1_PARTS, w)
    V["q1c:stack"] = {"type": "stack", "parts": Q1_PARTS}
    V["q2:dec_s1s2"] = {"type": "decision", "members": ["pto:tf03", "pto:tlspo"]}
    V["q2:dec_s1s2s3"] = {"type": "decision", "members": ["pto:tf03", "pto:tlspo", "s3"]}
    V["q2:dec_s1s2s4"] = {"type": "decision", "members": ["pto:tf03", "pto:tlspo", "s4"]}
    V["q2:dec_s1s2s5"] = {"type": "decision", "members": ["pto:tf03", "pto:tlspo", "s5"]}
    V["q2:dec_all5"] = {"type": "decision", "members": ["pto:tf03", "pto:tlspo", "s3", "s4", "s5"]}
    for base in ("tf03", "tlspo"):
        for m in (1, 2, 5, 10):
            V[f"q3:{base}_m{m}"] = {"type": "margin", "base": MEM(base), "m": float(m)}
        for k in (0.25, 0.5, 1.0):
            V[f"q3:{base}_k{k}"] = {"type": "margin", "base": MEM(base), "k": k}
    cands = {"mean7": M7, "tf03": MEM("tf03"), "tlspo": MEM("tlspo"), "blend05": W([M7, MEM("tf03")], [0.5, 0.5])}
    V["q4:trail_argmax"] = {"type": "trail", "cands": cands, "mode": "argmax"}
    V["q4:trail_softmax"] = {"type": "trail", "cands": cands, "mode": "softmax", "tau": 100.0}
    V["q5:vol_tf03"] = {"type": "vol", "anchor": M7, "model": MEM("tf03"), "w_hi": 0.75, "w_lo": 0.25}
    V["q5:vol_tlspo"] = {"type": "vol", "anchor": M7, "model": MEM("tlspo"), "w_hi": 0.75, "w_lo": 0.25}
    for hl in (1, 2, 3, 5):
        e = {"type": "anchor", "kind": "ewma", "hl": hl}
        V[f"q6:ewma_h{hl}"] = e
        V[f"q6:blend_ewma_h{hl}_tf03"] = W([e, MEM("tf03")], [0.5, 0.5])
    d = {"type": "anchor", "kind": "daytype"}
    V["q6:daytype"] = d
    V["q6:blend_daytype_tf03"] = W([d, MEM("tf03")], [0.5, 0.5])
    return V


FORECAST_GROUPS = ("ctrl", "q1a", "q1b", "q1c", "q4", "q5", "q6")
MARGIN_SPECS = [("m", 1.0), ("m", 2.0), ("m", 5.0), ("m", 10.0), ("k", 0.25), ("k", 0.5), ("k", 1.0)]


def src_dir(key):
    hits = glob.glob(str(ROOT / SRC[key]))
    assert len(hits) == 1, (key, hits)
    return hits[0]


def ens_total(key, b):
    s = json.load(open(Path(src_dir(key)) / "summary.json"))
    return float(s["totals"][b]["ens"])


def make_context(fname, market, train_days):
    fns = {"tf03": C.CachedForecast(C.load_forecast_fn(src_dir("tf03"), fname, SEEDS)),
           "tlspo": {b: C.CachedForecast(C.load_forecast_fn(src_dir(f"tlspo_{b}"), fname, SEEDS)) for b in BATTERIES},
           "h2": C.CachedForecast(C.load_forecast_fn(src_dir("h2"), fname, SEEDS))}
    pol = {b: C.load_policies(src_dir(f"pol_{b}"), fname, SEEDS) for b in BATTERIES}
    diff = C.load_diffusion_fn(src_dir("diff"), fname, SEEDS)
    thr = float(np.median([C.vol_stat(market.obs(int(d), 5.0, 0)) for d in train_days]))
    return C.Context(fns, pol, diff, hist_days=2, vol_thr=thr)


def g0_state_independence(ctx, market, d):
    """Forecast members must not depend on initial_energy / days_remaining (otherwise caching is wrong)."""
    worst = 0.0
    for name in ("tf03", "h2"):
        f = ctx.fns[name].fn
        worst = max(worst, float(np.abs(f([market.obs(d, 5.0, 0)]) - f([market.obs(d, 2.1, 9)])).max()))
    for b in BATTERIES:
        f = ctx.fns["tlspo"][b].fn
        worst = max(worst, float(np.abs(f([market.obs(d, 5.0, 0)]) - f([market.obs(d, 2.1, 9)])).max()))
    return worst


def run_specs(specs, folds, market, res, oof, ctxs, log):
    for i, (train_days, test_days) in enumerate(folds):
        fname = f"dev_fold_{i}"
        todo = [(n, b) for n in specs for b in BATTERIES if f"{n}|{b}|{fname}" not in res]
        if not todo:
            continue
        if fname not in ctxs:
            ctxs[fname] = make_context(fname, market, train_days)
        ctx = ctxs[fname]
        for name, b in todo:
            spec = specs[name]
            if spec["type"] == "stack" and b not in ctx.stack_W:
                ctx.stack_W[b] = stack_weights_for_fold(i, b, oof, folds)
            t0 = time.time()
            kind, obj = C.build(spec, ctx, b)
            rec, pred = C.evaluate(kind, obj, market, test_days, b)
            key = f"{name}|{b}|{fname}"
            res[key] = rec
            if pred is not None and name.startswith("ctrl:"):
                oof[f"{name[5:]}|{b}|{fname}"] = pred
            save(res, oof)
            log(f"{key}: ${rec['total']:.0f} mae={rec['mae']:.2f} thr={rec['throughput_mwh_per_day']:.2f} "
                f"max_day={rec['max_day_s']:.2f}s ({time.time() - t0:.0f}s)" + (f" counts={rec['counts']}" if "counts" in rec else ""))


def stack_weights_for_fold(i, b, oof, folds, lam_log=None):
    """Nested: fit per-hour ridge weights on the OOF member forecasts of the other folds; lambda by leave-one-fold-out."""
    market = load_market()
    Fg, yg = [], []
    for j, (_, test_days) in enumerate(folds):
        if j == i:
            continue
        Fg.append(np.stack([oof[f"{m}|{b}|dev_fold_{j}"] for m in Q1_PART_NAMES]))        # (M, n_j, 24)
        yg.append(np.stack([market.price[int(d) + 7] for d in test_days]))
    lam, errs = C.select_stack_lambda(Fg, yg)
    W = C.fit_hourly_stack(np.concatenate(Fg, 1), np.concatenate(yg, 0), lam)
    if lam_log is not None:
        lam_log[f"{b}|dev_fold_{i}"] = {"lambda": lam, "mean_weights": W.mean(0).tolist()}
    return W


def save(res, oof):
    OUT.mkdir(exist_ok=True)
    tmp = OUT / "combo.json.tmp"
    tmp.write_text(json.dumps(res)); tmp.replace(OUT / "combo.json")
    np.savez(OUT / "oof.npz", **oof)


def load():
    res, oof = {}, {}
    if (OUT / "combo.json").exists():
        res = json.load(open(OUT / "combo.json"))
        res = res.get("per_fold", res)
    if (OUT / "oof.npz").exists():
        oof = dict(np.load(OUT / "oof.npz"))
    return res, oof


def totals(res, names):
    tot = {}
    for n in names:
        for b in BATTERIES:
            ks = [k for k in res if k.startswith(f"{n}|{b}|")]
            if ks:
                tot[f"{n}|{b}"] = float(sum(res[k]["total"] for k in ks))
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="fold 0 only, 4 days, a few variants (no outputs kept)")
    args = ap.parse_args()
    log = lambda *a: print(*a, flush=True)
    market = load_market()
    folds = [(tr, te) for tr, te in cv_folds()]
    if args.smoke:
        global OUT
        OUT = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / "84_smoke"; OUT.mkdir(parents=True, exist_ok=True)
        folds = [(folds[0][0], folds[0][1][:4])]
    res, oof = load()
    ctxs = {}

    # ---- stage 1: controls and gates
    ctrl = control_specs()
    if args.smoke:
        ctrl = {k: v for k, v in ctrl.items() if k in ("ctrl:mean7", "ctrl:tf03", "ctrl:tlspo", "ctrl:bias025", "q3:tf03_m0")}
    ctx0 = ctxs.setdefault("dev_fold_0", make_context("dev_fold_0", market, folds[0][0]))
    g0 = g0_state_independence(ctx0, market, int(folds[0][1][0]))
    log(f"G0 state independence of forecast members: max |diff| = {g0:.2e} ->", "pass" if g0 < 1e-6 else "FAIL")
    if g0 >= 1e-6:
        sys.exit(2)
    run_specs(ctrl, folds, market, res, oof, ctxs, log)
    tot = totals(res, ctrl)
    gates = {"G0_max_state_dependence": g0}
    if not args.smoke:
        ref = {"ctrl:mean7|lossless": MEAN7_REF["lossless"], "ctrl:mean7|lossy": MEAN7_REF["lossy"],
               "ctrl:tf03|lossless": ens_total("tf03", "lossless"), "ctrl:tf03|lossy": ens_total("tf03", "lossy"),
               "ctrl:tlspo|lossless": ens_total("tlspo_lossless", "lossless"), "ctrl:tlspo|lossy": ens_total("tlspo_lossy", "lossy")}
        g2 = {k: {"ours": tot[k], "reference": v, "diff": tot[k] - v} for k, v in ref.items()}
        g2_pass = all(abs(v["diff"]) < 1.0 for v in g2.values())
        g3 = {f"{base}|{b}": tot[f"q3:{base}_m0|{b}"] - tot[f"ctrl:{base}|{b}"] for base in ("tf03", "tlspo") for b in BATTERIES}
        g3_pass = all(abs(v) < 1.0 for v in g3.values())
        gates.update({"G2": g2, "G2_pass": g2_pass, "G3_margin0_minus_pto": g3, "G3_pass": g3_pass})
        log("G2 controls:", "pass" if g2_pass else "VOID", json.dumps({k: round(v["diff"], 2) for k, v in g2.items()}))
        log("G3 margin m=0 vs LP/MILP:", "pass" if g3_pass else "VOID", json.dumps({k: round(v, 2) for k, v in g3.items()}))
        (OUT / "gates.json").write_text(json.dumps(gates, indent=1))
        if not (g2_pass and g3_pass):
            log("gate failed: program error; results must not be interpreted")
            sys.exit(2)

    # ---- stage 2: Q1-Q6
    V = variant_specs()
    if args.smoke:
        V = {k: V[k] for k in ("q1a:eq4", "q1c:stack", "q2:dec_all5", "q3:tlspo_m2", "q3:tf03_k0.5", "q4:trail_softmax",
                               "q5:vol_tf03", "q6:blend_daytype_tf03")}
        for b in BATTERIES:          # smoke: stack weights from the single fold's own OOF (not nested; smoke only)
            Fg = [np.stack([oof[f"{m}|{b}|dev_fold_0"] for m in Q1_PART_NAMES])]
            yg = [np.stack([market.price[int(d) + 7] for d in folds[0][1]])]
            ctx0.stack_W[b] = C.fit_hourly_stack(Fg[0], yg[0], 1e4)
    run_specs(V, folds, market, res, oof, ctxs, log)
    if args.smoke:
        log(json.dumps({k: round(v["total"]) for k, v in res.items()}, indent=0)); return

    # ---- stage 3: G3b direction check, selection + Q7
    all_names = list(ctrl) + list(V)
    tot = totals(res, all_names)
    thr = lambda n, b: float(np.mean([res[f"{n}|{b}|dev_fold_{i}"]["throughput_mwh_per_day"] for i in range(len(folds))]))
    g3b = {f"{base}|{b}": thr(f"q3:{base}_m10", b) - thr(f"q3:{base}_m0", b) for base in ("tf03", "tlspo") for b in BATTERIES}
    g3b_pass = all(v < 0 for v in g3b.values())
    gates.update({"G3b_throughput_m10_minus_m0": g3b, "G3b_pass": g3b_pass})
    (OUT / "gates.json").write_text(json.dumps(gates, indent=1))
    log("G3b margin reduces throughput:", "pass" if g3b_pass else "VOID", json.dumps({k: round(v, 3) for k, v in g3b.items()}))
    if not g3b_pass:
        log("gate failed: margin sign/implementation error; Q3 and Q7 must not be interpreted")
        sys.exit(2)
    sel = {}
    for b in BATTERIES:
        fl = [n for n in all_names if n.split(":")[0] in FORECAST_GROUPS]
        f_star = max(fl, key=lambda n: tot[f"{n}|{b}"])
        gains = {}
        for kind, val in MARGIN_SPECS:
            tag = f"{kind}{val:g}" if kind == "m" else f"k{val}"
            gains[tag] = float(np.mean([tot[f"q3:{base}_{tag}|{b}"] - tot[f"ctrl:{base}|{b}"] for base in ("tf03", "tlspo")]))
        best_tag = max(gains, key=gains.get)
        m_star = best_tag if gains[best_tag] > 0 else None
        f_spec = V.get(f_star, ctrl.get(f_star))
        if m_star:
            q7 = {"type": "margin", "base": f_spec, **({"m": float(best_tag[1:])} if best_tag.startswith("m") else {"k": float(best_tag[1:])})}
        else:
            q7 = f_spec
        candidates = [n for n in V if not n.startswith("q3:") or not n.endswith("_m0")]
        best_single = max(candidates, key=lambda n: tot[f"{n}|{b}"])
        sel[b] = {"F_star": f_star, "margin_gains_mean_over_bases": gains, "M_star": m_star, "q7_spec": q7,
                  "q7_degenerate": m_star is None, "best_single": best_single, "best_single_spec": V[best_single]}
    q7_specs = {f"q7:final_{b}": sel[b]["q7_spec"] for b in BATTERIES}
    # q7 is battery-specific: evaluate each only on its own battery
    for b in BATTERIES:
        name = f"q7:final_{b}"
        for i, (train_days, test_days) in enumerate(folds):
            fname = f"dev_fold_{i}"
            key = f"{name}|{b}|{fname}"
            if key in res:
                continue
            ctx = ctxs.setdefault(fname, make_context(fname, market, train_days))
            if b not in ctx.stack_W:
                ctx.stack_W[b] = stack_weights_for_fold(i, b, oof, folds)
            kind, obj = C.build(q7_specs[name], ctx, b)
            rec, _ = C.evaluate(kind, obj, market, test_days, b)
            res[key] = rec; save(res, oof)
            log(f"{key}: ${rec['total']:.0f}")
    tot.update(totals(res, list(q7_specs)))

    # fixed quantities for the hold-out specs: stack W on all dev OOF, vol threshold on all dev days
    lam_log = {}
    stack_all = {}
    for b in BATTERIES:
        Fg = [np.stack([oof[f"{m}|{b}|dev_fold_{j}"] for m in Q1_PART_NAMES]) for j in range(len(folds))]
        yg = [np.stack([market.price[int(d) + 7] for d in te]) for _, te in folds]
        lam, errs = C.select_stack_lambda(Fg, yg)
        stack_all[b] = {"lambda": lam, "W": C.fit_hourly_stack(np.concatenate(Fg, 1), np.concatenate(yg, 0), lam).tolist(), "lofo_sse": errs}
    dev_days = np.concatenate([te for _, te in folds])
    vol_thr_all = float(np.median([C.vol_stat(market.obs(int(d), 5.0, 0)) for d in dev_days]))

    def freeze(spec):
        """Fill the fitted quantities so the hold-out wrapper needs no dev data."""
        s = json.loads(json.dumps(spec))
        def rec(x):
            if isinstance(x, dict):
                if x.get("type") == "stack" and x.get("W") is None:
                    x["W"] = "PER_BATTERY"
                if x.get("type") == "vol" and x.get("thr") is None:
                    x["thr"] = vol_thr_all
                for v in x.values():
                    rec(v)
            elif isinstance(x, list):
                for v in x:
                    rec(v)
        rec(s)
        return s

    holdout = {}
    for b in BATTERIES:
        cands = {"best_single": (sel[b]["best_single"], V[sel[b]["best_single"]]),
                 "q7": (f"q7:final_{b}", sel[b]["q7_spec"]), "eq4": ("q1a:eq4", V["q1a:eq4"])}
        specs = {}
        for role, (n, s) in cands.items():
            fs = freeze(s)
            fs_json = json.dumps(fs, sort_keys=True)
            if any(json.dumps(o["spec"], sort_keys=True) == fs_json for o in specs.values()):
                continue                              # identical wrapper already selected
            specs[role] = {"dev_name": n, "dev_total": tot[f"{n}|{b}"], "spec": fs}
        holdout[b] = specs
    selection = {"per_battery": sel, "holdout_candidates": holdout, "stack_all_dev": stack_all, "vol_thr_all_dev": vol_thr_all,
                 "rule": "per battery: (i) best Q1-Q6 variant by dev total, (ii) Q7 stack, (iii) q1a:eq4; duplicates dropped; "
                         "stack W marked PER_BATTERY is stack_all_dev[battery].W"}
    (OUT / "selection.json").write_text(json.dumps(selection, indent=1))

    # summary tables
    table = {}
    for n in all_names + list(q7_specs):
        for b in BATTERIES:
            k = f"{n}|{b}"
            if k in tot:
                table[k] = {"total": tot[k], "vs_mean7": tot[k] - tot[f"ctrl:mean7|{b}"], "vs_tf03": tot[k] - tot[f"ctrl:tf03|{b}"],
                            "vs_tlspo": tot[k] - tot[f"ctrl:tlspo|{b}"],
                            "per_fold": [res[f"{n}|{b}|dev_fold_{i}"]["total"] for i in range(len(folds)) if f"{n}|{b}|dev_fold_{i}" in res]}
    final = {"per_fold": res, "totals": tot, "table": table, "gates": gates, "selection": selection}
    (OUT / "combo.json").write_text(json.dumps(final))
    for b in BATTERIES:
        log(f"== {b}: top 12 by total")
        for k, v in sorted([(k, v) for k, v in table.items() if k.endswith("|" + b)], key=lambda kv: -kv[1]["total"])[:12]:
            log(f"  {k:40s} {v['total']:10.0f}  vs mean7 {v['vs_mean7']:+7.0f}  vs tf03 {v['vs_tf03']:+7.0f}  vs tlspo {v['vs_tlspo']:+7.0f}")
        log(f"  selection: {json.dumps({k: v['dev_name'] for k, v in holdout[b].items()})}  F*={sel[b]['F_star']} M*={sel[b]['M_star']}")
    (OUT / "DONE").touch()


if __name__ == "__main__":
    main()
