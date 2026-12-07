"""090: the ONE additional look at the hold-out (second look overall; recorded as such). Prereg 090: per battery at most 6
entrants = up to 4 new candidates (round-'effective' ones first, then the highest nested-pair gain) + the incumbent submission
(80_holdout/combo_best_single_<b>) + the tf_03 reference (80_holdout/s1_tf_03). Selection rule = 000 appendix C verbatim:
D = entrant with the highest dev total (deployment-identical config); every other entrant C gets the paired daily difference
C - D over the 84 hold-out days with a moving-block bootstrap (7-day blocks, 2000 resamples) 95% CI; switch only if some CI is
entirely > 0 (then the highest hold-out total among those); direction check of D vs tf_03; otherwise D stands. Verdict words
(000): 採用 = CI excludes 0 and point estimate >= 2% of the comparator; 無差異 = CI contains 0 or < 2%; 不採用 = CI entirely < 0.
Nothing is tuned here. Model entrants are trained on the 282 dev days (3 seeds) by run_cv --mode holdout into results/91_holdout2;
combo entrants are rebuilt from their JSON spec on the hold-out member checkpoints (fitted layers refitted on all 10 dev folds' OOF).
usage: python scripts/91_holdout2.py --prepare      -> entrants.json + configs + launch commands
       python scripts/91_holdout2.py --evaluate     -> holdout2.json (+ figure)
"""
from __future__ import annotations
import argparse, glob, importlib.util, json, site, sys, time
from pathlib import Path
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
torch.set_num_threads(4)
from bess.data import load_market, split, cv_folds
from bess.cv import pto_scheduler, cfg_hash
from bess.evaluator import run_rollout
from bess import combo as C

OUT = ROOT / "results/91_holdout2"; OUT.mkdir(parents=True, exist_ok=True); (OUT / "configs").mkdir(exist_ok=True)
HO = ROOT / "results/80_holdout"
B = ("lossless", "lossy")
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
MAX_NEW = 4
COMBO_EXPS = {"90h_combo": {"ctrl", "g3", "g4", "h"}, "90r3_refine": {"r3"}}   # combination experiments: entrant name -> static spec via 90h_combo.static_specs
rng = np.random.default_rng(0)


def block_bootstrap_ci(diff, L=7, Bn=2000):
    n = len(diff); idx = np.arange(n); nb = int(np.ceil(n / L)); sums = []
    for _ in range(Bn):
        starts = rng.integers(0, n - L + 1, nb)
        take = np.concatenate([idx[s:s + L] for s in starts])[:n]
        sums.append(diff[take].sum())
    return float(np.percentile(sums, 2.5)), float(np.percentile(sums, 97.5))


def h_mod():
    spec = importlib.util.spec_from_file_location("h90", ROOT / "scripts/90h_combo.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def hashed_dir(root, name):
    hits = [p for p in glob.glob(str(root / f"{name}_*")) if Path(p).is_dir() and len(Path(p).name) == len(name) + 9 and Path(p).name[len(name) + 1:].isalnum()]
    assert len(hits) == 1, (root, name, hits)
    return Path(hits[0])


def spec_members(spec, acc=None):
    acc = set() if acc is None else acc
    if isinstance(spec, dict):
        if spec.get("type") == "member":
            acc.add(spec["name"])
        for v in spec.values():
            spec_members(v, acc)
    elif isinstance(spec, list):
        for v in spec:
            spec_members(v, acc)
    return acc


# ----------------------------------------------------------------------------- prepare
def prepare():
    rounds = json.load(open(ROOT / "results/90_rounds.json"))["rounds"]
    h = h_mod(); mem = h.members_table()
    entrants = {b: [] for b in B}; configs = {}
    for b in B:
        cands = {}
        for r in rounds.values():
            for n, c in r["batteries"][b]["candidates"].items():
                cands[n] = c
        order = sorted(cands, key=lambda n: (not cands[n]["effective"], -cands[n]["gain_nested_pair"]))
        chosen = [n for n in order if cands[n]["effective"] or cands[n]["gain_nested_pair"] > 0][:MAX_NEW]
        for n in chosen:
            exp, cname = n.split("/", 1)
            if exp in COMBO_EXPS:
                SS = h.static_specs(mem, COMBO_EXPS[exp]); spec_static = SS.get(cname, SS.get(f"{cname}@{b}"))   # R3 names may carry a battery selector
                e = {"name": n, "kind": "combo", "exp": exp, "battery": b, "spec": spec_static, "fitted": spec_static is None, "why": "effective" if cands[n]["effective"] else "top nested-pair gain",
                     "gain_nested_pair": cands[n]["gain_nested_pair"]}
                for alias in spec_members(spec_static or {}) | (set(mem) if spec_static is None else set()):
                    if alias not in ("tf03", "tlspo"):
                        for bb in B:
                            src = mem[alias][bb]; sexp, sname = src.split("/", 1)
                            cfg = json.load(open(hashed_dir(ROOT / "results" / sexp, sname) / "config.json"))
                            configs[f"h2m_{alias}_{bb}"] = {**cfg, "name": f"h2m_{alias}_{bb}"}
            else:
                cfg = json.load(open(hashed_dir(ROOT / "results" / exp, cname) / "config.json"))
                hname = f"h2_{exp}_{cname}"
                configs[hname] = {**cfg, "name": hname}
                e = {"name": n, "kind": "model", "battery": b, "holdout_name": hname, "why": "effective" if cands[n]["effective"] else "top nested-pair gain",
                     "gain_nested_pair": cands[n]["gain_nested_pair"], "dev_total_ens": json.load(open(hashed_dir(ROOT / "results" / exp, cname) / "summary.json"))["totals"][b]["ens"]}
            entrants[b].append(e)
        entrants[b].append({"name": f"incumbent:combo_best_single_{b}", "kind": "existing", "battery": b, "dir": f"results/80_holdout/combo_best_single_{b}"})
        entrants[b].append({"name": "ref:s1_tf_03", "kind": "existing", "battery": b, "dir": str(hashed_dir(HO, "s1_tf_03").relative_to(ROOT))})
    (OUT / "entrants.json").write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "entrants": entrants, "n_model_configs": len(configs)}, indent=1))
    cfgs = list(configs.values())
    n_files = max(1, min(4, len(cfgs)))
    for c in range(n_files):
        (OUT / "configs" / f"h2_{c:02d}.json").write_text(json.dumps(cfgs[c::n_files], indent=1))
    print(json.dumps({b: [(e["name"], e["kind"], e.get("why")) for e in entrants[b]] for b in B}, indent=1, ensure_ascii=False))
    print(f"{len(cfgs)} hold-out model configs in {n_files} files -> launch:  python scripts/90_launch.py --exp 91_holdout2 --glob 'results/91_holdout2/configs/h2_*.json' --seeds 0,1,2 --mode holdout --prefix h2 --go")


# ----------------------------------------------------------------------------- evaluate
def daily_from_dir(d, b, tag="ens"):
    out = []
    for i in range(3):
        fp = Path(d) / f"holdout_{i}_{tag}.json"
        if not fp.exists():
            return None
        rec = json.load(open(fp))
        if b + "_daily" not in rec:
            return None
        out.append(rec[b + "_daily"])
    return np.concatenate(out)


def holdout_context(h, mem, seeds, fname):
    fns = {"tf03": C.CachedForecast(C.load_forecast_fn(str(hashed_dir(HO, "s1_tf_03")), fname, seeds)),
           "tlspo": {b: C.CachedForecast(C.load_forecast_fn(str(hashed_dir(HO, f"s2b_tl_spo_a0{'' if b == 'lossless' else '.5'}")), fname, seeds)) for b in B}}
    for alias in mem:
        if alias in fns:
            continue
        fns[alias] = {b: C.CachedForecast(C.load_forecast_fn(str(hashed_dir(OUT, f"h2m_{alias}_{b}")), fname, seeds)) for b in B}
    return C.Context(fns, hist_days=2)


def refit_spec(h, name, b, mem):
    """Fitted layers (d2 gate / revenue stack / f3 adjust): refit on ALL ten dev folds' OOF predictions (2-seed level)."""
    market = load_market(); folds = cv_folds(); oof = h.OOF(market, folds, mem)
    names = list(mem) + list(h.ANCHORS); part = lambda n: h.ANCHORS[n] if n in h.ANCHORS else h.MEM(n)
    if name.startswith("d2:") or name.startswith("stack:"):
        norm = h.norm_of(h.rdir(mem["tf03"]["lossless"]), "dev_fold_0")
        P = np.stack([oof.pred(n, b, "ens") for n in names], -1)
        if name.startswith("d2:"):
            ridge = 1e-2 if "r1e-2" in name else 1e-1
            Phi = np.stack([C.gate_features(o, norm) for o in oof.obs])
            W, _ = h.fit_spo_weights(P, oof.Y, Phi, b, ridge)
            return {"type": "gate", "parts": [part(n) for n in names], "W": W.tolist(), "norm": norm}
        W, _ = h.fit_spo_weights(P, oof.Y, np.ones((len(P), 1), np.float32), b, 1e-3)
        w = np.exp(W[0] - W[0].max()); w /= w.sum()
        return {"type": "weighted", "parts": [part(n) for n in names], "weights": w.tolist()}
    if name.startswith("f3:"):
        P = oof.pred("tlspo", b, "ens"); wd = np.array([o["weekday"] for o in oof.obs])
        x, info = h.fit_adjust(P, oof.Y, wd, b, np.random.default_rng(91))
        return {"type": "adjust", "base": h.MEM("tlspo"), **h.theta_to_params(x), "fit": {k: v for k, v in info.items() if k != "log"}}
    raise ValueError(name)


def evaluate():
    ent = json.load(open(OUT / "entrants.json"))["entrants"]
    h = h_mod(); mem = h.members_table()
    m = load_market(); sp = split(); hold = sp["holdout_blocks"]
    mean7 = lambda obs: np.stack([o["past_realized_da_prices"].mean(1) for o in obs])[:, None, :, None]
    tables = {ex: json.load(open(ROOT / "results" / ex / "table.json"))["table"] for ex in COMBO_EXPS if (ROOT / "results" / ex / "table.json").exists()}
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "note": "second look at the hold-out (first: 80_holdout, 2026-12-07); CIs carry second-look selection bias", "batteries": {}}
    for b in B:
        base = np.concatenate([run_rollout(pto_scheduler(mean7, b), m, d, b)["daily_revenue"] for d in hold])
        oracle = sum(HEAD[f"{b}|holdout_{i}"]["oracle_full"] for i in range(3))
        rows, dev_tot = {}, {}
        for e in ent[b]:
            n = e["name"]
            if e["kind"] == "existing":
                rows[n] = daily_from_dir(ROOT / e["dir"], b)
                s = json.load(open(ROOT / e["dir"] / "summary.json"))
                dev_tot[n] = s["cfg"].get("dev_total") if s["cfg"].get("kind") == "combo" else None
                if dev_tot[n] is None:
                    hs = json.load(open(ROOT / "results/holdout_summary.json"))[b]["rows"]
                    key = ("combo_best_single_%s/ens" % b) if "incumbent" in n else "s1_tf_03/ens"
                    dev_tot[n] = next(r["dev_total"] for r in hs if r["strategy"] == key)
            elif e["kind"] == "model":
                rows[n] = daily_from_dir(hashed_dir(OUT, e["holdout_name"]), b); dev_tot[n] = e["dev_total_ens"]
            else:
                cexp, cname = n.split("/", 1); table90 = tables.get(cexp, {})
                spec = e["spec"] if not e["fitted"] else refit_spec(h, cname, b, mem)
                out_dir = OUT / f"combo_{cname.replace(':', '_').replace('+', '-')}_{b}"; out_dir.mkdir(exist_ok=True)
                daily = []
                for i, blk in enumerate(hold):
                    fp = out_dir / f"holdout_{i}_ens.json"
                    if not fp.exists():
                        ctx = holdout_context(h, mem, (0, 1, 2), f"holdout_{i}")
                        kind, obj = C.build2(spec, ctx, b)
                        rec, _ = C.evaluate(kind, obj, m, blk, b)
                        fp.write_text(json.dumps({"fold": f"holdout_{i}", b: rec["total"], b + "_daily": rec["daily"], "spec": spec}))
                    daily.append(json.load(open(fp))[b + "_daily"])
                rows[n] = np.concatenate(daily)
                dev_tot[n] = sum(v[b] for k, v in table90[cname]["folds"].items() if k.endswith("/ens")) if cname in table90 else None
            assert rows[n] is not None and len(rows[n]) == 84, (n, b)
        D = max([n for n in rows if dev_tot.get(n) is not None], key=lambda n: dev_tot[n])
        ref = rows["ref:s1_tf_03"]
        out = []
        for n, d in rows.items():
            row = {"entrant": n, "total": round(float(d.sum())), "pct_oracle": round(100 * d.sum() / oracle, 2), "dev_total": dev_tot.get(n)}
            for tag, other in (("mean7", base), ("tf03", ref), ("D", rows[D])):
                if tag == "D" and n == D:
                    continue
                diff = d - other; lo, hi = block_bootstrap_ci(diff); pct = 100 * diff.sum() / other.sum()
                verdict = "採用" if (lo > 0 and pct >= 2) else ("不採用" if hi < 0 else "無差異")
                row[f"vs_{tag}"] = {"diff": round(float(diff.sum())), "ci": [round(lo), round(hi)], "pct": round(pct, 2), "verdict": verdict}
            out.append(row)
        better = [r for r in out if r["entrant"] != D and r["vs_D"]["ci"][0] > 0]
        if better:
            pick = max(better, key=lambda r: r["total"])["entrant"]; rule = "step 3: paired CI vs D entirely > 0"
        elif next(r for r in out if r["entrant"] == D)["vs_tf03"]["diff"] < 0 and D != "ref:s1_tf_03":
            pick = "ref:s1_tf_03"; rule = "step 4: D not directionally better than tf_03 -> tf_03"
        else:
            pick = D; rule = "step 5: D stands"
        incumbent = f"incumbent:combo_best_single_{b}"
        res["batteries"][b] = {"oracle": round(oracle), "mean7_total": round(float(base.sum())), "D": D, "pick": pick, "rule": rule,
                               "pick_is_incumbent": pick == incumbent, "rows": out}
        print(f"{b}: D={D} pick={pick} ({rule})")
        for r in out:
            print(f"   {r['entrant']:<55} {r['total']:>7} {r['pct_oracle']:>6}% vs_D={r.get('vs_D', {}).get('diff')} {r.get('vs_D', {}).get('ci')} vs_tf03={r['vs_tf03']['diff']} {r['vs_tf03']['ci']} {r['vs_tf03']['verdict']}")
    (OUT / "holdout2.json").write_text(json.dumps(res, indent=1, ensure_ascii=False)); print("->", OUT / "holdout2.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--prepare", action="store_true"); ap.add_argument("--evaluate", action="store_true"); a = ap.parse_args()
    if a.prepare:
        prepare()
    if a.evaluate:
        evaluate()
