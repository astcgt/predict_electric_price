"""Hold-out comparison: paired daily revenue differences vs the mean7 floor, vs the S1 reference (s1_tf_03), vs the
dev-best candidate D and (for combos) vs their strongest component; moving-block bootstrap (block 7 days, 2000
resamples) 95% CI; the final pick per battery by the rule fixed in 000 appendix C; cumulative revenue curves; summary json."""
import json, glob, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess.data import load_market, split
from bess.evaluator import run_rollout
from bess.cv import pto_scheduler
FIG = ROOT / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
PAL = {"S1": "#257de0", "S2": "#f47230", "S3": "#00b894", "S4": "#f2a600", "S5": "#ee7fac", "Combo": "#7b5ea7", "control": "#666666", "mean7": "#9c9c9c"}
rng = np.random.default_rng(0)


def block_bootstrap_ci(diff, L=7, B=2000):
    n = len(diff); idx = np.arange(n)
    nb = int(np.ceil(n / L))
    sums = []
    for _ in range(B):
        starts = rng.integers(0, n - L + 1, nb)
        take = np.concatenate([idx[s:s + L] for s in starts])[:n]
        sums.append(diff[take].sum())
    return float(np.percentile(sums, 2.5)), float(np.percentile(sums, 97.5))


def dev_total(summary, b):
    """Dev total of the exact deployed configuration (ensemble level), or None when it was never evaluated on dev."""
    cfg = summary.get("cfg", {})
    if cfg.get("kind") == "combo":
        return (float(cfg["dev_total"]), 2) if cfg.get("battery") == b else (None, 2)
    if "wraps" in cfg:
        if cfg["wraps"] != "s1_tf_03":
            return None, 1
        if "online_bias_shrink" in cfg:
            on = json.load(open(ROOT / "results/51_s5_online/online.json"))
            per = on.get("per_fold", on)
            return float(sum(v["total"] for k, v in per.items() if k.startswith(f"bias{cfg['online_bias_shrink']}|{b}|"))), 1
        if "mean7_blend" in cfg:
            rb = json.load(open(ROOT / "results/70_robustness/robustness.json"))
            return float(rb["totals"][f"identity|blend{cfg['mean7_blend']}|{b}"]), 1
        return None, 1
    src = cfg.get("src")
    if src:
        exp, name = src.split("/", 1)
        hits = glob.glob(str(ROOT / "results" / exp / f"{name}_*" / "summary.json"))
        for hp in hits:
            d = json.load(open(hp))
            if d.get("name") == name and d.get("totals", {}).get(b, {}).get("ens") is not None:
                return float(d["totals"][b]["ens"]), 0
    return None, 0


def combo_components(cfg, b):
    """Hold-out row names of the model members a combo spec uses (anchors are not rows except mean7)."""
    names = set()
    def walk(x):
        if isinstance(x, dict):
            if x.get("type") == "member":
                names.add({"tf03": "s1_tf_03", "tlspo": "s2b_tl_spo_a0" if b == "lossless" else "s2b_tl_spo_a0.5", "h2": "s5_h2_mse_tf_tl"}.get(x["name"], x["name"]))
            if x.get("type") == "anchor" and x.get("kind") == "mean7":
                names.add("mean7")
            if x.get("type") == "weighted" and "weights" in x:
                for part, w in zip(x["parts"], x["weights"]):      # zero-weight parts are not components
                    if abs(w) > 0:
                        walk(part)
                for k, v in x.items():
                    if k != "parts":
                        walk(v)
                return
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(cfg.get("spec", {}))
    return names


def main():
    m = load_market(); sp = split()
    hold_days = [b for b in sp["holdout_blocks"]]
    h = json.load(open(ROOT / "results" / "00_headroom" / "headroom.json"))["table"]
    mean7 = lambda obs: np.stack([o["past_realized_da_prices"].mean(1) for o in obs])[:, None, :, None]
    res = {}
    for b in ("lossless", "lossy"):
        base = np.concatenate([run_rollout(pto_scheduler(mean7, b), m, d, b)["daily_revenue"] for d in hold_days])
        oracle = sum(h[f"{b}|holdout_{i}"]["oracle_full"] for i in range(3))
        rows = {"mean7": base}
        meta = {"mean7": {"dev_total": float(sum(h[f"{b}|dev_fold_{i}"]["mean7"] for i in range(10))), "complexity": 0, "components": set()}}
        for f in sorted(glob.glob(str(ROOT / "results" / "80_holdout" / "*" / "summary.json"))):
            s = json.load(open(f))
            dt, cx = dev_total(s, b)
            meta[f"{s['name']}/ens"] = {"dev_total": dt, "complexity": cx, "components": combo_components(s.get("cfg", {}), b) if s.get("cfg", {}).get("kind") == "combo" else set()}
            for tag in ("ens",) + tuple(str(x) for x in range(5)):
                daily = []
                for i in range(3):
                    fp = ROOT / "results" / "80_holdout" / Path(f).parent.name / (f"holdout_{i}_ens.json" if tag == "ens" else f"holdout_{i}_seed{tag}.json")
                    if not fp.exists():
                        break
                    rec = json.load(open(fp))
                    if b + "_daily" not in rec:          # single-battery config (e.g. a policy trained for one battery)
                        break
                    daily.append(rec[b + "_daily"])
                if len(daily) == 3:
                    rows[f"{s['name']}/{tag}"] = np.concatenate(daily)
        # reference rows: the S1 reference tf_03 and the dev-best candidate D (000 appendix C, step 1)
        ref_tf = rows.get("s1_tf_03/ens")
        ens_rows = {k: v for k, v in rows.items() if k == "mean7" or k.endswith("/ens")}
        with_dev = {k: meta[k]["dev_total"] for k in ens_rows if meta.get(k, {}).get("dev_total") is not None}
        D = max(with_dev, key=with_dev.get) if with_dev else None
        out = []
        for name, d in rows.items():
            diff = d - base
            lo, hi = block_bootstrap_ci(diff)
            row = {"strategy": name, "total": float(d.sum()), "pct_oracle": float(d.sum() / oracle * 100),
                   "diff_vs_mean7": float(diff.sum()), "ci_lo": lo, "ci_hi": hi,
                   "dev_total": meta.get(name, {}).get("dev_total"), "complexity": meta.get(name, {}).get("complexity")}
            if ref_tf is not None:
                dd = d - ref_tf; l2, h2 = block_bootstrap_ci(dd)
                row.update({"diff_vs_tf03": float(dd.sum()), "ci_tf03_lo": l2, "ci_tf03_hi": h2})
            if D is not None and name != D:
                dd = d - rows[D]; l3, h3 = block_bootstrap_ci(dd)
                row.update({"diff_vs_D": float(dd.sum()), "ci_D_lo": l3, "ci_D_hi": h3})
            comps = [c + "/ens" if c != "mean7" else c for c in meta.get(name, {}).get("components", set())]
            comps = [c for c in comps if c in rows]
            if comps:
                best_c = max(comps, key=lambda c: rows[c].sum())
                dd = d - rows[best_c]; l4, h4 = block_bootstrap_ci(dd)
                row.update({"best_component": best_c, "diff_vs_component": float(dd.sum()), "ci_comp_lo": l4, "ci_comp_hi": h4})
            out.append(row)
        # final pick (000 appendix C): D stands unless some candidate is significantly better (paired CI > 0);
        # if D is not even directionally better than tf_03 on hold-out, fall back to tf_03
        pick = {"D": D, "D_dev_total": with_dev.get(D)}
        if D is not None:
            better = [r for r in out if r["strategy"] in ens_rows and r["strategy"] != D and r.get("ci_D_lo", -1) > 0]
            if better:
                top = max(r["total"] for r in better)
                cands = [r for r in better if top - r["total"] < 1.0]
                chosen = min(cands, key=lambda r: (r["complexity"] if r["complexity"] is not None else 9, -r["total"]))
                pick.update({"final": chosen["strategy"], "reason": "step 3: paired CI vs D entirely > 0", "better_than_D": [r["strategy"] for r in better]})
            else:
                dr = next(r for r in out if r["strategy"] == D)
                if ref_tf is not None and D != "s1_tf_03/ens" and dr.get("diff_vs_tf03", 0.0) < 0:
                    pick.update({"final": "s1_tf_03/ens", "reason": f"step 4: D not directionally better than tf_03 on hold-out (diff {dr['diff_vs_tf03']:.0f})"})
                else:
                    pick.update({"final": D, "reason": "step 5: D stands (no candidate significantly better; direction vs tf_03 ok)"})
        res[b] = {"oracle": oracle, "rows": out, "pick": pick}
        print(f"\n== final pick {b}: {json.dumps(pick)}")
        df = pd.DataFrame(out).sort_values("total", ascending=False)
        print(f"\n== hold-out {b} (84 days; oracle ${oracle:,.0f}) ==")
        cols = [c for c in ("strategy", "total", "pct_oracle", "dev_total", "diff_vs_mean7", "ci_lo", "ci_hi", "diff_vs_tf03", "ci_tf03_lo", "ci_tf03_hi", "diff_vs_D", "ci_D_lo", "ci_D_hi", "best_component", "diff_vs_component", "ci_comp_lo", "ci_comp_hi") if c in df]
        print(df[cols].round(1).to_string(index=False))
        # figure: ensemble rows only
        e = df[df.strategy.str.endswith("/ens") | (df.strategy == "mean7")].copy()
        def fam_of(name):
            if name == "mean7": return "mean7"
            if "ridge" in name or "lgbm" in name: return "control"
            if name.startswith("combo"): return "Combo"
            m = pd.Series([name]).str.extract(r"^(s\d)")[0].iloc[0]
            return m.upper() if isinstance(m, str) else "control"
        e["fam"] = e.strategy.map(fam_of)
        fig, ax = plt.subplots(figsize=(9, 0.5 * len(e) + 1.5))
        y = np.arange(len(e))[::-1]
        cols = [PAL.get(fm, "#666666") for fm in e.fam]
        ax.barh(y, e["diff_vs_mean7"], color=cols, height=0.5, edgecolor="white")
        ax.errorbar(e["diff_vs_mean7"], y, xerr=[e["diff_vs_mean7"] - e["ci_lo"], e["ci_hi"] - e["diff_vs_mean7"]], fmt="none", ecolor="#191919", elinewidth=1, capsize=3)
        for yi, (v, nm, pct) in enumerate(zip(e["diff_vs_mean7"], e["strategy"], e["pct_oracle"])):
            ax.text(max(e["ci_hi"]) + 30, y[yi], f"{nm}: {pct:.1f}% of oracle", va="center", fontsize=8)
        ax.axvline(0, color="#9c9c9c", lw=1); ax.set_yticks(y); ax.set_yticklabels(e["strategy"], fontsize=8)
        ax.set_xlabel("hold-out revenue difference vs mean7 floor ($, 84 days) with 95% moving-block bootstrap CI")
        ax.set_title(f"{b}: hold-out blocks (Mar 25–Apr 21, Jul 15–Aug 11, Nov 4–Dec 1)", loc="left", fontsize=10)
        fig.tight_layout(); fig.savefig(FIG / f"fig4_holdout_{b}.png", dpi=160); plt.close(fig)
        # cumulative curves
        fig, ax = plt.subplots(figsize=(10, 3.8))
        for name, d in rows.items():
            if name == "mean7" or name.endswith("/ens"):
                fm = "mean7" if name == "mean7" else ("control" if ("ridge" in name or "lgbm" in name) else name[:2].upper())
                ax.plot(np.cumsum(d - base), lw=1.6 if name != "mean7" else 1.0, color=PAL.get(fm, "#666666"), label=name)
        for x in (28, 56):
            ax.axvline(x, color="#e5e5e5", lw=1)
        ax.set_xlabel("hold-out day (three 28-day blocks)"); ax.set_ylabel("cumulative revenue minus mean7 ($)")
        ax.set_title(f"{b}: cumulative advantage over the mean7 floor", loc="left", fontsize=10); ax.legend(frameon=False, fontsize=7, ncol=2)
        fig.tight_layout(); fig.savefig(FIG / f"fig5_cumulative_{b}.png", dpi=160); plt.close(fig)
    json.dump(res, open(ROOT / "results" / "holdout_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
