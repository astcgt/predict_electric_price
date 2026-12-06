"""Hold-out comparison: paired daily revenue differences vs the mean7 floor and vs the S1 reference,
moving-block bootstrap (block 7 days, 2000 resamples) 95% CI; cumulative revenue curves; summary json."""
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
        for f in sorted(glob.glob(str(ROOT / "results" / "80_holdout" / "*" / "summary.json"))):
            s = json.load(open(f))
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
        out = []
        for name, d in rows.items():
            diff = d - base
            lo, hi = block_bootstrap_ci(diff)
            out.append({"strategy": name, "total": float(d.sum()), "pct_oracle": float(d.sum() / oracle * 100),
                        "diff_vs_mean7": float(diff.sum()), "ci_lo": lo, "ci_hi": hi})
        res[b] = {"oracle": oracle, "rows": out}
        df = pd.DataFrame(out).sort_values("total", ascending=False)
        print(f"\n== hold-out {b} (84 days; oracle ${oracle:,.0f}) ==")
        print(df.round(1).to_string(index=False))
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
