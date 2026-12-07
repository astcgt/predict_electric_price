"""090 figures for the report (phase 2): fig6 ceiling curve (90b), fig7 hp-search distribution (90c), fig8 nested round
scores vs oracle (90_rounds.json), fig9 second-look hold-out paired differences (91_holdout2). Panels whose inputs are
missing are skipped. Style follows the phase-1 figures (same palette, thin marks, direct labels, one y-axis per panel)."""
import json, glob, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
PAL = {"S1": "#257de0", "S2": "#f47230", "S3": "#00b894", "S4": "#f2a600", "S5": "#ee7fac", "Combo": "#7b5ea7", "control": "#666666", "mean7": "#9c9c9c", "ink": "#222222"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
B = ("lossless", "lossy")


def fig10_ceiling():
    c = json.load(open(ROOT / "results/90b_ceiling/ceiling.json"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, b in zip(axes, B):
        for m, col, lab, dy in (("tf03", PAL["S1"], "tf_03 (MSE)", -7), ("tlspo", PAL["S2"], "tl_spo (SPO+)", 7)):
            cur = c["B1"][m]["curve"]; ks = sorted(float(k) for k in cur)
            ax.plot(ks, [cur[f"{k:.1f}"][b]["pct_oracle"] for k in ks], color=col, lw=2, marker="o", ms=4, label=lab)
            ax.annotate(f"{lab.split()[0]} {cur['1.0'][b]['pct_oracle']:.1f}%", (1.0, cur["1.0"][b]["pct_oracle"]), xytext=(5, dy), textcoords="offset points", color=col, va="center", fontsize=8)
        top = c["B1"]["tf03"]["curve"]["0.0"][b]["pct_oracle"]
        ax.axhline(99, color=PAL["ink"], lw=1, ls="--"); ax.text(1.1, 99.0, "target 99%", fontsize=8, color=PAL["ink"], ha="right", va="bottom")
        ax.axhline(top, color=PAL["control"], lw=1, ls=":"); ax.text(1.1, top, f"perfect daily forecast + daily LP/MILP: {top:.1f}%", fontsize=7.5, color=PAL["control"], ha="right", va="top")
        ax.set_title(b, fontsize=10, loc="left")
        ax.set_xlabel("k"); ax.set_xlim(-0.03, 1.3); ax.set_ylim(95.3, 100.3)
    axes[0].set_ylabel("% of full-period oracle (dev, 282 days)"); axes[0].legend(loc="lower left", frameon=False)
    fig.suptitle("Residual-scaling ceiling: price_hat(k) = truth + k * (OOF forecast - truth), daily LP/MILP rollout", fontsize=9, y=1.0)
    fig.text(0.5, 0.005, "k = fraction of the forecast error kept  (1 = current model, 0 = perfect day-ahead forecast)", ha="center", fontsize=8)
    fig.subplots_adjust(bottom=0.2)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(FIG / "fig10_ceiling_curve.png", dpi=160); plt.close(fig); print("fig10")


def fig11_hpsearch():
    rows = []
    for f in glob.glob(str(ROOT / "results/90c_hpsearch/*/summary.json")):
        s = json.load(open(f)); t = s["totals"]
        if t["lossless"]["seed_mean"] is None:
            continue
        rows.append(("DFL" if s["cfg"]["loss"].startswith("dfl") else "MSE", t["lossless"]["seed_mean"], t["lossy"]["seed_mean"]))
    refs = {"lossless": {"tl_spo": 90251, "tf_03": 89879, "mean7": 89171}, "lossy": {"tl_spo": 80851, "tf_03": 80529, "mean7": 79460}}
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, b, j in zip(axes, B, (1, 2)):
        for i, fam in enumerate(("DFL", "MSE")):
            v = np.array([r[j] for r in rows if r[0] == fam]); x = i + rng.uniform(-0.18, 0.18, len(v))
            ax.scatter(x, v, s=14, color=PAL["S2"] if fam == "DFL" else PAL["S1"], alpha=0.75, lw=0)
            labels = locals().setdefault("labels", []); labels.append(f"{fam} family\n(n={len(v)}, median {np.median(v):,.0f})")
        for name, y, col in (("tl_spo", refs[b]["tl_spo"], PAL["ink"]), ("tf_03", refs[b]["tf_03"], PAL["control"]), ("mean7", refs[b]["mean7"], PAL["mean7"])):
            ax.axhline(y, color=col, lw=1, ls="--" if name == "tl_spo" else ":", zorder=0)
            ax.text(1.62, y, f"{name} {y:,}", fontsize=7.5, color=col, va="bottom" if name == "tl_spo" else "top")
        lo = min(refs[b]["mean7"] - 2500, np.percentile([r[j] for r in rows], 5) - 300)
        ax.set_ylim(lo, refs[b]["tl_spo"] + 700); ax.set_xlim(-0.5, 2.0); ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=8); del labels
        ax.set_title(b, fontsize=10, loc="left")
        n_below = sum(1 for r in rows if r[j] < lo); 
        if n_below:
            ax.text(0.5, lo + 60, f"{n_below} configs below axis", fontsize=7, color=PAL["control"], ha="center")
    axes[0].set_ylabel("dev total revenue ($, 282 days, seed-mean)")
    fig.suptitle("Random hyper-parameter search (96 configs, 2 seeds x 10 folds): no config reaches tl_spo + Y_round", fontsize=9, y=1.0)
    fig.tight_layout(); fig.savefig(FIG / "fig11_hpsearch.png", dpi=160); plt.close(fig); print("fig11")


def fig12_rounds():
    p = ROOT / "results/90_rounds.json"
    if not p.exists():
        return
    R = json.load(open(p)); rounds = [r for r in ("R1", "R2", "R3") if r in R["rounds"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, b in zip(axes, B):
        orc = R["oracle_dev"][b]
        xs = ["incumbent\n(tl_spo)"] + [f"after {r}" for r in rounds]
        ys = [100 * R["rounds"][rounds[0]]["batteries"][b]["incumbent_raw"] / orc] + [100 * R["rounds"][r]["batteries"][b]["nested_after_round"] / orc for r in rounds]
        ax.bar(range(len(xs)), ys, color=[PAL["S2"]] + [PAL["Combo"]] * len(rounds), width=0.55)
        for i, y in enumerate(ys):
            ax.text(i, y + 0.05, f"{y:.2f}%", ha="center", fontsize=8)
        ax.axhline(99, color=PAL["ink"], lw=1, ls="--"); ax.text(len(xs) - 0.6, 99.05, "99%", fontsize=8)
        ceil = 98.77 if b == "lossless" else 99.02
        ax.axhline(ceil, color=PAL["control"], lw=1, ls=":"); ax.text(-0.4, ceil + 0.05, f"perfect daily forecast {ceil}%", fontsize=7, color=PAL["control"])
        ax.set_ylim(95.5, 99.6); ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs); ax.set_title(f"{b}: nested-dev score, % of oracle", fontsize=9)
    axes[0].set_ylabel("% of full-period oracle (nested dev)")
    fig.tight_layout(); fig.savefig(FIG / "fig12_rounds.png", dpi=160); plt.close(fig); print("fig12")


def fig13_holdout2():
    p = ROOT / "results/91_holdout2/holdout2.json"
    if not p.exists():
        return
    H = json.load(open(p))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, b in zip(axes, B):
        x = H["batteries"][b]; rows = [r for r in x["rows"] if "vs_D" in r]
        rows = sorted(rows, key=lambda r: r["vs_D"]["diff"])
        for i, r in enumerate(rows):
            lo, hi = r["vs_D"]["ci"]; col = PAL["Combo"] if "90h" in r["entrant"] else (PAL["control"] if r["entrant"].startswith(("ref", "incumbent")) else PAL["S1"])
            ax.plot([lo, hi], [i, i], color=col, lw=2); ax.plot(r["vs_D"]["diff"], i, "o", color=col, ms=5)
            ax.text(hi + 40, i, f"{r['vs_D']['diff']:+,} [{lo:+,}, {hi:+,}]", va="center", fontsize=7)
        ax.axvline(0, color=PAL["ink"], lw=1)
        short = lambda n: n.split("/")[-1].replace("incumbent:", "incumbent ").replace("ref:", "ref ").replace("+", "+").replace(":", " ")
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([short(r["entrant"]) for r in rows], fontsize=6.5)
        ax.set_title(f"{b}: paired difference vs D (84 days, block-bootstrap 95% CI)\nD = {short(x['D'])}", fontsize=8)
        ax.set_xlabel("$ over 84 days"); ax.set_xlim(left=min(r["vs_D"]["ci"][0] for r in rows) - 100, right=max(r["vs_D"]["ci"][1] for r in rows) + 900)
    fig.tight_layout(); fig.savefig(FIG / "fig13_holdout2.png", dpi=160); plt.close(fig); print("fig13")


if __name__ == "__main__":
    which = sys.argv[1:] or ["10", "11", "12", "13"]
    for w in which:
        {"10": fig10_ceiling, "11": fig11_hpsearch, "12": fig12_rounds, "13": fig13_holdout2}[w]()
