"""Overview figure for the team summary (report/TEAM_SUMMARY.md): gain over the mean7 floor, as % of the oracle,
for the key methods on the three evaluation sets (dev 282 days, forward-chaining 198 days, hold-out 84 days).
Dev and hold-out numbers are the audited totals quoted in report/REPORT.md (dev = seed-mean, Exp11/15/20/29;
hold-out = 3-seed ensemble, Exp20/30); forward numbers are read from results/100_forward/forward.json (/ens)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
ORACLE = {"dev": {"lossless": 93717, "lossy": 84146}, "hold-out": {"lossless": 32645, "lossy": 29971}}
MEAN7 = {"dev": {"lossless": 89171, "lossy": 79460}, "hold-out": {"lossless": 31675, "lossy": 29007}}
# method -> battery -> (dev total, hold-out total); None = not evaluated on that set
TOT = {
    "tf_03 (MSE Transformer)": {"lossless": (89879, 31237), "lossy": (80529, 28612)},
    "tl_spo (decision-focused)": {"lossless": (90251, 31646), "lossy": (80851, 28701)},
    "phase-1 submission": {"lossless": (90299, 31274), "lossy": (80937, 28735)},
    "current submission (multi-way blend)": {"lossless": (90424, 31825), "lossy": (81241, 29210)},
}
FWD_KEY = {"tf_03 (MSE Transformer)": {"lossless": "tf_03", "lossy": "tf_03"},
           "tl_spo (decision-focused)": {"lossless": "tl_spo_a0", "lossy": "tl_spo_a0.5"},
           "phase-1 submission": None,
           "current submission (multi-way blend)": {"lossless": "incumbent", "lossy": "incumbent"}}
F = json.load(open(ROOT / "results/100_forward/forward.json"))
FT = F["totals"]
SETS = [("dev", "dev, 282 days", "#257de0", "o"), ("forward", "forward chaining, 198 days", "#f47230", "s"), ("hold-out", "hold-out, 84 days", "#7b5ea7", "D")]


HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]


def fwd_oracle(b):
    """Forward folds = dev folds 3..9 (results/100_forward/forward.json folds fwd_3..fwd_9)."""
    return sum(HEAD[f"{b}|dev_fold_{i}"]["oracle_full"] for i in range(3, 10))


def gain(method, b, s):
    if s == "forward":
        k = FWD_KEY[method]
        if k is None:
            return None
        v = FT[k[b]][b].get("ens", FT[k[b]][b].get("0"))
        return 100 * (v - FT["mean7"][b]["0"]) / fwd_oracle(b)
    t = TOT[method][b][0 if s == "dev" else 1]
    return 100 * (t - MEAN7[s][b]) / ORACLE[s][b]


methods = list(TOT)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, b in zip(axes, ("lossless", "lossy")):
    for j, (s, lab, col, mk) in enumerate(SETS):
        for i, m in enumerate(methods):
            g = gain(m, b, s)
            y = i + (1 - j) * 0.22
            if g is None:
                ax.text(0.02, y, "not run", fontsize=7, color="#888888", va="center")
                continue
            ax.plot([0, g], [y, y], color=col, lw=2, solid_capstyle="round")
            ax.plot(g, y, marker=mk, color=col, ms=6, ls="none", label=lab if i == 0 else None)
            ax.text(g + (0.06 if g >= 0 else -0.06), y, f"{g:+.2f}", fontsize=7, va="center", ha="left" if g >= 0 else "right", color="#222222")
    ax.axvline(0, color="#222222", lw=0.9)
    ax.set_yticks(range(len(methods))); ax.set_yticklabels(methods)
    ax.set_xlim(-1.9, 2.7); ax.invert_yaxis()
    ax.set_title(f"{b} battery", fontsize=9.5, loc="left")
    ax.set_xlabel("gain over mean7 floor (percentage points of the oracle)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Right of 0 = better than 'average of the last 7 days fed to the LP'", y=0.91, fontsize=9, color="#444444")
fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(FIG / "fig18_overview.png", dpi=160); plt.close(fig); print("fig18")
for b in ("lossless", "lossy"):
    print(b, {m: [None if gain(m, b, s) is None else round(gain(m, b, s), 2) for s, *_ in SETS] for m in methods})
