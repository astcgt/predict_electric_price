"""100 figures for the report (phase 3): fig14 terminal-value sweep (100_terminal), fig15 affine stress test (100_robust/a5.json),
fig16 forward chaining (100_forward), fig17 single-model variants vs their backbone (100_rounds.json) + retraining (100_retrain).
Same style/palette as scripts/92_phase2_figures.py (thin marks, direct labels, one y-axis per panel). Missing inputs are skipped."""
import json, sys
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
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]


def ens_total(tab, name, b):
    return sum(v[b] for k, v in tab[name]["folds"].items() if k.endswith("/ens") and b in v)


def fig14_terminal():
    p = ROOT / "results/100_terminal/table.json"
    if not p.exists():
        return
    T = json.load(open(p))["table"]; lams = (0.25, 0.5, 0.75, 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, b in zip(axes, B):
        base = ens_total(T, "T0:ctrl", b)
        la1 = sum(HEAD[f"{b}|dev_fold_{i}"]["oracle_lookahead_1"] for i in range(10)); la2 = sum(HEAD[f"{b}|dev_fold_{i}"]["oracle_lookahead_2"] for i in range(10))
        series = {"T3 daytype anchor": ("T3:daytype_l{l:g}", PAL["S1"]), "T4 ridge a=1": ("T4:ridge_a1_l{l:g}", PAL["S2"]), "T4 ridge a=10": ("T4:ridge_a10_l{l:g}", PAL["S4"]),
                  "T4 ridge a=100": ("T4:ridge_a100_l{l:g}", PAL["S3"])}
        ends = []
        for i, (lab, (pat, col)) in enumerate(series.items()):
            ys = [ens_total(T, pat.format(l=l), b) - base for l in lams]
            ax.plot(lams, ys, color=col, lw=2, marker="o", ms=4, label=lab); ends.append((ys[-1], lab, col))
        # end labels staggered (sorted by value, minimum vertical gap) so they never overlap
        ends.sort(); y_prev = None
        for y, lab, col in ends:
            y_lab = y if y_prev is None else max(y, y_prev + 160.0); y_prev = y_lab
            ax.text(lams[-1] + 0.03, y_lab, f"{lab} {y:+,.0f}", color=col, fontsize=7.5, va="center")
        ref = [ens_total(T, f"T2:oracle_tomorrow_l{l:g}", b) - base for l in (0.5, 1.0)]
        ax.plot((0.5, 1.0), ref, color=PAL["control"], lw=1.5, ls="--", marker="s", ms=4, label="T2 true tomorrow (reference)")
        ax.annotate(f"T2 {ref[0]:+,.0f} / {ref[1]:+,.0f}", (0.5, ref[0]), xytext=(5, 6), textcoords="offset points", color=PAL["control"], fontsize=7.5)
        ax.axhline(la2 - la1, color=PAL["ink"], lw=1, ls=":"); ax.text(0.26, la2 - la1, f"coupling headroom (lookahead-2 minus daily oracle) {la2 - la1:,.0f}", fontsize=7.5, va="bottom", color=PAL["ink"])
        ax.axhline(0, color=PAL["ink"], lw=0.8)
        ax.set_title(f"{b}: midnight terminal value, gain vs control\n(dev 282 days, 2-seed ensemble forecasts)", fontsize=8.5)
        ax.set_xlabel("terminal scale λ"); ax.set_ylabel("$ vs control"); ax.set_xlim(0.2, 1.45); ax.legend(fontsize=7, loc="lower left", frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "fig14_terminal.png", dpi=160); plt.close(fig); print("fig14")


def fig15_a5():
    p = ROOT / "results/100_robust/a5.json"
    if not p.exists():
        return
    A = json.load(open(p))["transforms"]; ts = list(A)
    items = [("incumbent", "incumbent blend", PAL["control"]), ("incumbent_r2", "members retrained with price augmentation (R2)", PAL["Combo"]),
             ("R1q:a0.5_k0.25", "R1 conformal box wrapper (α 0.5, κ 0.25)", PAL["S3"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8)); w = 0.26
    for ax, b in zip(axes, B):
        for j, (key, lab, col) in enumerate(items):
            ys = [A[t]["minus_mean7"][key][b] for t in ts]; x = np.arange(len(ts)) + (j - 1) * w
            ax.bar(x, ys, width=w - 0.02, color=col, label=lab)
            for xi, y in zip(x, ys):
                ax.text(xi, y + (40 if y >= 0 else -40), f"{y:+,.0f}", ha="center", va="bottom" if y >= 0 else "top", fontsize=6.5, color=PAL["ink"])
        ax.set_xticks(range(len(ts))); ax.set_xticklabels([f"price {t}" if t != "identity" else "identity" for t in ts])
        ax.axhline(0, color=PAL["ink"], lw=0.8); ax.set_title(f"{b}: gain over mean7 under affine price-level transforms (dev 282 days)", fontsize=8.5)
        ax.set_ylabel("$ over mean7"); ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "fig15_a5_phase3.png", dpi=160); plt.close(fig); print("fig15")


def fig16_forward():
    p = ROOT / "results/100_forward/forward.json"
    if not p.exists():
        return
    F = json.load(open(p)); tot = F["totals"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, b in zip(axes, B):
        rows = []
        for n, v in tot.items():
            sv = "ens" if "ens" in v[b] else "0"
            rows.append((n, v[b][sv] - tot["mean7"][b]["0"]))
        rows = [r for r in rows if r[0] != "mean7"]; rows.sort(key=lambda r: r[1])
        cols = [PAL["Combo"] if n == "incumbent" else PAL["mean7"] if n == "daytype" else PAL["control"] if n in ("tf_03", "tl_spo_a0", "s1c_09") else PAL["S1"] for n, _ in rows]
        ax.barh(range(len(rows)), [r[1] for r in rows], color=cols, height=0.6)
        for i, (n, g) in enumerate(rows):
            ax.text(g + (15 if g >= 0 else -15), i, f"{g:+,.0f}", va="center", ha="left" if g >= 0 else "right", fontsize=7)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([("incumbent blend" if n == "incumbent" else n) for n, _ in rows], fontsize=7.5)
        ax.axvline(0, color=PAL["ink"], lw=0.8)
        ax.set_title(f"{b}: forward chaining, 7 folds / {F['n_days']} days, 2-seed ensemble, $ over mean7", fontsize=8.5); ax.set_xlabel("$ over mean7")
        lo = min(r[1] for r in rows); hi = max(r[1] for r in rows); ax.set_xlim(lo - 250, hi + 300)
    fig.tight_layout(); fig.savefig(FIG / "fig16_forward.png", dpi=160); plt.close(fig); print("fig16")


def fig17_variants():
    p = ROOT / "results/100_rounds.json"
    if not p.exists():
        return
    R = json.load(open(p))["rounds"]["P3R1"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, b in zip(axes, B):
        C = R["batteries"][b]["candidates"]; Y = R["Y_round"][b]["value"]
        rows = [(n.split("/")[1], c["gain_raw_vs_backbone"], c["gain_nested_pair_vs_backbone"], c["seed_absdiff"]) for n, c in C.items() if "gain_raw_vs_backbone" in c]
        rt = ROOT / "results/100_retrain/table.json"
        if rt.exists():
            T = json.load(open(rt))["table"]
            def tot(name, sv):
                return sum(v[b] for k, v in T[name]["folds"].items() if k.endswith(f"/{sv}") and b in v)
            for name in ("D1:ridge_p7", "D1:ridge_p1"):
                if name in T:
                    rows.append((name, tot(name, "0") - tot("D1:ridge_static", "0"), None, None))
            for name in ("D2:blend_p7", "D2:blend_p1"):
                if name in T:
                    rows.append((name, tot(name, "ens") - tot("D2:ctrl_static_blend", "ens"), None, None))
        rows.sort(key=lambda r: r[1])
        fam = lambda n: PAL["S5"] if n.startswith("D") else PAL["S3"] if "__r2" in n else PAL["S2"] if "__h" in n else PAL["S1"]
        ax.axvspan(-Y, Y, color="#f0f0f0", zorder=0)
        for i, (n, g, gn, sd) in enumerate(rows):
            ax.plot(g, i, "o", color=fam(n), ms=5)
            if sd is not None:
                ax.plot([g - sd / 2, g + sd / 2], [i, i], color=fam(n), lw=1, alpha=0.6)
            ax.text(max(g, Y) + 40, i, f"{g:+,.0f}" + (f" (nested {gn:+,.0f})" if gn else ""), va="center", fontsize=6.5)
        ax.axvline(0, color=PAL["ink"], lw=0.8)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6.5)
        ax.set_title(f"{b}: variant minus its backbone (dev seed-mean, bar = ±½|seed0−seed1|)\nD rows minus their static control; grey band = ±Y_round {Y:,.0f}", fontsize=8)
        ax.set_xlabel("$ vs backbone"); ax.set_xlim(min(r[1] for r in rows) - 150, max(Y, max(r[1] for r in rows)) + 1200)
        for lab, col in (("P preprocessing", PAL["S1"]), ("H heads", PAL["S2"]), ("R2 augmentation", PAL["S3"]), ("D retraining", PAL["S5"])):
            ax.plot([], [], "o", color=col, label=lab)
        ax.legend(fontsize=7, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, borderaxespad=0.0)
    fig.tight_layout(); fig.savefig(FIG / "fig17_variants.png", dpi=160); plt.close(fig); print("fig17")


if __name__ == "__main__":
    for f in (fig14_terminal, fig15_a5, fig16_forward, fig17_variants):
        f()
