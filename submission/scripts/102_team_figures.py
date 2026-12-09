"""Figures for the team summary (report/TEAM_SUMMARY.md). Same data as the report figures, but every label is a plain
description of the method instead of an internal configuration name. Output: report/figures/team_*.png.
Dev and hold-out totals quoted from report/REPORT.md are marked as such; everything else is read from results/."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})
C = {"blue": "#257de0", "orange": "#f47230", "green": "#00b894", "yellow": "#f2a600", "pink": "#ee7fac", "purple": "#7b5ea7",
     "grey": "#666666", "light": "#9c9c9c", "ink": "#222222"}
B = ("lossless", "lossy")
BAT = {"lossless": "lossless battery", "lossy": "lossy battery (95% efficiency)"}
ORACLE = {"lossless": 93717, "lossy": 84146}          # dev 282 days, results/00_headroom
FLOOR = {"lossless": 89171, "lossy": 79460}           # 7-day average fed to the LP, dev
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]

# plain names for the models that appear in the figures
NAME = {
    "incumbent": "Current submission (weighted blend of models)",
    "tf_03": "Transformer, trained on price error",
    "s1c_09": "Transformer, trained on price error (tuned)",
    "tl_spo_a0": "Transformer, trained on revenue",
    "tl_spo_a0.5": "Transformer, trained on revenue + price error",
    "dfl_44": "Small Transformer, revenue + price error, trained for 95% efficiency",
    "e5fourier_dfl": "Transformer + hour-of-day sine/cosine inputs, revenue",
    "e1full_mse": "Transformer + hourly reference-price inputs, price error",
    "daytype": "Same-day-type 7-day average (no model)",
}


def save(fig, name):
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight"); plt.close(fig); print(name)


def team1_overview():
    """Gain over the 7-day-average floor, % of oracle, on dev / forward chaining / hold-out."""
    hold_oracle = {"lossless": 32645, "lossy": 29971}; hold_floor = {"lossless": 31675, "lossy": 29007}
    # (dev seed-mean total, hold-out 3-seed ensemble total): report/REPORT.md Exp11, Exp15, Exp20, Exp29, Exp30
    tot = {"Current submission\n(blend of 3-4 models + same-day-type average)": ({"lossless": 90424, "lossy": 81241}, {"lossless": 31825, "lossy": 29210}, "incumbent"),
           "Phase-1 submission\n(blend of 2 models)": ({"lossless": 90299, "lossy": 80937}, {"lossless": 31274, "lossy": 28735}, None),
           "Transformer trained on revenue": ({"lossless": 90251, "lossy": 80851}, {"lossless": 31646, "lossy": 28701}, {"lossless": "tl_spo_a0", "lossy": "tl_spo_a0.5"}),
           "Transformer trained on price error": ({"lossless": 89879, "lossy": 80529}, {"lossless": 31237, "lossy": 28612}, "tf_03")}
    F = json.load(open(ROOT / "results/100_forward/forward.json"))["totals"]
    f_or = {b: sum(HEAD[f"{b}|dev_fold_{i}"]["oracle_full"] for i in range(3, 10)) for b in B}
    sets = [("dev, 282 days", C["blue"], "o"), ("time-ordered training, 198 days", C["orange"], "s"), ("hold-out, 84 days", C["purple"], "D")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, b in zip(axes, B):
        for i, (lab, (dev, hold, fk)) in enumerate(tot.items()):
            fkey = fk if (fk is None or isinstance(fk, str)) else fk[b]
            g = [100 * (dev[b] - FLOOR[b]) / ORACLE[b],
                 None if fkey is None else 100 * (F[fkey][b].get("ens", F[fkey][b].get("0")) - F["mean7"][b]["0"]) / f_or[b],
                 100 * (hold[b] - hold_floor[b]) / hold_oracle[b]]
            for j, (v, (sl, col, mk)) in enumerate(zip(g, sets)):
                y = i + (j - 1) * 0.24  # dev above, hold-out below (axis inverted)
                if v is None:
                    ax.text(0.03, y, "not run", fontsize=7, color=C["light"], va="center"); continue
                ax.plot([0, v], [y, y], color=col, lw=2); ax.plot(v, y, marker=mk, color=col, ms=6, ls="none", label=sl if i == 0 else None)
                ax.text(v + (0.06 if v >= 0 else -0.06), y, f"{v:+.2f}", fontsize=7, va="center", ha="left" if v >= 0 else "right")
        ax.axvline(0, color=C["ink"], lw=0.9); ax.set_yticks(range(len(tot))); ax.set_yticklabels(list(tot))
        if b == 'lossless': ax.invert_yaxis()
        ax.set_xlim(-1.9, 2.7); ax.set_title(BAT[b], loc="left", fontsize=9.5)
        ax.set_xlabel("gain over '7-day average price -> LP'\n(percentage points of the perfect-foresight revenue)")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.04))
    fig.tight_layout(); save(fig, "team1_overview.png")


def team2_families():
    df = pd.read_csv(ROOT / "results/aggregate_dev.csv")
    fam_of = {"10_s1": "S1", "11_s1b": "S1", "12_s1c": "S1", "20_s2": "S2", "21_s2b": "S2", "30_s3": "S3", "31_s3b": "S3", "40_s4": "S4", "50_s5": "S5"}
    df["family"] = df["exp"].map(fam_of).fillna("other"); df.loc[df.model.isin(["ridge", "lgbm"]), "family"] = "control"
    df = df[~((df.exp == "50_s5") & df.name.str.startswith("h1_"))]
    lab = {"control": ("Linear regression / gradient boosting -> LP", C["grey"]), "S1": ("Neural price forecast -> LP\n(trained on price error)", C["blue"]),
           "S2": ("Neural price forecast -> LP\n(trained on revenue)", C["orange"]), "S3": ("Network outputs the schedule directly", C["green"]),
           "S4": ("Diffusion model draws price scenarios", C["yellow"]), "S5": ("Forecast 2 days, plan 48 hours", C["pink"])}
    order = ["S2", "S1", "S5", "control", "S3", "S4"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, b in zip(axes, B):
        vals = [df[df.family == f][b].max() / ORACLE[b] * 100 for f in order]
        ax.barh(range(len(order)), vals, color=[lab[f][1] for f in order], height=0.55)
        for i, v in enumerate(vals):
            ax.text(v + 0.08, i, f"{v:.1f}%", va="center", fontsize=8)
        fl = FLOOR[b] / ORACLE[b] * 100
        ax.axvline(fl, color=C["light"], ls="--", lw=1.2); ax.text(fl + 0.05, len(order) - 0.35, f"dashed: 7-day average -> LP {fl:.1f}%", fontsize=7.5, color=C["grey"], va="top")
        ax.set_yticks(range(len(order))); ax.set_yticklabels([lab[f][0] for f in order])
        if b == 'lossless': ax.invert_yaxis()
        ax.set_xlim(90, 98); ax.set_title(f"{BAT[b]}", loc="left", fontsize=9.5)
        ax.set_xlabel("% of perfect-foresight revenue")
    fig.suptitle("Best setting of each approach, dev 282 days", fontsize=9.5, x=0.02, ha="left")
    fig.tight_layout(); save(fig, "team2_families.png")


def team3_loss():
    df = pd.read_csv(ROOT / "results/aggregate_dev.csv")
    pairs = [("20_s2", "mse_mlp_h1", "Plain network (MLP), price error", True), ("20_s2", "spo_mlp_h1_e100", "Plain network (MLP), revenue loss A", False),
             ("20_s2", "pfyl_mlp_h1_e300", "Plain network (MLP), revenue loss B", False),
             ("10_s1", "tf_03", "Transformer, price error", True), ("21_s2b", "tl_spo_a0", "Transformer, revenue loss A", False),
             ("21_s2b", "tl_pfyl_a0", "Transformer, revenue loss B", False), ("21_s2b", "tl_spo_a0.5", "Transformer, half revenue A + half price error", False)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for ax, b in zip(axes, B):
        rows = [(lab, float(df[(df.exp == e) & (df.name == n)].iloc[0][b]) - FLOOR[b], mse) for e, n, lab, mse in pairs]
        ax.barh(range(len(rows)), [r[1] for r in rows], color=[C["grey"] if r[2] else C["orange"] for r in rows], height=0.55)
        for i, (_, v, _) in enumerate(rows):
            ax.text(v + (30 if v >= 0 else -30), i, f"{v:+,.0f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
        ax.axvline(0, color=C["ink"], lw=0.9); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
        if b == 'lossless': ax.invert_yaxis()
        ax.set_xlim(-3300, 1900); ax.set_xlabel("$ more than '7-day average -> LP' (dev, 282 days)")
        ax.set_title(f"{BAT[b]}", loc="left", fontsize=9.5)
    fig.suptitle("Same network, different training target.  Grey = trained to minimise price error,  orange = trained to maximise schedule revenue", fontsize=9, x=0.02, ha="left")
    fig.tight_layout(); save(fig, "team3_loss.png")


def team4_ceiling():
    c = json.load(open(ROOT / "results/90b_ceiling/ceiling.json"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, b in zip(axes, B):
        for m, col, lab, dy in (("tf03", C["blue"], "Transformer, trained on price error", -8), ("tlspo", C["orange"], "Transformer, trained on revenue", 8)):
            cur = c["B1"][m]["curve"]; ks = sorted(float(k) for k in cur)
            ax.plot([1 - k for k in ks], [cur[f"{k:.1f}"][b]["pct_oracle"] for k in ks], color=col, lw=2, marker="o", ms=4, label=f"{lab} (now {cur['1.0'][b]['pct_oracle']:.1f}%)")
        top = c["B1"]["tf03"]["curve"]["0.0"][b]["pct_oracle"]
        ax.axhline(99, color=C["ink"], lw=1, ls="--"); ax.text(0.0, 99.05, "goal 99%", fontsize=8, va="bottom")
        ax.axhline(top, color=C["grey"], lw=1, ls=":")
        ax.text(0.0, top - 0.06, f"perfect forecast of today, each day planned alone: {top:.1f}%", fontsize=7.5, color=C["grey"], va="top")
        ax.set_title(BAT[b], loc="left", fontsize=9.5); ax.set_xlim(-0.03, 1.03); ax.set_ylim(95.3, 99.5)
        ax.set_xlabel("share of today's forecast error removed\n(0 = our model now, 1 = perfect forecast of today)")
    axes[0].set_ylabel("% of perfect-foresight revenue")
    for ax in axes:
        ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    fig.tight_layout(); save(fig, "team4_ceiling.png")


def team5_holdout():
    H = json.load(open(ROOT / "results/91_holdout2/holdout2.json"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), sharey=True)
    for ax, b in zip(axes, B):
        x = H["batteries"][b]; rows = []; k = 0
        for r in x["rows"]:
            e = r["entrant"]
            if e == x["pick"]:
                lab, col = "Blend now submitted", C["purple"]
            elif e.startswith("incumbent"):
                lab, col = "Phase-1 submission", C["grey"]
            elif e.startswith("ref"):
                lab, col = "Transformer, price error", C["light"]
            else:
                k += 1; lab, col = f"Other blend weights #{k}", "#a48fc9"
            rows.append((lab, r["vs_mean7"]["diff"], r["vs_mean7"]["ci"], col))
        for i, (lab, d, (lo, hi), col) in enumerate(rows):
            ax.plot([lo, hi], [i, i], color=col, lw=2); ax.plot(d, i, "o", color=col, ms=6)
            ax.text(hi + 40, i, f"{d:+,}  [{lo:+,}, {hi:+,}]", va="center", fontsize=7.5)
        ax.axvline(0, color=C["ink"], lw=0.9); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
        if b == 'lossless': ax.invert_yaxis()
        ax.set_xlim(-1600, 1100); ax.set_title(BAT[b], loc="left", fontsize=9.5)
        ax.set_xlabel("$ over 84 days (right of 0 = better than the 7-day average)")
    fig.suptitle("Hold-out 84 days: $ more than '7-day average -> LP'.  Dot = estimate, line = 95% interval", fontsize=9, x=0.02, ha="left")
    fig.tight_layout(); save(fig, "team5_holdout.png")


def team6_terminal():
    T = json.load(open(ROOT / "results/100_terminal/table.json"))["table"]
    tot = lambda n, b: sum(v[b] for k, v in T[n]["folds"].items() if k.endswith("/ens") and b in v)
    lams = (0.25, 0.5, 0.75, 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, b in zip(axes, B):
        base = tot("T0:ctrl", b)
        la1 = sum(HEAD[f"{b}|dev_fold_{i}"]["oracle_lookahead_1"] for i in range(10)); la2 = sum(HEAD[f"{b}|dev_fold_{i}"]["oracle_lookahead_2"] for i in range(10))
        s1 = [tot(f"T3:daytype_l{l:g}", b) - base for l in lams]
        s2 = [max(tot(f"T4:ridge_a{a}_l{l:g}", b) for a in (1, 10, 100)) - base for l in lams]
        s3 = [tot(f"T2:oracle_tomorrow_l{l:g}", b) - base for l in (0.5, 1.0)]
        ax.plot(lams, s1, color=C["blue"], lw=2, marker="o", ms=4, label="value estimated from same-day-type average")
        ax.plot(lams, s2, color=C["orange"], lw=2, marker="o", ms=4, label="value learned from today's features (best setting)")
        ax.plot((0.5, 1.0), s3, color=C["grey"], lw=1.5, ls="--", marker="s", ms=4, label="value from tomorrow's TRUE prices (reference, not usable)")
        ends = sorted([(s1[-1], C["blue"]), (s2[-1], C["orange"]), (s3[-1], C["grey"])]); prev = None
        span = max(abs(v) for v in s1 + s2 + s3)
        for v, col in ends:
            yl = v if prev is None else max(v, prev + 0.06 * span); prev = yl
            ax.text(1.02, yl, f"{v:+,.0f}", color=col, fontsize=7.5, va="center")
        ax.annotate(f"{s3[0]:+,.0f}", (0.5, s3[0]), xytext=(-4, 8), textcoords="offset points", color=C["grey"], fontsize=7.5, ha="right")
        ax.axhline(la2 - la1, color=C["ink"], lw=1, ls=":"); ax.text(0.22, la2 - la1 + 40, f"most that planning across midnight can add: {la2 - la1:,.0f}", fontsize=7.5)
        ax.axhline(0, color=C["ink"], lw=0.8); ax.set_xlim(0.2, 1.12)
        ax.set_title(BAT[b], loc="left", fontsize=9.5)
        ax.set_xlabel("weight given to the midnight value (0 = ignore it)"); ax.set_ylabel("$ vs not using it (dev, 282 days)")
        ax.legend(fontsize=7, loc="lower left", frameon=False)
    fig.suptitle("Telling each day's plan what energy left at midnight is worth (dev, 282 days)", fontsize=9.5, x=0.02, ha="left")
    fig.tight_layout(); save(fig, "team6_terminal.png")


def team7_stress():
    A = json.load(open(ROOT / "results/100_robust/a5.json"))["transforms"]; ts = list(A)
    tl = {"identity": "real\nprices", "x0.7": "all prices\nx0.7", "x1.5": "all prices\nx1.5", "+20": "all prices\n+20 $/MWh", "+50": "all prices\n+50 $/MWh"}
    items = [("incumbent", "Current submission", C["grey"]), ("incumbent_r2", "Same blend, models trained with random price scaling/shifting", C["purple"]),
             ("R1q:a0.5_k0.25", "Current submission + cautious schedule (assume prices may be off)", C["green"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=False)
    w = 0.26
    for ax, b in zip(axes, B):
        for j, (key, lab, col) in enumerate(items):
            ys = [A[t]["minus_mean7"][key][b] for t in ts]; x = np.arange(len(ts)) + (j - 1) * w
            ax.bar(x, ys, width=w - 0.02, color=col, label=lab)
            for xi, y in zip(x, ys):
                ax.text(xi, y + 30, f"{y:,.0f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        ax.set_xticks(range(len(ts))); ax.set_xticklabels([tl[t] for t in ts], fontsize=7.5)
        ax.axhline(0, color=C["ink"], lw=0.8); ax.set_ylim(0, max(A[t]["minus_mean7"][k][b] for t in ts for k, _, _ in items) * 1.25)
        ax.set_title(BAT[b], loc="left", fontsize=9.5); ax.set_ylabel("$ more than '7-day average -> LP'")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle("What happens if all prices move (dev 282 days, each price series transformed before forecasting)", fontsize=9.5, x=0.02, ha="left", y=1.13)
    fig.tight_layout(); save(fig, "team7_stress.png")


def team8_forward():
    F = json.load(open(ROOT / "results/100_forward/forward.json")); tot = F["totals"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=False)
    for ax, b in zip(axes, B):
        rows = [(n, v[b]["ens" if "ens" in v[b] else "0"] - tot["mean7"][b]["0"]) for n, v in tot.items() if n != "mean7"]
        rows.sort(key=lambda r: -r[1])
        cols = [C["purple"] if n == "incumbent" else C["light"] if n == "daytype" else C["blue"] if n in ("dfl_44", "e5fourier_dfl", "e1full_mse", "tl_spo_a0.5") else C["grey"] for n, _ in rows]
        ax.barh(range(len(rows)), [r[1] for r in rows], color=cols, height=0.6)
        for i, (_, g) in enumerate(rows):
            ax.text(g + (15 if g >= 0 else -15), i, f"{g:+,.0f}", va="center", ha="left" if g >= 0 else "right", fontsize=7)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([NAME[n] for n, _ in rows], fontsize=7.5); ax.invert_yaxis()
        ax.axvline(0, color=C["ink"], lw=0.8); ax.set_xlim(min(r[1] for r in rows) - 250, max(r[1] for r in rows) + 250)
        ax.set_title(BAT[b], loc="left", fontsize=9.5)
        ax.set_xlabel("$ more than '7-day average -> LP'")
    fig.suptitle(f"Trained only on earlier months, tested on the later ones ({F['n_days']} days)", fontsize=9.5, x=0.02, ha="left")
    fig.text(0.01, -0.02, "purple = current submission; blue = models inside the submission; dark grey = earlier single models; light grey = no model", fontsize=7.5, color=C["grey"])
    fig.tight_layout(); save(fig, "team8_forward.png")


def team9_variants():
    R = json.load(open(ROOT / "results/100_rounds.json"))["rounds"]["P3R1"]
    TECH = [("p1_asinh", "Compress the target prices (asinh)", "pre"), ("p2_robustnorm", "Normalise with median / spread", "pre"),
            ("p3_recency", "Weight recent days more", "pre"), ("p4_winsor", "Cap extreme target prices (1-99%)", "pre"),
            ("p5_histclip", "Cap spikes in the input history", "pre"), ("h1_shape", "Separate loss for daily level and hourly shape", "head"),
            ("h2_q10", "Predict a range (10/50/90%) instead of one price", "head"), ("h3_outaffine", "Learned per-hour scale and offset on the output", "head"),
            ("h4_peak", "Extra output: which hours are top/bottom 2", "head"), ("r2_aug", "Train with random price scaling/shifting", "aug")]
    col = {"pre": C["blue"], "head": C["orange"], "aug": C["green"], "re": C["pink"]}
    RT = json.load(open(ROOT / "results/100_retrain/table.json"))["table"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, b in zip(axes, B):
        cand = R["batteries"][b]["candidates"]; Y = R["Y_round"][b]["value"]; rows = []
        for key, lab, kind in TECH:
            g = [c["gain_raw_vs_backbone"] for n, c in cand.items() if key in n and "gain_raw_vs_backbone" in c]
            rows.append((lab, min(g), max(g), len(g), kind))
        rt = lambda n, sv: sum(v[b] for k, v in RT[n]["folds"].items() if k.endswith(f"/{sv}") and b in v)
        d1 = [rt(f"D1:ridge_p{p}", "0") - rt("D1:ridge_static", "0") for p in (7, 1)]
        d2 = [rt(f"D2:blend_p{p}", "ens") - rt("D2:ctrl_static_blend", "ens") for p in (7, 1)]
        rows += [("Refit linear model daily / weekly", min(d1), max(d1), 2, "re"), ("Retrain the blended neural models daily / weekly", min(d2), max(d2), 2, "re")]
        ax.axvspan(-Y, Y, color="#efefef", zorder=0)
        for i, (lab, lo, hi, n, kind) in enumerate(rows):
            ax.plot([lo, hi], [i, i], color=col[kind], lw=2); ax.plot(hi, i, "o", color=col[kind], ms=5)
            ax.text(max(hi, Y) + 40, i, f"best {hi:+,.0f}" + (f", worst {lo:+,.0f}" if n > 1 else ""), va="center", fontsize=7)
        ax.axvline(0, color=C["ink"], lw=0.8); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
        if b == 'lossless': ax.invert_yaxis()
        ax.set_xlim(-2400, 1400); ax.set_xlabel("$ vs the same model without the change (dev, 282 days)")
        ax.set_title(f"{BAT[b]}  (grey band = seed noise ±{Y:,.0f})", loc="left", fontsize=9.5)
    for lab, k in (("input / target preprocessing", "pre"), ("output head", "head"), ("training augmentation", "aug"), ("retraining during test", "re")):
        axes[0].plot([], [], "o", color=col[k], label=lab)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("Small changes to the model. Dot = best base model, line = range over the 1-3 base models tried", fontsize=9.5, x=0.02, ha="left", y=1.11)
    fig.tight_layout(); save(fig, "team9_variants.png")


def team10_mae():
    df = pd.read_csv(ROOT / "results/aggregate_dev.csv")
    fam_of = {"10_s1": "S1", "11_s1b": "S1", "12_s1c": "S1", "20_s2": "S2", "21_s2b": "S2", "40_s4": "S4", "50_s5": "S5"}
    df["family"] = df["exp"].map(fam_of); df.loc[df.model.isin(["ridge", "lgbm"]), "family"] = "control"
    df = df[~((df.exp == "50_s5") & df.name.str.startswith("h1_"))].dropna(subset=["family", "mae"])
    lab = {"S1": ("neural forecast, trained on price error", C["blue"]), "S2": ("neural forecast, trained on revenue", C["orange"]),
           "S4": ("diffusion-model scenarios", C["yellow"]), "S5": ("2-day forecast, 48-hour plan", C["pink"]), "control": ("linear regression / gradient boosting", C["grey"])}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    for ax, b in zip(axes, B):
        d = df.dropna(subset=[b])
        for f, (l, col) in lab.items():
            g = d[d.family == f]; ax.scatter(g["mae"], g[b] / ORACLE[b] * 100, s=22, color=col, label=l, edgecolor="white", linewidth=0.5)
        fl = FLOOR[b] / ORACLE[b] * 100
        ax.axhline(fl, color=C["light"], ls="--", lw=1.2); ax.text(345, fl + 0.15, "7-day average -> LP", ha="right", fontsize=7.5, color=C["grey"])
        ax.set_xlabel("average price error per hour, $/MWh (lower = more accurate)"); ax.set_ylabel("% of perfect-foresight revenue")
        ax.set_title(BAT[b], loc="left", fontsize=9.5)
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.suptitle("Each dot is one model setting (dev, 282 days). More accurate forecasts do not earn more.", fontsize=9.5, x=0.02, ha="left")
    fig.tight_layout(); save(fig, "team10_mae.png")


if __name__ == "__main__":
    for f in (team1_overview, team2_families, team3_loss, team4_ceiling, team5_holdout, team6_terminal, team7_stress, team8_forward, team9_variants, team10_mae):
        f()
