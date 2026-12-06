"""Build report figures + tables from the ledger / summaries (matplotlib PNG, palette per dataviz skill)."""
import json, glob, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
PAL = {"S1": "#257de0", "S2": "#f47230", "S3": "#00b894", "S4": "#f2a600", "S5": "#ee7fac", "control": "#666666", "floor": "#9c9c9c", "oracle": "#191919"}
FAMILY_OF = {"10_s1": "S1", "11_s1b": "S1", "12_s1c": "S1", "20_s2": "S2", "21_s2b": "S2", "30_s3": "S3", "31_s3b": "S3", "40_s4": "S4", "50_s5": "S5"}
ORACLE = {"lossless": 93717.0, "lossy": 84146.0}
FLOOR = {"lossless": 89171.0, "lossy": 79460.0}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True})


def load_dev():
    df = pd.read_csv(ROOT / "results" / "aggregate_dev.csv")
    df["family"] = df["exp"].map(FAMILY_OF).fillna("other")
    df.loc[df.model.isin(["ridge", "lgbm"]), "family"] = "control"
    df = df[~((df.exp == "50_s5") & df.name.str.startswith("h1_"))]      # horizon-1 controls inside 50_s5 are not S5 methods
    return df


def fig_mae_vs_revenue(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, b in zip(axes, ("lossless", "lossy")):
        d = df.dropna(subset=["mae", b])
        d = d[d.family.isin(["S1", "S2", "S4", "S5", "control"])]
        for fam, g in d.groupby("family"):
            ax.scatter(g["mae"], g[b] / ORACLE[b] * 100, s=22, color=PAL[fam], label=fam, alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.axhline(FLOOR[b] / ORACLE[b] * 100, color=PAL["floor"], lw=1.2, ls="--")
        ax.text(ax.get_xlim()[1], FLOOR[b] / ORACLE[b] * 100, " mean7 floor", va="center", ha="left", color="#666666", fontsize=8)
        ax.set_xlabel("24-h price MAE on dev folds ($/MWh)"); ax.set_ylabel("dev rollout revenue (% of perfect-foresight oracle)")
        ax.set_title(f"{b}: lower MAE does not mean higher revenue", loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, title="family", title_fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig2_mae_vs_revenue.png", dpi=160); plt.close(fig)


def best_per_family(df, b):
    rows = []
    for fam, g in df.dropna(subset=[b]).groupby("family"):
        r = g.sort_values(b, ascending=False).iloc[0]
        rows.append({"family": fam, "name": r["name"], "exp": r["exp"], b: r[b], "sd": r[b + "_sd"], "ens": r[b + "_ens"], "mae": r["mae"]})
    return pd.DataFrame(rows)


def fig_strategy_dev(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, b in zip(axes, ("lossless", "lossy")):
        bp = best_per_family(df, b)
        order = [f for f in ["control", "S1", "S2", "S3", "S4", "S5"] if f in set(bp.family)]
        bp = bp.set_index("family").loc[order].reset_index()
        y = np.arange(len(bp))
        vals = bp[b] / ORACLE[b] * 100
        ax.barh(y, vals, color=[PAL[f] for f in bp.family], height=0.55, edgecolor="white")
        ens = bp["ens"] / ORACLE[b] * 100
        ax.scatter(ens, y, marker="|", s=200, color="#191919", zorder=3, label="seed ensemble")
        for yi, (v, nm, sd) in enumerate(zip(vals, bp["name"], bp["sd"])):
            ax.text(v + 0.05, yi, f"{v:.1f}%  {nm}" + (f" (±{sd/ORACLE[b]*100:.2f})" if pd.notna(sd) else ""), va="center", fontsize=8, color="#191919")
        ax.axvline(FLOOR[b] / ORACLE[b] * 100, color=PAL["floor"], ls="--", lw=1.2)
        ax.axvline(100, color=PAL["oracle"], lw=1.0)
        ax.set_yticks(y); ax.set_yticklabels(bp.family); ax.set_xlim(90, 101.5)
        ax.set_xlabel("dev rollout revenue (% of perfect-foresight oracle); dashed = mean7 floor")
        ax.set_title(f"{b}: best configuration per strategy family (dev 10-fold CV)", loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "fig3_strategy_dev.png", dpi=160); plt.close(fig)


def fig_headroom():
    h = json.load(open(ROOT / "results" / "00_headroom" / "headroom.json"))["table"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    keys = ["oracle_full", "oracle_lookahead_2", "oracle_lookahead_1", "mean7", "yesterday", "fixed_profile_rule"]
    labels = ["perfect foresight (full horizon)", "perfect foresight, 48 h lookahead", "perfect foresight, 24 h myopic", "mean of last 7 days -> LP", "yesterday's prices -> LP", "fixed dev-mean profile -> LP"]
    for ax, b in zip(axes, ("lossless", "lossy")):
        tot = {k: sum(v[k] for kk, v in h.items() if kk.startswith(b + "|dev")) for k in keys}
        vals = [tot[k] / tot["oracle_full"] * 100 for k in keys]
        colors = [PAL["oracle"], PAL["oracle"], PAL["oracle"], PAL["S1"], PAL["floor"], PAL["floor"]]
        y = np.arange(len(keys))[::-1]
        ax.barh(y, vals, color=colors, height=0.55, edgecolor="white")
        for yi, v, k in zip(y, vals, keys):
            ax.text(v + 0.1, yi, f"{v:.1f}%  (${tot[k]:,.0f})", va="center", fontsize=8)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8); ax.set_xlim(85, 103)
        ax.set_title(f"{b}: headroom on dev blocks (282 days)", loc="left", fontsize=10); ax.set_xlabel("% of perfect-foresight revenue")
    fig.tight_layout(); fig.savefig(FIG / "fig1_headroom.png", dpi=160); plt.close(fig)


def fig_seasonal(df):
    """% of oracle per dev fold for the best config of each family (lossless)."""
    h = json.load(open(ROOT / "results" / "00_headroom" / "headroom.json"))["table"]
    for b in ("lossless", "lossy"):
        bp = best_per_family(df, b)
        mat, names = [], []
        for _, r in bp.iterrows():
            d = glob.glob(str(ROOT / "results" / r["exp"] / f"{r['name']}_*" / "summary.json"))
            if not d:
                continue
            s = json.load(open(d[0]))
            row = []
            for i in range(10):
                vals = [v[b] for k, v in s["folds"].items() if k.startswith(f"dev_fold_{i}/") and not k.endswith("/ens") and b in v]
                row.append(np.mean(vals) / h[f"{b}|dev_fold_{i}"]["oracle_full"] * 100 if vals else np.nan)
            mat.append(row); names.append(f"{r['family']}: {r['name']}")
        mat.append([h[f"{b}|dev_fold_{i}"]["mean7"] / h[f"{b}|dev_fold_{i}"]["oracle_full"] * 100 for i in range(10)]); names.append("floor: mean7")
        fig, ax = plt.subplots(figsize=(10, 0.45 * len(names) + 1.5))
        M = np.array(mat)
        im = ax.imshow(M, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#0e3d7e"]), aspect="auto", vmin=88, vmax=100)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i,j]:.1f}", ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > 95 else "#191919")
        months = ["Jan", "Jan–Feb", "Feb–Mar", "Apr–May", "May–Jun", "Jun–Jul", "Aug–Sep", "Sep–Oct", "Oct–Nov", "Dec"]
        ax.set_xticks(range(10)); ax.set_xticklabels(months, fontsize=8); ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
        ax.set_title(f"{b}: % of perfect-foresight revenue per dev block (block = 28 consecutive days)", loc="left", fontsize=10); ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02).set_label("% of oracle")
        fig.tight_layout(); fig.savefig(FIG / f"fig6_seasonal_{b}.png", dpi=160); plt.close(fig)


def fig_robustness():
    """070 O3: advantage over mean7 under affine price transforms, for tf_03 and the mean7 blends."""
    p = ROOT / "results" / "70_robustness" / "robustness.json"
    if not p.exists():
        return
    t = json.load(open(p))["totals"]
    T = ["identity", "x0.7", "x1.5", "+20", "+50"]; V = [("tf03", "tf_03 (S1 winner)", PAL["S1"]), ("blend0.25", "0.25·mean7 + 0.75·tf_03", "#7fb3ef"), ("blend0.5", "0.5·mean7 + 0.5·tf_03", "#0e3d7e")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, b in zip(axes, ("lossless", "lossy")):
        x = np.arange(len(T)); w = 0.26
        for k, (v, lab, col) in enumerate(V):
            vals = [t[f"{tr}|{v}|{b}"] - t[f"{tr}|mean7|{b}"] for tr in T]
            ax.bar(x + (k - 1) * w, vals, width=w - 0.03, color=col, label=lab, edgecolor="white")
        ax.axhline(0, color=PAL["floor"], lw=1)
        ax.set_xticks(x); ax.set_xticklabels(["none", "×0.7", "×1.5", "+20 $/MWh", "+50 $/MWh"], fontsize=8)
        ax.set_ylabel("dev revenue minus mean7 under the same transform ($)")
        ax.set_title(f"{b}: robustness to a level shift of all prices (inputs and truth)", loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig7_robustness.png", dpi=160); plt.close(fig)


def fig_dfl_pairs(df):
    """020: same parametrisation, MSE vs decision-focused losses (MLP resid_mean7, S2) and today_linear Transformer (S2b)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    pairs = [("20_s2", "mse_mlp_h1", "MLP · MSE"), ("20_s2", "spo_mlp_h1_e100", "MLP · SPO+"), ("20_s2", "pfyl_mlp_h1_e300", "MLP · PFYL"), ("20_s2", "pfyl_mlp_h1_eta95", "MLP · PFYL η=0.95"),
             ("10_s1", "tf_03", "today_linear TF · MSE"), ("21_s2b", "tl_spo_a0", "today_linear TF · SPO+"), ("21_s2b", "tl_pfyl_a0", "today_linear TF · PFYL"), ("21_s2b", "tl_spo_a0.5", "today_linear TF · SPO+ α=0.5")]
    for ax, b in zip(axes, ("lossless", "lossy")):
        rows = []
        for exp, name, lab in pairs:
            r = df[(df.exp == exp) & (df.name == name)]
            if len(r):
                rows.append((lab, float(r.iloc[0][b]), float(r.iloc[0][b + "_sd"]) if pd.notna(r.iloc[0][b + "_sd"]) else 0.0, "MSE" in lab))
        y = np.arange(len(rows))[::-1]
        ax.barh(y, [r[1] - FLOOR[b] for r in rows], color=[PAL["control"] if r[3] else PAL["S2"] for r in rows], height=0.55, edgecolor="white", xerr=[r[2] for r in rows], ecolor="#191919", capsize=2)
        ax.axvline(0, color=PAL["floor"], lw=1.2, ls="--")
        ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=8)
        ax.set_xlabel("dev revenue minus mean7 floor ($, seed mean ± seed sd)")
        ax.set_title(f"{b}: same network, MSE loss (grey) vs decision-focused loss (orange)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "fig8_dfl_vs_mse.png", dpi=160); plt.close(fig)


def fig_online():
    """050/070 O2: online wrappers on the tf_03 ensemble (dev), per fold difference vs base."""
    p = ROOT / "results" / "51_s5_online" / "online.json"
    if not p.exists():
        return
    per = json.load(open(p))["per_fold"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    V = [("bias0.25", "bias shrink 0.25", "#0e3d7e"), ("bias0.5", "bias shrink 0.5", "#257de0"), ("bias1.0", "bias shrink 1.0", "#7fb3ef"), ("finetune", "online fine-tune", PAL["S5"])]
    for ax, b in zip(axes, ("lossless", "lossy")):
        x = np.arange(10); w = 0.2
        for k, (v, lab, col) in enumerate(V):
            d = [per[f"{v}|{b}|dev_fold_{i}"]["total"] - per[f"base|{b}|dev_fold_{i}"]["total"] for i in range(10)]
            ax.bar(x + (k - 1.5) * w, d, width=w - 0.02, color=col, label=f"{lab} (Σ {sum(d):+,.0f})", edgecolor="white")
        ax.axhline(0, color=PAL["floor"], lw=1); ax.set_xticks(x); ax.set_xticklabels([f"f{i}" for i in range(10)], fontsize=8)
        ax.set_ylabel("revenue minus plain tf_03 ensemble ($ per dev fold)"); ax.set_ylim(-900, 300)
        ax.set_title(f"{b}: online recalibration wrappers around the S1 winner", loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig9_online.png", dpi=160); plt.close(fig)


def main():
    df = load_dev()
    fig_headroom(); fig_mae_vs_revenue(df); fig_strategy_dev(df); fig_seasonal(df); fig_robustness(); fig_dfl_pairs(df); fig_online()
    for b in ("lossless", "lossy"):
        print(b); print(best_per_family(df, b).round(1).to_string(index=False))
    print("figures in", FIG)


if __name__ == "__main__":
    main()
