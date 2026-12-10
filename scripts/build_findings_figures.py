"""Figures for docs/FINAL_MODELS.zh.md: data split, headline results, key findings, abandoned directions, blend-weight search.

Where a number exists in a results file it is read from that file; the remaining numbers are copied from the conclusion audits
(results/*_CONCLUSION_AUDIT.md, all passing postflight --check) and each one names its audit next to it. Writes docs/img/*.png.
usage: python scripts/build_findings_figures.py         (FIG_LANG=en: English labels into docs/img/en/, see scripts/figlang.py)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess.data import HOLDOUT_BLOCKS, blocks, load_market  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import figlang  # noqa: E402
OUT = figlang.out_dir(ROOT / "docs/img")
for f in [str(p) for p in Path.home().glob(".local/share/fonts/**/*.otf")] + font_manager.findSystemFonts():
    if "NotoSansTC" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans TC", "DejaVu Sans"], "axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#9a9a9a", "axes.labelcolor": "#333333",
                     "xtick.color": "#555555", "ytick.color": "#555555", "axes.grid": False})
figlang.install()
LL, LY = "#257de0", "#f47230"          # categorical slots 1 and 2: lossless, lossy
AQ, GR, DK, TXT = "#00b894", "#b8b8b8", "#666666", "#191919"
DEV, HOLD, FWD = "#257de0", "#f2a600", "#00b894"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def dev_total(rel, b, n=10):
    d = ROOT / "results" / rel
    return sum(json.load(open(d / f"dev_fold_{i}_ens.json"))[b] for i in range(n))


def seedmean_total(rel, b, n=10):
    """Mean over seeds 0 and 1 of each seed's own schedule revenue: the basis of the nested score (scripts/90_nested_score.py)."""
    d = ROOT / "results" / rel
    return sum(np.mean([json.load(open(d / f"dev_fold_{i}_seed{s}.json"))[b] for s in (0, 1)]) for i in range(n))


def find_dir(prefix):
    hits = sorted(ROOT.glob(f"results/{prefix}_*"))
    hits = [h for h in hits if h.is_dir() and len(h.name) == len(Path(prefix).name) + 9]
    assert len(hits) == 1, (prefix, hits)
    return hits[0].relative_to(ROOT / "results")


def mean7_total(b):
    return json.load(open(ROOT / "results/160_fourier/table.json"))["dev"]["table"][f"identity|{b}"]["mean7"]["total"]


MEAN7_MAE = json.load(open(ROOT / "results/06_diagnostics/diagnostics.json"))["mean7"]["mae"]


# --------------------------------------------------------------------------------------------------------- 1. data split
def fig_split():
    m = load_market(); bl = blocks()
    lab = [f"{m.month[b[0] + 7]}/{m.dom[b[0] + 7]}" for b in bl]
    dev_ids = [i for i in range(len(bl)) if i not in HOLDOUT_BLOCKS]
    fig, ax = plt.subplots(figsize=(14, 9.6))
    ax.set_xlim(-3.2, 13.2); ax.set_ylim(-3.2, 25.5); ax.axis("off")
    ax.text(5, 25.0, "2024 年 366 天怎麼切（每格 = 一個 28 天區塊，最後一塊 30 天）", ha="center", fontsize=15, weight="bold")

    def row(y, label, colors, texts=None, note=None):
        ax.text(-0.15, y + 0.4, label, ha="right", va="center", fontsize=10.5, color=TXT)
        for i, c in enumerate(colors):
            if c is None:
                continue
            ax.add_patch(Rectangle((i + 0.04, y), 0.92, 0.8, facecolor=c, edgecolor="white", linewidth=2))
            if texts and texts[i]:
                ax.text(i + 0.5, y + 0.4, texts[i], ha="center", va="center", fontsize=8.5, color="white", weight="bold")
        if note:
            ax.text(13.1, y + 0.4, note, ha="left", va="center", fontsize=9, color=DK)

    y = 23.0
    row(y, "區塊開始日", [GR] * 13, lab)
    row(y - 1.1, "用途", [HOLD if i in HOLDOUT_BLOCKS else DEV for i in range(13)],
        ["保留" if i in HOLDOUT_BLOCKS else "開發" for i in range(13)])
    ax.text(-0.15, y - 2.2, "第一階段：選", ha="right", fontsize=11.5, weight="bold", color=TXT)
    ax.text(0, y - 2.2, "開發交叉驗證：10 折，每折拿 1 個開發區塊當考題、其他 9 個訓練（保留區塊完全不碰）", fontsize=9.5, color=DK)
    for k, t in enumerate(dev_ids):
        cols = [None] * 13
        for j in dev_ids:
            cols[j] = "#9cc3ef" if j != t else DEV
        texts = [""] * 13; texts[t] = "考"
        row(y - 3.4 - k * 0.95, f"折 {k}", cols, texts)
    y2 = y - 3.4 - 10 * 0.95 - 0.6
    ax.text(0, y2 + 0.15, "往前滾的 7 折：只用「更早」的開發區塊訓練，考下一個開發區塊（模擬真的往未來預測）", fontsize=9.5, color=DK)
    for k, t in enumerate(range(3, 10)):
        cols = [None] * 13; texts = [""] * 13
        for j in dev_ids[:t]:
            cols[j] = "#7fdcc9"
        cols[dev_ids[t]] = FWD; texts[dev_ids[t]] = "考"
        row(y2 - 1.0 - k * 0.95, f"前向 {k}", cols, texts)
    y3 = y2 - 1.0 - 7 * 0.95 - 0.5
    row(y3, "保留集驗收", [HOLD if i in HOLDOUT_BLOCKS else None for i in range(13)], ["考" if i in HOLDOUT_BLOCKS else "" for i in range(13)],
        "選完後才看，共看過兩次")
    ax.text(-0.15, y3 - 1.0, "第二階段：重訓", ha="right", fontsize=11.5, weight="bold", color=TXT)
    row(y3 - 2.0, "最終模型", ["#5a5a5a"] * 13, ["訓"] * 13, "配方不動，366 天全部拿來訓練")
    ax.text(-0.15, y3 - 3.0, "外部考試", ha="right", fontsize=11.5, weight="bold", color=TXT)
    ax.add_patch(Rectangle((0.04, y3 - 4.2), 12.92, 0.8, facecolor="white", edgecolor=DK, linewidth=1.2, linestyle="--"))
    ax.text(6.5, y3 - 3.8, "Tester 排行榜：另一段沒公開的期間（推算約 367 天，價差約 2024 的 0.7 倍）", ha="center", va="center", fontsize=9.5,
            color=TXT)
    save(fig, "data_split.png")


# --------------------------------------------------------------------------------------------------------- 2. headline results
def fig_results():
    rounds = json.load(open(ROOT / "results/90_rounds.json"))
    full = rounds["oracle_dev"]                                                   # lookahead full-horizon oracle, dev 282 days
    nested = {b: rounds["rounds"]["R3"]["batteries"][b]["nested_after_round"] for b in ("lossless", "lossy")}
    perfect_daily = {"lossless": 92566.11, "lossy": 83321.15}                     # scripts/lib150.oracle_daily summed over the 10 dev folds
    mean7 = {b: mean7_total(b) for b in ("lossless", "lossy")}
    tf03 = {b: seedmean_total(find_dir("10_s1/tf_03"), b) for b in ("lossless", "lossy")}
    best_single = {"lossless": ("e5fourier_dfl", seedmean_total(find_dir("90e_embed/e5fourier_dfl"), "lossless")),
                   "lossy": ("dfl_44", seedmean_total(find_dir("90c_hpsearch/dfl_44"), "lossy"))}
    rows = [("過去 7 天平均（起點）", mean7), ("最好的一般誤差模型 tf_03", tf03),
            ("最好的單一成員（無損 e5fourier_dfl，有損 dfl_44）", {k: v[1] for k, v in best_single.items()}),
            ("出貨的混合（巢狀分數，不偏）", nested), ("每天價格完全猜中（上限）", perfect_daily)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})
    yy = np.arange(len(rows))[::-1]
    for k, (b, col, name) in enumerate((("lossless", LL, "無損"), ("lossy", LY, "有損"))):
        pct = [100 * r[1][b] / full[b] for r in rows]
        off = 0.13 if k == 0 else -0.13
        ax.scatter(pct, yy + off, s=70, color=col, edgecolor="white", linewidth=1.5, zorder=3, label=name)
        for y_, p in zip(yy, pct):
            ax.text(p + 0.08, y_ + off, f"{p:.2f}%", va="center", fontsize=8.5, color=TXT)
    for y_ in yy:
        ax.axhline(y_, color="#eeeeee", linewidth=1, zorder=0)
    ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    ax.set_xlim(94, 100); ax.set_xlabel("佔全知收益（%，全知 = 事後知道全年價格的最佳排程）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("2024 開發資料 282 天：每一步拿到全知收益的幾 %（神經網路：兩種子各自排程的平均）", fontsize=11, loc="left")
    # test leaderboard: distance to first place (user-reported scores, 2026-12-10)
    lead = {"無損": 84738.91, "有損": 73618.79}                        # best score of the other teams
    ups = [("無損", "出貨版", 84434.28, GR), ("無損", "+ 線上偏差修正（lossless_final）", 84568.74, LL),
           ("無損", "+ 截斷 + 評測中微調（lossless_final2）", 84967.97, LL),
           ("有損", "出貨版", 73447.50, GR), ("有損", "+ 線上偏差修正（lossy_final）", 73604.78, LY),
           ("有損", "+ 修正再截斷（lossy_final2）", 73646.93, LY)]
    y2 = [6.2, 5.2, 4.2, 2.6, 1.6, 0.6]
    for y_, (bt, lbl, v, c) in zip(y2, ups):
        d = v - lead[bt]
        ax2.barh(y_, d, color=c, height=0.62)
        ax2.text(d - 6 if d < 0 else d + 6, y_, f"{d:+,.2f}", va="center", ha="right" if d < 0 else "left", fontsize=9, color=TXT)
    ax2.set_yticks(y2); ax2.set_yticklabels([f"{bt}｜{lbl}" for bt, lbl, *_ in ups], fontsize=9.5)
    ax2.axvline(0, color=DK, linewidth=1)
    ax2.text(4, 6.95, "別組最好的分數", fontsize=9, color=DK)
    ax2.set_xlim(-430, 330); ax2.set_ylim(0, 7.3)
    ax2.set_xlabel("和別組最好分數的差距（美元；> 0 表示我們第一）")
    ax2.set_title("測試排行榜（另一段沒公開的期間）", fontsize=12, loc="left")
    fig.tight_layout(w_pad=4)
    save(fig, "results_overview.png")
    return {"full": full, "nested": nested, "perfect_daily": perfect_daily, "mean7": mean7, "tf03": tf03,
            "best_single": {b: v[1] for b, v in best_single.items()}}


# --------------------------------------------------------------------------------------------------------- 3. findings
def fig_mae_revenue():
    pts = []
    for d in sorted((ROOT / "results/10_s1").iterdir()):
        if not d.is_dir() or d.name in ("configs",):
            continue
        fam = d.name.split("_")[0]
        if fam == "ridge" and d.name.startswith("ridge_resid"):
            fam = "ridge"
        suffix = "ens" if (d / "dev_fold_0_ens.json").exists() else "seed0"
        fs = [d / f"dev_fold_{i}_{suffix}.json" for i in range(10)]
        if not all(f.exists() for f in fs):
            continue
        J = [json.load(open(f)) for f in fs]
        pts.append((fam, float(np.mean([j["mae"] for j in J])), sum(j["lossless"] for j in J)))
    mem = {"dfl_44": find_dir("90c_hpsearch/dfl_44"), "e5fourier_dfl": find_dir("90e_embed/e5fourier_dfl"),
           "e1full_mse": find_dir("90e_embed/e1full_mse"), "tl_spo_a0.5": find_dir("21_s2b/tl_spo_a0.5")}
    members = [(n, float(np.mean([json.load(open(ROOT / "results" / p / f"dev_fold_{i}_ens.json"))["mae"] for i in range(10)])),
                dev_total(p, "lossless")) for n, p in mem.items()]
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    ax.scatter([x for _, x, _ in pts], [y for *_, y in pts], s=34, color=LL, edgecolor="white", linewidth=0.8, zorder=3,
               label=f"第一階段 {len(pts)} 個一般誤差模型（Transformer、MLP、N-BEATS、ridge、LightGBM）")
    ax.scatter([x for _, x, _ in members], [y for *_, y in members], s=110, marker="*", color=LY, edgecolor="white", linewidth=0.8,
               label="出貨的四個成員", zorder=4)
    offs = {"dfl_44": (10, -14, "left"), "e5fourier_dfl": (-10, -16, "right"), "e1full_mse": (-4, 9, "right"),
            "tl_spo_a0.5": (4, 9, "left")}
    for n, x, y in members:
        ax.annotate(n, (x, y), xytext=offs[n][:2], textcoords="offset points", fontsize=8.5, color=TXT, ha=offs[n][2],
                    arrowprops=dict(arrowstyle="-", color=GR, linewidth=0.6))
    m7 = mean7_total("lossless")
    ax.axhline(m7, color=DK, linestyle="--", linewidth=1)
    ax.scatter([MEAN7_MAE], [m7], s=70, color=DK, zorder=4)
    ax.annotate(f"過去 7 天平均：誤差 {MEAN7_MAE:.1f}", (MEAN7_MAE, m7), xytext=(8, -14), textcoords="offset points", fontsize=9, color=DK)
    ax.set_xlabel("價格平均絕對誤差（$/MWh，越左越準）"); ax.set_ylabel("無損收益（美元，282 天）")
    ax.set_title("猜得準 ≠ 賺得多：第一階段的模型大多比「過去 7 天平均」準，收益卻比較低", fontsize=12, loc="left")
    ax.set_ylim(min(y for *_, y in pts) - 300, 90700)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    save(fig, "finding_mae_vs_revenue.png")
    return {"n_stage1": len(pts), "below_mean7": sum(1 for _, _, y in pts if y < mean7_total("lossless")),
            "more_accurate_than_mean7": sum(1 for _, x, _ in pts if x < MEAN7_MAE)}


def fig_info():
    # results/130_INFO_ABLATION_CONCLUSION_AUDIT.md, conclusion 1-2: revenue change vs control, (lossless, lossy), three backbones
    cells = {"拿掉目標日的負載預測": [(-872, -964), (-994, -1078), (-834, -1227)],
             "所有資訊晚一天": [(-869, -881), (-834, -819), (-999, -1441)],
             "晚一天，但補回目標日負載預測": [(-23, 29), (-165, -147), (-240, -138)]}
    names = ["dfl_44", "e5fourier_dfl", "e1full_mse"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, k, b, col in ((axes[0], 0, "無損", LL), (axes[1], 1, "有損", LY)):
        y = 0; ticks = []
        for cname, vals in cells.items():
            for j, n in enumerate(names):
                v = vals[j][k]
                ax.barh(y, v, color=col if "補回" not in cname else GR, height=0.7)
                ax.text(v - 20 if v < 0 else v + 20, y, f"{v:+,}", va="center", ha="right" if v < 0 else "left", fontsize=8.5)
                ticks.append((y, f"{cname}｜{n}")); y += 1
            y += 0.6
        ax.axvline(0, color=DK, linewidth=1)
        ax.set_yticks([t for t, _ in ticks]); ax.set_yticklabels([l for _, l in ticks], fontsize=8.5)
        ax.set_xlim(-1650, 250)
        ax.set_title(f"{b}：拿掉某種資訊後，收益少多少（美元，282 天）", fontsize=11, loc="left")
    axes[0].invert_yaxis()
    fig.suptitle("目標日的淨負載預測是最值錢的輸入：收益差距的 84%（無損）／92%（有損）來自它，最新一天的價格只佔 16%／8%",
                 fontsize=11.5, x=0.02, ha="left", y=1.02)
    save(fig, "finding_information.png")


def fig_level():
    div = json.loads((ROOT / "docs/img/member_diversity.json").read_text())["e5_level_test"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    lbl = {"as_is": "原樣", "shift_by_mean_bias": "整天加 7.43", "true_daily_level_hindsight": "每天換成真實水準（事後）"}
    for ax, b, col, name in ((axes[0], "lossless", LL, "無損"), (axes[1], "lossy", LY, "有損")):
        base = div[f"as_is|{b}"]
        vals = [(lbl[k], div[f"{k}|{b}"] - base) for k in lbl]
        ax.bar(range(3), [v for _, v in vals], color=[GR, col, col], width=0.6)
        for i, (_, v) in enumerate(vals):
            ax.text(i, v + (8 if v >= 0 else -8), f"{v:+.0f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=10)
        ax.axhline(0, color=DK, linewidth=1)
        ax.set_xticks(range(3)); ax.set_xticklabels([l for l, _ in vals], fontsize=9.5)
        ax.set_ylim(-80, 320); ax.set_title(f"{name}：e5fourier_dfl 的收益變化（美元）", fontsize=11, loc="left")
    fig.suptitle("整天的價格水準錯了，無損完全不受影響；有損很在意每天的水準", fontsize=12, x=0.02, ha="left", y=1.03)
    save(fig, "finding_level.png")


# --------------------------------------------------------------------------------------------------------- 4. abandoned
DEAD = [  # (group, label, lossless, lossy, reference, audit)
    ("換掉「先預測再排程」", "直接學排程的網路", -1673, -1407, "對 7 天平均", "030"),
    ("換掉「先預測再排程」", "擴散模型產生多種情境", -2072, -1539, "對 7 天平均", "040"),
    ("換掉「先預測再排程」", "傅立葉外差當預測器", -3864, -4156, "對出貨混合", "160"),
    ("跨日規劃", "直接排 48 小時（只執行第一天）", -446, -472, "對同架構 24 小時", "050"),
    ("跨日規劃", "替明天留電（決策當下可行的 4 種規則）", -771, -699, "對出貨混合（4 種裡最好的）", "220"),
    ("穩健與保守", "穩健排程（箱型不確定）最溫和的設定", -307, -530, "對出貨混合", "100"),
    ("輸入與架構", "負載曲線低頻截斷（留 4 個諧波）", -722, -236, "對出貨混合", "200"),
    ("輸入與架構", "dfl_44 改用旋轉位置編碼", -165, -91, "對 dfl_44", "140"),
    ("輸入與架構", "三層成員換成一層", -126, -80, "對出貨混合", "210"),
    ("輸入與架構", "三層成員換成兩層", -57, -45, "對出貨混合", "210"),
    ("訓練方式", "對抗訓練（FGSM）", -945, -205, "對出貨混合", "190A"),
    ("訓練方式", "GAN 產生假資料混進訓練（25%）", -254, -87, "對出貨混合", "190A"),
    ("訓練方式", "尖峰稀缺度通道重訓", -260, -119, "對出貨混合", "220"),
    ("線上調整", "線上修正力道 0.5（而不是 0.25）", -321, -318, "對出貨混合", "150"),
    ("線上調整", "評測中用 lr 1e-4 微調模型（後來在測試上翻案，見第十二節）", -294, -47, "對出貨混合", "150"),
    ("線上調整", "買、賣用不同預測（分價混合）", -703, -641, "對出貨混合（最好的搭配）", "190"),
]


def fig_dead():
    fig, ax = plt.subplots(figsize=(13, 9.4))
    y = 0; ticks = []; last = None
    for g, lbl, ll, ly, ref, aud in DEAD:
        if g != last:
            if last is not None:
                y += 0.7
            ax.text(-4500, y - 0.05, g, fontsize=10.5, weight="bold", color=TXT, va="center")
            y += 0.9; last = g
        if ll == "range":
            ax.plot(ly, [y, y], color=DK, linewidth=6, solid_capstyle="butt")
            ax.text(ly[0] - 25, y, f"{ly[1]:+,} ～ {ly[0]:+,}", va="center", ha="right", fontsize=8)
            ticks.append((y, f"{lbl}\n{ref}｜{aud}")); y += 1.05
            continue
        for k, (v, col) in enumerate(((ll, LL), (ly, LY))):
            vv = max(v, -2500)
            ax.barh(y + (k - 0.5) * 0.36, vv, height=0.34, color=col)
            ax.text(vv - 25, y + (k - 0.5) * 0.36, f"{v:+,}" + ("（截斷）" if v < -2500 else ""), va="center", ha="right", fontsize=8)
        ticks.append((y, f"{lbl}\n{ref}｜{aud}"))
        y += 1.05
    ax.axvspan(-100, 100, color="#eeeeee", zorder=0)
    ax.text(0, -0.9, "灰帶 ±100：最小的雜訊尺（各實驗自己的尺 100 以上）", ha="right", fontsize=8.5, color=DK)
    ax.axvline(0, color=DK, linewidth=1)
    ax.set_yticks([t for t, _ in ticks]); ax.set_yticklabels([l for _, l in ticks], fontsize=8.2)
    ax.set_xlim(-2900, 300); ax.set_ylim(y, -1.4)
    ax.set_xlabel("相對對照多賺（＋）或少賺（－），美元，2024 開發資料")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=LL), Rectangle((0, 0), 1, 1, color=LY)], labels=["無損", "有損"],
              frameon=False, loc="lower left", fontsize=9)
    ax.set_title("重要廢案：沒有一個方向在 2024 開發資料上贏過對照（列名第二行：對照｜實驗編號）", fontsize=12, loc="left")
    save(fig, "dead_ends.png")


# --------------------------------------------------------------------------------------------------------- 5. blend weights
def fig_weights():
    r2 = json.load(open(ROOT / "results/90h_combo/table.json"))["table"]
    r3 = json.load(open(ROOT / "results/90r3_refine/table.json"))["table"]

    def total(tab, k, b):
        f = tab[k]["folds"]
        return sum(f[f"dev_fold_{i}/ens"][b] for i in range(10))
    pts = []
    for tab, pre in ((r2, "h3:cbest+ebest+daytype:"), (r3, "r3h3:cbest+ebest+daytype:")):
        for k in tab:
            if k.startswith(pre):
                w = [float(x) for x in k[len(pre):].split("_")]
                pts.append((w, total(tab, k, "lossless")))
    hold = json.load(open(ROOT / "results/91_holdout2/holdout2.json"))["batteries"]
    fig = plt.figure(figsize=(17, 6.4))
    ax = fig.add_axes([0.02, 0.02, 0.36, 0.80]); ax.axis("off"); ax.set_aspect("equal")
    ax.set_xlim(-0.15, 1.15); ax.set_ylim(-0.14, 0.95)
    corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])          # dfl_44, e5fourier_dfl, daytype
    ax.add_patch(plt.Polygon(corners, fill=False, edgecolor=GR, linewidth=1))
    vals = np.array([v for _, v in pts]); lo, hi = vals.min(), vals.max()
    cmap = plt.get_cmap("Blues")
    for w, v in pts:
        xy = w[0] * corners[0] + w[1] * corners[1] + w[2] * corners[2]
        ship = w == [0.375, 0.5, 0.125]
        ax.scatter(*xy, s=340, color=cmap(0.25 + 0.75 * (v - lo) / (hi - lo)), edgecolor=LY if ship else "white", linewidth=3 if ship else 1,
                   zorder=3)
        ax.text(xy[0], xy[1] - 0.052, f"{v - lo:+.0f}", ha="center", fontsize=7.5, color=TXT)
    for c, t, off in ((corners[0], "dfl_44 = 1", (-0.02, -0.07)), (corners[1], "e5fourier_dfl = 1", (0.02, -0.07)),
                      (corners[2], "同類型日均價 = 1", (0, 0.04))):
        ax.text(c[0] + off[0], c[1] + off[1], t, ha="center", fontsize=9.5, color=TXT)
    ax.text(0.2, 0.95, "無損：三個成員的 21 種權重（每格 1/8，都 > 0）", ha="center", fontsize=11.5, weight="bold", transform=fig.transFigure)
    ax.text(0.2, 0.905, f"顏色越深 = 開發資料收益越高；數字 = 比最低那格多幾美元；橘框 = 出貨權重", ha="center", fontsize=9, color=DK,
            transform=fig.transFigure)
    for k, (b, col, name) in enumerate((("lossless", LL, "無損"), ("lossy", LY, "有損"))):
        ax2 = fig.add_axes([0.45 + k * 0.29, 0.12, 0.24, 0.72])
        H = hold[b]
        for r in H["rows"]:
            e = r["entrant"]; isD = e == H["D"]; isP = e == H["pick"]
            c = col if isP else (DK if isD else GR)
            ax2.scatter(r["dev_total"], r["total"], s=120 if (isD or isP) else 60, color=c, edgecolor="white", zorder=3)
            if isP or isD:
                ws = e.split(":")[-1].replace("_", "/")
                n = len(ws.split("/"))
                txt = (f"出貨：{n} 個成員 {ws}" + ("（也是 D）" if isD else "")) if isP else f"D（開發第一）：{n} 個成員 {ws}"
                ax2.annotate(txt, (r["dev_total"], r["total"]), xytext=(-8, -16 if isD and not isP else 8),
                             textcoords="offset points", fontsize=8, ha="right", color=TXT)
            elif "combo_best_single" in e or "tf_03" in e:
                ax2.annotate("tf_03（MSE 最好）" if "tf_03" in e else "前一版出貨（單一組合）", (r["dev_total"], r["total"]),
                             xytext=(-8, 6), textcoords="offset points", fontsize=8, ha="right" if "combo" in e else "left", color=TXT)
        ax2.set_xlabel("開發資料收益（282 天）"); ax2.set_ylabel("保留集收益（84 天）")
        ax2.set_title(f"{name}：保留集第二次看的候選（灰點 = 其他候選）", fontsize=11, loc="left")
    save(fig, "blend_weights.png")
    return {"lossless_grid": sorted(((w, round(v, 2)) for w, v in pts), key=lambda x: -x[1])}


def main():
    fig_split()
    res = fig_results()
    mr = fig_mae_revenue()
    fig_info(); fig_level(); fig_dead()
    wg = fig_weights()
    if figlang.LANG == "zh":
        (OUT / "findings_numbers.json").write_text(json.dumps({"results": res, "mae_vs_revenue": mr, "weights": wg}, indent=1,
                                                          ensure_ascii=False, default=float))
    print(json.dumps({"results": res, "mae_vs_revenue": mr}, indent=1, default=float))


if __name__ == "__main__":
    main()
