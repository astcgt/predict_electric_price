"""Architecture diagrams for docs/FINAL_MODELS.zh.md.

Reads the shipped checkpoints in submission/saved_models (config, normalisation and every weight tensor), so the shapes and
parameter counts printed in the figures come from the files that run in the evaluator. Writes docs/img/*.png.
usage: python scripts/build_model_figures.py            (FIG_LANG=en: English labels into docs/img/en/, see scripts/figlang.py)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figlang  # noqa: E402
OUT = figlang.out_dir(ROOT / "docs/img")
MODELS = ROOT / "submission/saved_models"

for f in font_manager.findSystemFonts() + [str(p) for p in Path.home().glob(".local/share/fonts/**/*.otf")]:
    if "NotoSansTC" in f or "NotoSansCJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = ["Noto Sans TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
figlang.install()

C = {"in": "#E8EAED", "lin": "#D6E4F5", "emb": "#DCEFD9", "att": "#FBE3C8", "ffn": "#E7DDF3", "norm": "#F1F1F1",
     "out": "#F8D7D3", "frame": "#FAFAFA", "edge": "#5F6368", "hi": "#C5221F", "txt": "#202124", "sub": "#5F6368"}
MEMBERS = [("dfl_44", 0), ("e5fourier_dfl", 3), ("e1full_mse", 6), ("tl_spo_a0.5", 9)]
DIFF = {"dfl_44": "和基本款的差別：寬度 64（基本款 128）、2 層（3 層）、dropout 0（0.1）、學習率 0.001（0.0003）、權重衰減 0.1（0.01）、輸出層初值 0、SPO+ 用有損電池",
        "e5fourier_dfl": "和基本款的差別：多了小時 sin、cos；損失 100% SPO+（基本款 50% MSE + 50% SPO+）",
        "e1full_mse": "和基本款的差別：今天 token 有 7 個輸入（基本款 1 個）；損失 100% MSE（基本款 50% MSE + 50% SPO+）",
        "tl_spo_a0.5": "這個就是基本款，其他三個成員都拿它來比"}


def n_params(state, prefix=""):
    return sum(v.numel() for k, v in state.items() if k.startswith(prefix))


def box(ax, x, y, w, h, title, lines=(), color="lin", hi=False, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.6", linewidth=2.4 if hi else 1.0,
                                edgecolor=C["hi"] if hi else C["edge"], facecolor=C[color]))
    n = len(lines)
    ty = y + h - 1.6 if n else y + h / 2
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=fs, weight="bold", color=C["txt"])
    for i, s in enumerate(lines):
        ax.text(x + w / 2, ty - 1.9 * (i + 1), s, ha="center", va="center", fontsize=fs - 1.5, color=C["sub"])
    return (x, y, w, h)


def arrow(ax, p, q, text=None, color=None, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, linewidth=1.2, color=color or C["edge"], linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + 0.8, (p[1] + q[1]) / 2, text, fontsize=8, color=C["sub"], va="center")


def top(b):
    return (b[0] + b[2] / 2, b[1] + b[3])


def bot(b):
    return (b[0] + b[2] / 2, b[1])


def member_figure(name, idx):
    ck = torch.load(MODELS / f"member_{idx:02d}.pt", map_location="cpu", weights_only=False)
    cfg, st, norm = ck["cfg"], ck["state"], ck["norm"]
    d, L, nh = cfg["d_model"], cfg["layers"], cfg.get("nhead", 4)
    nt = st["today_proj.weight"].shape[1]
    fourier = "fourier_proj.weight" in st
    zero = bool(cfg.get("zero_init"))
    dh = d // nh
    total = n_params(st)
    per_layer = n_params(st, "encoder.layers.0.")
    eta = cfg.get("dfl_eta", 1.0)
    alpha = cfg.get("dfl_alpha", 0.0)
    if cfg["loss"] == "mse":
        loss = "100% 一般誤差（MSE）"
    elif alpha == 0:
        loss = f"100% 排程損失 SPO+（{'有損 η=0.95' if eta < 1 else '無損'}電池）"
    else:
        loss = f"{alpha:.0%} MSE + {1 - alpha:.0%} SPO+（{'有損 η=0.95' if eta < 1 else '無損'}電池）"

    fig, ax = plt.subplots(figsize=(13, 20.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 158); ax.axis("off")
    ax.text(50, 156, f"{name}", ha="center", fontsize=18, weight="bold")
    ax.text(50, 153.2, f"d = {d}，{L} 層，{nh} 個注意力頭（每頭 {dh} 維），dropout {cfg['dropout']}，參數 {total:,}",
            ha="center", fontsize=11, color=C["sub"])
    ax.text(50, 149.0, DIFF[name], ha="center", fontsize=9.5, color=C["hi"], weight="bold")
    ax.text(50, 151.0, "B = 一次處理幾天（每天推論時 B = 1）；紅框 = 這個成員和基本款 tl_spo_a0.5 不同的地方", ha="center", fontsize=9,
            color=C["sub"])

    # inputs
    bi = [box(ax, 4, 139, 27, 8, "情境 token 的原始輸入", ["(B, 63)", "日曆 13 + 價格統計 50"], "in"),
          box(ax, 36.5, 139, 27, 8, "今天 token 的原始輸入", [f"(B, 24, {nt})",
              "淨負載預測" + (" + 6 條價格參考線" if nt > 1 else "")], "in", hi=nt > 1),
          box(ax, 69, 139, 27, 8, "歷史 token 的原始輸入", ["(B, 2, 24, 3)", "前 2 天 × 24 小時 × 3 個值"], "in")]
    # projections
    bp = [box(ax, 4, 125, 27, 9.5, "ctx_proj 線性層", [f"W ({d}, 63) + b ({d})", f"{n_params(st, 'ctx_proj'):,} 參數", f"輸出 (B, 1, {d})"]),
          box(ax, 36.5, 125, 27, 9.5, "today_proj 線性層", [f"W ({d}, {nt}) + b ({d})", f"{n_params(st, 'today_proj'):,} 參數",
              f"輸出 (B, 24, {d})"], hi=nt > 1),
          box(ax, 69, 125, 27, 9.5, "hist_proj 線性層", [f"W ({d}, 3) + b ({d})", f"{n_params(st, 'hist_proj'):,} 參數",
              f"輸出 (B, 2, 24, {d})"])]
    for a, b in zip(bi, bp):
        arrow(ax, bot(a), top(b))
    # embeddings (added)
    be_t = box(ax, 36.5, 109, 27, 11, "加上標記（逐元素相加）", [f"+ hour_emb (24, {d})", f"+ day_emb[今天] ({d},)", f"+ type_emb[今天] ({d},)",
               f"輸出 (B, 24, {d})"], "emb")
    be_h = box(ax, 69, 109, 27, 11, "加上標記（逐元素相加）", [f"+ hour_emb (24, {d}) 同一張表", f"+ day_emb[昨天, 前天] (2, {d})",
               f"+ type_emb[歷史] ({d},)", f"攤平 (B, 48, {d})"], "emb")
    arrow(ax, bot(bp[1]), top(be_t)); arrow(ax, bot(bp[2]), top(be_h))
    box(ax, 9, 109, 22, 11, "可學的標記表", [f"hour_emb (24, {d})：{24 * d:,}", f"day_emb (3, {d})：{3 * d:,}",
        f"type_emb (2, {d})：{2 * d:,}", "初值：小亂數／0"], "emb", fs=9.5)
    arrow(ax, (31, 114.5), (36.5, 114.5))
    arrow(ax, (31, 118.5), (69, 118.5), rad=-0.12)
    if fourier:
        box(ax, 9, 95.5, 22, 10.5, "小時 sin、cos（e5 專有）", ["固定表 (24, 4)", f"fourier_proj W ({d}, 4) + b",
            f"{n_params(st, 'fourier_proj'):,} 參數，輸出 (24, {d})", "加到今天與歷史 token"], "emb", hi=True, fs=9.5)
        arrow(ax, (31, 103), (36.5, 110.5), color=C["hi"], rad=-0.1)
        arrow(ax, (31, 99), (69, 110.5), color=C["hi"], rad=-0.12)
    # concat; the context token bypasses the embedding boxes along the left margin
    box(ax, 20, 84, 60, 7, "接成一串 token（順序：情境 1 + 今天 24 + 歷史 48）", [f"(B, 73, {d})"], "in")
    ax.plot([6, 6], [125, 87.5], color=C["edge"], linewidth=1.2)
    arrow(ax, (6, 87.5), (20, 87.5))
    ax.text(6.8, 92, "情境 token\n(B, 1, d)\n不加標記", fontsize=8, color=C["sub"], va="center")
    arrow(ax, bot(be_t), (50, 91)); arrow(ax, bot(be_h), (72, 91))

    # encoder frame
    ax.add_patch(Rectangle((8, 24), 84, 57, linewidth=2.4 if L != 3 else 1.2, edgecolor=C["hi"] if L != 3 else C["edge"],
                           facecolor=C["frame"], linestyle="--"))
    ax.text(10, 79.3, f"編碼器層 × {L}（每層 {per_layer:,} 參數，{L} 層共 {per_layer * L:,}）", fontsize=12, weight="bold",
            color=C["hi"] if L != 3 else C["txt"])
    n1 = box(ax, 30, 72.5, 40, 4.5, f"LayerNorm 1：γ ({d},)、β ({d},)", [], "norm", fs=9)
    att = box(ax, 18, 53.5, 64, 17, "多頭自注意力（4 頭）", [
        f"in_proj W ({3 * d}, {d}) + b ({3 * d})  →  Q、K、V 各 (B, 73, {d})",
        f"切成 4 頭：(B, 4, 73, {dh})",
        f"分數 = Q Kᵀ / √{dh}：(B, 4, 73, 73)，softmax 後每列加總 = 1",
        f"分數 × V：(B, 4, 73, {dh})，4 頭接回 (B, 73, {d})",
        f"out_proj W ({d}, {d}) + b ({d})",
        f"{n_params(st, 'encoder.layers.0.self_attn'):,} 參數"], "att", fs=10)
    r1 = box(ax, 40, 46.5, 20, 3.8, "＋ 殘差（加回輸入）", [], "norm", fs=9)
    n2 = box(ax, 30, 41, 40, 4.0, f"LayerNorm 2：γ ({d},)、β ({d},)", [], "norm", fs=9)
    ffn = box(ax, 18, 31.5, 64, 8.3, "前饋網路（每個 token 各自做）", [
        f"linear1 W ({2 * d}, {d}) → (B, 73, {2 * d}) → GELU → linear2 W ({d}, {2 * d}) → (B, 73, {d})",
        f"{n_params(st, 'encoder.layers.0.linear'):,} 參數"], "ffn", fs=10)
    arrow(ax, (50, 84), top(n1)); arrow(ax, bot(n1), top(att)); arrow(ax, bot(att), top(r1)); arrow(ax, bot(r1), top(n2))
    arrow(ax, bot(n2), top(ffn))
    arrow(ax, (86, 77.5), (60.5, 48.4), text=None, ls="--", rad=-0.25)
    ax.text(88, 62, "殘差\n（跳過）", fontsize=8.5, color=C["sub"], ha="center")
    rr = box(ax, 40, 25.5, 20, 3.8, "＋ 殘差", [], "norm", fs=9)
    arrow(ax, bot(ffn), top(rr))
    arrow(ax, (12, 45), (40, 27.4), ls="--", rad=0.25)
    ax.text(10.5, 37, "殘差", fontsize=8.5, color=C["sub"], ha="center")
    ax.text(62, 27.3, f"回到下一層的 LayerNorm 1（共 {L} 次）", fontsize=8.5, color=C["sub"], va="center")

    # head
    fn = box(ax, 25, 19, 50, 4.5, f"最後的 LayerNorm：γ ({d},)、β ({d},)；輸出 (B, 73, {d})", [], "norm", fs=9)
    arrow(ax, bot(rr), top(fn))
    sel = box(ax, 25, 13, 50, 4.5, f"只取第 2 到第 25 個 token（今天 24 小時）：(B, 24, {d})", [], "in", fs=9)
    arrow(ax, bot(fn), top(sel))
    ho = box(ax, 25, 5.2, 50, 6.2, "輸出線性層 out（24 個小時共用）", [
        f"W (1, {d}) + b (1,)，{n_params(st, 'out'):,} 參數，輸出 (B, 24)" + ("；初值全為 0" if zero else "")], "out", hi=zero, fs=10)
    arrow(ax, bot(sel), top(ho))
    ax.text(50, 2.6, f"還原成 $/MWh：× {norm['price_std']:.2f} + {norm['price_mean']:.2f}  →  今天 24 小時的預測電價 (B, 24)",
            ha="center", fontsize=10.5, weight="bold")
    ax.text(50, 0.6, f"訓練損失：{loss}", ha="center", fontsize=10.5, color=C["hi"] if name != "tl_spo_a0.5" else C["txt"])
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"arch_{name}.png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"name": name, "d": d, "layers": L, "n_today": nt, "params": total, "per_layer": per_layer,
            "attn": n_params(st, "encoder.layers.0.self_attn"), "ffn": n_params(st, "encoder.layers.0.linear"),
            "fourier": n_params(st, "fourier_proj"), "out": n_params(st, "out"), "loss": loss}


def blend_figure():
    man = json.loads((MODELS / "manifest.json").read_text())["combo"]
    names = {"cbest": "dfl_44", "ebest": None, "tlspo": "tl_spo_a0.5"}
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.5))
    for ax, b in zip(axes, ("lossless", "lossy")):
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
        spec, mem = man[b]["spec"], man[b]["members"]
        ax.text(50, 97, "無損電池" if b == "lossless" else "有損電池（η = 0.95）", ha="center", fontsize=15, weight="bold")
        parts = list(zip(spec["parts"], spec["weights"]))
        n = len(parts); w = 92 / n
        boxes = []
        for i, (p, wt) in enumerate(parts):
            x = 4 + i * w
            if p["type"] == "member":
                nm = names[p["name"]] or ("e5fourier_dfl" if b == "lossless" else "e1full_mse")
                files = ", ".join(Path(f).stem.replace("member_", "#") for f in mem[p["name"]])
                bb = box(ax, x + 0.5, 70, w - 1, 15, nm, ["3 個種子各預測", "(24,) × 3", "取平均 (24,)", f"檔案 {files}"], "lin", fs=10)
            else:
                bb = box(ax, x + 0.5, 70, w - 1, 15, "同類型日均價", ["不用訓練", "過去 7 天同類型", "逐時平均 (24,)"], "emb", fs=10)
            boxes.append(bb)
            arrow(ax, (x + w / 2, 70), (50, 55.5), text=None)
            ax.text(x + w / 2, 72, f"權重 × {wt:g}", ha="center", fontsize=11.5, weight="bold", color=C["hi"])
        ax.add_patch(Rectangle((4, 89), 92, 5, facecolor=C["in"], edgecolor=C["edge"]))
        ax.text(50, 91.5, "評測程式給的當天輸入（9 個欄位）", ha="center", va="center", fontsize=10)
        s = box(ax, 25, 47, 50, 8.5, "加權相加", ["權重合計 1，輸出 (24,) $/MWh"], "att")
        o = box(ax, 25, 33, 50, 9.5, "線上偏差修正（只在這個軌道的 zip 打開）",
                ["減去 0.25 × 最近 5 天逐時平均誤差 (24,)"], "norm")
        arrow(ax, bot(s), top(o))
        sv = box(ax, 25, 18, 50, 10.5, "LP 求解（HiGHS）" if b == "lossless" else "MILP 求解（HiGHS）",
                 ["決策 24 小時充放電量", "電量 0–5 MWh，每小時 ±2.5 MWh"], "ffn")
        arrow(ax, bot(o), top(sv))
        r = box(ax, 25, 4, 50, 9, "逐小時檢查電池限制後回傳", ["24 小時充放電計畫 (24,)"], "out")
        arrow(ax, bot(sv), top(r))
    fig.savefig(OUT / "blend.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def daytype_figure():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
    ax.text(50, 42, "同類型日均價（例：今天是星期三，平日）", ha="center", fontsize=14, weight="bold")
    days = ["昨天 二", "前天 一", "3 天前 日", "4 天前 六", "5 天前 五", "6 天前 四", "7 天前 三"]
    same = [True, True, False, False, True, True, True]
    for i, (dname, ok) in enumerate(zip(days, same)):
        x = 6 + i * 9.6
        ax.add_patch(Rectangle((x, 16), 8.4, 20, facecolor=C["lin"] if ok else C["norm"], edgecolor=C["hi"] if ok else C["edge"],
                               linewidth=2 if ok else 1))
        ax.text(x + 4.2, 26, dname + "\n\n24 小時\n電價", ha="center", va="center", fontsize=9, color=C["txt"] if ok else "#9AA0A6")
    ax.text(40, 13, "過去 7 天電價表 (24, 7)；紅框 = 和今天同為平日的 5 天", ha="center", fontsize=10, color=C["sub"])
    arrow(ax, (74, 26), (80, 26))
    box(ax, 80.5, 20.5, 17, 11, "逐小時平均", ["5 欄平均", "輸出 (24,)", "沒有參數"], "emb", fs=10)
    ax.text(50, 4, "今天是週末時，改取過去 7 天裡的 2 個週末日平均。", ha="center", fontsize=10, color=C["sub"])
    fig.savefig(OUT / "daytype.png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def spo_figure():
    """SPO+ training step as implemented in bess/dfl.py (make_dfl_loss, TorchGridDP, _SPOPlus)."""
    fig, ax = plt.subplots(figsize=(15, 13))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.text(50, 98.5, "SPO+ 訓練的一步（一批 B = 32 天）", ha="center", fontsize=17, weight="bold")
    ax.text(50, 96.2, "實線 = 往前算；紅色虛線 = 梯度往回傳；灰底的兩個排程器不傳梯度", ha="center", fontsize=10, color=C["sub"])
    x = box(ax, 3, 84, 22, 8, "一批訓練資料", ["輸入：情境、今天、歷史 token", "答案：真實電價 (B, 24)"], "in")
    m = box(ax, 30, 84, 20, 8, "Transformer 成員", ["第五、六節的架構", "權重 θ"], "lin")
    pn = box(ax, 55, 84, 19, 8, "標準化的預測", ["(B, 24)"], "lin")
    ch = box(ax, 79, 84, 18, 8, "預測電價 ĉ", ["ĉ = 預測 × σ + μ", "(B, 24) $/MWh"], "lin")
    arrow(ax, (25, 88), (30, 88)); arrow(ax, (50, 88), (55, 88)); arrow(ax, (74, 88), (79, 88))
    c = box(ax, 3, 66, 22, 9, "真實電價 c", ["(B, 24) $/MWh"], "in")
    s0 = box(ax, 3, 52, 22, 10, "起始電量 s0 (B,)", ["每天隨機抽：", "0 MWh 60%、2.5 MWh 20%", "5 MWh 20%"], "in")
    arrow(ax, (14, 84), (14, 75))
    mix = box(ax, 58, 66, 39, 9, "混合價格 2ĉ − c", ["(B, 24)：把預測錯的方向放大一倍", "預測完全正確時 2ĉ − c = c"], "att")
    arrow(ax, (88, 84), (85, 75)); arrow(ax, (25, 70.5), (58, 70.5))
    dp1 = box(ax, 30, 45, 26, 14, "排程器 DP(c, s0)", ["用真實價格排出最佳計畫", "w*  (B, 24) MWh", "正 = 充電，負 = 放電"], "norm")
    dp2 = box(ax, 63, 45, 30, 14, "排程器 DP(2ĉ − c, s0)", ["用混合價格排出的計畫", "w̃  (B, 24) MWh"], "norm")
    arrow(ax, (20, 66), (36, 59)); arrow(ax, (25, 57), (30, 52))
    ax.plot([25, 28.5, 28.5, 66], [54, 54, 42, 42], color=C["edge"], linewidth=1.2)
    arrow(ax, (66, 42), (66, 45))
    arrow(ax, (77, 66), (77, 59))
    box(ax, 3, 27, 24.5, 21, "排程器怎麼算（動態規劃）", ["電量切成格子：", "無損 0.5 MWh 一格，共 11 格", "有損 0.0625 MWh 一格，共 81 格",
        "每小時可從任一格移到另一格", "（充放不超過 2.5 MWh）", "從第 24 小時往回算每一格的最佳值", "再從 s0 往前讀出計畫"], "norm", fs=9.5)
    sp = box(ax, 35, 27, 58, 11, "SPO+ 損失（每天一個數）", ["ℓ = (2ĉ − c) · (w* − w̃)　　（24 小時相加）",
        "預測完全正確時 ℓ = 0；ℓ ≥ 0；它是「照預測排程會少賺多少」的上界"], "out")
    arrow(ax, (43, 45), (55, 38)); arrow(ax, (78, 45), (72, 38))
    mse = box(ax, 3, 11, 27, 11, "一般誤差 MSE", ["(標準化預測 − 標準化真實)²", "24 小時、B 天平均"], "ffn")
    tot = box(ax, 35, 11, 58, 11, "總損失", ["α × MSE + (1 − α) × 平均(ℓ) ÷ (σ × 5 MWh)",
        "σ × 5 ≈ 165 美元：讓兩種損失大小相近"], "att")
    arrow(ax, (64, 27), (64, 22)); arrow(ax, (30, 16.5), (35, 16.5))
    arrow(ax, (93, 16.5), (97, 16.5))
    ax.text(97.5, 19, "AdamW\n更新 θ", fontsize=9.5, color=C["hi"], ha="left")
    arrow(ax, (95, 22), (95, 84), color=C["hi"], ls="--")
    ax.text(96, 55, "梯度：\n∂ℓ/∂ĉ = 2 (w* − w̃)\n再乘 σ 傳回\n標準化預測", fontsize=9, color=C["hi"], ha="left")
    ax.text(50, 4.5, "梯度的直覺：真最佳要充電、混合價格的計畫卻沒充的小時，ĉ 被往下拉（看起來更便宜）；真最佳要放電的小時，ĉ 被往上推。兩個計畫一致的小時不動。",
            ha="center", fontsize=10, color=C["txt"])
    ax.text(50, 1.5, "dfl_44：α = 0.5，有損排程器；e5fourier_dfl：α = 0，無損；tl_spo_a0.5：α = 0.5，無損；e1full_mse：不用 SPO+（只有 MSE）",
            ha="center", fontsize=10, color=C["sub"])
    fig.savefig(OUT / "spo_training.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    rows = [member_figure(n, i) for n, i in MEMBERS]
    blend_figure(); daytype_figure(); spo_figure()
    if figlang.LANG == "zh":
        (OUT / "arch_params.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
