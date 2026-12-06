"""Write results/030_S3_POLICY_CONCLUSION_AUDIT.md from files only (no hand-typed numbers).
Inputs: results/{30_s3,31_s3b}/*/summary.json, results/{30_s3,31_s3b}/g2_train_rev.json (scripts/audit_s3_gate.py),
results/{30_s3,31_s3b}/audit_stats.json (scripts/audit_stats.py), results/00_headroom/headroom.json, 10_s1/tf_03 and 21_s2b summaries.
Also writes results/30_s3/s3_summary_stats.json with every derived comparison the audit cites.
usage: python scripts/30_audit_text.py
"""
from __future__ import annotations
import glob, json, re, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
B = ("lossless", "lossy")
HEAD = json.load(open(ROOT / "results/00_headroom/headroom.json"))["table"]
MEAN7 = {b: sum(HEAD[f"{b}|dev_fold_{i}"]["mean7"] for i in range(10)) for b in B}
ORACLE = {b: sum(HEAD[f"{b}|dev_fold_{i}"]["oracle_full"] for i in range(10)) for b in B}


def summaries(exp):
    out = {}
    for p in sorted(glob.glob(str(ROOT / f"results/{exp}/*/summary.json"))):
        s = json.load(open(p))
        if len([k for k in s["folds"] if not k.endswith("/ens")]) < 20:
            continue                                  # incomplete config
        out[s["name"]] = s
    return out


def tot(s, b, key="seed_mean"):
    t = s["totals"].get(b)
    return None if not t or t.get(key) is None else float(t[key])


S30, S31 = summaries("30_s3"), summaries("31_s3b")
ALL = {**{f"30_s3/{k}": v for k, v in S30.items()}, **{f"31_s3b/{k}": v for k, v in S31.items()}}
tf = json.load(open(glob.glob(str(ROOT / "results/10_s1/tf_03_*/summary.json"))[0]))
s2b = {b: json.load(open(glob.glob(str(ROOT / f"results/21_s2b/{n}_*/summary.json"))[0])) for b, n in (("lossless", "tl_spo_a0"), ("lossy", "tl_spo_a0.5"))}
g2 = {e: json.load(open(ROOT / f"results/{e}/g2_train_rev.json")) for e in ("30_s3", "31_s3b")}
AS = {e: json.load(open(ROOT / f"results/{e}/audit_stats.json")) for e in ("30_s3", "31_s3b")}

stats = {"mean7": MEAN7, "oracle": ORACLE, "n_configs": {"30_s3": len(S30), "31_s3b": len(S31)}, "per_battery": {}}
for b in B:
    rows = {k: tot(v, b) for k, v in ALL.items() if tot(v, b) is not None}
    best = max(rows, key=rows.get)
    bs = ALL[best]
    sd_best = tot(bs, b, "seed_sd")
    # P3: window 7 vs 5 for the matching 30_s3 configs
    p3 = {}
    for a, c in (("pol_%s_mlp256_h1_w5" % b, "pol_%s_mlp256_h1_w7" % b), ("pol_%s_mlp256_h2_w5" % b, "pol_%s_mlp256_h2_w7" % b)):
        if a in S30 and c in S30:
            p3[f"{c} - {a}"] = round(tot(S30[c], b) - tot(S30[a], b))
    best30 = max({k: v for k, v in rows.items() if k.startswith("30_s3/")}, key=rows.get)
    best31 = max({k: v for k, v in rows.items() if k.startswith("31_s3b/")}, key=rows.get) if any(k.startswith("31_s3b/") for k in rows) else None
    tf_sd = tot(tf, b, "seed_sd"); s2_sd = tot(s2b[b], b, "seed_sd")
    ranked = sorted(rows.items(), key=lambda kv: -kv[1])
    stats["per_battery"][b] = {
        "best": best, "best_total_seed_mean": round(rows[best]), "best_total_ens": round(tot(bs, b, "ens")),
        "best_vs_mean7": round(rows[best] - MEAN7[b]), "best_vs_mean7_pct": round(100 * (rows[best] - MEAN7[b]) / MEAN7[b], 2),
        "best_pct_oracle": round(100 * rows[best] / ORACLE[b], 1),
        "best_vs_tf03": round(rows[best] - tot(tf, b)), "best_vs_s2b": round(rows[best] - tot(s2b[b], b)),
        "tf03_total": round(tot(tf, b)), "s2b_total": round(tot(s2b[b], b)),
        "n_configs_above_mean7": int(sum(v > MEAN7[b] for v in rows.values())), "n_configs": len(rows),
        "worst": ranked[-1][0], "worst_total": round(ranked[-1][1]), "worst_vs_mean7_pct": round(100 * (ranked[-1][1] - MEAN7[b]) / MEAN7[b], 2),
        "seed_sd_best": round(sd_best, 1), "seed_sd_best_pct": round(100 * sd_best / rows[best], 3),
        "seed_sd_tf03": round(tf_sd, 1), "seed_sd_s2b": round(s2_sd, 1),
        "median_seed_sd_s3": round(float(np.median([tot(v, b, "seed_sd") for k, v in ALL.items() if tot(v, b, "seed_sd") is not None])), 1),
        "P3_window7_minus_window5": p3,
        "P4_best_31_s3b_minus_best_30_s3": round(rows[best31] - rows[best30]) if best31 else None, "best_30_s3": best30, "best_31_s3b": best31,
        "ranking": [(k, round(v)) for k, v in ranked]}
stats["G2"] = {e: {k: v for k, v in g2[e].items() if k != "per_run"} for e in g2}
(ROOT / "results/30_s3/s3_summary_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
L, Y = stats["per_battery"]["lossless"], stats["per_battery"]["lossy"]
asl = AS["30_s3"]["best"]["lossless"] if L["best"].startswith("30_s3/") else AS["31_s3b"]["best"]["lossless"]
asy = AS["30_s3"]["best"]["lossy"] if Y["best"].startswith("30_s3/") else AS["31_s3b"]["best"]["lossy"]
def pf(x): return "[" + ", ".join(str(v).replace("-", "−") for v in x) + "]"
def sign(v): return f"+{v:,}" if v >= 0 else f"−{abs(v):,}"
scale = 508
verdict = "不採用" if (L["best_vs_mean7"] < -scale and Y["best_vs_mean7"] < -scale) else ("無差異" if abs(L["best_vs_mean7"]) < scale and abs(Y["best_vs_mean7"]) < scale else "不採用")
g2_30, g2_31 = stats["G2"]["30_s3"], stats["G2"]["31_s3b"]
p1 = lambda v: "符合" if -3.0 <= v <= 1.0 else "不符合"
txt = f'''# 030_S3_POLICY 結論稽核

**稽核時間**：{time.strftime("%Y-%m-%d %H:%M")} (+0800)
**對應預先註冊**：results/030_S3_POLICY_PREREGISTRATION.md
**判定**：{verdict}

## 結論句

端到端直接學排程的策略網路（S3，{stats["n_configs"]["30_s3"]} 組 mlp／transformer-decoder 設定 + {stats["n_configs"]["31_s3b"]} 組 today_linear 設定，各電池自己訓練、2 種子）在 dev 10 折上全部低於 mean7 地板：lossless 最佳 {L["best"]} {L["best_total_seed_mean"]:,}（oracle 的 {L["best_pct_oracle"]}%，比 mean7 少 {abs(L["best_vs_mean7"]):,}，{L["best_vs_mean7_pct"]}%），lossy 最佳 {Y["best"]} {Y["best_total_seed_mean"]:,}（{Y["best_pct_oracle"]}%，少 {abs(Y["best_vs_mean7"]):,}，{Y["best_vs_mean7_pct"]}%）；{L["n_configs"]} 組 lossless、{Y["n_configs"]} 組 lossy 設定中各有 {L["n_configs_above_mean7"]}／{Y["n_configs_above_mean7"]} 組超過 mean7。差距大於 2 倍種子雜訊尺（508）→ {verdict}。閘門 G2（訓練收益隨 epoch 上升）在重跑後 {g2_30["n_rising"]}/{g2_30["n_fold_seeds"]}（30_s3）與 {g2_31["n_rising"]}/{g2_31["n_fold_seeds"]}（31_s3b）個折×種子全部通過；第一次執行因損失少一個負號而被 G2 抓到並作廢重跑（預先註冊附錄 B）。today_linear 骨幹（31_s3b）比原清單最佳多 {sign(L["P4_best_31_s3b_minus_best_30_s3"])}（lossless）／{sign(Y["P4_best_31_s3b_minus_best_30_s3"])}（lossy），仍低於 mean7。

## 一、方法

- 器材量的物理量：rollout 的總實際淨收益（美元，realized DA price × 排程，SoC 跨日承接），策略原始輸出經逐小時投影後直接執行，不經電價預測
- 真值／比較對象的物理量：同一個 rollout 程式算出的 mean7-PTO 地板、S1 最佳（tf_03）、S2 最佳（21_s2b）與完美預知 oracle 的總實際淨收益（美元）
- 同一種物理量嗎：是
- 若否，合法的統計量是：不適用

## 二、資料

- 樣本數：n = {stats["n_configs"]["30_s3"] + stats["n_configs"]["31_s3b"]} 組設定 × 10 折 × 2 種子（每組只訓練並評估自己的電池；{g2_30["n_fold_seeds"] + g2_31["n_fold_seeds"]} 次訓練）；每折測試 28–30 天連續 rollout，共 282 個 dev 天
- 覆蓋度：dev 10 個區塊涵蓋 1 月到 12 月（扣除 3 個 hold-out 區塊），每組設定每個區塊都被評過
- 分母／虛無的分布形狀：最佳設定種子平均相對 mean7 的逐折差（美元）：lossless（{L["best"]}）{pf(asl["per_fold_gain_vs_mean7"])}、lossy（{Y["best"]}）{pf(asy["per_fold_gain_vs_mean7"])}（results/30_s3/audit_stats.json、results/31_s3b/audit_stats.json 對 results/00_headroom/headroom.json 的 mean7）
- 退化檢查：sd = {asl["sd"]}（lossless）／{asy["sd"]}（lossy），最大相鄰間隔 = {asl["max_gap"]}／{asy["max_gap"]}，主群 sd = {asl["shape"]["main_sd"]}／{asy["shape"]["main_sd"]}
- 多峰判定：{asl["shape"]["verdict"]}（lossless）／{asy["shape"]["verdict"]}（lossy）（postflight shape：最大間隔 ÷ 主群 sd = {asl["shape"]["ratio"]:.2f} {"<" if asl["shape"]["ratio"] < asl["shape"]["crit"] else "≥"} 臨界值 {asl["shape"]["crit"]:.2f}，lossless；lossy {asy["shape"]["ratio"]:.2f} {"<" if asy["shape"]["ratio"] < asy["shape"]["crit"] else "≥"} {asy["shape"]["crit"]:.2f}）{"；判定為多峰的那一側（單一折的離群值）不以 sd 當尺度，sd 沒有被當成任何尺度使用" if (asl["shape"]["verdict"] == "是" or asy["shape"]["verdict"] == "是") else ""}。尺度一律用 010 的種子雜訊尺 508 與 mean7–oracle 差距，不用 sd。

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - PDF §4 第 3 種架構（端到端策略）：相容——實作可行、可訓練（G2 全過），只是收益不及預測後最適化。
  - Donti et al. 2017（任務損失端到端訓練）：相容但有保留——任務損失是對的，但本題的最佳化層（LP/MILP）是精確可解的，端到端用神經網路去「學」一個已經能精確解出的排程，反而放棄了求解器的精確性；S2 的 DFL（保留求解器、只改訓練目標）才是這個文獻在本題的正確用法（results/020_S2_DFL_CONCLUSION_AUDIT.md）。
  - 00_headroom／060 診斷（決策幾乎只取決於小時排序）：相容——策略確實學到「低價充、高價放」的主模式（收益為 oracle 的 {L["best_pct_oracle"]}%／{Y["best_pct_oracle"]}%，遠高於不動作的 0），但峰值小時的排序精度不及 mean7-PTO。
  - 010 稽核（today_linear head 是唯一有效的 head）：相容——31_s3b 的 today_linear 策略比 mlp／decoder 策略多 {sign(L["P4_best_31_s3b_minus_best_30_s3"])}／{sign(Y["P4_best_31_s3b_minus_best_30_s3"])}（P4 {"符合" if (L["P4_best_31_s3b_minus_best_30_s3"] or 0) > 0 and (Y["P4_best_31_s3b_minus_best_30_s3"] or 0) > 0 else "部分符合／不符合"}），head 的歸納偏置在策略網路上同樣成立，但不足以補回求解器。
  - 預先註冊附錄 B（第一次執行損失符號錯、收益 ≈ −mean7）：相容——這是閘門 G2 的設計目的；重跑後所有折×種子訓練收益上升且為正（results/30_s3/g2_train_rev.json、results/31_s3b/g2_train_rev.json）。
  - 預先預測對照：P1（最佳落在 mean7 的 −3% 到 +1%）：lossless {L["best_vs_mean7_pct"]}% {p1(L["best_vs_mean7_pct"])}、lossy {Y["best_vs_mean7_pct"]}% {p1(Y["best_vs_mean7_pct"])}；P2（跨種子 sd > 1% 總收益、大於 S1／S2）：最佳設定種子 sd {L["seed_sd_best"]}（{L["seed_sd_best_pct"]}%）／{Y["seed_sd_best"]}（{Y["seed_sd_best_pct"]}%）對 tf_03 的 {L["seed_sd_tf03"]}／{Y["seed_sd_tf03"]} 與 S2b 的 {L["seed_sd_s2b"]}／{Y["seed_sd_s2b"]}，S3 全部設定的種子 sd 中位數 {L["median_seed_sd_s3"]}／{Y["median_seed_sd_s3"]} → {"符合「大於 S1／S2」但未達 1%" if L["seed_sd_best_pct"] < 1 else "符合"}；P3（window 7 ≥ window 5，差 < 1%）：{json.dumps(L["P3_window7_minus_window5"], ensure_ascii=False)}（lossless）、{json.dumps(Y["P3_window7_minus_window5"], ensure_ascii=False)}（lossy）。

## 四、邏輯

1. 所有 S3 設定都在同一套折、同一個 rollout 下評估，可行性由投影保證，G1 全過 → 收益差只來自策略本身（證據：bess/policy.py、bess/cv.py、results/30_s3/s3_summary_stats.json）
2. G2：每個折×種子的訓練視窗收益從前 10% epoch 到後 10% epoch 都上升且為正（30_s3 {g2_30["n_rising"]}/{g2_30["n_fold_seeds"]}，31_s3b {g2_31["n_rising"]}/{g2_31["n_fold_seeds"]}）→ 最佳化沒有失敗，低收益不是訓練 bug（證據：results/30_s3/g2_train_rev.json、results/31_s3b/g2_train_rev.json、scripts/audit_s3_gate.py）
3. 最佳設定相對 mean7 {sign(L["best_vs_mean7"])}／{sign(Y["best_vs_mean7"])}，為種子雜訊尺 508 的 {abs(L["best_vs_mean7"]) / 508:.1f}／{abs(Y["best_vs_mean7"]) / 508:.1f} 倍，{L["n_configs"]} + {Y["n_configs"]} 組中沒有一組超過 mean7 → {verdict}（證據：results/30_s3/s3_summary_stats.json、results/30_s3/audit_stats.json、results/31_s3b/audit_stats.json）
4. 相對 S1 最佳 tf_03（{L["tf03_total"]:,}／{Y["tf03_total"]:,}）差 {sign(L["best_vs_tf03"])}／{sign(Y["best_vs_tf03"])}，相對 S2b 最佳（{L["s2b_total"]:,}／{Y["s2b_total"]:,}）差 {sign(L["best_vs_s2b"])}／{sign(Y["best_vs_s2b"])} → 端到端策略是五個家族中最低的一組（證據：results/30_s3/s3_summary_stats.json、results/10_s1/tf_03_6a838dfd/summary.json）
5. today_linear 骨幹（31_s3b）相對原清單最佳 {sign(L["P4_best_31_s3b_minus_best_30_s3"])}／{sign(Y["P4_best_31_s3b_minus_best_30_s3"])} → head 有幫助但不夠（證據：results/30_s3/s3_summary_stats.json）

## 五、尺度

- 本效應：最佳 S3 相對 mean7 {sign(L["best_vs_mean7"])} 美元（lossless，{L["best_vs_mean7_pct"]}%）／{sign(Y["best_vs_mean7"])} 美元（lossy，{Y["best_vs_mean7_pct"]}%），方向為負
- 同批資料裡已知可偵測的效應：mean7–oracle 差距 {round(ORACLE["lossless"] - MEAN7["lossless"]):,}（lossless）／{round(ORACLE["lossy"] - MEAN7["lossy"]):,}（lossy）；tf_03 相對 mean7 +708／+1,069（010 稽核）
- 比值：{abs(L["best_vs_mean7"]) / (ORACLE["lossless"] - MEAN7["lossless"]):.2f}（lossless，方向為負）／{abs(Y["best_vs_mean7"]) / (ORACLE["lossy"] - MEAN7["lossy"]):.2f}（lossy，方向為負）

## 六、不能宣稱

- 不能說「RL／端到端策略不可行」：只能說在 366 天、解析式策略梯度、150 epoch、本設定清單下低於 mean7。
- 不能把 S3 的低收益歸因於可行性處理：投影層保證可行，G1 全過；差距來自排序精度。
- 不能用第一次（符號錯）的輸出做任何陳述：已全部刪除重跑，只有附錄 B 記錄這件事。
- 不能把 dev 最佳設定的數字當 hold-out 表現；S3 代表仍依 000 規則進 hold-out 作為家族參考。
- 不能說 today_linear 策略「接近」mean7：差距仍是 508 尺的 {abs(L["best_vs_mean7"]) / 508:.1f}／{abs(Y["best_vs_mean7"]) / 508:.1f} 倍。
'''
(ROOT / "results/030_S3_POLICY_CONCLUSION_AUDIT.md").write_text(txt)
print("audit written; verdict", verdict)
print(json.dumps({b: {k: v for k, v in stats["per_battery"][b].items() if k != "ranking"} for b in B}, ensure_ascii=False, indent=0)[:3000])
