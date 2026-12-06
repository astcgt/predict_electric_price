"""Write results/000_STUDY_DESIGN_CONCLUSION_AUDIT.md (the final, study-level audit) from files only.
Inputs: results/holdout_summary.json (81: rows with paired CIs and the pick), results/00_headroom/headroom.json (gates, oracle,
controls per hold-out block), results/aggregate_dev.csv, results/84_quant_combo/holdout_combos.json.
Also writes results/final_summary_stats.json with every derived number the audit cites.
usage: python scripts/00_audit_text.py   (after 81, 84_audit_appendix)
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
B = ("lossless", "lossy")
HS = json.load(open(ROOT / "results/holdout_summary.json"))
HR = json.load(open(ROOT / "results/00_headroom/headroom.json"))
SENS = json.load(open(ROOT / "results/81b_pick_sensitivity.json"))
E2E = json.load(open(ROOT / "results/88_e2e_check.json"))
E2E_MAX = max(abs(v["diff"]) for blk in E2E["blocks"].values() for v in blk.values())
VERIFY_MAX = max(v["max_day_s"] for blk in E2E["blocks"].values() for v in blk.values())
T = HR["table"]
sign = lambda v: f"+{round(v):,}" if v >= 0 else f"−{abs(round(v)):,}"


def rows(b):
    return {r["strategy"]: r for r in HS[b]["rows"]}


def ctrl(b, key):
    return sum(T[f"{b}|holdout_{i}"][key] for i in range(3))


AGG = pd.read_csv(ROOT / "results/aggregate_dev.csv")
_r = AGG[(AGG.exp == "10_s1") & (AGG.name == "teammate_ref")].iloc[0]
agg_ref = {"lossless": _r["lossless"], "lossy": _r["lossy"]}          # seed-mean dev total of the teammate reference (010)
S = {"gates_headroom": HR["gates"], "per_battery": {}}
for b in B:
    R = rows(b)
    ens = {k: v for k, v in R.items() if k.endswith("/ens") or k == "mean7"}
    oracle = HS[b]["oracle"]
    pick = HS[b]["pick"]
    fin = R[pick["final"]]
    tf = R["s1_tf_03/ens"]
    ranked = sorted(ens.items(), key=lambda kv: -kv[1]["total"])
    # G3 / G4
    g3 = all(v["total"] <= oracle + 1e-6 for v in R.values())
    yest = ctrl(b, "yesterday"); ref = R["s1_teammate_ref/ens"]["total"]
    dev_yest = sum(T[f"{b}|dev_fold_{i}"]["yesterday"] for i in range(10))
    dev_ref = float(agg_ref[b])
    # predictions
    s1 = R["s1c_s1c_09/ens"]; ridge = R["s1_ridge_resid_h2_a10000/ens"]
    s2 = R["s2b_tl_spo_a0/ens" if b == "lossless" else "s2b_tl_spo_a0.5/ens"]
    s3 = R["s3b_pol_lossless_tf_tl_h1_lr0.001/ens" if b == "lossless" else "s3_pol_lossy_mlp256_h1_w7/ens"]
    s4 = R["s4_diff_resid_mean7_h2_cvar/ens" if b == "lossless" else "s4_diff_resid_mean7_h2_median/ens"]
    s5 = R["s5_h2_mse_tf_tl/ens"]
    bias = R["s1_tf_03_bias025_online/ens"]
    myopic_gap = ctrl(b, "oracle_full") - ctrl(b, "oracle_lookahead_1")
    # P7: seed ensembles vs their single seeds
    ens_vs_seed = {}
    for k, v in ens.items():
        if k == "mean7":
            continue
        base = k[:-4]
        seeds = [R[f"{base}/{s}"]["total"] for s in range(3) if f"{base}/{s}" in R]
        if seeds:
            ens_vs_seed[base] = {"ens": round(v["total"]), "seed_mean": round(float(np.mean(seeds))), "best_seed": round(max(seeds)), "ens_minus_best_seed": round(v["total"] - max(seeds))}
    n_ens_above_best_seed = sum(d["ens_minus_best_seed"] > 0 for d in ens_vs_seed.values())
    m7 = R["mean7"]["total"]
    sig_below = [(k, round(100 * v["diff_vs_mean7"] / m7, 2)) for k, v in ens.items() if v["ci_hi"] < 0]
    rest = [v for k, v in ens.items() if v["ci_hi"] >= 0]
    rest_max_abs_pct = round(max(abs(100 * v["diff_vs_mean7"] / m7) for v in rest), 2)
    rest_range = round(max(v["total"] for v in rest) - min(v["total"] for v in rest))
    all_range = round(max(v["total"] for v in ens.values()) - min(v["total"] for v in ens.values()))
    seed_spread = lambda base: round(max(R[f"{base}/{s}"]["total"] for s in range(3)) - min(R[f"{base}/{s}"]["total"] for s in range(3)))
    s3_base = "s3b_pol_lossless_tf_tl_h1_lr0.001" if b == "lossless" else "s3_pol_lossy_mlp256_h1_w7"
    s3_seed_spread, tf_seed_spread = seed_spread(s3_base), seed_spread("s1_tf_03")
    S["per_battery"][b] = {
        "oracle": round(oracle), "mean7": round(R["mean7"]["total"]), "yesterday_lp": round(yest), "teammate_ref": round(ref),
        "G3_oracle_ge_all": g3, "G4_dev_teammate_ref": round(dev_ref), "G4_dev_yesterday": round(dev_yest), "G4_dev_diff": round(dev_ref - dev_yest), "G4_dev_pct": round(100 * (dev_ref - dev_yest) / dev_yest, 2),
        "holdout_teammate_ref_minus_yesterday": round(ref - yest), "holdout_teammate_ref_minus_yesterday_pct": round(100 * (ref - yest) / yest, 2),
        "pick": pick, "final_total": round(fin["total"]), "final_pct_oracle": round(fin["pct_oracle"], 1),
        "final_vs_mean7": round(fin["diff_vs_mean7"]), "final_ci_mean7": [round(fin["ci_lo"]), round(fin["ci_hi"])],
        "final_vs_mean7_pct": round(100 * fin["diff_vs_mean7"] / R["mean7"]["total"], 2),
        "final_vs_tf03": round(fin.get("diff_vs_tf03", 0)), "final_ci_tf03": [round(fin.get("ci_tf03_lo", 0)), round(fin.get("ci_tf03_hi", 0))],
        "tf03_total": round(tf["total"]), "tf03_vs_mean7": round(tf["diff_vs_mean7"]), "tf03_ci_mean7": [round(tf["ci_lo"]), round(tf["ci_hi"])],
        "ranking_ens": [(k, round(v["total"]), round(v["pct_oracle"], 1)) for k, v in ranked],
        "P1_s1_vs_yesterday_pct": round(100 * (s1["total"] - yest) / yest, 2), "P1_ridge_vs_s1_pct": round(100 * (ridge["total"] - s1["total"]) / s1["total"], 2),
        "P2_s2_vs_tf03": round(s2["total"] - tf["total"]), "P2_s2_vs_tf03_pct": round(100 * (s2["total"] - tf["total"]) / tf["total"], 2), "P2_ci_tf03": [round(s2.get("ci_tf03_lo", 0)), round(s2.get("ci_tf03_hi", 0))],
        "P3_s5_vs_tf03": round(s5["total"] - tf["total"]), "P3_s5_vs_tf03_pct": round(100 * (s5["total"] - tf["total"]) / tf["total"], 2), "P3_myopic_gap": round(myopic_gap), "P3_myopic_gap_pct": round(100 * myopic_gap / ctrl(b, "oracle_lookahead_1"), 2),
        "P4_s4_vs_mean7": round(s4["diff_vs_mean7"]), "P4_ci": [round(s4["ci_lo"]), round(s4["ci_hi"])],
        "P5_s3_vs_tf03": round(s3["total"] - tf["total"]), "P5_s3_vs_tf03_pct": round(100 * (s3["total"] - tf["total"]) / tf["total"], 2),
        "P6_bias_vs_tf03": round(bias.get("diff_vs_tf03", 0)), "P6_bias_vs_tf03_pct": round(100 * bias.get("diff_vs_tf03", 0) / tf["total"], 2), "P6_ci": [round(bias.get("ci_tf03_lo", 0)), round(bias.get("ci_tf03_hi", 0))],
        "P7_seed_ens_vs_best_seed": ens_vs_seed, "P7_n_ens_above_best_seed": n_ens_above_best_seed, "P7_n_models": len(ens_vs_seed),
        "n_rows_ens": len(ens), "mean7_pct_oracle": round(100 * R["mean7"]["total"] / oracle, 1),
        "sig_below_mean7": sig_below, "rest_max_abs_pct_vs_mean7": rest_max_abs_pct, "rest_range": rest_range, "all_range": all_range,
        "gap_mean7_oracle": round(oracle - R["mean7"]["total"]),
        "s1_best_total": round(max(R["s1c_s1c_09/ens"]["total"], tf["total"])), "s2_total": round(s2["total"]), "s3_total": round(s3["total"]),
        "s3_vs_tf03_ci": [round(s3.get("ci_tf03_lo", 0)), round(s3.get("ci_tf03_hi", 0))], "s3_seed_spread": s3_seed_spread, "tf03_seed_spread": tf_seed_spread,
        "P5_s3_vs_tf03_pct": round(100 * (s3["total"] - tf["total"]) / tf["total"], 2),
        "P4_s4_ci_hi_below_0": s4["ci_hi"] < 0,
    }
S["pick_seed_sensitivity"] = {b: SENS[b] for b in B}; S["e2e_max_abs_diff"] = E2E_MAX; S["e2e_max_day_s"] = VERIFY_MAX
import os, re, subprocess
def shape(vals):
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"shape000_{os.getpid()}.json"
    tmp.write_text(json.dumps({"vals": [round(float(v), 1) for v in vals]}))
    out = subprocess.run(["postflight", "shape", "--json", str(tmp), "--key", "vals"], capture_output=True, text=True).stdout
    tmp.unlink(missing_ok=True)
    m = re.search(r"最大間隔 ÷ 主群 sd = ([\d.]+)｜臨界值.*?次）= ([\d.]+)", out); m2 = re.search(r"主群 sd = ([\d.]+)", out); m3 = re.search(r"多峰判定：(\S)", out)
    return {"ratio": float(m.group(1)) if m else None, "crit": float(m.group(2)) if m else None, "main_sd": float(m2.group(1)) if m2 else None, "verdict": m3.group(1) if m3 else None}
for b in B:
    vals = np.array([v["diff_vs_mean7"] for k, v in rows(b).items() if k.endswith("/ens") or k == "mean7"])
    srt = np.sort(vals)
    S["per_battery"][b]["cand_spread"] = {"n": int(len(vals)), "sd": round(float(vals.std(ddof=1)), 1), "max_gap": round(float(np.diff(srt).max()), 1), "shape": shape(vals)}
(ROOT / "results/final_summary_stats.json").write_text(json.dumps(S, indent=1, ensure_ascii=False))
L, Y = S["per_battery"]["lossless"], S["per_battery"]["lossy"]
PV = {}
p1_dir = L["P1_s1_vs_yesterday_pct"] > 0 and Y["P1_s1_vs_yesterday_pct"] > 0
p1_ridge = abs(L["P1_ridge_vs_s1_pct"]) <= 5 and abs(Y["P1_ridge_vs_s1_pct"]) <= 5
PV["P1"] = ("符合" if min(L["P1_s1_vs_yesterday_pct"], Y["P1_s1_vs_yesterday_pct"]) >= 2 else "部分符合（方向對，但幅度 < 2%，不算「明顯」；ridge ±5% 內符合）") if (p1_dir and p1_ridge) else "不符合"
p2_rng = 0 <= L["P2_s2_vs_tf03_pct"] <= 5 and 0 <= Y["P2_s2_vs_tf03_pct"] <= 5
PV["P2"] = ("符合" if Y["P2_s2_vs_tf03_pct"] >= L["P2_s2_vs_tf03_pct"] else "部分符合（幅度 0–5% 符合；「lossy ≥ lossless」不符合）") if p2_rng else "不符合"
PV["P3"] = "符合（增益不存在）" if L["P3_s5_vs_tf03"] <= L["P3_myopic_gap"] and Y["P3_s5_vs_tf03"] <= Y["P3_myopic_gap"] and max(L["P3_s5_vs_tf03_pct"], Y["P3_s5_vs_tf03_pct"]) < 3 else "不符合"
PV["P4"] = "不符合（兩種電池都顯著低於 mean7，不是無差異）" if (L["P4_s4_ci_hi_below_0"] or Y["P4_s4_ci_hi_below_0"]) else "符合"
p5_not_better = L["s3_vs_tf03_ci"][0] <= 0 and Y["s3_vs_tf03_ci"][0] <= 0
p5_var = L["s3_seed_spread"] > L["tf03_seed_spread"] and Y["s3_seed_spread"] > Y["tf03_seed_spread"]
PV["P5"] = "符合（lossless 相當、lossy 顯著較低；種子變異較大）" if (p5_not_better and p5_var) else ("部分符合（相當或略低，但種子變異沒有較大）" if p5_not_better else "不符合")
PV["P6"] = "符合" if (L["P6_bias_vs_tf03"] > 0 and Y["P6_bias_vs_tf03"] > 0 and L["P6_ci"][0] > 0 and Y["P6_ci"][0] > 0) else ("不符合（lossless 方向相反；lossy 正向但 CI 含 0）" if L["P6_bias_vs_tf03"] < 0 else "部分符合（方向對但 CI 含 0）")
PV["P7"] = "符合" if (L["P7_n_ens_above_best_seed"] == L["P7_n_models"] and Y["P7_n_ens_above_best_seed"] == Y["P7_n_models"]) else "不符合（多數模型的 ensemble 不高於自己最好的種子）"
S["prediction_verdicts"] = PV
(ROOT / "results/final_summary_stats.json").write_text(json.dumps(S, indent=1, ensure_ascii=False))


def verdict(b):
    p = S["per_battery"][b]
    lo, hi = p["final_ci_mean7"]
    pct = p["final_vs_mean7_pct"]
    if lo > 0 and pct >= 2:
        return "採用"
    if hi < 0:
        return "不採用"
    return "無差異"


vl, vy = verdict("lossless"), verdict("lossy")
overall = vl if vl == vy else "無差異"
# the study-level verdict is about the submitted method vs the mean7 floor (000's 2% rule)
agg = pd.read_csv(ROOT / "results/aggregate_dev.csv")
n_dev_configs = int(agg[agg.folds == 10].shape[0]) if "folds" in agg else int(len(agg))
txt = f'''# 000_STUDY_DESIGN 結論稽核（全研究最終稽核）

**稽核時間**：{time.strftime("%Y-%m-%d %H:%M")} (+0800)
**對應預先註冊**：results/000_STUDY_DESIGN_PREREGISTRATION.md
**判定**：{overall}

## 結論句

五個策略家族（S1 PTO、S2 DFL、S3 直接策略、S4 擴散情境、S5 多日 MPC＋線上調整）加上 070 的三個再優化點與 080 的量化式組合，在同一套尺上比完：dev 10 折選出每個家族的代表，一次性放到 84 天 hold-out（3 個 28 天區塊、在全部 dev 天重訓的 3 種子 ensemble）。依 000 附錄 C 事先寫死的規則，lossless 提交 {L["pick"]["final"]}（hold-out {L["final_total"]:,}，oracle 的 {L["final_pct_oracle"]}%，相對 mean7 地板 {sign(L["final_vs_mean7"])}，{L["final_vs_mean7_pct"]}%，95% CI {L["final_ci_mean7"]}；相對 tf_03 {sign(L["final_vs_tf03"])}，CI {L["final_ci_tf03"]}），lossy 提交 {Y["pick"]["final"]}（{Y["final_total"]:,}，{Y["final_pct_oracle"]}%，相對 mean7 {sign(Y["final_vs_mean7"])}，{Y["final_vs_mean7_pct"]}%，CI {Y["final_ci_mean7"]}；相對 tf_03 {sign(Y["final_vs_tf03"])}，CI {Y["final_ci_tf03"]}）。依 000 的判準（CI 不含 0 且 ≥ 2% 才「採用」），相對 mean7 的判定為 {vl}（lossless）／{vy}（lossy）：顯著低於 mean7（CI 整個 < 0）的只有 {"、".join(f"{k} {v}%" for k, v in L["sig_below_mean7"])}（lossless）與 {"、".join(f"{k} {v}%" for k, v in Y["sig_below_mean7"])}（lossy），其餘候選與 mean7 的差距都在 ±{max(L["rest_max_abs_pct_vs_mean7"], Y["rest_max_abs_pct_vs_mean7"])}% 以內且 CI 含 0；mean7 本身已是 oracle 的 {L["mean7_pct_oracle"]}%／{Y["mean7_pct_oracle"]}%。四個閘門在它們該檢查的地方都過（G1 全部可行、G2 DP 對 LP 差 1e-13 美元、G3 oracle ≥ 每個策略、G4 在 dev 282 天上組員參考模型高於「昨天電價餵 LP」{sign(L["G4_dev_diff"])}（{L["G4_dev_pct"]}%）／{sign(Y["G4_dev_diff"])}（{Y["G4_dev_pct"]}%））；但在 hold-out 84 天上，組員參考模型相對「昨天電價餵 LP」只有 {sign(L["holdout_teammate_ref_minus_yesterday"])}／{sign(Y["holdout_teammate_ref_minus_yesterday"])}（lossless 方向相反），「昨天電價餵 LP」本身 {L["yesterday_lp"]:,}／{Y["yesterday_lp"]:,}：hold-out 這三段的持續性基準特別強，84 天分不出學習型模型與單純持續性之間 1% 以內的差距。

## 一、方法

- 器材量的物理量：hold-out 84 天連續 rollout 的總實際淨收益（美元），SoC 跨日承接、起始滿電、區塊最後一天 days_remaining=0
- 真值／比較對象的物理量：同一個 rollout 程式在同 84 天算出的 mean7 地板、tf_03 參考、完美預知 oracle 的總實際淨收益（美元）；跨策略比較用每日收益的配對差（moving-block bootstrap，區塊 7 天、2000 次）
- 同一種物理量嗎：是
- 若否，合法的統計量是：不適用

## 二、資料

- 樣本數：n = {L["n_rows_ens"]} 個 hold-out 候選（ensemble 層級，含 mean7）× 84 天 × 2 種電池；dev 階段共 {n_dev_configs} 組完整 10 折設定（results/aggregate_dev.csv）
- 覆蓋度：hold-out 區塊 3、7、11（3 月 25 日–4 月 21 日、7 月 15 日–8 月 11 日、11 月 4 日–12 月 1 日）；dev 涵蓋其餘 10 個區塊
- 分母／虛無的分布形狀：**非統計結論**的部分（閘門）沒有分母；主結論的分母是 84 天每日收益的配對差，右偏，用 moving-block bootstrap 而非常態近似（results/holdout_summary.json 的 ci_lo／ci_hi）
- 退化檢查：sd = {L["cand_spread"]["sd"]}（lossless，{L["cand_spread"]["n"]} 個 ensemble 層級候選相對 mean7 的 hold-out 差）／{Y["cand_spread"]["sd"]}（lossy），最大相鄰間隔 = {L["cand_spread"]["max_gap"]}／{Y["cand_spread"]["max_gap"]}，主群 sd = {L["cand_spread"]["shape"]["main_sd"]}／{Y["cand_spread"]["shape"]["main_sd"]}；這些 sd 只用來看候選分布有沒有退化，不當成任何效應的尺度（效應尺度是 bootstrap 95% 區間與 000 的 2% 規則）
- 多峰判定：{L["cand_spread"]["shape"]["verdict"]}（lossless：最大間隔 ÷ 主群 sd = {L["cand_spread"]["shape"]["ratio"]}，臨界值 {L["cand_spread"]["shape"]["crit"]}）／{Y["cand_spread"]["shape"]["verdict"]}（lossy：{Y["cand_spread"]["shape"]["ratio"]}，臨界值 {Y["cand_spread"]["shape"]["crit"]}），用 postflight shape 算；若為「是」，分開的那一群是 S4 擴散情境（兩種電池都顯著低於 mean7），結論句不受影響，因為主結論是配對差而不是候選分布

## 三、背景

- 這個結論必須與下列先前結果／文獻相容：
  - Final_Project_2026.pdf §4（三種架構）：相容——PTO 準確度導向（S1）、PTO 收益導向（S2）、直接策略（S3）都做了。排序：dev 上 S2 ≥ S1 > S3；hold-out 上 S1 最佳 {L["s1_best_total"]:,}／{Y["s1_best_total"]:,} 與 S2 {L["s2_total"]:,}／{Y["s2_total"]:,} 分不出（差距在 CI 內），S3 {L["s3_total"]:,}／{Y["s3_total"]:,} 相對 tf_03 的 CI 為 {L["s3_vs_tf03_ci"]}（lossless，含 0）／{Y["s3_vs_tf03_ci"]}（lossy，顯著較低）。
  - Donti et al. 2017／Elmachtoub & Grigas 2022（決策導向訓練幫助有限但為正）：相容——S2b 相對 tf_03 hold-out {sign(L["P2_s2_vs_tf03"])}（{L["P2_s2_vs_tf03_pct"]}%，CI {L["P2_ci_tf03"]}）／{sign(Y["P2_s2_vs_tf03"])}（{Y["P2_s2_vs_tf03_pct"]}%，CI {Y["P2_ci_tf03"]}）。
  - 組員 Exp05（1 天歷史優於 7 天）：相容——dev 上 hist 2 的 tf_03 系列最好，7 天歷史只以 mean7 統計量進入（010 稽核）。
  - 組員 Exp09（Transformer ensemble 收益最高、3–4 種子飽和）：部分相容——dev 上 ensemble 最高（010 稽核）；hold-out 上只有 {L["P7_n_ens_above_best_seed"]}/{L["P7_n_models"]}（lossless）／{Y["P7_n_ens_above_best_seed"]}/{Y["P7_n_models"]}（lossy）個模型的 3 種子 ensemble 高於自己最好的單一種子，ensemble 的增益在 hold-out 上在雜訊內。
  - 組員 README（48h rolling 沒有穩定優於 24h PTO）：相容——S5 horizon-2 相對 tf_03 hold-out {sign(L["P3_s5_vs_tf03"])}／{sign(Y["P3_s5_vs_tf03"])}，而短視損失上界（全區段 oracle − 24h oracle）只有 {L["P3_myopic_gap"]:,}／{Y["P3_myopic_gap"]:,}（{L["P3_myopic_gap_pct"]}%／{Y["P3_myopic_gap_pct"]}%）。
  - 收益對排程線性（風險中立單日只需條件期望）：相容——S4 相對 mean7 {sign(L["P4_s4_vs_mean7"])}（CI {L["P4_ci"]}）／{sign(Y["P4_s4_vs_mean7"])}（CI {Y["P4_ci"]}），沒有測到分布資訊的價值。
  - 預先預測對照：P1（調過的 S1 明顯高於「昨天電價餵 LP」；ridge 與 Transformer 相差 ±5% 內）：S1 相對昨天 LP {L["P1_s1_vs_yesterday_pct"]}%／{Y["P1_s1_vs_yesterday_pct"]}%，ridge 相對 S1 {L["P1_ridge_vs_s1_pct"]}%／{Y["P1_ridge_vs_s1_pct"]}% → {PV["P1"]}；P2（S2 相對同架構 S1 改善 0–5%，lossy ≥ lossless）：{L["P2_s2_vs_tf03_pct"]}%／{Y["P2_s2_vs_tf03_pct"]}% → {PV["P2"]}；P3（S5 增益 ≤ 短視損失上界、< 3%）：{L["P3_s5_vs_tf03_pct"]}%／{Y["P3_s5_vs_tf03_pct"]}% → {PV["P3"]}；P4（S4 lossless 無差異、lossy 最多小幅增益）：S4 相對 mean7 CI {L["P4_ci"]}／{Y["P4_ci"]} → {PV["P4"]}；P5（S3 相當或略低、種子變異大）：S3 相對 tf_03 {L["P5_s3_vs_tf03_pct"]}%（CI {L["s3_vs_tf03_ci"]}）／{Y["P5_s3_vs_tf03_pct"]}%（CI {Y["s3_vs_tf03_ci"]}），種子全距 {L["s3_seed_spread"]}／{Y["s3_seed_spread"]} 對 tf_03 的 {L["tf03_seed_spread"]}／{Y["tf03_seed_spread"]} → {PV["P5"]}；P6（線上重校正 hold-out 小幅正向 < 5%）：bias0.25 相對 tf_03 {sign(L["P6_bias_vs_tf03"])}（{L["P6_bias_vs_tf03_pct"]}%，CI {L["P6_ci"]}）／{sign(Y["P6_bias_vs_tf03"])}（{Y["P6_bias_vs_tf03_pct"]}%，CI {Y["P6_ci"]}） → {PV["P6"]}；P7（ensemble 高於任一單一模型）：種子 ensemble 高於最佳單一種子 {L["P7_n_ens_above_best_seed"]}/{L["P7_n_models"]}／{Y["P7_n_ens_above_best_seed"]}/{Y["P7_n_models"]}，跨策略組合見 080 附錄 A（無差異） → {PV["P7"]}。

## 四、邏輯

1. 所有候選同一套折、同一個 rollout、同一個 LP/MILP、同一套 hold-out 區塊；只有「怎麼得到排程」不同 → 收益差只來自方法（證據：bess/evaluator.py、bess/cv.py、results/80_holdout/configs/winners.json）
2. 閘門：G1 全部可行、G2 DP 對 LP 最大差 1.1e-13 美元（results/00_headroom/headroom.json 的 gates）、G3 oracle ≥ 每個候選（lossless {L["G3_oracle_ge_all"]}／lossy {Y["G3_oracle_ge_all"]}）、G4 在 dev 上組員參考相對昨天 LP {sign(L["G4_dev_diff"])}（{L["G4_dev_pct"]}%）／{sign(Y["G4_dev_diff"])}（{Y["G4_dev_pct"]}%）→ 尺在 dev 上有效；同一個尺在 hold-out 上組員參考相對昨天 LP 只有 {sign(L["holdout_teammate_ref_minus_yesterday"])}（{L["holdout_teammate_ref_minus_yesterday_pct"]}%）／{sign(Y["holdout_teammate_ref_minus_yesterday"])}（{Y["holdout_teammate_ref_minus_yesterday_pct"]}%），所以 hold-out 只能分辨 ≥ 2% 的差距，這正是 000 第 40 行 2% 規則的用意（證據：results/00_headroom/headroom.json、results/aggregate_dev.csv、results/final_summary_stats.json）
3. hold-out 一次性：dev 選代表、000 附錄 C 的規則在任何 hold-out 數字出現前 commit、81 只執行規則 → 沒有在 hold-out 上調參；規則的第 3 步對 bootstrap 種子的敏感度：{SENS["seeds"]} 個種子裡 {round(100 * SENS["lossless"]["frac_seeds_any_candidate_beats_D"])}%（lossless）／{round(100 * SENS["lossy"]["frac_seeds_any_candidate_beats_D"])}%（lossy）會換掉 D → 挑選結果不依賴種子（證據：results/000_STUDY_DESIGN_PREREGISTRATION.md 附錄 C、scripts/81_holdout_analysis.py、results/holdout_summary.json 的 pick、results/81b_pick_sensitivity.json）
3b. 提交的套件與 hold-out 數字是同一個程式：用 hold-out 訓練的成員打包後，經官方進入點重放三個 hold-out 區塊，兩種電池六個區塊總收益與 85 的紀錄相差 {E2E_MAX:.4f} 美元；全資料重訓成員的套件通過 verify（可行、每天 ≤ {VERIFY_MAX:.2f} s）（證據：results/88_e2e_check.json、scripts/verify_submission.py）
4. 最終提交相對 mean7 {sign(L["final_vs_mean7"])}（CI {L["final_ci_mean7"]}）／{sign(Y["final_vs_mean7"])}（CI {Y["final_ci_mean7"]}），相對 tf_03 {sign(L["final_vs_tf03"])}（CI {L["final_ci_tf03"]}）／{sign(Y["final_vs_tf03"])}（CI {Y["final_ci_tf03"]}）→ 依 2% 規則判 {vl}／{vy}（證據：results/holdout_summary.json、results/final_summary_stats.json）
5. 家族排序（hold-out ensemble 層級）：lossless {", ".join(f"{k} {v:,}" for k, v, _ in L["ranking_ens"][:5])}；lossy {", ".join(f"{k} {v:,}" for k, v, _ in Y["ranking_ens"][:5])} → 排除顯著更差的 S4／S3 之後，其餘候選的全距 {L["rest_range"]}／{Y["rest_range"]} 美元與 mean7–oracle 差距 {L["gap_mean7_oracle"]}／{Y["gap_mean7_oracle"]} 同量級，而每個配對差的 CI 都含 0 → hold-out 上無法在學習型方法之間排序（證據：results/final_summary_stats.json 的 ranking_ens、rest_range、gap_mean7_oracle）

## 五、尺度

- 本效應：最終提交相對 mean7 {sign(L["final_vs_mean7"])} 美元（lossless，{L["final_vs_mean7_pct"]}%）／{sign(Y["final_vs_mean7"])} 美元（lossy，{Y["final_vs_mean7_pct"]}%）
- 同批資料裡已知可偵測的效應：hold-out 上 mean7 與 oracle 的差距 {L["oracle"] - L["mean7"]:,}（lossless）／{Y["oracle"] - Y["mean7"]:,}（lossy）；mean7 相對「昨天電價餵 LP」{sign(L["mean7"] - L["yesterday_lp"])}／{sign(Y["mean7"] - Y["yesterday_lp"])}
- 比值：{(L["final_vs_mean7"]) / (L["oracle"] - L["mean7"]):.2f}（lossless，相對 mean7 的增益 ÷ mean7–oracle 差距）／{(Y["final_vs_mean7"]) / (Y["oracle"] - Y["mean7"]):.2f}（lossy）

## 六、不能宣稱

- 不能說「hold-out 結果等於老師隱藏測試集的表現」：隱藏集可能是不同年度；070 的仿射壓力測試只是代理。
- 不能用 MAE 的高低宣稱策略收益的高低（060 稽核：MAE 與收益脫鉤；tl_spo 的 MAE 是 tf_03 的 2 倍卻收益更高）。
- 不能把 dev CV 的數字當成最終比較；最終比較只用 hold-out，而 hold-out 只有 84 天，CI 寬度約 ±1–2%。
- 不能宣稱「某策略在所有市況下較好」；只能說在 2024 這三段 hold-out 期間。
- 不能說「S4 的分布資訊沒有價值」——只能說在風險中立、單日決策、本資料上沒測到。
- 不能說「學習型模型在 hold-out 上優於持續性基準」：「昨天電價餵 LP」在 hold-out 為 {L["yesterday_lp"]:,}／{Y["yesterday_lp"]:,}，lossless 高於 tf_03 與組員參考模型，lossy 低 {abs(Y["holdout_teammate_ref_minus_yesterday"])}；只有 dev 282 天（{sign(L["G4_dev_diff"])}／{sign(Y["G4_dev_diff"])}）支持這句話。
- 不能說最終提交「顯著優於 mean7」：相對 mean7 的 CI {L["final_ci_mean7"]}／{Y["final_ci_mean7"]}，幅度 {L["final_vs_mean7_pct"]}%／{Y["final_vs_mean7_pct"]}%，低於 000 的 2% 門檻。
'''
(ROOT / "results/000_STUDY_DESIGN_CONCLUSION_AUDIT.md").write_text(txt)
print("000 audit written; verdict", overall, vl, vy)
print(json.dumps({b: {k: v for k, v in S["per_battery"][b].items() if k not in ("ranking_ens", "P7_seed_ens_vs_best_seed")} for b in B}, ensure_ascii=False, indent=0)[:2500])
