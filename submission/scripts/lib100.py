"""Shared helpers for the 100 (phase 3) CPU wrappers: the incumbent blends' out-of-fold forecasts, day lookup, custom-scheduler rollouts."""
from __future__ import annotations
import importlib.util, json, re, glob
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
B = ("lossless", "lossy")
SV = {"0": (0,), "1": (1,), "ens": (0, 1)}
WEEKEND = (1, 7)


def h90():
    spec = importlib.util.spec_from_file_location("h90", ROOT / "scripts/90h_combo.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def incumbent_specs():
    """The 090 shipped blends (results/final_build2.json picks) as weighted specs per battery, plus their 90r3 table names."""
    H = json.load(open(ROOT / "results/91_holdout2/holdout2.json"))["batteries"]
    E = json.load(open(ROOT / "results/91_holdout2/entrants.json"))["entrants"]
    out = {}
    for b in B:
        pick = H[b]["pick"]; ent = next(e for e in E[b] if e["name"] == pick)
        out[b] = {"name": pick, "spec": ent["spec"]}
    return out


def incumbent_fold_totals():
    """{b: {"dev_fold_i/sv": total}} from the 90r3_refine table (the numbers every control must reproduce)."""
    T = json.load(open(ROOT / "results/90r3_refine/table.json"))["table"]
    inc = incumbent_specs()
    return {b: {k: v[b] for k, v in T[inc[b]["name"].split("/", 1)[1]]["folds"].items() if b in v} for b in B}


class Blend:
    """Out-of-fold day-0 forecasts of the incumbent blend over the 282 dev days (per battery, per seed variant)."""
    def __init__(self, market, folds):
        h = h90(); mem = json.load(open(ROOT / "results/90h_combo/table.json"))["members"]
        self.oof = h.OOF(market, folds, mem); self.specs = incumbent_specs()
        self.days = self.oof.days; self.fold_of = self.oof.fold_of; self.Y = self.oof.Y; self.obs = self.oof.obs
        self.lookup = {(o["month"], o["day"]): i for i, o in enumerate(self.obs)}       # (month, day) -> row
        self.cache = {}

    def pred(self, b, sv):
        key = (b, sv)
        if key not in self.cache:
            spec = self.specs[b]["spec"]; P = np.zeros((len(self.days), 24))
            for part, w in zip(spec["parts"], spec["weights"]):
                P += w * (self.oof.pred(part["name"], b, sv) if part["type"] == "member" else self.oof.anch[part["kind"]])
            self.cache[key] = P
        return self.cache[key]

    def row(self, o):
        return self.lookup[(o["month"], o["day"])]


def tomorrow_daytype_anchor(o):
    """Mean of the revealed 7 days (24,7; col 0 = yesterday) whose weekend/weekday type equals TOMORROW's; all 7 if none."""
    pp = np.asarray(o["past_realized_da_prices"], dtype=float)
    tomorrow_we = ((o["weekday"] % 7) + 1) in WEEKEND
    wk = [((o["weekday"] - 1 - j) % 7) + 1 for j in range(1, 8)]
    same = [j for j in range(7) if (wk[j] in WEEKEND) == tomorrow_we]
    return pp[:, same].mean(1) if same else pp.mean(1)


def rollout_custom(market, days, b, day_fn):
    """Consecutive-day rollout where day_fn(o, row) -> 24 actions (already projected). Returns total, daily, max_day_s."""
    from bess.evaluator import run_rollout
    r = run_rollout(lambda **o: day_fn(o), market, days, b)
    return {"total": float(r["total_revenue"]), "daily": [float(x) for x in r["daily_revenue"]], "max_day_s": float(r["max_day_s"])}


def write_table(out_dir, table, gates, extra=None):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rec = {"table": table, "gates": gates, **(extra or {})}
    (out_dir / "table.json").write_text(json.dumps(rec, indent=1))
    if all(bool(v) for v in gates.values()):
        (out_dir / "DONE").write_text("ok\n")
    return rec
