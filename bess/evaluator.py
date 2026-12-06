"""Faithful replay of the course evaluator + results ledger."""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from .battery import S_MAX, eta_of, transition, validate
from .data import Market, ROOT

LEDGER = ROOT / "results" / "ledger.jsonl"


def run_rollout(scheduler, market: Market, days, battery, s0=S_MAX, strict=True):
    """Call scheduler(**nine_inputs) for each consecutive day; carry SoC; score.

    Returns dict with daily arrays and totals. Infeasible output raises (strict)
    which mirrors the evaluator's -inf failure.
    """
    eta = eta_of(battery)
    days = np.asarray(days)
    assert np.all(np.diff(days) == 1), "rollout days must be consecutive"
    s = float(s0)
    rev, acts, energies, times = [], [], [], []
    for n, d in enumerate(days):
        o = market.obs(int(d), s, len(days) - n - 1)
        t0 = time.perf_counter()
        a = np.asarray(scheduler(**o), dtype=float).reshape(-1)
        times.append(time.perf_counter() - t0)
        e = validate(a, s, eta)
        p = market.price[d + 7]
        rev.append(float(-(p * a).sum()))
        acts.append(a)
        energies.append(e)
        s = float(np.clip(e[-1], 0.0, S_MAX))
    return {"days": days, "daily_revenue": np.asarray(rev), "actions": np.asarray(acts),
            "energies": np.asarray(energies), "total_revenue": float(np.sum(rev)),
            "runtime_s": float(np.sum(times)), "max_day_s": float(np.max(times)), "end_energy": s}


def append_ledger(record: dict, path=LEDGER):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in record.items()}
    rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_ledger(path=LEDGER):
    import pandas as pd
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return pd.DataFrame(rows)
