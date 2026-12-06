"""Data loading, block/fold definitions, evaluator-compatible observations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
COLS = ["month", "day_of_month", "day_of_week", "hour",
        "da_net_load_forecast_mw", "realized_net_load_mw", "da_price_usd_per_mwh"]

N_HIST = 7            # evaluator supplies 7 preceding days
BLOCK_LEN = 28
HOLDOUT_BLOCKS = (3, 7, 11)


@dataclass
class Market:
    """All days in order: index 0..6 are the initial history, 7.. are trading days."""
    month: np.ndarray
    dom: np.ndarray
    dow: np.ndarray
    fc: np.ndarray       # (N,24) day-ahead net-load forecast
    load: np.ndarray     # (N,24) realized net load
    price: np.ndarray    # (N,24) realized DA price

    @property
    def n_days(self):
        return len(self.month) - N_HIST

    def obs(self, i, s0, days_remaining):
        """Nine official inputs for trading day i (0-based within trading days)."""
        k = i + N_HIST
        past = slice(k - 7, k)
        return dict(month=int(self.month[k]), day=int(self.dom[k]), weekday=int(self.dow[k]),
                    initial_energy=float(s0), days_remaining=int(days_remaining),
                    net_load_forecast=self.fc[k].reshape(24, 1).copy(),
                    past_net_load_forecasts=self.fc[past][::-1].T.copy(),
                    past_realized_net_load=self.load[past][::-1].T.copy(),
                    past_realized_da_prices=self.price[past][::-1].T.copy())

    def trading_prices(self):
        return self.price[N_HIST:]


def _frame_to_arrays(df):
    v = df.to_numpy(float)
    n = len(df) // 24
    assert len(df) % 24 == 0 and np.array_equal(v[:, 3].reshape(n, 24)[0], np.arange(1, 25))
    return (v[::24, 0].astype(int), v[::24, 1].astype(int), v[::24, 2].astype(int),
            v[:, 4].reshape(n, 24), v[:, 5].reshape(n, 24), v[:, 6].reshape(n, 24))


def load_market(data_dir=DATA) -> Market:
    import pandas as pd
    tr = pd.read_csv(Path(data_dir) / "training_data.csv")
    hi = pd.read_csv(Path(data_dir) / "initial_history.csv")
    for f in (tr, hi):
        if "da_price_used_per_mwh" in f.columns:
            f.rename(columns={"da_price_used_per_mwh": COLS[-1]}, inplace=True)
        assert list(f.columns) == COLS, f.columns
    parts = [_frame_to_arrays(hi), _frame_to_arrays(tr)]
    arrs = [np.concatenate([p[j] for p in parts]) for j in range(6)]
    assert len(parts[0][0]) == N_HIST
    return Market(*arrs)


# ----------------------------------------------------------------------------- blocks
def blocks(n_days=366):
    """Contiguous blocks of trading-day indices (0-based). Last block absorbs the tail."""
    nb = n_days // BLOCK_LEN
    out = []
    for b in range(nb):
        end = n_days if b == nb - 1 else (b + 1) * BLOCK_LEN
        out.append(np.arange(b * BLOCK_LEN, end))
    return out


def split(n_days=366):
    """Return dict(dev_blocks, holdout_blocks) as lists of index arrays."""
    bl = blocks(n_days)
    dev = [b for i, b in enumerate(bl) if i not in HOLDOUT_BLOCKS]
    hold = [b for i, b in enumerate(bl) if i in HOLDOUT_BLOCKS]
    return {"dev_blocks": dev, "holdout_blocks": hold,
            "dev_days": np.concatenate(dev), "holdout_days": np.concatenate(hold)}


def cv_folds(n_days=366):
    """Leave-one-dev-block-out folds: list of (train_days, test_block)."""
    sp = split(n_days)
    folds = []
    for i, test in enumerate(sp["dev_blocks"]):
        train = np.concatenate([b for j, b in enumerate(sp["dev_blocks"]) if j != i])
        folds.append((train, test))
    return folds


# ----------------------------------------------------------------------------- calendar
def us_holiday(month, day, weekday):
    """Fixed-date and weekday-rule US holidays derivable from (month, day, Sunday=1 weekday)."""
    if (month, day) in {(1, 1), (7, 4), (12, 25), (11, 11), (6, 19)}:
        return 1.0
    if month == 1 and weekday == 2 and 15 <= day <= 21:      # MLK: 3rd Monday Jan
        return 1.0
    if month == 2 and weekday == 2 and 15 <= day <= 21:      # Presidents: 3rd Monday Feb
        return 1.0
    if month == 5 and weekday == 2 and day >= 25:            # Memorial: last Monday May
        return 1.0
    if month == 9 and weekday == 2 and day <= 7:             # Labor: 1st Monday Sep
        return 1.0
    if month == 11 and weekday == 5 and 22 <= day <= 28:     # Thanksgiving: 4th Thursday
        return 1.0
    return 0.0
