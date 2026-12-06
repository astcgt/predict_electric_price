"""Official evaluator entrypoint (schedule_lossless). Delegates to bess.deploy (CPU, offline, no hidden files)."""
import sys
from pathlib import Path
_here = str(Path(__file__).resolve().parent)
if _here not in sys.path:
    sys.path.insert(0, _here)
from bess.deploy import schedule as _schedule


def schedule_lossless(month, day, weekday, initial_energy, days_remaining, net_load_forecast,
             past_net_load_forecasts, past_realized_net_load, past_realized_da_prices):
    return _schedule("lossless", month, day, weekday, initial_energy, days_remaining, net_load_forecast,
                     past_net_load_forecasts, past_realized_net_load, past_realized_da_prices)
