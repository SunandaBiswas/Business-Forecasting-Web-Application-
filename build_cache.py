"""Pre-compute backtests and forecasts so the app opens instantly. Run again whenever the data changes:
    python build_cache.py            (premium and claims)
    python build_cache.py premium    (premium only)
    python build_cache.py claims     (claims only)
"""
import sys
import time
from pathlib import Path

import pandas as pd

import analysis as A
import forecasting as F
import registers as R

CUT = pd.Timestamp("2026-10-01")          # premium cut-off; keep in step with DEFAULT_CUT in common.py
CLAIMS_START = "2016-01-01"               # claims history used by the models (longer history helps lumpy claims)
FIRST_ORIGIN = pd.Timestamp("2023-12-01") # claims backtest: forecasts made from Dec 2023 on, like the premium backtest
CLAIMS_H = 15                             # Oct 2026 -> Dec 2027


def run(series: dict[str, pd.Series], h: int, first_origin=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    bts, fcs = [], []
    for name, y in series.items():
        t0 = time.time()
        bt = F.backtest(y, horizon=h, first_origin=first_origin)
        lb = F.leaderboard(bt)
        best = F.best_model(lb)
        fc = F.forecast_with_band(y, best, h, bt)
        fc.insert(0, "model", best)
        fc.insert(0, "series", name)
        bts.append(bt.assign(series=name))
        fcs.append(fc.reset_index(names="month"))
        print(f"{name:13s} best={best:10s} WAPE={lb['WAPE %'].iloc[0]:6.1f}  2m={lb['Next-2-month total error %'].iloc[0]:5.1f}  {time.time() - t0:.0f}s")
    return pd.concat(bts), pd.concat(fcs)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "premium"):
        print("Premium")
        m = pd.read_csv("data/monthly_by_dept.csv", parse_dates=["month"])
        m = m[m.month <= CUT]
        t = m.pivot(index="month", columns="dept", values="premium_cr").fillna(0).asfreq("MS", fill_value=0)
        t.insert(0, "ALL BUSINESS", t.sum(axis=1))
        bt, fc = run({c: t[c] for c in t.columns}, 14)
        bt.to_csv("data/backtest_cache.csv.gz", index=False)
        fc.to_csv("data/forecast_cache.csv", index=False)
    if what in ("all", "claims"):
        print("Claims")
        ds = R.load(Path("data"))
        ser = {d: A.claims_series(ds, d, CLAIMS_START) for d in [R.ALL] + R.DEPTS}
        bt, fc = run(ser, CLAIMS_H, FIRST_ORIGIN)
        bt.to_csv("data/claims_backtest_cache.csv.gz", index=False)
        fc.to_csv("data/claims_forecast_cache.csv", index=False)
