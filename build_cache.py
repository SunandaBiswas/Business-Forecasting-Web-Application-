"""Pre-compute backtests and 14-month forecasts for the bundled series so the app opens instantly.
Run again whenever data/monthly_by_dept.csv changes:  python build_cache.py"""
import time

import pandas as pd

import forecasting as F

CUT = pd.Timestamp("2026-10-01")          # keep in step with DEFAULT_CUT in common.py
m = pd.read_csv("data/monthly_by_dept.csv", parse_dates=["month"])
m = m[m.month <= CUT]
t = m.pivot(index="month", columns="dept", values="premium_cr").fillna(0).asfreq("MS", fill_value=0)
t.insert(0, "ALL BUSINESS", t.sum(axis=1))
bts, fcs = [], []
for name in t.columns:
    t0 = time.time()
    bt = F.backtest(t[name])
    lb = F.leaderboard(bt)
    best = F.best_model(lb)
    fc = F.forecast_with_band(t[name], best, 14, bt)
    fc.insert(0, "model", best)
    fc.insert(0, "series", name)
    bts.append(bt.assign(series=name))
    fcs.append(fc.reset_index(names="month"))
    print(f"{name:13s} best={best:10s} WAPE={lb['WAPE %'].iloc[0]:6.1f}  2m={lb['Next-2-month total error %'].iloc[0]:5.1f}  {time.time() - t0:.0f}s")
pd.concat(bts).to_csv("data/backtest_cache.csv.gz", index=False)
pd.concat(fcs).to_csv("data/forecast_cache.csv", index=False)
