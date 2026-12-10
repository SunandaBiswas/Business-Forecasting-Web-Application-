"""Monthly premium forecasting engine (GDIPLC).

Models compared by rolling-origin backtest:
  snaive       - same month last year
  growth_rpt   - report-STYLE baseline: mid-point of two growth-adjusted 'same month'
                 projections (1 and 2 years back), growth measured on trailing 12 months.
                 (The workbook builds New and Existing separately, so numbers differ slightly.)
  ets          - Holt-Winters exponential smoothing (damped trend, additive seasonality)
  sarima       - seasonal ARIMA (0,1,1)(0,1,1,12)
  ridge        - ridge regression on lag / seasonal features (recursive multi-step)
  mlp          - small neural net (MLP) on the same features, averaged over seeds
  ensemble     - mean of ets, ridge and mlp
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

MODELS = {
    "snaive": "Seasonal naive (same month last year)",
    "growth_rpt": "Growth-rate (report style)",
    "ets": "Holt-Winters (ETS)",
    "sarima": "SARIMA",
    "ridge": "Ridge regression on lags",
    "mlp": "MLP neural network",
    "ensemble": "Ensemble (ETS + Ridge + MLP)",
}
MIN_TRAIN = 36          # months needed before the first backtest origin
BT_HORIZON = 14         # backtest horizons 1..14 (Nov 2026 -> Dec 2027 from an Oct 2026 cut-off)
N_BANDS = 7             # horizons are pooled in pairs (1-2, 3-4, ... 13-14) for stable interval estimates


# ----------------------------------------------------------------------------- data
def monthly_series(df: pd.DataFrame, date_col: str, value_col: str, scale: float = 1.0) -> pd.Series:
    """Aggregate any transaction/monthly table to a complete monthly series (month start)."""
    d = df[[date_col, value_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce").fillna(0.0)
    d = d.dropna(subset=[date_col])
    s = d.groupby(d[date_col].dt.to_period("M").dt.to_timestamp())[value_col].sum() / scale
    s = s.asfreq("MS", fill_value=0.0)
    s.name = "value"
    return s


def last_complete_month(df: pd.DataFrame, date_col: str) -> pd.Timestamp:
    """Last month whose data reaches month end (the final month is dropped when partial)."""
    dmax = pd.to_datetime(df[date_col], errors="coerce").max()
    month = dmax.to_period("M").to_timestamp()
    return month if dmax >= month + pd.offsets.MonthEnd(0) else month - pd.offsets.MonthBegin(1)


# ------------------------------------------------------------------------ forecasters
def _fut_index(y: pd.Series, h: int) -> pd.DatetimeIndex:
    return pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")


def f_snaive(y: pd.Series, h: int) -> np.ndarray:
    v = y.values
    return np.array([v[len(v) - 12 + (i % 12)] for i in range(h)])


def f_growth(y: pd.Series, h: int) -> np.ndarray:
    """Report-style: mid-point of (value 12m ago x growth vs 1y back) and (value 24m ago x growth vs 2y back).
    Growth = trailing-12-month total vs the same 12 months one / two years earlier."""
    v = y.values
    n = len(v)
    ttm = v[-12:].sum()
    g1 = ttm / max(v[-24:-12].sum(), 1e-9) - 1 if n >= 24 else 0.0
    g2 = ttm / max(v[-36:-24].sum(), 1e-9) - 1 if n >= 36 else g1
    g1, g2 = np.clip(g1, -0.5, 1.0), np.clip(g2, -0.5, 1.5)   # same spirit as the report's capped growth
    out = []
    ext = list(v)
    for i in range(h):
        t = n + i
        # growth is applied once, to ACTUAL bases only; a base that is itself a forecast already carries it
        a = ext[t - 12] * (1 + g1) if t - 12 < n else ext[t - 12]
        b = (ext[t - 24] * (1 + g2) if t - 24 < n else ext[t - 24]) if t - 24 >= 0 else a
        out.append((a + b) / 2)
        ext.append(out[-1])
    return np.array(out)


def f_ets(y: pd.Series, h: int) -> np.ndarray:
    m = ExponentialSmoothing(y.values + 1.0, trend="add", damped_trend=True, seasonal="add",
                             seasonal_periods=12, initialization_method="estimated").fit(optimized=True)
    return m.forecast(h) - 1.0


def f_sarima(y: pd.Series, h: int) -> np.ndarray:
    ly = np.log1p(y.values)
    m = SARIMAX(ly, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), enforce_stationarity=False,
                enforce_invertibility=False).fit(disp=False, maxiter=60)
    return np.expm1(m.forecast(h))


def _feat(hist: list[float], t_idx: int, month: int) -> list[float]:
    h = np.log1p(np.maximum(hist, 0))
    return [h[-1], h[-2], h[-3], h[-12], h[-3:].mean(), h[-12:].mean(),
            np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12), t_idx / 12.0]


def _design(y: pd.Series):
    v = y.values.tolist()
    X, T = [], []
    for t in range(12, len(v)):
        X.append(_feat(v[:t], t, y.index[t].month))
        T.append(np.log1p(max(v[t], 0)))
    return np.array(X), np.array(T)


def _recursive(predict, y: pd.Series, h: int, bounds=None) -> np.ndarray:
    hist = y.values.tolist()
    idx = _fut_index(y, h)
    out = []
    for i in range(h):
        x = np.array([_feat(hist, len(hist), idx[i].month)])
        lp = float(predict(x)[0])
        if bounds is not None:                      # keep recursive forecasts inside the observed range
            lp = float(np.clip(lp, bounds[0], bounds[1]))
        p = max(float(np.expm1(lp)), 0.0)
        out.append(p)
        hist.append(p)
    return np.array(out)


def f_ridge(y: pd.Series, h: int) -> np.ndarray:
    X, T = _design(y)
    sc = StandardScaler().fit(X)
    m = Ridge(alpha=3.0).fit(sc.transform(X), T)
    return _recursive(lambda x: m.predict(sc.transform(x)), y, h, (T.min() - 0.2, T.max() + 0.2))


def f_mlp(y: pd.Series, h: int) -> np.ndarray:
    X, T = _design(y)
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    ms = [MLPRegressor(hidden_layer_sizes=(16,), alpha=1.0, max_iter=800, learning_rate_init=0.01,
                       random_state=s).fit(Xs, T) for s in range(3)]
    return _recursive(lambda x: np.mean([m.predict(sc.transform(x)) for m in ms], axis=0), y, h, (T.min() - 0.2, T.max() + 0.2))


def f_ensemble(y: pd.Series, h: int) -> np.ndarray:
    return (f_ets(y, h) + f_ridge(y, h) + f_mlp(y, h)) / 3


FUNCS = {"snaive": f_snaive, "growth_rpt": f_growth, "ets": f_ets, "sarima": f_sarima,
         "ridge": f_ridge, "mlp": f_mlp, "ensemble": f_ensemble}


def forecast(y: pd.Series, model: str, h: int) -> pd.Series:
    try:
        vals = FUNCS[model](y, h)
    except Exception:                       # never let one model break the app
        vals = f_snaive(y, h)
    return pd.Series(np.maximum(vals, 0.0), index=_fut_index(y, h), name=model)


# ----------------------------------------------------------------------------- backtest
def backtest(y: pd.Series, models: list[str] | None = None, horizon: int = BT_HORIZON,
             first_origin: pd.Timestamp | None = None) -> pd.DataFrame:
    """Rolling-origin backtest. Returns long table: model, origin, h, target month, actual, forecast.
    first_origin limits the test to forecasts made from that month on (keeps long series fast)."""
    models = models or list(FUNCS)
    rows = []
    n = len(y)
    o0 = MIN_TRAIN if first_origin is None else max(MIN_TRAIN, int((y.index <= first_origin).sum()))
    for o in range(o0, n - 1):
        hh = min(horizon, n - o)
        train = y.iloc[:o]
        for m in models:
            f = forecast(train, m, hh)
            for k in range(hh):
                rows.append((m, train.index[-1], k + 1, f.index[k], float(y.iloc[o + k]), float(f.iloc[k])))
    return pd.DataFrame(rows, columns=["model", "origin", "h", "month", "actual", "forecast"])


def leaderboard(bt: pd.DataFrame) -> pd.DataFrame:
    g = bt.assign(err=bt.forecast - bt.actual, ae=(bt.forecast - bt.actual).abs())
    out = g.groupby("model").apply(lambda d: pd.Series({
        "WAPE %": 100 * d.ae.sum() / max(d.actual.sum(), 1e-9),
        "MAE (Cr)": d.ae.mean(),
        "Bias %": 100 * d.err.sum() / max(d.actual.sum(), 1e-9),
        "Backtest points": len(d)}), include_groups=False)
    # 2-month-ahead window sums are what the report cares about (e.g. Nov-Dec): error of 2-month totals
    w = bt[bt.h <= 2].groupby(["model", "origin"]).agg(a=("actual", "sum"), f=("forecast", "sum")).reset_index()
    w["ae"] = (w.f - w.a).abs()
    gw = w.groupby("model")
    out["Next-2-month total error %"] = 100 * gw.ae.sum() / gw.a.sum().clip(lower=1e-9)
    return out.sort_values("WAPE %").round(2)


def interval_factors(bt: pd.DataFrame, model: str, lo: float = 0.10, hi: float = 0.90):
    """Multiplicative 80% band from backtest relative errors, by horizon (pooled pairs for stability)."""
    d = bt[bt.model == model].copy()
    d["rel"] = d.actual / d.forecast.clip(lower=1e-9)
    d["hb"] = ((d.h - 1) // 2) + 1          # 1-2, 3-4, ... 13-14
    q = d.groupby("hb").rel.quantile([lo, hi]).unstack()
    lo_f = q[lo].reindex(range(1, N_BANDS + 1)).ffill().fillna(1.0)
    hi_f = q[hi].reindex(range(1, N_BANDS + 1)).ffill().fillna(1.0)
    return lo_f, hi_f


def forecast_with_band(y: pd.Series, model: str, h: int, bt: pd.DataFrame) -> pd.DataFrame:
    f = forecast(y, model, h)
    lo_f, hi_f = interval_factors(bt, model)
    hb = np.minimum(((np.arange(1, h + 1) - 1) // 2) + 1, N_BANDS)
    # the band can never be narrower than the point forecast
    lo = f.values * np.minimum(lo_f.reindex(hb).values, 1.0)
    hi = f.values * np.maximum(hi_f.reindex(hb).values, 1.0)
    return pd.DataFrame({"forecast": f.values, "low": lo, "high": hi}, index=f.index)


def error_by_horizon(bt: pd.DataFrame, model: str) -> pd.DataFrame:
    """WAPE % and bias % by months-ahead for one model."""
    d = bt[bt.model == model]
    g = d.groupby("h")
    out = pd.DataFrame({"WAPE %": 100 * g.apply(lambda x: (x.forecast - x.actual).abs().sum(), include_groups=False)
                        / g.actual.sum().clip(lower=1e-9),
                        "Bias %": 100 * g.apply(lambda x: (x.forecast - x.actual).sum(), include_groups=False)
                        / g.actual.sum().clip(lower=1e-9),
                        "pairs": g.size()})
    return out


def window_total_error(bt: pd.DataFrame, k: int) -> pd.Series:
    """WAPE % of k-month TOTALS (forecast made at one origin for the next k months, summed), by model.
    Lumpy series (claims) are far more predictable as window totals than month by month."""
    d = bt[bt.h <= k]
    g = d.groupby(["model", "origin"]).agg(a=("actual", "sum"), f=("forecast", "sum"), n=("h", "size")).reset_index()
    g = g[g.n == k]
    g["ae"] = (g.f - g.a).abs()
    gm = g.groupby("model")
    return (100 * gm.ae.sum() / gm.a.sum().clip(lower=1e-9)).rename(f"{k}-month total error %")


def best_model(lb: pd.DataFrame) -> str:
    """Most accurate model for automatic use. The report-style growth baseline is a benchmark only: it repeats
    last year's growth rate unchanged, which is not credible beyond 12 months, so it is never auto-selected."""
    return lb.drop(index="growth_rpt", errors="ignore").index[0]
