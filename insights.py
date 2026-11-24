"""Short, data-driven business insights shown under every chart. Every number is computed, none is hard-coded."""
import numpy as np
import pandas as pd

import forecasting as F

MON = {i: pd.Timestamp(2000, i, 1).strftime("%b") for i in range(1, 13)}


def _pct(a: float, b: float) -> str:
    return f"{(a / b - 1) * 100:+.0f}%" if b else "n/a"


def forecast_chart(y: pd.Series, fc: pd.DataFrame, cut: pd.Timestamp, unit: str) -> str:
    yr = cut.year
    n2 = fc.iloc[:2]
    n2_prev = y.reindex(n2.index - pd.DateOffset(years=1)).sum()
    rest = fc[fc.index.year == yr].forecast.sum()
    fy = y[y.index.year == yr].sum() + rest
    fy_prev = y[y.index.year == yr - 1].sum()
    s = (f"{n2.index[0]:%b}-{n2.index[-1]:%b %Y} is expected at {n2.forecast.sum():,.1f} {unit} "
         f"({_pct(n2.forecast.sum(), n2_prev)} vs the same months last year), "
         f"putting {yr} at about {fy:,.1f} ({_pct(fy, fy_prev)} vs {yr - 1}).")
    nxt = fc[fc.index.year == yr + 1]
    if len(nxt) == 12:
        s += f" {yr + 1} is forecast at {nxt.forecast.sum():,.1f} ({_pct(nxt.forecast.sum(), fy)} vs {yr})."
    last = fc.iloc[-1]
    s += f" Certainty falls with distance: by {fc.index[-1]:%b %Y} the 80% range is {last.low:,.0f}-{last.high:,.0f}."
    return s


def forecast_table(fc: pd.DataFrame, unit: str) -> str:
    top = fc.forecast.nlargest(3)
    share = top.sum() / fc.forecast.sum() * 100
    low = fc.forecast.idxmin()
    return (f"Collections are concentrated: {', '.join(d.strftime('%b %Y') for d in top.index)} carry {share:.0f}% of the "
            f"forecast total, while {low:%b %Y} is the lowest at {fc.forecast.min():,.1f} {unit}. Plan cash and targets by month, not by an even spread.")


def compare(ref: float, n2: pd.DataFrame, unit: str) -> str:
    f = n2.forecast.sum()
    inside = n2.low.sum() <= ref <= n2.high.sum()
    gap = (f / ref - 1) * 100
    word = "above" if gap > 0 else "below"
    return (f"The model is {abs(gap):.0f}% {word} your estimate ({f:,.1f} vs {ref:,.1f} {unit}). "
            + ("Your number sits inside the model's range, so the two views are consistent."
               if inside else "Your number is outside the model's range, so review which large policies drive the difference."))


def models(lb: pd.DataFrame, auto: str) -> str:
    best = lb.loc[auto]
    parts = [f"{F.MODELS[auto]} is the most accurate, missing by {best['WAPE %']:.0f}% a month on average"]
    if "snaive" in lb.index and auto != "snaive":
        gain = lb.loc["snaive", "WAPE %"] - best["WAPE %"]
        parts.append(f"{gain:.0f} points better than simply repeating last year")
    tail = ""
    if "growth_rpt" in lb.index and auto != "growth_rpt":
        gain = lb.loc["growth_rpt", "WAPE %"] - best["WAPE %"]
        if gain >= 0:
            parts.append(f"{gain:.0f} points better than the report-style growth-rate method")
        else:
            parts.append(f"the report-style growth-rate method scored {abs(gain):.0f} points better on past error")
            tail = (" That method simply repeats last year's growth rate, which is not credible beyond 12 months, "
                    "so it is kept as a benchmark and not used for the forecast.")
    return "; ".join(parts) + ". No model gets near zero because a few very large policies make collections lumpy." + tail


def backtest(bt: pd.DataFrame, model: str, h: int, unit: str) -> str:
    b = bt[(bt.model == model) & (bt.h == h)].sort_values("month").copy()
    bias = (b.forecast - b.actual).sum() / max(b.actual.sum(), 1e-9) * 100
    worst = b.loc[(b.forecast - b.actual).abs().idxmax()]
    prev = b.actual.shift(1)
    mv = b.dropna()
    hit = ((np.sign(b.forecast - prev) == np.sign(b.actual - prev)).iloc[1:]).mean() * 100
    lean = "over-forecasts" if bias > 1 else "under-forecasts" if bias < -1 else "is well balanced"
    return (f"Looking {h} month(s) ahead, the model {lean} ({bias:+.0f}% overall) and called the up/down direction right "
            f"{hit:.0f}% of the time. The biggest miss was {worst.month:%b %Y} ({worst.actual:,.1f} actual vs {worst.forecast:,.1f} forecast): "
            f"one-off large policies are the main source of surprise.")


def horizon(eh: pd.DataFrame) -> str:
    a, b = eh["WAPE %"].iloc[0], eh["WAPE %"].iloc[-1]
    near = eh["WAPE %"].iloc[:3].mean()
    return (f"Error is about {a:.0f}% one month ahead and {b:.0f}% at {int(eh.index[-1])} months. The first 3 months average {near:.0f}%, "
            f"so use near-term numbers for targets and long-range ones for direction and planning.")


def heatmap(y_hist: pd.Series, unit: str) -> str:
    full = y_hist[y_hist.index.year < y_hist.index[-1].year]           # complete years only
    yrs = full.groupby(full.index.year).sum()
    share = (full / full.groupby(full.index.year).transform("sum")).groupby(full.index.month).mean() * 100
    top2, bot2 = share.nlargest(2), share.nsmallest(2)
    peak = y_hist.idxmax()
    return (f"On average {MON[top2.index[0]]} and {MON[top2.index[1]]} bring in {top2.sum():.0f}% of a year's premium, while "
            f"{MON[bot2.index[0]]} and {MON[bot2.index[1]]} bring only {bot2.sum():.0f}%. The single biggest month on record is "
            f"{peak:%b %Y} at {y_hist.max():,.1f} {unit}. Cells marked * are forecasts.")


def yearly(y: pd.Series, fc: pd.DataFrame, unit: str) -> str:
    comb = pd.concat([y, fc.forecast])
    yt = comb.groupby(comb.index.year).sum()
    full = yt[[i for i in yt.index if (comb.index.year == i).sum() == 12]]
    peak = full.idxmax()
    cagr = (full.iloc[-1] / full.iloc[0]) ** (1 / (len(full) - 1)) - 1 if len(full) > 1 else np.nan
    last = full.index[-1]
    return (f"{peak} is the strongest year at {full.max():,.1f} {unit}. Across {full.index[0]}-{last} (actual plus forecast) the "
            f"average growth is {cagr * 100:+.1f}% a year; growth has been uneven, with big swings from year to year.")
