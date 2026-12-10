"""Machine-learning forecast of monthly claims paid, and the implied claims ratio."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analysis as A
import forecasting as F
from common import AMBER, GREEN, GREY, RED, dataset_sidebar, dept_picker, ml_claims, ml_premium, algo, model_name, note

st.set_page_config(page_title="Claims Forecast Models", page_icon="🧮", layout="wide")
st.sidebar.title("🧮 Claims Forecast Models")
ds = dataset_sidebar()
dept = dept_picker()
name = dept.title()

y, bt, fc = ml_claims(ds, dept)
yp, _, pfc = ml_premium(ds, dept)
lb = F.leaderboard(bt)
best = str(fc["model"].iloc[0])
wape = float(lb.loc[best, "WAPE %"])
k7 = F.window_total_error(bt, 7)
k12 = F.window_total_error(bt, 12)

st.title(f"{name} - claims paid forecast ({algo(fc)})")
st.caption(f"Monthly claims paid (amount + survey fees, by payment date) from Jan 2016 to {ds.claims_cut:%b %Y}; forecast to "
           f"{fc.index[-1]:%b %Y} with {model_name(fc)}, the most accurate of seven models in a rolling backtest. BDT crore.")
if wape > 60 or not np.isfinite(wape):
    st.warning(f"Claims are lumpy: even the best model misses single months by about {min(wape, 999):.0f}%. Use the totals over several "
               f"months (error about {k7.get(best, np.nan):.0f}% for 7-month totals) and the range, not individual months.")

yr = ds.claims_cut.year
rest = fc[fc.index.year == yr]
nxt = fc[fc.index.year == yr + 1]
ytd = y[y.index.year == yr].sum()
prev = y[y.index.year == yr - 1].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Rest of {yr} ({rest.index[0]:%b}-Dec)" if len(rest) else f"{yr}", f"{rest.forecast.sum():,.1f} Cr",
          f"range {rest.low.sum():,.0f} - {rest.high.sum():,.0f}", delta_color="off")
c2.metric(f"Full-year {yr} claims estimate", f"{ytd + rest.forecast.sum():,.1f} Cr", f"{A.fmt_pct(A.pct(ytd + rest.forecast.sum(), prev))} vs {yr - 1}",
          delta_color="inverse")
c3.metric(f"Full-year {yr + 1} claims forecast", f"{nxt.forecast.sum():,.1f} Cr" if len(nxt) == 12 else "n/a",
          f"range {nxt.low.sum():,.0f} - {nxt.high.sum():,.0f}" if len(nxt) == 12 else None, delta_color="off")
c4.metric("Backtest accuracy, 7-month totals", f"{100 - k7.get(best, np.nan):.0f}%", f"monthly error ~{min(wape, 999):.0f}%", delta_color="off")

tab1, tab2, tab3 = st.tabs(["Forecast & claims ratio", "Model comparison", "About claims forecasting"])

with tab1:
    fig = go.Figure()
    hist = y[y.index >= y.index[-1] - pd.DateOffset(months=47)]
    fig.add_scatter(x=hist.index, y=hist.values, name="Actual claims paid", mode="lines+markers", line=dict(color=RED, width=2.2))
    fig.add_scatter(x=list(fc.index) + list(fc.index[::-1]), y=list(fc.high) + list(fc.low[::-1]), fill="toself",
                    fillcolor="rgba(200,85,61,0.15)", line=dict(width=0), name=f"{algo(fc)} 80% range", hoverinfo="skip")
    fig.add_scatter(x=[y.index[-1]] + list(fc.index), y=[y.iloc[-1]] + list(fc.forecast), name=f"{algo(fc)} forecast", mode="lines+markers",
                    line=dict(color=AMBER, width=2.5, dash="dash"))
    fig.update_layout(height=400, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10), yaxis_title="BDT Cr",
                      hovermode="x unified", legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    yy = pd.concat([y, fc.forecast]).groupby(lambda d: d.year).sum()
    pp = pd.concat([yp, pfc.forecast]).groupby(lambda d: d.year).sum()
    t = pd.DataFrame({"Claims paid": yy, "Premium received": pp}).dropna()
    t = t[t.index >= 2021]
    t["Claims ratio"] = t["Claims paid"] / t["Premium received"]
    t["Basis"] = ["actual" if i < yr else ("actual + forecast" if i == yr else "forecast") for i in t.index]
    st.subheader("Yearly claims ratio, actual and forecast")
    f2 = go.Figure()
    f2.add_bar(x=t.index.astype(str), y=t["Premium received"], name="Premium", marker_color=GREEN)
    f2.add_bar(x=t.index.astype(str), y=t["Claims paid"], name="Claims", marker_color=RED)
    f2.add_scatter(x=t.index.astype(str), y=t["Claims ratio"] * 100, name="Claims ratio %", yaxis="y2", mode="lines+markers+text",
                   text=(t["Claims ratio"] * 100).round(1).astype(str) + "%", textposition="top center", line=dict(color=AMBER, width=2.5))
    f2.update_layout(barmode="group", height=380, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10),
                     yaxis=dict(title="BDT Cr"), yaxis2=dict(title="%", overlaying="y", side="right", rangemode="tozero"),
                     legend=dict(orientation="h", y=1.08))
    st.plotly_chart(f2, width="stretch")
    show = pd.DataFrame({"Premium received": t["Premium received"].map("{:,.1f}".format),
                         "Claims paid": t["Claims paid"].map("{:,.1f}".format),
                         "Claims ratio": (t["Claims ratio"] * 100).map("{:.1f}%".format), "Basis": t.Basis}, index=t.index.astype(str))
    st.dataframe(show.T, width="stretch")
    if yr + 1 in t.index:
        note(f"The models expect {name} to pay about {t.loc[yr + 1, 'Claims paid']:.1f} Cr of claims in {yr + 1} against "
             f"{t.loc[yr + 1, 'Premium received']:.1f} Cr of premium, a claims ratio of about {t.loc[yr + 1, 'Claims ratio']:.0%} "
             f"(history {t.loc[t.Basis == 'actual', 'Claims ratio'].min():.0%}-{t.loc[t.Basis == 'actual', 'Claims ratio'].max():.0%}). "
             f"The claims figure carries a wide range ({nxt.low.sum():.0f}-{nxt.high.sum():.0f} Cr): one large loss can move it a lot.")
    out = fc.copy()
    out.index = out.index.strftime("%b %Y")
    st.download_button("Download claims forecast (CSV)", out.round(3).to_csv().encode(), f"claims_forecast_{dept}.csv", "text/csv")

with tab2:
    lbs = lb.copy()
    lbs["7-month total error %"] = k7.reindex(lbs.index)
    lbs["12-month total error %"] = k12.reindex(lbs.index)
    lbs.index = [F.MODELS[i] for i in lbs.index]
    st.dataframe(lbs.rename(columns={"WAPE %": "Monthly error % (WAPE)", "MAE (Cr)": "MAE (Cr)"}).round(1), width="stretch")
    st.caption("Each model forecast up to 15 months ahead from every month since Dec 2023 using only earlier data, and was scored against "
               "the claims actually paid. Lower is better. Totals over several months are much more predictable than single months.")
    h = st.radio("Forecast made this many months ahead", [1, 3, 6], horizontal=True)
    b = bt[(bt.model == best) & (bt.h == h)].sort_values("month")
    f3 = go.Figure()
    f3.add_scatter(x=b.month, y=b.actual, name="Actual", line=dict(color=RED, width=2.2))
    f3.add_scatter(x=b.month, y=b.forecast, name=f"Forecast made {h} month(s) earlier", line=dict(color=AMBER, dash="dash", width=2.2))
    f3.update_layout(height=320, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10), yaxis_title="BDT Cr",
                     legend=dict(orientation="h", y=1.1), hovermode="x unified")
    st.plotly_chart(f3, width="stretch")
    note(f"{F.MODELS[best]} is the most accurate here with a monthly error of about {min(wape, 999):.0f}%, and about "
         f"{k7.get(best, np.nan):.0f}% on 7-month totals. The monthly line shows why: the models catch the general level and "
         f"seasonality, but not the timing of large single claims.")

with tab3:
    st.markdown("""
**What is being forecast.** The total claims paid each month for the business line (amount paid + survey fees, by payment date).
It is the claims side of the Premium vs Claims analysis, so the claims ratio can be projected forward, not just reported.

**Why it is harder than premium.** Premium follows renewal calendars. Claims follow losses, which arrive irregularly, plus
settlement delays. A single large claim (a ship, a factory fire) can be bigger than a normal quarter. That is why the app shows
totals and ranges, and judges models on multi-month totals.

**Models.** The same seven as for premium: seasonal naive, a growth-rate baseline, Holt-Winters (ETS), SARIMA, Ridge regression
and an MLP neural network on lag and seasonality features, and an ensemble. History from 2016 is used, because claims need more
history than premium to show a stable pattern.

**Limits.** Paid claims only: outstanding (reported but unpaid) claims and IBNR are not in the register, so this is a cash
forecast, not a reserving or loss-ratio estimate in the actuarial sense.
""")
