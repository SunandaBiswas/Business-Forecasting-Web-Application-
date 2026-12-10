"""GDIPLC Business Forecast - Streamlit app (premium collection forecasting)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import forecasting as F
import insights as I
from common import DEFAULT_CUT, HORIZON_DEFAULT, REF_DEFAULT, load_backtests, load_bundled

st.set_page_config(page_title="GDIPLC Business Forecast", page_icon="📈", layout="wide")

GREEN, AMBER, RED, GREY = "#0B5D3B", "#F2A900", "#C8553D", "#6B7B74"


def note(text: str) -> None:
    st.info(f"💡 **Business insight:** {text}")


@st.cache_data(show_spinner="Backtesting 7 models on this series (about 30 seconds)...")
def run_backtest(y: pd.Series) -> pd.DataFrame:
    return F.backtest(y)


def read_upload(file) -> pd.DataFrame:
    return pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)


def money(x: float, unit: str) -> str:
    return f"{x:,.1f} {unit}"


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("📈 GDIPLC Business Forecast")
src = st.sidebar.radio("Data", ["Bundled monthly premium (Jan 2021 - Oct 2026)", "Upload my own file"])
unit = "Cr"
series_name = ""
y_full: pd.Series | None = None
cut_default = DEFAULT_CUT
bundled = src.startswith("Bundled")

if bundled:
    tbl = load_bundled()
    series_name = st.sidebar.selectbox("Business line", list(tbl.columns))
    y_full = tbl[series_name][tbl.index <= DEFAULT_CUT]
    st.sidebar.caption("Premium collected by credit date, BDT crore. Data complete to 31 Oct 2026.")
else:
    up = st.sidebar.file_uploader("CSV or Excel (a date column and a value column)", type=["csv", "xlsx"])
    if up is None:
        st.title("GDIPLC Business Forecast")
        st.info("Upload a file with a date column and a premium/value column (daily, transaction-level or monthly). "
                "It is aggregated to months automatically. Need at least 4 years of history.")
        st.stop()
    raw = read_upload(up)
    cols = list(raw.columns)
    guess_d = next((c for c in cols if "date" in str(c).lower()), cols[0])
    dcol = st.sidebar.selectbox("Date column", cols, index=cols.index(guess_d))
    nums = [c for c in cols if c != dcol and pd.api.types.is_numeric_dtype(raw[c])]
    if not nums:
        st.error("No numeric column found for the value.")
        st.stop()
    vcol = st.sidebar.selectbox("Value column", nums)
    gcol = st.sidebar.selectbox("Split by (optional)", ["(none)"] + [c for c in cols if c not in (dcol, vcol)])
    if gcol != "(none)":
        pick = st.sidebar.selectbox("Series", sorted(raw[gcol].dropna().astype(str).unique()))
        raw = raw[raw[gcol].astype(str) == pick]
        series_name = pick
    else:
        series_name = str(vcol)
    div = st.sidebar.selectbox("Divide values by", [1, 1_000, 100_000, 1_000_000, 10_000_000],
                               index=0, format_func=lambda v: f"{v:,}")
    unit = st.sidebar.text_input("Unit label", "BDT")
    y_full = F.monthly_series(raw, dcol, vcol, scale=div)
    cut_default = F.last_complete_month(raw, dcol)

months_avail = list(y_full.index[y_full.index <= cut_default])
if len(months_avail) < 48:
    st.error("Need at least 48 months of history to backtest and forecast.")
    st.stop()
cut_opts = months_avail[-12:][::-1]
cut = st.sidebar.selectbox("Last actual month (forecast starts after)", cut_opts,
                           format_func=lambda d: d.strftime("%b %Y"))
horizon = st.sidebar.slider("Months to forecast", 3, 14, HORIZON_DEFAULT)
y = y_full[y_full.index <= cut]

# ----------------------------------------------------------------------------- backtest
pre = load_backtests() if (bundled and cut == DEFAULT_CUT) else None
if pre is not None and series_name in set(pre.series):
    bt = pre[pre.series == series_name].drop(columns="series")
else:
    bt = run_backtest(y)
lb = F.leaderboard(bt)
auto = F.best_model(lb)
choice = st.sidebar.selectbox("Model", ["Auto: best in backtest"] + [F.MODELS[m] for m in F.MODELS])
model = auto if choice.startswith("Auto") else next(k for k, v in F.MODELS.items() if v == choice)
st.sidebar.caption(f"Using: **{F.MODELS[model]}**")

fc = F.forecast_with_band(y, model, horizon, bt)
wape = float(lb.loc[model, "WAPE %"])

# ----------------------------------------------------------------------------- header + KPIs
st.title(f"{series_name.title()} - premium forecast")
st.caption(f"Actuals to {cut:%b %Y} · {len(y)} months of history · model: {F.MODELS[model]} · all figures in {unit}"
           + (" (BDT crore)" if bundled else ""))
if wape > 50:
    st.warning(f"This series is small and lumpy: the best model still misses by about {wape:.0f}% month to month in backtests. "
               "Treat the numbers as indicative only.")

yr = cut.year
rest = fc[fc.index.year == yr]
ytd = y[y.index.year == yr].sum()
fy = ytd + rest.forecast.sum()
fy_prev = y[y.index.year == yr - 1].sum()
n2 = fc.iloc[:2]
n2_prev = y.reindex(n2.index - pd.DateOffset(years=1)).sum()
nxt_year = fc[fc.index.year == yr + 1]
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Next 2 months ({n2.index[0]:%b}-{n2.index[-1]:%b %Y})", money(n2.forecast.sum(), unit),
          f"{(n2.forecast.sum() / n2_prev - 1) * 100:+.1f}% vs same months last year" if n2_prev else None)
c1.caption(f"Indicative 80% range {n2.low.sum():,.0f} - {n2.high.sum():,.0f}")
if len(rest):
    c2.metric(f"Full-year {yr} estimate", money(fy, unit), f"{(fy / fy_prev - 1) * 100:+.1f}% vs {yr - 1} ({fy_prev:,.1f})" if fy_prev else None)
    c2.caption(f"Actual to {cut:%b}: {ytd:,.1f} + forecast {rest.forecast.sum():,.1f}")
else:
    c2.metric(f"Full-year {yr}", money(ytd, unit), "complete")
if len(nxt_year) == 12:
    c3.metric(f"Full-year {yr + 1} forecast", money(nxt_year.forecast.sum(), unit),
              f"{(nxt_year.forecast.sum() / fy - 1) * 100:+.1f}% vs {yr} estimate" if fy else None)
    c3.caption(f"Indicative 80% range {nxt_year.low.sum():,.0f} - {nxt_year.high.sum():,.0f}")
else:
    c3.metric(f"Total {fc.index[0]:%b %Y} - {fc.index[-1]:%b %Y}", money(fc.forecast.sum(), unit))
    c3.caption("Raise 'Months to forecast' to 14 for the full 2027 view")
c4.metric("Backtest accuracy", f"{100 - wape:.0f}%", f"monthly error ~{wape:.0f}% (WAPE)", delta_color="off")
c4.caption(f"2-month totals miss by ~{lb.loc[model, 'Next-2-month total error %']:.0f}%")

tab1, tab2, tab3, tab4 = st.tabs(["Forecast", "Model comparison", "Seasonality & data", "About"])

# ----------------------------------------------------------------------------- tab 1
with tab1:
    fig = go.Figure()
    hist = y[y.index >= y.index[-1] - pd.DateOffset(months=47)]
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Actual", mode="lines+markers", line=dict(color=GREEN, width=2.5)))
    fig.add_trace(go.Scatter(x=list(fc.index) + list(fc.index[::-1]), y=list(fc.high) + list(fc.low[::-1]), fill="toself",
                             fillcolor="rgba(242,169,0,0.18)", line=dict(width=0), name=f"{F.MODELS[model]} 80% range", hoverinfo="skip"))
    xs = [y.index[-1]] + list(fc.index)
    fig.add_trace(go.Scatter(x=xs, y=[y.iloc[-1]] + list(fc.forecast), name=f"{F.MODELS[model]} forecast", mode="lines+markers",
                             line=dict(color=AMBER, width=2.5, dash="dash")))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), yaxis_title=unit, hovermode="x unified",
                      legend=dict(orientation="h", y=1.08), template="plotly_white")
    st.plotly_chart(fig, width="stretch")
    note(I.forecast_chart(y, fc, cut, unit))

    left, right = st.columns([3, 2])
    with left:
        out = fc.copy()
        out["Same month last year"] = y.reindex(out.index - pd.DateOffset(years=1)).values
        out["YoY %"] = (out.forecast / out["Same month last year"].replace(0, np.nan) - 1) * 100
        show = out.rename(columns={"forecast": "Forecast", "low": "Low (10%)", "high": "High (90%)"})
        show.index = show.index.strftime("%b %Y")
        st.dataframe(show.round(1), width="stretch")
        st.download_button("Download forecast (CSV)", out.round(3).to_csv().encode(), f"forecast_{series_name}.csv", "text/csv")
        note(I.forecast_table(fc, unit))
    with right:
        st.subheader("Compare with another estimate")
        ref0 = REF_DEFAULT.get(series_name, 0.0) if (bundled and cut == DEFAULT_CUT) else 0.0
        ref = st.number_input(f"Your current estimate for the next 2 months ({unit})", min_value=0.0, value=float(ref0), step=1.0)
        if ref > 0:
            d = n2.forecast.sum() - ref
            st.metric("Model minus your estimate", f"{d:+,.1f} {unit}", f"{d / ref * 100:+.1f}%", delta_color="off")
            note(I.compare(ref, n2, unit))
        if bundled and ref0:
            st.caption("Pre-filled with the Nov-Dec 2026 mid-point in the Business Forecast Report workbook.")

# ----------------------------------------------------------------------------- tab 2
with tab2:
    st.markdown(f"**How the models were tested.** For every month from Dec 2023 onward, each model was trained only on earlier data "
                f"and asked to forecast up to the next 14 months, then compared with what actually happened "
                f"({int(lb['Backtest points'].iloc[0])} forecast-vs-actual pairs per model). Lower is better.")
    lbs = lb.copy()
    lbs.index = [F.MODELS[i] for i in lbs.index]
    st.dataframe(lbs.rename(columns={"WAPE %": "Monthly error % (WAPE)", "Bias %": "Bias % (+ = over-forecasts)"}),
                 width="stretch")
    bar = go.Figure(go.Bar(x=lbs["WAPE %"], y=lbs.index, orientation="h",
                           marker_color=[GREEN if i == F.MODELS[auto] else GREY for i in lbs.index],
                           text=lbs["WAPE %"].round(1), textposition="outside"))
    bar.update_layout(height=320, margin=dict(l=10, r=30, t=10, b=10), xaxis_title="Monthly error % (WAPE) - lower is better",
                      yaxis=dict(autorange="reversed"), template="plotly_white")
    st.plotly_chart(bar, width="stretch")
    note(I.models(lb, auto))
    eh = F.error_by_horizon(bt, model)
    eg = go.Figure(go.Bar(x=eh.index, y=eh["WAPE %"], marker_color=GREEN, text=eh["WAPE %"].round(0), textposition="outside"))
    eg.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), template="plotly_white",
                     xaxis_title="Months ahead", yaxis_title="Error % (WAPE)", title="How accuracy changes with distance")
    st.plotly_chart(eg, width="stretch")
    note(I.horizon(eh))
    h = st.radio("Backtest view: forecast made this many months ahead", [1, 2, 3], horizontal=True)
    b = bt[(bt.model == model) & (bt.h == h)].sort_values("month")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=b.month, y=b.actual, name="Actual", line=dict(color=GREEN, width=2.5)))
    fig2.add_trace(go.Scatter(x=b.month, y=b.forecast, name=f"Forecast made {h} month(s) earlier", line=dict(color=AMBER, dash="dash", width=2.5)))
    fig2.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title=unit, template="plotly_white",
                       legend=dict(orientation="h", y=1.1), hovermode="x unified")
    st.plotly_chart(fig2, width="stretch")
    note(I.backtest(bt, model, h, unit))

    st.subheader(f"Actual vs predicted - every model (forecast made {h} month(s) ahead)")
    mkeys = [m for m in F.MODELS if m in set(bt.model)]
    for i in range(0, len(mkeys), 2):
        cols = st.columns(2)
        for col, m in zip(cols, mkeys[i:i + 2]):
            bm = bt[(bt.model == m) & (bt.h == h)].sort_values("month")
            if bm.empty:
                continue
            fm = go.Figure()
            fm.add_trace(go.Scatter(x=bm.month, y=bm.actual, name="Actual", line=dict(color=GREEN, width=2.2)))
            fm.add_trace(go.Scatter(x=bm.month, y=bm.forecast, name="Predicted", line=dict(color=AMBER, dash="dash", width=2.2)))
            fm.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10), yaxis_title=unit, template="plotly_white",
                             title=f"{F.MODELS[m]} (error {lb.loc[m, 'WAPE %']:.0f}%)" if m in lb.index else F.MODELS[m],
                             legend=dict(orientation="h", y=-0.2), hovermode="x unified")
            col.plotly_chart(fm, width="stretch")

# ----------------------------------------------------------------------------- tab 3
with tab3:
    comb = pd.concat([y, fc.forecast])
    is_f = comb.index > y.index[-1]
    piv = comb.to_frame("v").assign(Y=comb.index.year, M=comb.index.month).pivot(index="Y", columns="M", values="v")
    fmask = pd.Series(is_f, index=comb.index).to_frame("f").assign(Y=comb.index.year, M=comb.index.month).pivot(index="Y", columns="M", values="f")
    txt = np.where(piv.isna(), "", np.where(fmask.fillna(False).astype(bool), piv.round(1).astype(str) + "*", piv.round(1).astype(str)))
    piv.columns = [pd.Timestamp(2000, m, 1).strftime("%b") for m in piv.columns]
    hm = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index.astype(str), colorscale=[[0, "#EAF3EE"], [1, GREEN]],
                              text=txt, texttemplate="%{text}", hoverongaps=False))
    hm.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white", yaxis=dict(autorange="reversed"))
    st.subheader("Monthly collections by year (* = forecast)")
    st.plotly_chart(hm, width="stretch")
    note(I.heatmap(y, unit))
    yt = comb.groupby(comb.index.year).sum().to_frame("Total")
    yt["YoY %"] = yt.Total.pct_change() * 100
    ytab = pd.DataFrame({
        "Total": yt.Total.map("{:,.1f}".format),
        "YoY %": yt["YoY %"].map(lambda v: "" if pd.isna(v) else f"{v:+.1f}%"),
        "Basis": ["actual" if (comb.index.year == i).sum() == 12 and not is_f[comb.index.year == i].any()
                  else "actual + forecast" for i in yt.index]}, index=yt.index.astype(str))
    st.subheader("Calendar-year totals")
    st.dataframe(ytab.T, width="stretch")
    note(I.yearly(y, fc, unit))
    st.download_button("Download monthly data (CSV)", y.round(4).to_csv().encode(), f"monthly_{series_name}.csv", "text/csv")

# ----------------------------------------------------------------------------- tab 4
with tab4:
    st.markdown(f"""
**What this is.** A monthly premium-collection forecaster for Green Delta Insurance PLC. It is a machine-learning
counterpart to the growth-rate method in the *Business Forecast Report*, and follows the idea of the open-source
project *Predictive analysis on Future sales* (time-series forecasting with neural-net and MLP models).

**How it differs from that project.** That project trains an LSTM on about 2.9 million daily transactions. Here the history
is about 70 monthly points, far too little for an LSTM to learn from without over-fitting. So the app tests seven models
fairly and uses the one that actually predicts best:

- Seasonal naive (same month last year) and a report-style growth-rate baseline
- Holt-Winters (ETS) and SARIMA, the standard statistical models for seasonal data
- Ridge regression and a small MLP neural network on lag and seasonality features
- An ensemble of ETS, Ridge and MLP

**How to read the accuracy.** The backtest repeatedly pretends it is a past month, forecasts the next 14 months, and compares with
reality. "WAPE" is the total absolute miss as a share of total actuals. The 80% range comes from those past misses, so it is
an honest guide, not a theoretical one. For sums of several months the range shown (adding monthly lows and highs) is wider than needed.

**Limits.** Premium arrives in large, irregular policies (one-off renewals, new projects), so no model can see them coming.
The model uses past collections only: it knows nothing about pipeline, pricing, regulation or the economy. A client that
stops paying (for example a large Marine account) shows up in the forecast only after it has already left the data.
Use it as an independent cross-check next to the growth-rate report, not as a replacement for underwriting judgement.

**Data.** Monthly premium by department, aggregated from the Collection Register by credit date. The analysis pages also use
monthly client-level aggregates of the Collection and Claim Registers (no policy-level rows).

**Other pages.** *Premium vs Claims* (profitability, top payers and claimants, concentration), *Client Outlook* (which clients
will pay and claim most, with a forecasting-model cross-check), *Claims Forecast Models*, *Growth-Rate vs Forecast Models* (the report's Nov-Dec method beside
the models), *Excel Report Builder* (download a formatted report) and *Ask the Forecast* (chatbot).
""")
