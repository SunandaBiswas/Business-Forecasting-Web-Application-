"""The Business Forecast Report's growth-rate forecast (New vs Existing, two bases, mid-point) next to the best forecasting model."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analysis as A
from common import AMBER, BLUE, GREEN, GREY, algo, dataset_sidebar, dept_picker, ml_premium, note

st.set_page_config(page_title="Growth-Rate vs Forecast Models", page_icon="📐", layout="wide")
st.sidebar.title("📐 Growth-Rate vs Forecast Models")
ds = dataset_sidebar()
dept = dept_picker(default="ALL BUSINESS")
name = dept.title()

g = A.growth_rate_rest_of_year(ds, dept)
yr, m = g["year"], g["month"]
_cap = (f"The workbook method (sheet *4.Detail_Backup*): each remaining month of {yr} = the same month of an earlier year grown by "
           f"the Jan-{A.mon(m)} growth, built separately for New and Existing/Renewal business, two bases, mid-point as headline.")
if m == 12:
    st.title(f"{name} - report growth-rate forecast")
    st.caption(_cap)
    st.info(f"Data is complete to December {yr}: there are no remaining months to forecast this year.")
    st.stop()

y, bt, fc = ml_premium(ds, dept)
win = fc[(fc.index.year == yr)]
M = algo(fc)
st.title(f"{name} - report growth-rate forecast vs {M}")
st.caption(_cap + f" {M} was chosen as the most accurate of seven forecasting models in the backtest.")
ml, lo, hi = win.forecast.sum(), win.low.sum(), win.high.sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Collection Jan-{A.mon(m)} {yr}", f"{g['ytd']:,.1f} Cr", f"{A.fmt_pct(A.pct(g['ytd'], g['ytd_prev']))} vs {yr - 1}")
c2.metric(f"{g['window']} - growth-rate mid-point", f"{g['mid']:,.1f} Cr", f"range {g['m2']:,.1f} - {g['m1']:,.1f}" if g['m2'] < g['m1']
          else f"range {g['m1']:,.1f} - {g['m2']:,.1f}", delta_color="off")
c3.metric(f"{g['window']} - {M}", f"{ml:,.1f} Cr", f"80% range {lo:,.0f} - {hi:,.0f}", delta_color="off")
c4.metric(f"Full year {yr} (growth-rate / {M})", f"{g['full_year']:,.1f} / {g['ytd'] + ml:,.1f}",
          f"{A.fmt_pct(A.pct(g['full_year'], g['prev_full']))} / {A.fmt_pct(A.pct(g['ytd'] + ml, g['prev_full']))} vs {g['prev_full']:,.1f}",
          delta_color="off")

bm = g["by_month"].copy()
bm["F"] = win.forecast.reindex(bm.index).values
bm["L"] = win.low.reindex(bm.index).values
bm["H"] = win.high.reindex(bm.index).values
show = bm.rename(columns={"last_year": f"Actual {yr - 1}", "two_years_back": f"Actual {yr - 2}", "m1": "Method 1", "m2": "Method 2",
                          "mid": "Mid-point (headline)", "F": f"{M} forecast",
                          "L": f"{M} low (80%)", "H": f"{M} high (80%)"})
show.loc["Total"] = show.sum()
show.index = [i if isinstance(i, str) else i.strftime("%b %Y") for i in show.index]
st.dataframe(show.round(2), width="stretch")

fig = go.Figure()
for yy, col, dash in [(yr - 2, GREY, "dot"), (yr - 1, BLUE, "dot")]:
    s = y[y.index.year == yy]
    fig.add_scatter(x=[d.strftime("%b") for d in s.index], y=s.values, name=f"{yy} actual", line=dict(color=col, dash=dash))
cur = y[y.index.year == yr]
fig.add_scatter(x=[d.strftime("%b") for d in cur.index], y=cur.values, name=f"{yr} actual", line=dict(color=GREEN, width=3))
xs = [d.strftime("%b") for d in bm.index]
fig.add_scatter(x=xs, y=bm["mid"], name="Growth-rate mid-point", mode="lines+markers", line=dict(color=AMBER, width=3, dash="dash"))
fig.add_scatter(x=xs, y=bm["F"], name=f"{M} forecast", mode="lines+markers", line=dict(color="#7B2CBF", width=3, dash="dash"))
fig.add_scatter(x=xs + xs[::-1], y=list(bm["H"]) + list(bm["L"][::-1]), fill="toself", fillcolor="rgba(123,44,191,0.12)",
                line=dict(width=0), name=f"{M} 80% range", hoverinfo="skip")
fig.update_layout(height=420, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10), yaxis_title="BDT Cr",
                  legend=dict(orientation="h", y=1.1), hovermode="x unified")
st.plotly_chart(fig, width="stretch")

gap = A.pct(g["mid"], ml)
note(f"For {g['window']} the report method gives {g['mid']:.1f} Cr (Method 1 {g['m1']:.1f}, Method 2 {g['m2']:.1f}) and {M} "
     f"{ml:.1f} Cr, {abs(gap):.0%} {'lower' if gap > 0 else 'higher'} than the mid-point. "
     + (f"The mid-point sits inside the {M} 80% range, so the two methods agree." if lo <= g["mid"] <= hi else
        f"The mid-point is outside the {M} 80% range - check whether last year's same months held one-off premium.")
     + f" The two growth-rate bases differ by {abs(g['m1'] - g['m2']):.1f} Cr because {yr - 1} and {yr - 2} had very different "
       f"{g['window']} collections; {M} weighs the whole history instead of two single years.")

st.subheader("Growth used by business status")
gr = pd.DataFrame({st_: {f"Jan-{A.mon(m)} {yr}": v[2], f"Jan-{A.mon(m)} {yr - 1}": v[3], f"Growth vs {yr - 1}": v[0],
                         f"Growth vs {yr - 2}": v[1]} for st_, v in g["growth"].items()}).T
gr.index = ["New", "Existing / Renewal"]
disp = gr.copy()
for c in [c for c in gr.columns if c.startswith("Growth")]:
    disp[c] = (gr[c] * 100).round(1).astype(str) + "%"
st.dataframe(disp.round(2), width="stretch")
if not np.isnan(g["q4"]):
    st.caption(f"Q4 (Oct-Dec) estimate by growth rate: {g['q4']:.1f} Cr ({A.fmt_pct(A.pct(g['q4'], g['q4_prev']))} vs {g['q4_prev']:.1f} Cr in {yr - 1}).")
n_new, n_ex = g["growth"]["NEW"][0], g["growth"]["EXISTING"][0]
note(f"New business is {A.fmt_pct(n_new)} and Existing/Renewal {A.fmt_pct(n_ex)} year to date versus {yr - 1}. Building them separately "
     f"stops a swing in one from being spread over the other.")
