"""Premium received vs claims paid: profitability, top payers and claimants, client profitability, concentration."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analysis as A
from common import AMBER, GREEN, GREY, RED, dataset_sidebar, dept_picker, note
from registers import OTHER

st.set_page_config(page_title="Premium vs Claims", page_icon="⚖️", layout="wide")
st.sidebar.title("⚖️ Premium vs Claims")
ds = dataset_sidebar()
dept = dept_picker()
first_year = st.sidebar.selectbox("First year", list(range(2021, ds.prem_cut.year)), index=0)
top_n = st.sidebar.slider("Clients in rankings", 3, 15, 5)
name = dept.title()

k = A.kpis(ds, dept)
yr = k["year"]
st.title(f"{name} - premium received vs claims paid")
st.caption(f"Premium = collections by credit date (complete to {ds.prem_cut:%b %Y}). Claims = claims paid incl. survey fees, by payment "
           f"date (complete to {ds.claims_cut:%b %Y}). Cash basis, gross, BDT crore.")

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Premium received (Jan-{A.mon(k['prem_month'])} {yr})", f"{k['premium']:,.1f} Cr",
          f"{A.fmt_pct(k['premium_growth'])} vs same months {yr - 1}")
c2.metric(f"Claims paid (Jan-{A.mon(k['claims_month'])} {yr})", f"{k['claims']:,.1f} Cr",
          f"{A.fmt_pct(k['claims_growth'])} vs same months {yr - 1}", delta_color="inverse")
c3.metric(f"Claims ratio (Jan-{A.mon(k['common_month'])} {yr})", A.fmt_pct(k["ratio"], False),
          f"{(k['ratio'] - k['ratio_prev']) * 100:+.1f} pts vs {A.fmt_pct(k['ratio_prev'], False)} in {yr - 1}", delta_color="inverse")
cn = A.concentration(ds, dept, first_year)
c4.metric(f"Top 5 payers' share of {yr} premium", A.fmt_pct(cn["top5_prem_share"], False),
          f"largest: {str(cn['top1_prem'])[:22]} {A.fmt_pct(cn['top1_prem_share'], False)}", delta_color="off")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Yearly profit / (loss)", "Top payers & claimants", "Client profitability",
                                        "Concentration & risks", "Key insights"])

# ----------------------------------------------------------------------------- yearly
with tab1:
    yp = A.yearly_pvc(ds, dept, first_year)
    fig = go.Figure()
    fig.add_bar(x=yp.Period, y=yp["Premium received"], name="Premium received", marker_color=GREEN)
    fig.add_bar(x=yp.Period, y=yp["Claims paid"], name="Claims paid", marker_color=RED)
    fig.add_scatter(x=yp.Period, y=yp["Claims ratio"] * 100, name="Claims ratio %", yaxis="y2", mode="lines+markers+text",
                    text=(yp["Claims ratio"] * 100).round(1).astype(str) + "%", textposition="top center", line=dict(color=AMBER, width=2.5))
    fig.update_layout(barmode="group", height=420, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10),
                      yaxis=dict(title="BDT Cr"), yaxis2=dict(title="Claims ratio %", overlaying="y", side="right", rangemode="tozero"),
                      legend=dict(orientation="h", y=1.08), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    show = yp.set_index("Period").copy()
    show["Claims ratio"] = (show["Claims ratio"] * 100).round(1).astype(str) + "%"
    st.dataframe(show.round(2), width="stretch")
    full = yp.iloc[:-2]
    ratio = full["Claims paid"].sum() / full["Premium received"].sum() if len(full) else np.nan
    worst = full.loc[full["Claims ratio"].idxmax()] if len(full) else None
    note(f"Over {full.Period.iloc[0]}-{full.Period.iloc[-1]} {name} kept {(1 - ratio):.0%} of premium after claims paid "
         f"(claims ratio {ratio:.1%}). The worst year was {worst.Period} at {worst['Claims ratio']:.1%}. "
         f"So far in {yr} the ratio is {yp['Claims ratio'].iloc[-2]:.1%} against {yp['Claims ratio'].iloc[-1]:.1%} in the same months of "
         f"{yr - 1}. This is a gross cash margin: outstanding claims, commission, expenses and reinsurance are not deducted, and "
         f"recent claims are still developing, so the true margin is lower.")

# ----------------------------------------------------------------------------- top clients
with tab2:
    tp = A.top_by_year(ds, dept, "premium", top_n, first_year)
    tc = A.top_by_year(ds, dept, "claims", top_n, first_year)
    st.subheader(f"Top {top_n} clients by premium paid (BDT Cr)")
    st.caption("Past years are full calendar years; the latest year is January to the data cut-off.")
    st.dataframe(A.top_table(tp).round(2), width="stretch")
    st.subheader(f"Top {top_n} clients by claims paid (BDT Cr)")
    st.dataframe(A.top_table(tc).round(2), width="stretch")
    yl = st.select_slider("Year to chart", list(tp.keys()), value=list(tp.keys())[-1])
    a, b = st.columns(2)
    for col, data, title, colr in [(a, tp[yl], f"Top payers {yl}", GREEN), (b, tc.get(yl, pd.Series(dtype=float)), f"Top claimants {yl}", RED)]:
        f = go.Figure(go.Bar(x=data.values, y=data.index, orientation="h", marker_color=colr, text=data.round(2), textposition="outside"))
        f.update_layout(height=320, title=title, template="plotly_white", margin=dict(l=10, r=40, t=40, b=10),
                        yaxis=dict(autorange="reversed"), xaxis_title="BDT Cr")
        col.plotly_chart(f, width="stretch")
    regulars = pd.Series([c for s in tp.values() for c in s.index]).value_counts()
    steady = regulars[regulars >= max(2, len(tp) - 1)].index.tolist()
    both = sorted(set(tp[yl].index) & set(tc.get(yl, pd.Series(dtype=float)).index))
    note((f"Steady top payers (in the top {top_n} in almost every year): {', '.join(steady[:6])}. " if steady else "")
         + (f"In {yl}, {', '.join(both)} {'is' if len(both) == 1 else 'are'} among both the top payers and the top claimants - "
            f"the accounts to watch most closely at renewal." if both else
            f"In {yl} none of the top payers is also a top claimant."))

# ----------------------------------------------------------------------------- client profitability
with tab3:
    n = st.slider("Clients shown", 5, 30, 8)
    by = st.radio("Rank by", ["premium", "claims"], horizontal=True, format_func=lambda v: f"{v} paid")
    cp = A.client_profitability(ds, dept, n, first_year, by)
    show = cp.copy()
    for c in ["Claims ratio", "Share of all claims", "Share of all premium"]:
        show[c] = (show[c] * 100).round(1).astype(str) + "%"
    st.dataframe(show.round(2), width="stretch")
    body = cp.drop(index=cp.index[-1])
    bub = go.Figure(go.Scatter(x=body.Premium, y=body["Claims ratio"] * 100, mode="markers+text", text=body.index,
                               textposition="top center", marker=dict(size=np.sqrt(body["Claims paid"].clip(lower=0.01)) * 12 + 6,
                                                                       color=np.where(body["Claims ratio"] > cp["Claims ratio"].iloc[-1], RED, GREEN),
                                                                       opacity=0.7)))
    bub.add_hline(y=cp["Claims ratio"].iloc[-1] * 100, line_dash="dash", line_color=GREY,
                  annotation_text=f"{name} average {cp['Claims ratio'].iloc[-1]:.1%}")
    bub.update_layout(height=430, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title=f"Premium {first_year} to date (BDT Cr)", yaxis_title="Claims ratio %")
    st.plotly_chart(bub, width="stretch")
    st.caption("Bubble size = claims paid. Red = claims ratio above the business-line average.")
    hi = body[body["Claims ratio"] > cp["Claims ratio"].iloc[-1]].sort_values("Claims paid", ascending=False)
    note((f"{', '.join(hi.index[:3])} run above the {name} average claims ratio of {cp['Claims ratio'].iloc[-1]:.1%}; "
          f"{hi.index[0]} paid {hi['Claims paid'].iloc[0]:.1f} Cr of claims on {hi.Premium.iloc[0]:.1f} Cr of premium "
          f"({hi['Claims ratio'].iloc[0]:.0%}). Review terms, deductibles and risk-improvement for these accounts."
          if len(hi) else f"All the clients shown are below the {name} average claims ratio.")
         + f" The clients shown bring {body.Premium.sum() / cp.Premium.iloc[-1]:.0%} of premium and "
           f"{body['Claims paid'].sum() / max(cp['Claims paid'].iloc[-1], 1e-9):.0%} of claims since {first_year}.")

# ----------------------------------------------------------------------------- concentration
with tab4:
    a, b, c = st.columns(3)
    a.metric(f"Top 2 claimants' share of claims since {first_year}", A.fmt_pct(cn["top2_claims_share"], False),
             " & ".join(str(x)[:18] for x in cn["top2_claimants"]), delta_color="off")
    b.metric(f"Top 5 payers' share of {yr} premium", A.fmt_pct(cn["top5_prem_share"], False))
    c.metric(f"Largest payer's share of {yr} premium", A.fmt_pct(cn["top1_prem_share"], False), str(cn["top1_prem"])[:30], delta_color="off")
    st.subheader("Large clients that have gone quiet")
    q = st.slider("Months with no premium", 2, 8, 4)
    mn = st.number_input("Paid at least this much (Cr) in the 12 months before", 0.1, 50.0, 1.0, 0.5)
    dor = A.dormant_clients(ds, dept, q, mn)
    if dor.empty:
        st.success("No large client has gone quiet on these settings.")
    else:
        st.dataframe(dor.round(2), width="stretch")
        note(f"{len(dor)} client(s) paid at least {mn:.1f} Cr before and nothing in the last {q} months, led by {dor.index[0]} "
             f"({dor.iloc[0, 0]:.1f} Cr, last paid {dor['Last premium month'].iloc[0]}). A growth-rate projection keeps adding "
             f"their past premium until they are excluded, so confirm renewal status before relying on any target. "
             f"They are pre-selected as exclusions on the Client Outlook page.")
    pr = A._prem(ds, dept)
    sh = pr[pr.client != OTHER].groupby([pr.month.dt.year, "client"]).premium_cr.sum()
    tot = pr.groupby(pr.month.dt.year).premium_cr.sum()
    t5 = sh.groupby(level=0).apply(lambda s: s.nlargest(5).sum()) / tot
    t1 = sh.groupby(level=0).max() / tot
    f = go.Figure()
    f.add_scatter(x=t5.index.astype(str), y=t5 * 100, name="Top 5 payers", mode="lines+markers", line=dict(color=GREEN, width=2.5))
    f.add_scatter(x=t1.index.astype(str), y=t1 * 100, name="Largest payer", mode="lines+markers", line=dict(color=AMBER, width=2.5))
    f.update_layout(height=300, template="plotly_white", title="Premium concentration by year (% of the year's premium)",
                    margin=dict(l=10, r=10, t=40, b=10), yaxis_title="%", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(f, width="stretch")
    note(f"The top 5 payers' share moved from {t5.iloc[0]:.0%} in {t5.index[0]} to {t5.iloc[-1]:.0%} in {t5.index[-1]}. "
         + ("Rising concentration means losing one account moves the whole business line." if t5.iloc[-1] > t5.iloc[0]
            else "Lower concentration makes the line less exposed to any single renewal."))

with tab5:
    excl = st.session_state.get("_excl", {}).get(dept, list(A.dormant_clients(ds, dept).index))
    for i, s in enumerate(A.key_insights(ds, dept, excl, first_year=first_year), 1):
        st.markdown(f"**{i}.** {s}")
    st.caption("Generated from the data each time; nothing is typed in. The same text goes into the Excel report.")
