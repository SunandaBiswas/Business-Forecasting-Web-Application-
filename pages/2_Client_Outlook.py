"""Client outlook: which clients are expected to pay / claim most in the coming months (report growth-rate method),
cross-checked against the machine-learning forecast for the whole business line."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analysis as A
from common import AMBER, BLUE, GREEN, GREY, RED, dataset_sidebar, dept_picker, ml_claims, ml_premium, algo, note, window_sum
from registers import OTHER

st.set_page_config(page_title="Client Outlook", page_icon="🔭", layout="wide")
st.sidebar.title("🔭 Client Outlook")
ds = dataset_sidebar()
dept = dept_picker()
name = dept.title()
end_month = st.sidebar.selectbox("Outlook runs to the end of", list(range(1, 13)), index=3, format_func=A.mon)
top_n = st.sidebar.slider("Clients ranked", 3, 20, 5)
cap = st.sidebar.number_input("Client growth cap", 0.0, 5.0, 1.0, 0.25, help="+1.0 = growth limited to +100%")
floor = st.sidebar.number_input("Client growth floor", -1.0, 0.0, -1.0, 0.25, help="-1.0 = a client can fall to zero")

dormant = list(A.dormant_clients(ds, dept).index)
pp_all, _, _ = A.project_premium_clients(ds, dept, end_month, cap, floor)
choices = [c for c in pp_all.index if c != OTHER][:200]
ss = st.session_state
ss.setdefault("_excl", {})
default_ex = [c for c in ss["_excl"].get(dept, dormant) if c in choices]
excl = st.sidebar.multiselect("Exclude from the projection (set to 0)", choices, default=default_ex,
                              help="Pre-selected: large clients with no premium in the last 4 months. Confirm their renewal status.")
ss["_excl"][dept] = excl
ccap = st.sidebar.selectbox("Cap the business-line claims growth", [None, 0.25, 0.5, 1.0],
                            format_func=lambda v: "No cap (as the workbook)" if v is None else f"+/-{v:.0%}",
                            help="One year with a few very large losses can make the line's claims growth extreme; the method then "
                                 "multiplies every client's past claims by it.")
wb_mode = st.sidebar.checkbox("Reproduce the Excel workbook's claims numbers", value=False,
                              help="The workbook's Method-1 claims growth cell (3.Calc_Clients!C2) is blank, so it applies 0% growth. "
                                   "Tick to reproduce its figures; untick for the corrected calculation.")

st.title(f"{name} - client outlook")
st.caption("Which clients are expected to pay and to claim the most in the coming months. Client-level figures use the report's "
           "growth-rate method (clients are too few and too lumpy for a model each); the machine-learning forecast for the whole "
           "business line is shown beside them as an independent check.")

pp, w, ctx = A.project_premium_clients(ds, dept, end_month, cap, floor, excl)
pc, wc, cctx = A.project_claims_clients(ds, dept, end_month, wb_mode, ccap)
_, _, pfc = ml_premium(ds, dept)
_, _, cfc = ml_claims(ds, dept)
mlp, mlp_lo, mlp_hi, mlp_n = window_sum(pfc, w.start, w.end)
mlc, mlc_lo, mlc_hi, mlc_n = window_sum(cfc, wc.start, wc.end)
months_w = len(pd.date_range(w.start, w.end, freq="MS"))
months_c = len(pd.date_range(wc.start, wc.end, freq="MS"))

c1, c2, c3, c4 = st.columns(4)
topP = pp.drop(OTHER, errors="ignore").head(top_n)
topC = pc.drop(OTHER, errors="ignore").head(top_n)
c1.metric(f"Top {top_n} payers, {w.label}", f"{topP['Projected premium (used)'].sum():,.1f} Cr")
c2.metric(f"All {name} premium (growth-rate)", f"{ctx['total_projected']:,.1f} Cr",
          f"{A.fmt_pct(A.pct(ctx['total_projected'], ctx['total_last_year']))} vs {ctx['total_last_year']:,.1f} same months last yr")
c3.metric(f"Top {top_n} claimants, {wc.label}", f"{topC['Projected claims (mid-point)'].sum():,.1f} Cr")
c4.metric(f"All {name} claims (growth-rate)", f"{cctx['total_projected']:,.1f} Cr",
          f"{A.fmt_pct(A.pct(cctx['total_projected'], cctx['total_last_year']))} vs {cctx['total_last_year']:,.1f} same months last yr",
          delta_color="inverse")

tab1, tab2, tab3 = st.tabs(["Premium outlook", "Claims outlook", "How it is calculated"])

with tab1:
    st.subheader(f"Top {top_n} clients expected to pay most - {w.label} (BDT Cr)")
    base_col = [c for c in pp.columns if c.startswith("Same months last year")][0]
    show = topP.copy()
    # ML-consistent allocation: the ML total for the line, shared by each client's weight in the same months last year
    live = pp[~pp["Excluded"]]
    share = live[base_col] / max(live[base_col].sum(), 1e-9)
    if mlp_n == months_w:
        show[f"{algo(pfc)} line total x client share"] = (share.reindex(show.index).fillna(0) * mlp).values
    cols = ["Projected premium (used)", "Method 1", "Method 2", base_col] + [c for c in show.columns if c.startswith("Premium Jan")][:1] \
        + [c for c in show.columns if c.startswith("Growth vs")][:1] + ([f"{algo(pfc)} line total x client share"] if mlp_n == months_w else [])
    st.dataframe(show[cols].round(2), width="stretch")
    f = go.Figure()
    f.add_bar(x=show.index, y=show["Method 1"], name="Method 1 (vs last year)", marker_color=GREY)
    f.add_bar(x=show.index, y=show["Method 2"], name="Method 2 (vs 2 years back)", marker_color=BLUE)
    f.add_bar(x=show.index, y=show["Projected premium (used)"], name="Mid-point (used)", marker_color=GREEN)
    f.update_layout(barmode="group", height=360, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10),
                    yaxis_title="BDT Cr", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(f, width="stretch")
    if excl:
        st.warning(f"Excluded (set to 0): {', '.join(excl)}. If they resumed at their own growth rate they would add "
                   f"{ctx['excluded_upper']:.1f} Cr - an upper bound.")
    st.subheader("Cross-check with the machine-learning forecast")
    if mlp_n == months_w:
        a, b, c = st.columns(3)
        a.metric("Growth-rate, all clients", f"{ctx['total_projected']:,.1f} Cr")
        b.metric(f"{algo(pfc)} forecast", f"{mlp:,.1f} Cr", f"range {mlp_lo:,.0f} - {mlp_hi:,.0f}", delta_color="off")
        c.metric("Same months last year (actual)", f"{ctx['total_last_year']:,.1f} Cr")
        gap = A.pct(ctx["total_projected"], mlp)
        note(f"The client-by-client growth-rate total ({ctx['total_projected']:.1f} Cr) is {abs(gap):.0%} "
             f"{'above' if gap > 0 else 'below'} the {algo(pfc)} forecast for {name} ({mlp:.1f} Cr) over {w.label}. "
             + (f"The two agree within the {algo(pfc)} range, so the outlook is consistent." if mlp_lo <= ctx["total_projected"] <= mlp_hi else
                f"The gap is outside the {algo(pfc)} range: check the excluded clients and any one-off premium in last year's base. "
                f"{algo(pfc)} learns from all history, so it only sees a lost client after the loss shows in the data; the growth-rate "
                "method removes it at once when excluded.")
             + f" The '{algo(pfc)} line total x client share' column splits that total by each client's weight in the same months last year.")
    else:
        st.info(f"The {algo(pfc)} forecast covers {mlp_n} of the {months_w} outlook months; choose an earlier end month for a full comparison.")
    if len(topP):
        lead = topP.index[0]
        r = topP.iloc[0]
        gcol = [c for c in topP.columns if c.startswith("Growth vs")][0]
        note(f"{lead} leads with {r['Projected premium (used)']:.1f} Cr: it paid {r[base_col]:.1f} Cr in the same months last year and "
             f"is {r[gcol]:+.0%} year to date. The top {top_n} are {topP['Projected premium (used)'].sum() / max(ctx['total_projected'], 1e-9):.0%} "
             f"of the projected {name} premium, so their renewal dates drive the outcome.")

with tab2:
    st.subheader(f"Top {top_n} clients expected to claim most - {wc.label} (BDT Cr)")
    bc = [c for c in pc.columns if c.startswith("Same months last year")][0]
    showc = topC[["Projected claims (mid-point)", "Method 1", "Method 2", bc] + [c for c in topC.columns if c.startswith("Claims ")]]
    st.dataframe(showc.round(2), width="stretch")
    st.caption(f"{name}-wide claims growth applied: Method 1 {A.fmt_pct(cctx['growth_1_used'])} "
               f"(Jan-{A.mon(cctx['month'])} {cctx['year']} vs {cctx['year'] - 1}), Method 2 {A.fmt_pct(cctx['growth_2'])} (vs {cctx['year'] - 2}).")
    if ccap is None and max(abs(cctx["growth_1"]), abs(cctx["growth_2"])) > 0.5:
        st.warning(f"The {name}-wide claims growth is extreme ({A.fmt_pct(cctx['growth_1'])} vs {cctx['year'] - 1}, "
                   f"{A.fmt_pct(cctx['growth_2'])} vs {cctx['year'] - 2}), usually because of a few very large losses this year. "
                   f"The method multiplies every client's past claims by it, so the projection is likely overstated. Compare with the "
                   f"forecasting-model figure below (SARIMA / Holt-Winters / Ridge / MLP, whichever tested best), or cap the growth in the sidebar.")
    if wb_mode:
        st.warning(f"Workbook mode: Method 1 uses 0% growth because the workbook's growth cell is blank. The correct growth is "
                   f"{A.fmt_pct(cctx['growth_1'])}.")
    else:
        pw, _, wctx = A.project_claims_clients(ds, dept, end_month, True, ccap)
        tw = pw.drop(OTHER, errors="ignore").head(top_n)["Projected claims (mid-point)"].sum()
        if abs(tw - topC["Projected claims (mid-point)"].sum()) > 0.05:
            st.info(f"The Excel workbook shows {tw:.2f} Cr for these top {top_n} because its Method-1 growth cell is blank (0% instead of "
                    f"{A.fmt_pct(cctx['growth_1'])}). Corrected: {topC['Projected claims (mid-point)'].sum():.2f} Cr.")
    fc_ = go.Figure()
    fc_.add_bar(x=showc.index, y=showc[bc], name="Same months last year", marker_color=GREY)
    fc_.add_bar(x=showc.index, y=showc["Projected claims (mid-point)"], name="Projected (mid-point)", marker_color=RED)
    fc_.update_layout(barmode="group", height=340, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10),
                      yaxis_title="BDT Cr", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fc_, width="stretch")
    st.subheader("Cross-check with the machine-learning claims forecast")
    if mlc_n == months_c:
        a, b, c = st.columns(3)
        a.metric("Growth-rate, all clients", f"{cctx['total_projected']:,.1f} Cr")
        b.metric(f"{algo(cfc)} forecast", f"{mlc:,.1f} Cr", f"range {mlc_lo:,.0f} - {mlc_hi:,.0f}", delta_color="off")
        c.metric("Same months last year (actual)", f"{cctx['total_last_year']:,.1f} Cr")
        ratio_ml = mlc / mlp if mlp_n == months_w and mlp else np.nan
        note(f"Expected claims for {name} over {wc.label}: {cctx['total_projected']:.1f} Cr by growth rate and {mlc:.1f} Cr by {algo(cfc)}. "
             f"Claims arrive in large, irregular payments, so either figure can be overtaken by one big loss; the {algo(cfc)} range "
             f"({mlc_lo:.0f}-{mlc_hi:.0f} Cr) is the more honest guide. See the Claims Forecast page for its accuracy."
             + (f" Set against the {algo(pfc)} premium forecast, the implied claims ratio is about {ratio_ml:.0%} (windows differ by a month)."
                if ratio_ml == ratio_ml else ""))
    else:
        st.info(f"The {algo(cfc)} forecast covers {mlc_n} of the {months_c} months.")

with tab3:
    st.markdown(f"""
**Premium, per client** (the Excel workbook's sheet *3.Calc_Clients*):
- Method 1 = the client's premium in the same months last year x (1 + its growth Jan-{A.mon(ctx['month'])} {ctx['year']} vs {ctx['year'] - 1}), growth capped between {floor:+.0%} and {cap:+.0%}.
- Method 2 = the same with two years back.
- Mid-point = average of the two; if one base is zero the other method is used. Excluded clients are set to 0.

**Claims, per client:** the client's own claims in the same months last year x (1 + the {name}-wide claims growth Jan-{A.mon(cctx['month'])}),
and the same with two years back; mid-point = average. Client claims are too lumpy for client-level growth.

**Forecasting-model cross-check:** seven models (seasonal naive, growth-rate, Holt-Winters, SARIMA, Ridge, MLP neural net, ensemble) are
backtested on the monthly totals of the whole business line, and the most accurate one forecasts the same window. Its 80% range comes
from its own past misses.

**Data:** clients outside each business line's largest 400 payers / 200 claimants are pooled as *{OTHER}*; their total is exact
but they are not ranked. Client = group code, or the customer name for generic groups (LIMITED COMPANY, INDIVIDUAL, PROPRIETOR).
""")
