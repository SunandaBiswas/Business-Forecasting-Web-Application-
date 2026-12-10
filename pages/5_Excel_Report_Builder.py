"""Generate a formatted Excel management report from the loaded register data."""
import pandas as pd
import streamlit as st

import analysis as A
import excel_report as X
from common import ORDER, dataset_sidebar, ml_claims, ml_premium

st.set_page_config(page_title="Excel Report Builder", page_icon="📊", layout="wide")
st.sidebar.title("📊 Excel Report Builder")
ds = dataset_sidebar()

st.title("Excel report builder")
st.caption("Choose the business lines and the sections, and download a formatted Excel report with native charts, live formulas "
           "for the derived columns, and auto-written insight notes. It uses whatever register data is loaded: the bundled registers, "
           "or newer registers uploaded in the sidebar.")

a, b = st.columns([2, 3])
with a:
    st.subheader("1. Scope")
    depts = st.multiselect("Business lines (one set of sheets each)", ORDER, default=["MARINE"])
    first_year = st.selectbox("History from", list(range(2021, ds.prem_cut.year)), index=0)
    top_n = st.slider("Clients in each ranking", 3, 15, 5)
    title = st.text_input("Report title", "GDIPLC Management Report - Premium vs Claims")
    who = st.text_input("Prepared by (optional)", "")
with b:
    st.subheader("2. Sections")
    secs = []
    cols = st.columns(2)
    for i, (k, v) in enumerate(X.SECTIONS.items()):
        if cols[i % 2].checkbox(v, value=True, key=f"sec_{k}"):
            secs.append(k)
    st.subheader("3. Outlook settings")
    c1, c2, c3 = st.columns(3)
    end_month = c1.selectbox("Outlook runs to the end of", list(range(1, 13)), index=3, format_func=A.mon)
    cap = c2.number_input("Client growth cap", 0.0, 5.0, 1.0, 0.25)
    floor = c3.number_input("Client growth floor", -1.0, 0.0, -1.0, 0.25)
    c4, c5 = st.columns(2)
    ccap = c4.selectbox("Cap the line's claims growth", [None, 0.25, 0.5, 1.0],
                        format_func=lambda v: "No cap (as the workbook)" if v is None else f"+/-{v:.0%}")
    wb_mode = c5.checkbox("Reproduce the original workbook's claims outlook (Method-1 growth 0%)", value=False)

excl = {}
if depts:
    with st.expander("Clients excluded from the premium projection (pre-filled with large clients that have gone quiet)", expanded=True):
        saved = st.session_state.get("_excl", {})
        for d in depts:
            pp, _, _ = A.project_premium_clients(ds, d, end_month, cap, floor)
            choices = [c for c in pp.index if c != "ALL OTHER CLIENTS"][:200]
            default = [c for c in saved.get(d, list(A.dormant_clients(ds, d).index)) if c in choices]
            excl[d] = st.multiselect(d.title(), choices, default=default, key=f"rx_{d}")

need_ml = any(s in secs for s in ("ml_prem", "ml_claims", "outlook", "growth", "insights"))
live = ds.source != "bundled"
if live and need_ml and depts:
    st.info(f"Uploaded data: the machine-learning sections retrain and backtest 7 models per series, about 15-40 seconds for each of the "
            f"{len(depts) * 2} series. Results are kept for the session.")

if st.button("Build the Excel report", type="primary", disabled=not (depts and secs)):
    prog = st.progress(0.0, "Preparing...")
    ml_results = {}
    steps = len(depts) * 2 + 1
    i = 0
    for d in depts:
        ml_results[d] = {}
        if need_ml:
            prog.progress(i / steps, f"Machine-learning premium forecast: {d.title()}")
            ml_results[d]["premium"] = ml_premium(ds, d)
            i += 1
            if "ml_claims" in secs or "outlook" in secs:
                prog.progress(i / steps, f"Machine-learning claims forecast: {d.title()}")
                ml_results[d]["claims"] = ml_claims(ds, d)
            i += 1
    prog.progress(i / steps, "Writing the workbook...")
    opts = X.Options(depts=depts, sections=secs, top_n=top_n, end_month=end_month, cap=cap, floor=floor, first_year=first_year,
                     exclude=excl, workbook_claims_mode=wb_mode, claims_growth_cap=ccap, title=title, prepared_by=who)
    data = X.build(ds, opts, ml_results)
    prog.progress(1.0, "Done")
    st.session_state["_report"] = (data, f"GDIPLC_Report_{'_'.join(X.SHORT[d] for d in depts)}_{ds.prem_cut:%b%Y}.xlsx")
    st.success(f"Report ready: {len(depts)} business line(s), {len(secs)} section(s) each, plus a Summary sheet.")

if "_report" in st.session_state:
    data, fname = st.session_state["_report"]
    st.download_button("⬇️ Download the Excel report", data, fname,
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")

with st.expander("What goes into each section"):
    st.markdown("""
| Section | Sheet | Contents |
|---|---|---|
| Key insights | `1.Insights` | The numbered management notes (profitability, concentration, dormant clients, outlook, actions) and the method notes |
| Premium vs claims | `2.Prem_vs_Claims` | KPIs, yearly premium / claims / profit / claims ratio (live formulas), combo chart |
| Top clients | `3.Top_Clients` | Top payers and top claimants for every year, bar charts for the latest year |
| Client profitability | `4.Client_Profit` | Premium, claims, profit and claims ratio per client, concentration note, clients gone quiet |
| Client outlook | `5.Client_Outlook` | Projected premium and claims per client (Method 1 / 2 / mid-point as formulas), total for the line from the best forecasting model |
| Growth-rate vs forecast model | `6.Growth_vs_Model` | Remaining months of the year: report method (New / Existing) beside the best model's forecast (e.g. Holt-Winters, SARIMA), full year and Q4 |
| Premium forecast | `7.Premium_Forecast` | Monthly forecast by the best model, 80% range, accuracy of all 7 models, line chart |
| Claims forecast | `8.Claims_Forecast` | Monthly claims forecast by the best model, accuracy (incl. 7-month totals), projected yearly claims ratio |
| Monthly data | `9.Monthly_Data` | Month-by-month premium, claims and claims ratio, filterable |
""")
