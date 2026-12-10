"""Build a formatted Excel management report (premium vs claims, client outlook, growth-rate and statistical / machine-learning forecasts)
from whatever register data is loaded. Pure python + xlsxwriter: native Excel charts, live formulas for the
derived columns (profit, claims ratio, mid-point), and the auto-generated insight notes."""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import analysis as A
import forecasting as F
from registers import ALL, OTHER, Dataset

SECTIONS = {
    "insights": "Key insights & method notes",
    "pvc": "Premium vs claims by year (profit / loss, claims ratio)",
    "top": "Top payers and top claimants by year",
    "profit": "Client profitability & concentration (incl. dormant clients)",
    "outlook": "Client outlook - premium and claims (growth-rate method + best forecasting model as a check)",
    "growth": "Rest-of-year forecast: growth-rate (New / Existing) vs the best forecasting model",
    "ml_prem": "Premium forecast by the best model (monthly, 80% range, accuracy of all 7 models)",
    "ml_claims": "Claims forecast by the best model and projected claims ratio",
    "data": "Monthly premium & claims data",
}
SHORT = {"ALL BUSINESS": "ALL", "MARINE": "MAR", "FIRE": "FIR", "MISC": "MSC", "MOTOR": "MTR", "ENGINEERING": "ENG", "AVIATION": "AVN"}
GREEN, LIGHT, AMBER, RED, GREY = "#0B5D3B", "#EAF3EE", "#F2A900", "#C8553D", "#6B7B74"


@dataclass
class Options:
    depts: list[str]
    sections: list[str] = field(default_factory=lambda: list(SECTIONS))
    top_n: int = 5
    end_month: int = 4
    cap: float = 1.0
    floor: float = -1.0
    first_year: int = 2021
    exclude: dict[str, list[str]] = field(default_factory=dict)      # dept -> excluded clients
    workbook_claims_mode: bool = False
    claims_growth_cap: float | None = None
    title: str = "GDIPLC Management Report - Premium vs Claims"
    prepared_by: str = ""


class _W:
    """Small helper around one xlsxwriter workbook."""

    def __init__(self, buf):
        import xlsxwriter
        self.wb = xlsxwriter.Workbook(buf, {"in_memory": True, "nan_inf_to_errors": True})
        wb = self.wb
        self.f = {
            "title": wb.add_format({"bold": True, "font_size": 15, "font_color": GREEN}),
            "sub": wb.add_format({"italic": True, "font_color": GREY}),
            "h": wb.add_format({"bold": True, "font_size": 12, "font_color": "white", "bg_color": GREEN}),
            "th": wb.add_format({"bold": True, "bg_color": LIGHT, "border": 1, "text_wrap": True, "valign": "top"}),
            "txt": wb.add_format({"border": 1}),
            "num": wb.add_format({"num_format": "#,##0.00", "border": 1}),
            "num1": wb.add_format({"num_format": "#,##0.0", "border": 1}),
            "pct": wb.add_format({"num_format": "0.0%", "border": 1}),
            "pctp": wb.add_format({"num_format": "+0.0%;-0.0%;0.0%", "border": 1}),
            "bold_num": wb.add_format({"num_format": "#,##0.00", "border": 1, "bold": True, "bg_color": LIGHT}),
            "bold_pct": wb.add_format({"num_format": "0.0%", "border": 1, "bold": True, "bg_color": LIGHT}),
            "bold_txt": wb.add_format({"border": 1, "bold": True, "bg_color": LIGHT}),
            "wrap": wb.add_format({"text_wrap": True, "valign": "top"}),
            "kpi_l": wb.add_format({"bold": True, "font_color": GREY, "text_wrap": True}),
            "kpi_v": wb.add_format({"bold": True, "font_size": 16, "font_color": GREEN, "num_format": "#,##0.0"}),
            "kpi_p": wb.add_format({"bold": True, "font_size": 16, "font_color": GREEN, "num_format": "0.0%"}),
            "note": wb.add_format({"italic": True, "font_color": "#7A5B00", "bg_color": "#FFF6DB", "text_wrap": True, "valign": "top"}),
            "date": wb.add_format({"num_format": "mmm yyyy", "border": 1}),
        }

    def sheet(self, name: str):
        ws = self.wb.add_worksheet(name[:31])
        ws.hide_gridlines(2)
        ws.set_landscape()
        ws.set_paper(9)                                  # A4
        ws.fit_to_pages(1, 0)                            # one page wide when printed / saved as PDF
        ws.set_margins(0.4, 0.4, 0.5, 0.5)
        return ws

    def table(self, ws, r: int, c: int, df: pd.DataFrame, fmts: dict | None = None, index: bool = True, total_last: bool = False) -> tuple[int, int]:
        """Write df at (r, c) with a header row. Returns (first data row, last data row)."""
        fmts = fmts or {}
        cols = ([df.index.name or ""] if index else []) + [str(x) for x in df.columns]
        for j, h in enumerate(cols):
            ws.write(r, c + j, h, self.f["th"])
        for i, (idx, row) in enumerate(df.iterrows()):
            last = total_last and i == len(df) - 1
            j0 = 0
            if index:
                v = idx.strftime("%b %Y") if isinstance(idx, pd.Timestamp) else idx
                ws.write(r + 1 + i, c, v, self.f["bold_txt" if last else "txt"])
                j0 = 1
            for j, col in enumerate(df.columns):
                v = row[col]
                kind = fmts.get(col, "num" if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) else "txt")
                fmt = self.f[("bold_" + ("pct" if kind == "pct" else "num" if kind != "txt" else "txt")) if last else kind]
                if isinstance(v, pd.Timestamp):
                    ws.write_datetime(r + 1 + i, c + j0 + j, v.to_pydatetime(), self.f["date"])
                elif v is None or (isinstance(v, float) and not np.isfinite(v)):
                    ws.write_blank(r + 1 + i, c + j0 + j, None, fmt)
                elif isinstance(v, (bool, np.bool_)):
                    ws.write(r + 1 + i, c + j0 + j, "Yes" if v else "", fmt)
                else:
                    ws.write(r + 1 + i, c + j0 + j, v.item() if hasattr(v, "item") else v, fmt)
        return r + 1, r + len(df)

    def note(self, ws, r: int, c: int, text: str, width_cols: int = 10, height: int = 48):
        ws.merge_range(r, c, r, c + width_cols - 1, "Insight: " + text, self.f["note"])
        ws.set_row(r, height)


def _col(c: int) -> str:
    s = ""
    c += 1
    while c:
        c, rem = divmod(c - 1, 26)
        s = chr(65 + rem) + s
    return s


# ----------------------------------------------------------------------------- sections
def _insights(w: _W, ds, dept, o: Options, ml: dict):
    ws = w.sheet(f"{SHORT[dept]} 1.Insights")
    ws.set_column(0, 0, 4)
    ws.set_column(1, 1, 130)
    ws.write(0, 1, f"{o.title} - {dept.title()}", w.f["title"])
    ws.write(1, 1, f"Premium data to {ds.prem_max:%d %b %Y} (complete to {ds.prem_cut:%b %Y}); claims data to {ds.claims_max:%d %b %Y}. "
                   f"Source: {ds.source} registers. BDT crore." + (f" Prepared by {o.prepared_by}." if o.prepared_by else ""), w.f["sub"])
    ws.write(3, 1, "KEY INSIGHTS", w.f["h"])
    ins = A.key_insights(ds, dept, o.exclude.get(dept, []), o.end_month, o.cap, o.floor, o.first_year)
    if "premium" in ml:
        y, bt, fc = ml["premium"]
        nxt = fc[fc.index.year == ds.prem_cut.year + 1]
        if len(nxt) == 12:
            ins.insert(5, f"Machine-learning outlook - premium: {F.MODELS.get(fc['model'].iloc[0], 'best model')} forecasts "
                          f"{nxt.forecast.sum():,.1f} Cr for {ds.prem_cut.year + 1} (80% range {nxt.low.sum():,.0f}-{nxt.high.sum():,.0f} Cr), "
                          f"chosen as the most accurate of seven models in a rolling backtest.")
    for i, s in enumerate(ins, 1):
        ws.write(3 + i, 0, i)
        ws.write(3 + i, 1, s, w.f["wrap"])
        ws.set_row(3 + i, 15 * (1 + len(s) // 150) + 3)
    r = 5 + len(ins)
    ws.write(r, 1, "DEFINITIONS AND METHOD", w.f["h"])
    notes = [
        "Premium received = collections by credit date. Claims = claims paid (amount paid + survey fees) by payment date. Both cash-basis and gross.",
        "Profit / (loss) = premium received minus claims paid: a gross margin, not underwriting profit (no outstanding claims, commission, expenses or reinsurance).",
        "Client = group code; for generic groups (LIMITED COMPANY, INDIVIDUAL, PROPRIETOR) the customer / insured name. Smaller clients are pooled as "
        f"'{OTHER}' (their totals are exact; they are not ranked).",
        f"Client premium outlook: same months last year x (1 + client growth Jan-cut, capped {o.floor:+.0%} to {o.cap:+.0%}), and the same using two years "
        "back; mid-point = average (if one base is zero the other is used). Excluded clients are set to 0.",
        "Client claims outlook: the client's claims in the same months of the two earlier years x (1 + business-line claims growth Jan-cut); mid-point = average."
        + (" Workbook mode: Method 1 uses 0% growth, as in the original workbook." if o.workbook_claims_mode else ""),
        "Rest-of-year growth-rate forecast: built separately for New and Existing/Renewal business, Method 1 (vs last year) and Method 2 (vs two years back), mid-point headline.",
        "Machine-learning forecasts: seven models (seasonal naive, growth-rate, Holt-Winters, SARIMA, Ridge regression, MLP neural network, ensemble) are "
        "backtested by forecasting up to 14-15 months ahead from every month since Dec 2023; the most accurate is used. The 80% range comes from its own past errors.",
        f"Excluded clients: {', '.join(o.exclude.get(dept, [])) or 'none'}.",
    ]
    for i, s in enumerate(notes, 1):
        ws.write(r + i, 0, i)
        ws.write(r + i, 1, s, w.f["wrap"])
        ws.set_row(r + i, 15 * (1 + len(s) // 150) + 3)


def _pvc(w: _W, ds, dept, o: Options):
    ws = w.sheet(f"{SHORT[dept]} 2.Prem_vs_Claims")
    ws.set_column(0, 0, 3)
    ws.set_column(1, 1, 30)
    ws.set_column(2, 7, 15)
    k = A.kpis(ds, dept)
    yr = k["year"]
    ws.write(0, 1, f"{dept.title()} - premium received vs claims paid (BDT Cr)", w.f["title"])
    kp = [(f"Premium received Jan-{A.mon(k['prem_month'])} {yr}", k["premium"], "kpi_v", f"vs prev yr {A.fmt_pct(k['premium_growth'])}"),
          (f"Claims paid Jan-{A.mon(k['claims_month'])} {yr}", k["claims"], "kpi_v", f"vs prev yr {A.fmt_pct(k['claims_growth'])}"),
          (f"Claims ratio Jan-{A.mon(k['common_month'])} {yr}", k["ratio"], "kpi_p", f"vs {A.fmt_pct(k['ratio_prev'], False)} prev yr")]
    for j, (l, v, f, d) in enumerate(kp):
        ws.write(2, 1 + j * 2, l, w.f["kpi_l"])
        ws.write(3, 1 + j * 2, v, w.f[f])
        ws.write(4, 1 + j * 2, d, w.f["sub"])
    yp = A.yearly_pvc(ds, dept, o.first_year)
    r0 = 6
    t = yp.set_index("Period")[["Premium received", "Claims paid"]]
    t["Profit / (loss)"] = 0.0
    t["Claims ratio"] = 0.0
    t["Result"] = ""
    a, b = w.table(ws, r0, 1, t, {"Claims ratio": "pct", "Result": "txt"})
    for r in range(a, b + 1):                          # live formulas
        x = r + 1
        rv = yp.iloc[r - a]
        ws.write_formula(r, 4, f"=C{x}-D{x}", w.f["num"], rv["Profit / (loss)"])
        ws.write_formula(r, 5, f"=IF(C{x}>0,D{x}/C{x},\"\")", w.f["pct"], rv["Claims ratio"])
        ws.write_formula(r, 6, f"=IF(E{x}>=0,\"Profit\",\"Loss\")", w.f["txt"], rv["Result"])
    ch = w.wb.add_chart({"type": "column"})
    n_full = len(yp) - 1                               # exclude the 'comparable' row from the chart
    sh = ws.get_name()
    ch.add_series({"name": "Premium received", "categories": [sh, a, 1, a + n_full - 1, 1], "values": [sh, a, 2, a + n_full - 1, 2], "fill": {"color": GREEN}})
    ch.add_series({"name": "Claims paid", "categories": [sh, a, 1, a + n_full - 1, 1], "values": [sh, a, 3, a + n_full - 1, 3], "fill": {"color": RED}})
    ln = w.wb.add_chart({"type": "line"})
    ln.add_series({"name": "Claims ratio", "categories": [sh, a, 1, a + n_full - 1, 1], "values": [sh, a, 5, a + n_full - 1, 5],
                   "y2_axis": True, "line": {"color": AMBER, "width": 2.5}, "marker": {"type": "circle"}, "data_labels": {"value": True, "num_format": "0%"}})
    ch.combine(ln)
    ch.set_title({"name": f"{dept.title()}: premium vs claims by year"})
    ch.set_y_axis({"name": "BDT Cr", "num_format": "#,##0"})
    ln.set_y2_axis({"name": "Claims ratio", "num_format": "0%"})
    ch.set_legend({"position": "bottom"})
    ch.set_size({"width": 760, "height": 340})
    ws.insert_chart(b + 3, 1, ch)
    full = yp.iloc[:-2]
    if len(full):
        ratio = full["Claims paid"].sum() / full["Premium received"].sum()
        w.note(ws, b + 22, 1, f"Over {full.Period.iloc[0]}-{full.Period.iloc[-1]} the claims ratio was {ratio:.1%}; in Jan-{A.mon(k['common_month'])} {yr} "
                              f"it is {k['ratio']:.1%} against {k['ratio_prev']:.1%} a year earlier. Gross cash margin: outstanding claims, "
                              f"commission, expenses and reinsurance are not deducted.", 7)


def _top(w: _W, ds, dept, o: Options):
    ws = w.sheet(f"{SHORT[dept]} 3.Top_Clients")
    ws.set_column(0, 0, 4)
    ws.set_column(1, 40, 14)
    ws.write(0, 0, f"{dept.title()} - top {o.top_n} clients by premium paid and by claims paid (BDT Cr)", w.f["title"])
    ws.write(1, 0, "Past years are full calendar years; the latest year is January to the data cut-off.", w.f["sub"])
    r = 3
    out = {}
    for kind in ["premium", "claims"]:
        ws.write(r, 0, f"TOP {o.top_n} BY {kind.upper()} PAID", w.f["h"])
        tops = A.top_by_year(ds, dept, kind, o.top_n, o.first_year)
        out[kind] = tops
        tt = A.top_table(tops)
        a, b = w.table(ws, r + 1, 0, tt)
        for j, c in enumerate(tt.columns):
            if c.endswith("client"):
                ws.set_column(1 + j, 1 + j, 30)
        r = b + 3
    sh = ws.get_name()
    latest = list(out["premium"])[-1]
    latest_c = list(out["claims"])[-1] if out["claims"] else latest
    ws.write(r, 1, f"LATEST YEAR - payers {latest}, claimants {latest_c}", w.f["h"])
    lp = out["premium"][latest].rename("Premium").to_frame()
    lc = out["claims"].get(latest_c, pd.Series(dtype=float)).rename("Claims").to_frame()
    lp.index.name = lc.index.name = "Client"
    a1, b1 = w.table(ws, r + 1, 1, lp)
    a2, b2 = w.table(ws, r + 1, 5, lc)
    ws.set_column(1, 1, 34)
    ws.set_column(5, 5, 34)
    for (a, b, c0, nm, col) in [(a1, b1, 1, "Top payers", GREEN), (a2, b2, 5, "Top claimants", RED)]:
        if b < a:
            continue
        ch = w.wb.add_chart({"type": "bar"})
        ch.add_series({"name": nm, "categories": [sh, a, c0, b, c0], "values": [sh, a, c0 + 1, b, c0 + 1], "fill": {"color": col},
                       "data_labels": {"value": True, "num_format": "0.0"}})
        ch.set_title({"name": f"{nm} {latest if c0 == 1 else latest_c}"})
        ch.set_y_axis({"reverse": True})
        ch.set_legend({"none": True})
        ch.set_size({"width": 480, "height": 300})
        ws.insert_chart(max(b1, b2) + 3, c0, ch)
    both = sorted(set(out["premium"][latest].index) & set(out["claims"].get(latest_c, pd.Series(dtype=float)).index))
    w.note(ws, max(b1, b2) + 19, 0, (f"{', '.join(both)} {'is' if len(both) == 1 else 'are'} among both the top payers and the top claimants in {latest}: "
                                     "the accounts to watch most closely at renewal.") if both else
           f"In {latest} none of the top payers is also a top claimant.", 9)


def _profit(w: _W, ds, dept, o: Options):
    ws = w.sheet(f"{SHORT[dept]} 4.Client_Profit")
    ws.set_column(0, 0, 40)
    ws.set_column(1, 8, 15)
    ws.write(0, 0, f"{dept.title()} - client profitability, {o.first_year} to latest (BDT Cr)", w.f["title"])
    cp = A.client_profitability(ds, dept, max(8, o.top_n), o.first_year)
    t = cp[["Premium", "Claims paid"]].copy()
    t["Profit / (loss)"] = 0.0
    t["Claims ratio"] = 0.0
    t["Share of all claims"] = cp["Share of all claims"]
    t["Share of all premium"] = cp["Share of all premium"]
    a, b = w.table(ws, 2, 0, t, {"Claims ratio": "pct", "Share of all claims": "pct", "Share of all premium": "pct"}, total_last=True)
    for r in range(a, b + 1):
        x = r + 1
        fb = "bold_" if r == b else ""
        rv = cp.iloc[r - a]
        ws.write_formula(r, 3, f"=B{x}-C{x}", w.f[fb + "num"], rv["Profit / (loss)"])
        ws.write_formula(r, 4, f"=IF(B{x}>0,C{x}/B{x},\"\")", w.f[fb + "pct"], rv["Claims ratio"])
    sh = ws.get_name()
    ch = w.wb.add_chart({"type": "column"})
    if b - 1 >= a:
        ch.add_series({"name": "Premium", "categories": [sh, a, 0, b - 1, 0], "values": [sh, a, 1, b - 1, 1], "fill": {"color": GREEN}})
        ch.add_series({"name": "Claims paid", "categories": [sh, a, 0, b - 1, 0], "values": [sh, a, 2, b - 1, 2], "fill": {"color": RED}})
        ch.set_title({"name": "Premium vs claims by client"})
        ch.set_legend({"position": "bottom"})
        ch.set_size({"width": 760, "height": 320})
        ws.insert_chart(b + 3, 0, ch)
    cn = A.concentration(ds, dept, o.first_year)
    r = b + 21
    w.note(ws, r, 0, (f"Claims are concentrated: {' and '.join(cn['top2_claimants'])} are {cn['top2_claims_share']:.0%} of claims paid since "
                      f"{o.first_year}. " if cn["top2_claimants"] else "No client claims in the period. ")
           + (f"The top 5 payers bring {cn['top5_prem_share']:.0%} of {ds.prem_cut.year} premium; {cn['top1_prem']} alone {cn['top1_prem_share']:.0%}."
              if cn["top1_prem"] else ""), 7)
    dor = A.dormant_clients(ds, dept)
    r += 2
    ws.write(r, 0, "LARGE CLIENTS WITH NO PREMIUM IN THE LAST 4 MONTHS (confirm renewal status)", w.f["h"])
    if dor.empty:
        ws.write(r + 1, 0, "None.")
    else:
        dor.index.name = "Client"
        w.table(ws, r + 1, 0, dor)


def _outlook(w: _W, ds, dept, o: Options, ml: dict):
    ws = w.sheet(f"{SHORT[dept]} 5.Client_Outlook")
    ws.set_column(0, 0, 4)
    ws.set_column(1, 1, 40)
    ws.set_column(2, 9, 15)
    excl = o.exclude.get(dept, [])
    pp, wnd, ctx = A.project_premium_clients(ds, dept, o.end_month, o.cap, o.floor, excl)
    pc, wc, cctx = A.project_claims_clients(ds, dept, o.end_month, o.workbook_claims_mode, o.claims_growth_cap)
    ws.write(0, 1, f"{dept.title()} - client outlook (BDT Cr)", w.f["title"])
    # ---- premium
    ws.write(2, 1, f"TOP {o.top_n} CLIENTS EXPECTED TO PAY MOST - {wnd.label.upper()}", w.f["h"])
    base = [c for c in pp.columns if c.startswith("Same months last year")][0]
    base2 = [c for c in pp.columns if c.startswith("Same months 2 yrs")][0]
    g1 = [c for c in pp.columns if c.startswith("Growth vs")][0]
    g2 = [c for c in pp.columns if c.startswith("Growth vs")][1]
    top = pp.drop(OTHER, errors="ignore").head(o.top_n)
    t = pd.DataFrame({"Client": top.index, base: top[base].values, g1: top[g1].values, "Method 1": 0.0,
                      base2: top[base2].values, g2: top[g2].values, "Method 2": 0.0, "Projected (mid-point)": 0.0}).set_index("Client")
    t.index.name = "Client"
    a, b = w.table(ws, 3, 1, t, {g1: "pctp", g2: "pctp"})
    for r in range(a, b + 1):                          # B client | C base1 | D g1 | E M1 | F base2 | G g2 | H M2 | I mid
        x = r + 1
        rv = top.iloc[r - a]
        ws.write_formula(r, 4, f"=C{x}*(1+D{x})", w.f["num"], rv["Method 1"])
        ws.write_formula(r, 7, f"=F{x}*(1+G{x})", w.f["num"], rv["Method 2"])
        if rv["Excluded"]:
            ws.write(r, 8, 0.0, w.f["num"])
            ws.write_comment(r, 8, "Excluded from the projection (set to 0).")
        else:
            ws.write_formula(r, 8, f"=IF(F{x}=0,E{x},IF(C{x}=0,H{x},AVERAGE(E{x},H{x})))", w.f["num"], rv["Projected premium (used)"])
    ws.write(b + 1, 1, f"Top {o.top_n} total", w.f["bold_txt"])
    for c in (2, 4, 5, 7, 8):
        if b >= a:
            ws.write_formula(b + 1, c, f"=SUM({_col(c)}{a + 1}:{_col(c)}{b + 1})", w.f["bold_num"])
        else:
            ws.write(b + 1, c, 0.0, w.f["bold_num"])
    r = b + 3
    ws.write(r, 1, f"All {dept.title()} clients, same months last year (actual)")
    ws.write(r, 2, ctx["total_last_year"], w.f["num"])
    ws.write(r + 1, 1, f"All {dept.title()} clients, projected by growth rate")
    ws.write(r + 1, 2, ctx["total_projected"], w.f["num"])
    if "premium" in ml:
        f, lo, hi, n = _wsum(ml["premium"][2], wnd.start, wnd.end)
        months = len(pd.date_range(wnd.start, wnd.end, freq="MS"))
        if n == months:
            ws.write(r + 2, 1, f"Machine-learning forecast for the line ({F.MODELS.get(ml['premium'][2]['model'].iloc[0], '')})")
            ws.write(r + 2, 2, f, w.f["num"])
            ws.write(r + 2, 3, f"80% range {lo:,.1f} - {hi:,.1f}", w.f["sub"])
    if excl:
        ws.write(r + 3, 1, f"Excluded (set to 0): {', '.join(excl)}. If they resumed at their own growth rate: {ctx['excluded_upper']:,.1f} Cr (upper bound).", w.f["sub"])
    sh = ws.get_name()
    ch = w.wb.add_chart({"type": "column"})
    for col, nm, colr in ([(4, "Method 1", GREY), (7, "Method 2", "#2F6690"), (8, "Mid-point", GREEN)] if b >= a else []):
        ch.add_series({"name": nm, "categories": [sh, a, 1, b, 1], "values": [sh, a, col, b, col], "fill": {"color": colr}})
    ch.set_title({"name": f"Projected premium, {wnd.label}"})
    ch.set_legend({"position": "bottom"})
    ch.set_size({"width": 720, "height": 300})
    if b >= a:
        ws.insert_chart(r + 5, 1, ch)
    # ---- claims
    r = r + 22
    ws.write(r, 1, f"TOP {o.top_n} CLIENTS EXPECTED TO CLAIM MOST - {wc.label.upper()}", w.f["h"])
    bc = [c for c in pc.columns if c.startswith("Same months last year")][0]
    bc2 = [c for c in pc.columns if c.startswith("Same months 2 yrs")][0]
    topc = pc.drop(OTHER, errors="ignore").head(o.top_n)
    tc = pd.DataFrame({"Client": topc.index, bc: topc[bc].values, "Growth applied (M1)": cctx["growth_1_used"], "Method 1": 0.0,
                       bc2: topc[bc2].values, "Growth applied (M2)": cctx["growth_2"], "Method 2": 0.0, "Projected (mid-point)": 0.0}).set_index("Client")
    a, b = w.table(ws, r + 1, 1, tc, {"Growth applied (M1)": "pctp", "Growth applied (M2)": "pctp"})
    for rr in range(a, b + 1):
        x = rr + 1
        rv = topc.iloc[rr - a]
        ws.write_formula(rr, 4, f"=C{x}*(1+D{x})", w.f["num"], rv["Method 1"])
        ws.write_formula(rr, 7, f"=F{x}*(1+G{x})", w.f["num"], rv["Method 2"])
        ws.write_formula(rr, 8, f"=IF(F{x}=0,E{x},IF(C{x}=0,H{x},AVERAGE(E{x},H{x})))", w.f["num"], rv["Projected claims (mid-point)"])
    ws.write(b + 1, 1, f"Top {o.top_n} total", w.f["bold_txt"])
    for c in (2, 4, 5, 7, 8):
        if b >= a:
            ws.write_formula(b + 1, c, f"=SUM({_col(c)}{a + 1}:{_col(c)}{b + 1})", w.f["bold_num"])
        else:
            ws.write(b + 1, c, 0.0, w.f["bold_num"])
    rr = b + 3
    ws.write(rr, 1, f"All {dept.title()} clients, same months last year (actual)")
    ws.write(rr, 2, cctx["total_last_year"], w.f["num"])
    ws.write(rr + 1, 1, f"All {dept.title()} clients, projected by growth rate")
    ws.write(rr + 1, 2, cctx["total_projected"], w.f["num"])
    if "claims" in ml:
        f, lo, hi, n = _wsum(ml["claims"][2], wc.start, wc.end)
        if n == len(pd.date_range(wc.start, wc.end, freq="MS")):
            ws.write(rr + 2, 1, f"{F.MODELS.get(ml['claims'][2]['model'].iloc[0], 'Model')} claims forecast for the line")
            ws.write(rr + 2, 2, f, w.f["num"])
            ws.write(rr + 2, 3, f"80% range {lo:,.1f} - {hi:,.1f}", w.f["sub"])
    if o.claims_growth_cap is None and max(abs(cctx["growth_1"]), abs(cctx["growth_2"])) > 0.5:
        ws.write(rr + 4, 1, f"Caution: the line's claims growth is extreme ({A.fmt_pct(cctx['growth_1'])} / {A.fmt_pct(cctx['growth_2'])}), usually from a few "
                            "very large losses; the client claims projection is likely overstated. Compare with the forecasting-model figure.", w.f["sub"])
    if o.workbook_claims_mode:
        ws.write(rr + 3, 1, f"Workbook mode: Method 1 growth set to 0% as in the original workbook (correct value {A.fmt_pct(cctx['growth_1'])}).", w.f["sub"])
    msg = (f"Premium: the top {o.top_n} clients are expected to pay {top['Projected premium (used)'].sum():.1f} Cr over {wnd.label}, led by "
           f"{top.index[0]} ({top['Projected premium (used)'].iloc[0]:.1f} Cr). " if len(top) else "No client premium to project. ")
    msg += (f"Claims: the top {o.top_n} may claim {topc['Projected claims (mid-point)'].sum():.1f} Cr over {wc.label}, led by {topc.index[0]}."
            if len(topc) and topc['Projected claims (mid-point)'].sum() > 0 else f"No claims history in the base months for {wc.label}.")
    w.note(ws, rr + 5, 1, msg, 8)


def _wsum(fc, start, end):
    f = fc[(fc.index >= start) & (fc.index <= end)]
    return float(f.forecast.sum()), float(f.low.sum()), float(f.high.sum()), len(f)


def _growth(w: _W, ds, dept, o: Options, ml: dict):
    g = A.growth_rate_rest_of_year(ds, dept)
    if g["month"] == 12:
        return
    ws = w.sheet(f"{SHORT[dept]} 6.Growth_vs_Model")
    ws.set_column(0, 0, 14)
    ws.set_column(1, 9, 15)
    yr = g["year"]
    MN = F.MODELS.get(str(ml["premium"][2]["model"].iloc[0]), "model") if "premium" in ml else "model"
    ws.write(0, 0, f"{dept.title()} - {g['window']} forecast: growth-rate (report) vs {MN} (BDT Cr)", w.f["title"])
    bm = g["by_month"].rename(columns={"last_year": f"Actual {yr - 1}", "two_years_back": f"Actual {yr - 2}", "m1": "Method 1",
                                        "m2": "Method 2", "mid": "Mid-point"}).copy()
    if "premium" in ml:
        fc = ml["premium"][2]
        bm[f"{MN} forecast"] = fc.forecast.reindex(bm.index).values
        bm[f"{MN} low"] = fc.low.reindex(bm.index).values
        bm[f"{MN} high"] = fc.high.reindex(bm.index).values
    bm.index.name = "Month"
    a, b = w.table(ws, 2, 0, bm)
    for r in range(a, b + 1):
        ws.write_formula(r, 5, f"=AVERAGE(D{r + 1},E{r + 1})", w.f["num"], bm["Mid-point"].iloc[r - a])
    ws.write(b + 1, 0, "Total", w.f["bold_txt"])
    for c in range(1, len(bm.columns) + 1):
        ws.write_formula(b + 1, c, f"=SUM({_col(c)}{a + 1}:{_col(c)}{b + 1})", w.f["bold_num"])
    r = b + 3
    rows = [(f"Collection Jan-{A.mon(g['month'])} {yr}", g["ytd"]), (f"Growth-rate full year {yr}", g["full_year"]),
            (f"Full year {yr - 1} (actual)", g["prev_full"])]
    if "premium" in ml:
        rows.append((f"{MN} full year {yr}", g["ytd"] + _wsum(ml["premium"][2], bm.index[0], bm.index[-1])[0]))
    if not np.isnan(g["q4"]):
        rows += [(f"Q4 {yr} estimate (growth-rate)", g["q4"]), (f"Q4 {yr - 1} actual", g["q4_prev"])]
    for i, (l, v) in enumerate(rows):
        ws.write(r + i, 0, l)
        ws.write(r + i, 2, v, w.f["num"])
    ws.set_column(0, 0, 32)
    sh = ws.get_name()
    ch = w.wb.add_chart({"type": "line"})
    for col, nm, colr in [(1, f"Actual {yr - 1}", "#2F6690"), (2, f"Actual {yr - 2}", GREY), (5, "Growth-rate mid-point", AMBER)] + \
            ([(6, f"{MN} forecast", "#7B2CBF")] if "premium" in ml else []):
        ch.add_series({"name": nm, "categories": [sh, a, 0, b, 0], "values": [sh, a, col, b, col], "line": {"color": colr, "width": 2.25},
                       "marker": {"type": "circle"}})
    ch.set_title({"name": f"{g['window']}: growth-rate vs {MN}"})
    ch.set_legend({"position": "bottom"})
    ch.set_size({"width": 720, "height": 320})
    ws.insert_chart(r + len(rows) + 1, 0, ch)
    st = pd.DataFrame({k: {"Growth vs last year": v[0], "Growth vs 2 yrs back": v[1]} for k, v in g["growth"].items()}).T
    st.index = ["New", "Existing / Renewal"]
    st.index.name = "Status"
    w.table(ws, r + len(rows) + 19, 0, st, {"Growth vs last year": "pctp", "Growth vs 2 yrs back": "pctp"})


def _ml(w: _W, ds, dept, o: Options, kind: str, res, prem_res=None):
    y, bt, fc = res
    nm = "Premium" if kind == "premium" else "Claims"
    ws = w.sheet(f"{SHORT[dept]} {'7.Premium_Forecast' if kind == 'premium' else '8.Claims_Forecast'}")
    ws.set_column(0, 0, 12)
    ws.set_column(1, 8, 14)
    best = str(fc["model"].iloc[0])
    lb = F.leaderboard(bt)
    ws.write(0, 0, f"{dept.title()} - {nm.lower()} forecast by {F.MODELS.get(best, best)} (best of 7 models in backtest, BDT Cr)", w.f["title"])
    hist = y[y.index > y.index[-1] - pd.DateOffset(months=24)]
    t = pd.DataFrame({"Actual": hist}).reindex(hist.index.union(fc.index))
    t[f"{F.MODELS.get(best, best)} forecast"] = fc.forecast
    t["Low (10%)"] = fc.low
    t["High (90%)"] = fc.high
    t.index.name = "Month"
    a, b = w.table(ws, 2, 0, t)
    sh = ws.get_name()
    ch = w.wb.add_chart({"type": "line"})
    ch.add_series({"name": "Actual", "categories": [sh, a, 0, b, 0], "values": [sh, a, 1, b, 1], "line": {"color": GREEN if kind == "premium" else RED, "width": 2.25}})
    ch.add_series({"name": f"{F.MODELS.get(best, best)} forecast", "categories": [sh, a, 0, b, 0], "values": [sh, a, 2, b, 2], "line": {"color": AMBER, "width": 2.25, "dash_type": "dash"}})
    ch.add_series({"name": "Low (10%)", "categories": [sh, a, 0, b, 0], "values": [sh, a, 3, b, 3], "line": {"color": "#BBBBBB", "width": 1}})
    ch.add_series({"name": "High (90%)", "categories": [sh, a, 0, b, 0], "values": [sh, a, 4, b, 4], "line": {"color": "#BBBBBB", "width": 1}})
    ch.set_title({"name": f"{dept.title()} {nm.lower()}: actual and forecast"})
    ch.set_x_axis({"num_format": "mmm yy", "date_axis": True})
    ch.set_legend({"position": "bottom"})
    ch.set_size({"width": 760, "height": 340})
    ws.insert_chart(2, 7, ch)
    r = b + 3
    ws.write(r, 0, "MODEL ACCURACY (rolling backtest, lower error is better)", w.f["h"])
    lbs = lb[["WAPE %", "Bias %", "Next-2-month total error %"]].copy()
    if kind == "claims":
        lbs["7-month total error %"] = F.window_total_error(bt, 7).reindex(lbs.index)
    lbs.index = [F.MODELS[i] for i in lbs.index]
    lbs.index.name = "Model"
    a2, b2 = w.table(ws, r + 1, 0, lbs.round(1))
    ws.set_column(0, 0, 32)
    yr = (ds.prem_cut if kind == "premium" else ds.claims_cut).year
    nxt = fc[fc.index.year == yr + 1]
    msg = (f"{F.MODELS.get(best, best)} misses single months by about {lb.loc[best, 'WAPE %']:.0f}% in the backtest. "
           + (f"Forecast for {yr + 1}: {nxt.forecast.sum():,.1f} Cr (80% range {nxt.low.sum():,.0f}-{nxt.high.sum():,.0f}). " if len(nxt) == 12 else ""))
    if kind == "claims" and prem_res is not None:
        py, _, pfc = prem_res
        cy = pd.concat([y, fc.forecast]).groupby(lambda d: d.year).sum()
        pyy = pd.concat([py, pfc.forecast]).groupby(lambda d: d.year).sum()
        cr = pd.DataFrame({"Premium": pyy, "Claims": cy}).dropna()
        cr = cr[cr.index >= o.first_year]
        cr["Claims ratio"] = 0.0
        cr["Basis"] = ["actual" if i < yr else ("actual + forecast" if i == yr else "forecast") for i in cr.index]
        cr.index = cr.index.astype(str)
        cr.index.name = "Year"
        rr = b2 + 3
        ws.write(rr, 0, "YEARLY CLAIMS RATIO - ACTUAL AND FORECAST", w.f["h"])
        a3, b3 = w.table(ws, rr + 1, 0, cr, {"Claims ratio": "pct", "Basis": "txt"})
        for x in range(a3, b3 + 1):
            rv = cr.iloc[x - a3]
            ws.write_formula(x, 3, f"=IF(B{x + 1}>0,C{x + 1}/B{x + 1},\"\")", w.f["pct"], rv["Claims"] / rv["Premium"] if rv["Premium"] else "")
        if str(yr + 1) in cr.index:
            msg += f"Implied {yr + 1} claims ratio about {cr.loc[str(yr + 1), 'Claims'] / cr.loc[str(yr + 1), 'Premium']:.0%}. "
        msg += "Claims are lumpy: rely on totals and the range, not single months."
        w.note(ws, b3 + 2, 0, msg, 6, 60)
    else:
        w.note(ws, b2 + 2, 0, msg, 6, 48)


def _data(w: _W, ds, dept, o: Options):
    ws = w.sheet(f"{SHORT[dept]} 9.Monthly_Data")
    ws.set_column(0, 0, 12)
    ws.set_column(1, 4, 15)
    p = A.premium_series(ds, dept, f"{o.first_year}-01-01")
    c = A.claims_series(ds, dept, f"{o.first_year}-01-01")
    t = pd.DataFrame({"Premium received": p, "Claims paid": c})
    t["Claims ratio"] = 0.0
    t.index.name = "Month"
    ws.write(0, 0, f"{dept.title()} - monthly premium received and claims paid (BDT Cr)", w.f["title"])
    a, b = w.table(ws, 2, 0, t, {"Claims ratio": "pct"})
    for r in range(a, b + 1):
        rv = t.iloc[r - a]
        ws.write_formula(r, 3, f"=IF(AND(B{r + 1}>0,C{r + 1}<>\"\"),C{r + 1}/B{r + 1},\"\")", w.f["pct"],
                         rv["Claims paid"] / rv["Premium received"] if rv["Premium received"] > 0 else "")
    ws.autofilter(2, 0, b, 3)
    ws.freeze_panes(3, 1)


def _summary(w: _W, ds, o: Options, mls: dict, sheet_names: list[str]):
    ws = w.sheet("Summary")
    ws.set_column(0, 0, 18)
    ws.set_column(1, 10, 16)
    ws.write(0, 0, o.title, w.f["title"])
    ws.write(1, 0, f"Generated {pd.Timestamp.now():%d %b %Y %H:%M}. Premium data to {ds.prem_max:%d %b %Y}; claims data to {ds.claims_max:%d %b %Y}. "
                   f"BDT crore." + (f" Prepared by {o.prepared_by}." if o.prepared_by else ""), w.f["sub"])
    rows = []
    for d in o.depts:
        k = A.kpis(ds, d)
        r = {"Business line": d.title(), f"Premium Jan-{A.mon(k['prem_month'])} {k['year']}": k["premium"], "Premium growth": k["premium_growth"],
             f"Claims Jan-{A.mon(k['claims_month'])} {k['year']}": k["claims"], "Claims growth": k["claims_growth"], "Claims ratio YTD": k["ratio"],
             "Claims ratio prev yr": k["ratio_prev"]}
        ml = mls.get(d, {})
        if "premium" in ml:
            fc = ml["premium"][2]
            nxt = fc[fc.index.year == k["year"] + 1]
            r[f"Forecast premium {k['year'] + 1}"] = nxt.forecast.sum() if len(nxt) == 12 else np.nan
            r["Premium model"] = F.MODELS.get(str(fc["model"].iloc[0]), "")
        if "claims" in ml:
            fc = ml["claims"][2]
            nxt = fc[fc.index.year == k["year"] + 1]
            r[f"Forecast claims {k['year'] + 1}"] = nxt.forecast.sum() if len(nxt) == 12 else np.nan
            r["Claims model"] = F.MODELS.get(str(fc["model"].iloc[0]), "")
        rows.append(r)
    t = pd.DataFrame(rows).set_index("Business line")
    pc = {c: ("pctp" if "growth" in c else "pct") for c in t.columns if "growth" in c or "ratio" in c}
    w.table(ws, 3, 0, t, pc)
    r = 5 + len(t)
    ws.write(r, 0, "Sheets in this report", w.f["h"])
    for i, nm in enumerate(sheet_names, 1):
        ws.write_url(r + i, 0, f"internal:'{nm}'!A1", string=nm)


def _sheet_plan(ds: Dataset, o: Options, ml_results: dict) -> list[str]:
    names = []
    for d in o.depts:
        ml, p = ml_results.get(d, {}), SHORT[d]
        for key, nm, ok in [("insights", "1.Insights", True), ("pvc", "2.Prem_vs_Claims", True), ("top", "3.Top_Clients", True),
                            ("profit", "4.Client_Profit", True), ("outlook", "5.Client_Outlook", True),
                            ("growth", "6.Growth_vs_Model", ds.prem_cut.month != 12), ("ml_prem", "7.Premium_Forecast", "premium" in ml),
                            ("ml_claims", "8.Claims_Forecast", "claims" in ml), ("data", "9.Monthly_Data", True)]:
            if key in o.sections and ok:
                names.append(f"{p} {nm}")
    return names


def build(ds: Dataset, o: Options, ml_results: dict[str, dict]) -> bytes:
    """ml_results: dept -> {'premium': (y, bt, fc), 'claims': (y, bt, fc)} (either may be missing)."""
    buf = io.BytesIO()
    w = _W(buf)
    _summary(w, ds, o, ml_results, _sheet_plan(ds, o, ml_results))
    for d in o.depts:
        ml = ml_results.get(d, {})
        if "insights" in o.sections:
            _insights(w, ds, d, o, ml)
        if "pvc" in o.sections:
            _pvc(w, ds, d, o)
        if "top" in o.sections:
            _top(w, ds, d, o)
        if "profit" in o.sections:
            _profit(w, ds, d, o)
        if "outlook" in o.sections:
            _outlook(w, ds, d, o, ml)
        if "growth" in o.sections:
            _growth(w, ds, d, o, ml)
        if "ml_prem" in o.sections and "premium" in ml:
            _ml(w, ds, d, o, "premium", ml["premium"])
        if "ml_claims" in o.sections and "claims" in ml:
            _ml(w, ds, d, o, "claims", ml["claims"], ml.get("premium"))
        if "data" in o.sections:
            _data(w, ds, d, o)
    w.wb.close()
    return buf.getvalue()
