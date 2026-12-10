"""Premium-vs-claims business analysis (the Marine Management Report logic, for any department).

Pure pandas, no streamlit, so the same functions feed the app pages, the Excel report builder and the chatbot.
All amounts are BDT crore. Premium = collections by credit date; claims = claims paid by payment date.
Both are cash-basis and gross: profit here is premium minus claims PAID (no outstanding claims, commission,
expenses or reinsurance), i.e. a gross margin, not underwriting profit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from registers import ALL, OTHER, Dataset

MS = pd.offsets.MonthBegin


# ----------------------------------------------------------------------------- helpers
def _prem(ds: Dataset, dept: str) -> pd.DataFrame:
    return ds.prem if dept == ALL else ds.prem[ds.prem.dept == dept]


def _clm(ds: Dataset, dept: str) -> pd.DataFrame:
    return ds.claims if dept == ALL else ds.claims[ds.claims.dept == dept]


def _win(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Rows with month in [start, end] (month starts, inclusive)."""
    return df[(df.month >= start) & (df.month <= end)]


def _sum(df: pd.DataFrame, col: str, start, end) -> float:
    return float(_win(df, start, end)[col].sum())


def _by_client(df: pd.DataFrame, col: str, start, end) -> pd.Series:
    return _win(df, start, end).groupby("client")[col].sum()


def ym(y: int, m: int) -> pd.Timestamp:
    return pd.Timestamp(year=y, month=m, day=1)


def pct(a: float, b: float) -> float:
    return a / b - 1 if b else np.nan


def fmt_pct(v: float, signed: bool = True) -> str:
    return "n/a" if v is None or pd.isna(v) else (f"{v * 100:+.1f}%" if signed else f"{v * 100:.1f}%")


def premium_series(ds: Dataset, dept: str, start: str = "2021-01-01") -> pd.Series:
    s = _prem(ds, dept).groupby("month").premium_cr.sum()
    s = s.reindex(pd.date_range(start, ds.prem_cut, freq="MS"), fill_value=0.0)
    s.name = dept
    return s


def claims_series(ds: Dataset, dept: str, start: str = "2016-01-01") -> pd.Series:
    s = _clm(ds, dept).groupby("month").claims_cr.sum()
    s = s.reindex(pd.date_range(start, ds.claims_cut, freq="MS"), fill_value=0.0)
    s.name = dept
    return s


# ----------------------------------------------------------------------------- headline KPIs
def kpis(ds: Dataset, dept: str) -> dict:
    p, c = _prem(ds, dept), _clm(ds, dept)
    pc, cc = ds.prem_cut, ds.claims_cut
    yr = pc.year
    pm, cm = pc.month, (cc.month if cc.year == yr else 12)
    prem = _sum(p, "premium_cr", ym(yr, 1), pc)
    prem_prev = _sum(p, "premium_cr", ym(yr - 1, 1), ym(yr - 1, pm))
    clm = _sum(c, "claims_cr", ym(yr, 1), ym(yr, cm))
    clm_prev = _sum(c, "claims_cr", ym(yr - 1, 1), ym(yr - 1, cm))
    common = min(pm, cm)
    pr_c = _sum(p, "premium_cr", ym(yr, 1), ym(yr, common))
    pr_c_prev = _sum(p, "premium_cr", ym(yr - 1, 1), ym(yr - 1, common))
    return dict(year=yr, prem_month=pm, claims_month=cm, common_month=common,
                premium=prem, premium_prev=prem_prev, premium_growth=pct(prem, prem_prev),
                claims=clm, claims_prev=clm_prev, claims_growth=pct(clm, clm_prev),
                ratio=clm / pr_c if pr_c else np.nan, ratio_prev=clm_prev / pr_c_prev if pr_c_prev else np.nan)


def mon(m: int) -> str:
    return pd.Timestamp(2000, m, 1).strftime("%b")


# ----------------------------------------------------------------------------- 3. yearly P vs C
def yearly_pvc(ds: Dataset, dept: str, first_year: int = 2021) -> pd.DataFrame:
    """Premium received vs claims paid by year, profit/(loss) and claims ratio.
    The latest (incomplete) year uses the months both registers cover, with the same months of last year beside it."""
    p, c = _prem(ds, dept), _clm(ds, dept)
    k = kpis(ds, dept)
    yr, cm = k["year"], k["common_month"]
    rows = []
    for y in range(first_year, yr):
        rows.append((str(y), _sum(p, "premium_cr", ym(y, 1), ym(y, 12)), _sum(c, "claims_cr", ym(y, 1), ym(y, 12))))
    lab = f"Jan-{mon(cm)}"
    rows.append((f"{yr} {lab}", _sum(p, "premium_cr", ym(yr, 1), ym(yr, cm)), _sum(c, "claims_cr", ym(yr, 1), ym(yr, cm))))
    rows.append((f"{yr - 1} {lab} (comparable)", _sum(p, "premium_cr", ym(yr - 1, 1), ym(yr - 1, cm)),
                 _sum(c, "claims_cr", ym(yr - 1, 1), ym(yr - 1, cm))))
    t = pd.DataFrame(rows, columns=["Period", "Premium received", "Claims paid"])
    t["Profit / (loss)"] = t["Premium received"] - t["Claims paid"]
    t["Claims ratio"] = t["Claims paid"] / t["Premium received"].replace(0, np.nan)
    t["Result"] = np.where(t["Profit / (loss)"] >= 0, "Profit", "Loss")
    return t


# ----------------------------------------------------------------------------- 1-2. top clients
def top_by_year(ds: Dataset, dept: str, kind: str = "premium", n: int = 5, first_year: int = 2021) -> dict[str, pd.Series]:
    """Top-n clients each year. Past years are full years; the latest year is January to the data cut-off."""
    df, col, cut = (_prem(ds, dept), "premium_cr", ds.prem_cut) if kind == "premium" else (_clm(ds, dept), "claims_cr", ds.claims_cut)
    out = {}
    for y in range(first_year, ds.prem_cut.year + 1):
        end = min(ym(y, 12), cut)
        s = _by_client(df, col, ym(y, 1), end).drop(OTHER, errors="ignore")
        s = s[s > 0].nlargest(n)
        lab = str(y) if end.month == 12 else f"{y} (Jan-{end:%b})"
        out[lab] = s
    return out


def top_table(tops: dict[str, pd.Series]) -> pd.DataFrame:
    """Wide table: rank x (year client, year amount)."""
    n = max((len(s) for s in tops.values()), default=0)
    t = pd.DataFrame(index=pd.RangeIndex(1, n + 1, name="#"))
    for y, s in tops.items():
        t[f"{y} client"] = list(s.index) + [""] * (n - len(s))
        t[f"{y} BDT Cr"] = list(s.values) + [np.nan] * (n - len(s))
    return t


# ----------------------------------------------------------------------------- client profitability
def client_profitability(ds: Dataset, dept: str, top: int = 8, first_year: int = 2021, by: str = "premium") -> pd.DataFrame:
    p = _by_client(_prem(ds, dept), "premium_cr", ym(first_year, 1), ds.prem_cut)
    c = _by_client(_clm(ds, dept), "claims_cr", ym(first_year, 1), ds.claims_cut)
    t = pd.concat([p.rename("Premium"), c.rename("Claims paid")], axis=1).fillna(0.0)
    tot_p, tot_c = t.Premium.sum(), t["Claims paid"].sum()
    t = t.drop(OTHER, errors="ignore")
    t = t.nlargest(top, "Premium" if by == "premium" else "Claims paid")
    t["Profit / (loss)"] = t.Premium - t["Claims paid"]
    t["Claims ratio"] = t["Claims paid"] / t.Premium.replace(0, np.nan)
    t["Share of all claims"] = t["Claims paid"] / tot_c if tot_c else np.nan
    t["Share of all premium"] = t.Premium / tot_p if tot_p else np.nan
    t.loc[f"All {dept.title()} clients"] = [tot_p, tot_c, tot_p - tot_c, tot_c / tot_p if tot_p else np.nan, 1.0, 1.0]
    t.index.name = "Client"
    return t


def concentration(ds: Dataset, dept: str, first_year: int = 2021) -> dict:
    yr = ds.prem_cut.year
    ytd = _by_client(_prem(ds, dept), "premium_cr", ym(yr, 1), ds.prem_cut)
    tot_ytd = ytd.sum()
    ytd = ytd.drop(OTHER, errors="ignore").sort_values(ascending=False)
    cl = _by_client(_clm(ds, dept), "claims_cr", ym(first_year, 1), ds.claims_cut)
    tot_cl = cl.sum()
    cl = cl.drop(OTHER, errors="ignore").sort_values(ascending=False)
    pr_all = _by_client(_prem(ds, dept), "premium_cr", ym(first_year, 1), ds.prem_cut)
    top_cl = cl.index[0] if len(cl) else None
    return dict(top5_prem_share=ytd.head(5).sum() / tot_ytd if tot_ytd else np.nan,
                top1_prem=ytd.index[0] if len(ytd) else None,
                top1_prem_share=ytd.iloc[0] / tot_ytd if tot_ytd and len(ytd) else np.nan,
                top2_claimants=list(cl.index[:2]), top2_claims=list(cl.values[:2]),
                top2_claims_share=cl.head(2).sum() / tot_cl if tot_cl else np.nan,
                top_claimant_ratio=(cl.iloc[0] / pr_all.get(top_cl, np.nan)) if top_cl else np.nan,
                top_claimant_is_top_payer=bool(top_cl is not None and top_cl in set(pr_all.drop(OTHER, errors="ignore").nlargest(3).index)))


def dormant_clients(ds: Dataset, dept: str, quiet_months: int = 4, min_prior_cr: float = 1.0) -> pd.DataFrame:
    """Large clients that have paid nothing in the last `quiet_months` complete months but paid at least
    `min_prior_cr` in the 12 months before that. These distort a growth-rate projection and need a renewal check."""
    p = _prem(ds, dept)
    cut = ds.prem_cut
    q0 = cut - MS(quiet_months - 1)
    recent = _by_client(p, "premium_cr", q0, cut)
    prior = _by_client(p, "premium_cr", q0 - MS(12), q0 - MS(1))
    t = pd.concat([prior.rename("prior"), recent.rename("recent")], axis=1).fillna(0.0).drop(OTHER, errors="ignore")
    t = t[(t.prior >= min_prior_cr) & (t.recent <= 1e-6)]
    last = p[p.client.isin(t.index) & (p.premium_cr > 0)].groupby("client").month.max()
    t["Last premium month"] = last.reindex(t.index).dt.strftime("%b %Y")
    t = t.rename(columns={"prior": f"Premium in 12 months before {q0:%b %Y}"}).drop(columns="recent")
    return t.sort_values(t.columns[0], ascending=False)


# ----------------------------------------------------------------------------- 4. client premium outlook
@dataclass
class Window:
    start: pd.Timestamp
    end: pd.Timestamp

    @property
    def label(self) -> str:
        return f"{self.start:%b %Y} to {self.end:%b %Y}"

    def shift(self, years: int) -> "Window":
        return Window(self.start - pd.DateOffset(years=years), self.end - pd.DateOffset(years=years))


def outlook_window(cut: pd.Timestamp, end_month: int = 4) -> Window:
    start = cut + MS(1)
    end = ym(start.year if end_month >= start.month else start.year + 1, end_month)
    return Window(start, end)


def project_premium_clients(ds: Dataset, dept: str, end_month: int = 4, cap: float = 1.0, floor: float = -1.0,
                            exclude: list[str] | tuple = ()) -> tuple[pd.DataFrame, Window, dict]:
    """Report method, per client: same months last year x (1 + client growth Jan-cut, capped) and the same using
    two years back; mid-point = average (if one base is zero the other method is used). Excluded clients = 0."""
    p = _prem(ds, dept)
    cut = ds.prem_cut
    yr, m = cut.year, cut.month
    w = outlook_window(cut, end_month)
    A = _by_client(p, "premium_cr", ym(yr, 1), cut)
    B = _by_client(p, "premium_cr", ym(yr - 1, 1), ym(yr - 1, m))
    C = _by_client(p, "premium_cr", ym(yr - 2, 1), ym(yr - 2, m))
    w1, w2 = w.shift(1), w.shift(2)
    L1 = _by_client(p, "premium_cr", w1.start, w1.end)
    L2 = _by_client(p, "premium_cr", w2.start, w2.end)
    t = pd.concat([A.rename("ytd"), B.rename("ytd_1"), C.rename("ytd_2"), L1.rename("base1"), L2.rename("base2")], axis=1).fillna(0.0)
    t["g1"] = np.where(t.ytd_1 > 0, np.clip(t.ytd / t.ytd_1.replace(0, np.nan) - 1, floor, cap), 0.0)
    t["g2"] = np.where(t.ytd_2 > 0, np.clip(t.ytd / t.ytd_2.replace(0, np.nan) - 1, floor, cap), 0.0)
    t["m1"] = t.base1 * (1 + t.g1)
    t["m2"] = t.base2 * (1 + t.g2)
    t["mid"] = np.where(t.base2 == 0, t.m1, np.where(t.base1 == 0, t.m2, (t.m1 + t.m2) / 2))
    t["excluded"] = t.index.isin(list(exclude))
    t["projected"] = np.where(t.excluded, 0.0, t["mid"])
    # ML-consistent reference: each client's share of the same months last year
    out = t.rename(columns={"projected": "Projected premium (used)", "mid": "Mid-point", "m1": "Method 1", "m2": "Method 2",
                            "base1": f"Same months last year ({w1.label})", "base2": f"Same months 2 yrs back ({w2.label})",
                            "ytd": f"Premium Jan-{mon(m)} {yr}", "ytd_1": f"Premium Jan-{mon(m)} {yr - 1}",
                            "ytd_2": f"Premium Jan-{mon(m)} {yr - 2}", "g1": f"Growth vs {yr - 1} (capped)",
                            "g2": f"Growth vs {yr - 2} (capped)", "excluded": "Excluded"})
    out.index.name = "Client"
    ctx = dict(window=w, total_last_year=float(L1.sum()), total_projected=float(t.projected.sum()),
               excluded_upper=float(t.loc[t.excluded, "mid"].sum()), year=yr, month=m)
    return out.sort_values("Projected premium (used)", ascending=False), w, ctx


# ----------------------------------------------------------------------------- 5. client claims outlook
def project_claims_clients(ds: Dataset, dept: str, end_month: int = 4, workbook_mode: bool = False,
                           growth_cap: float | None = None) -> tuple[pd.DataFrame, Window, dict]:
    """Report method, per client: the client's own claims in the same months of last year x (1 + department-wide
    claims growth Jan-cut), and the same with two years back; mid-point = average. Client claims are too lumpy
    for client-level growth. workbook_mode=True reproduces the Excel workbook, whose Method-1 growth cell is blank (0%).
    growth_cap limits the department growth to +/- cap: one very large loss year can otherwise multiply every client's base."""
    c = _clm(ds, dept)
    cut = ds.claims_cut
    yr, m = cut.year, cut.month
    w = outlook_window(cut, end_month)
    cur = _sum(c, "claims_cr", ym(yr, 1), cut)
    b1 = _sum(c, "claims_cr", ym(yr - 1, 1), ym(yr - 1, m))
    b2 = _sum(c, "claims_cr", ym(yr - 2, 1), ym(yr - 2, m))
    ga = (cur / b1 - 1 if b1 > 0 else 0.0)
    gb = (cur / b2 - 1 if b2 > 0 else 0.0)
    if growth_cap is not None:
        ga_c, gb = float(np.clip(ga, -growth_cap, growth_cap)), float(np.clip(gb, -growth_cap, growth_cap))
    else:
        ga_c = ga
    ga_used = 0.0 if workbook_mode else ga_c
    w1, w2 = w.shift(1), w.shift(2)
    L1 = _by_client(c, "claims_cr", w1.start, w1.end)
    L2 = _by_client(c, "claims_cr", w2.start, w2.end)
    t = pd.concat([L1.rename("base1"), L2.rename("base2")], axis=1).fillna(0.0)
    t["m1"] = t.base1 * (1 + ga_used)
    t["m2"] = t.base2 * (1 + gb)
    t["mid"] = np.where(t.base2 == 0, t.m1, np.where(t.base1 == 0, t.m2, (t.m1 + t.m2) / 2))
    ytd = _by_client(c, "claims_cr", ym(yr, 1), cut)
    last_full = _by_client(c, "claims_cr", ym(yr - 1, 1), ym(yr - 1, 12))
    t[f"Claims Jan-{mon(m)} {yr}"] = ytd.reindex(t.index).fillna(0.0)
    t[f"Claims full year {yr - 1}"] = last_full.reindex(t.index).fillna(0.0)
    out = t.rename(columns={"mid": "Projected claims (mid-point)", "m1": "Method 1", "m2": "Method 2",
                            "base1": f"Same months last year ({w1.label})", "base2": f"Same months 2 yrs back ({w2.label})"})
    out.index.name = "Client"
    ctx = dict(window=w, growth_1=ga, growth_2=gb, growth_1_used=ga_used, capped=growth_cap is not None and (abs(ga) > growth_cap), total_last_year=float(L1.sum()),
               total_projected=float(t["mid"].sum()), year=yr, month=m)
    return out.sort_values("Projected claims (mid-point)", ascending=False), w, ctx


# ----------------------------------------------------------------------------- growth-rate rest-of-year (sheet 4/5)
def growth_rate_rest_of_year(ds: Dataset, dept: str) -> dict:
    """Workbook 'Detailed backup' method: remaining months of the year, built separately for New and
    Existing/Renewal. Method 1 = same month last year x (1 + Jan-cut growth vs last year); Method 2 = same month two
    years back x (1 + Jan-cut growth vs two years back); mid-point = average; no cap."""
    p = _prem(ds, dept)
    cut = ds.prem_cut
    yr, m = cut.year, cut.month
    months = list(range(m + 1, 13))
    rows, g = [], {}
    for st in ["NEW", "EXISTING"]:
        s = p[p.status == st]
        cur = _sum(s, "premium_cr", ym(yr, 1), cut)
        b1 = _sum(s, "premium_cr", ym(yr - 1, 1), ym(yr - 1, m))
        b2 = _sum(s, "premium_cr", ym(yr - 2, 1), ym(yr - 2, m))
        g1, g2 = (cur / b1 - 1 if b1 else 0.0), (cur / b2 - 1 if b2 else 0.0)
        g[st] = (g1, g2, cur, b1)
        for mm in months:
            a1 = _sum(s, "premium_cr", ym(yr - 1, mm), ym(yr - 1, mm))
            a2 = _sum(s, "premium_cr", ym(yr - 2, mm), ym(yr - 2, mm))
            rows.append((st, ym(yr, mm), a1, a2, a1 * (1 + g1), a2 * (1 + g2)))
    t = pd.DataFrame(rows, columns=["status", "month", "last_year", "two_years_back", "m1", "m2"])
    t["mid"] = (t.m1 + t.m2) / 2
    by_m = t.groupby("month")[["last_year", "two_years_back", "m1", "m2", "mid"]].sum()
    ytd = _sum(p, "premium_cr", ym(yr, 1), cut)
    prev_full = _sum(p, "premium_cr", ym(yr - 1, 1), ym(yr - 1, 12))
    oct_ = _sum(p, "premium_cr", ym(yr, 10), ym(yr, 10)) if m >= 10 else np.nan
    q4_prev = _sum(p, "premium_cr", ym(yr - 1, 10), ym(yr - 1, 12))
    tot = by_m.sum()
    return dict(by_month=by_m, by_status=t, growth=g, ytd=ytd, ytd_prev=_sum(p, "premium_cr", ym(yr - 1, 1), ym(yr - 1, m)),
                m1=tot.m1, m2=tot.m2, mid=tot.mid, full_year=ytd + tot.mid, prev_full=prev_full,
                q4=(oct_ + tot.mid) if m == 10 else np.nan, q4_prev=q4_prev, year=yr, month=m,
                window=f"{mon(m + 1)}-Dec {yr}" if months else "")


# ----------------------------------------------------------------------------- key insights (the '1.Notes' sheet)
def key_insights(ds: Dataset, dept: str, exclude: list[str] | tuple = (), end_month: int = 4,
                 cap: float = 1.0, floor: float = -1.0, first_year: int = 2021) -> list[str]:
    name = dept.title()
    yp = yearly_pvc(ds, dept, first_year)
    full = yp.iloc[:-2]
    k = kpis(ds, dept)
    yr = k["year"]
    out = []
    if len(full):
        ratio = full["Claims paid"].sum() / full["Premium received"].sum()
        losses = full[full["Profit / (loss)"] < 0].Period.tolist()
        out.append(f"Profitability: in {full.Period.iloc[0]}-{full.Period.iloc[-1]} {name} received {full['Premium received'].sum():,.0f} Cr "
                   f"of premium and paid {full['Claims paid'].sum():,.0f} Cr in claims, a claims ratio of {ratio:.1%}. "
                   + ("Every year shows a profit on this basis. " if not losses else f"Loss years on this basis: {', '.join(losses)}. ")
                   + f"In Jan-{mon(k['common_month'])} {yr} the ratio is {yp['Claims ratio'].iloc[-2]:.1%} against "
                     f"{yp['Claims ratio'].iloc[-1]:.1%} in the same months of {yr - 1}.")
    out.append("Read with care: profit here is premium minus claims PAID. Outstanding claims, commission, expenses and reinsurance "
               "are not deducted, and the latest months are still developing, so the true margin is lower than shown.")
    cn = concentration(ds, dept, first_year)
    if cn["top2_claimants"] and cn["top2_claims_share"] == cn["top2_claims_share"]:
        names = " and ".join(f"{c} ({v:.1f} Cr)" for c, v in zip(cn["top2_claimants"], cn["top2_claims"]))
        out.append(f"Claims are concentrated: {names} are {cn['top2_claims_share']:.0%} of all {name} claims paid since {first_year}. "
                   f"{cn['top2_claimants'][0]} has a claims ratio of {cn['top_claimant_ratio']:.0%} over the period"
                   + (" - it is a top payer and the top claimant." if cn["top_claimant_is_top_payer"] else "."))
    dor = dormant_clients(ds, dept)
    if cn["top1_prem"]:
        out.append(f"Premium is concentrated too: in {yr} the top 5 payers brought {cn['top5_prem_share']:.0%} of {name} premium; "
                   f"{cn['top1_prem']} alone is {cn['top1_prem_share']:.0%}."
                   + (" Large clients with no premium in the last 4 months (renewal status must be confirmed): "
                      + "; ".join(f"{c} (last paid {m})" for c, m in dor["Last premium month"].head(4).items()) + "." if len(dor) else ""))
    pp, w, ctx = project_premium_clients(ds, dept, end_month, cap, floor, exclude)
    top = pp.drop(OTHER, errors="ignore").head(5)["Projected premium (used)"]
    top = top[top > 0]
    out.append(f"Outlook - premium ({w.label}): "
               + (f"the top {len(top)} clients are expected to pay {top.sum():.1f} Cr, led by "
                  + ", ".join(f"{c} ({v:.1f} Cr)" for c, v in top.head(3).items()) + ". " if len(top) else "no client-level premium to project. ")
               + f"All {name} clients: {ctx['total_projected']:.1f} Cr against {ctx['total_last_year']:.1f} Cr in the same months last year.")
    pc, wc, cctx = project_claims_clients(ds, dept, end_month)
    topc = pc.drop(OTHER, errors="ignore").head(5)["Projected claims (mid-point)"]
    topc = topc[topc > 0]
    ytdc = top_by_year(ds, dept, "claims", 3)
    latest = list(ytdc.values())[-1] if ytdc else pd.Series(dtype=float)
    out.append(f"Outlook - claims ({wc.label}): "
               + (f"the top {len(topc)} clients may claim {topc.sum():.1f} Cr, led by "
                  + ", ".join(f"{c} ({v:.1f} Cr)" for c, v in topc.head(3).items()) if len(topc)
                  else "no claims in the same months of the two earlier years, so nothing is projected")
               + (f". Largest claimants so far in {yr}: {', '.join(latest.index)}." if len(latest) else "."))
    out.append("Suggested actions: (a) confirm the renewal status of dormant large clients before relying on the full-year target; "
               "(b) review terms, deductibles and risk-improvement for the clients with the highest claims ratios; "
               "(c) keep the steady payers protected from competition; (d) set a claims-ratio watch-list for new large claimants.")
    out.append(f"Method: growth-rate analysis - last year's same-months actuals grown by the latest growth, two bases, mid-point shown; "
               f"the machine-learning forecasts are shown beside it as an independent check. Premium data to {ds.prem_max:%d-%b-%Y}; "
               f"claims data to {ds.claims_max:%d-%b-%Y}.")
    return out
