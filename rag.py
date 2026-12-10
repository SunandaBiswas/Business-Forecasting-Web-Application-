"""Retrieval-augmented chat over the forecast data (no streamlit import, so it is easy to test).

1. build_kb()  turns the data, forecasts, backtests and report facts into short text passages
2. Retriever   finds the passages most relevant to a question (TF-IDF, no embedding service needed)
3. ask_llm()   sends the question + passages to Groq's LLM, which must answer only from those passages
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import forecasting as F

DATA = Path(__file__).parent / "data"
ORDER = ["ALL BUSINESS", "MARINE", "FIRE", "MISC", "MOTOR", "ENGINEERING", "AVIATION"]
CUT = pd.Timestamp("2026-10-01")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "openai/gpt-oss-20b"


@dataclass
class Chunk:
    id: str
    title: str
    text: str


# ------------------------------------------------------------------------------ knowledge base
def _load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    m = pd.read_csv(DATA / "monthly_by_dept.csv", parse_dates=["month"])
    t = m.pivot(index="month", columns="dept", values="premium_cr").fillna(0).asfreq("MS", fill_value=0)
    t.insert(0, "ALL BUSINESS", t.sum(axis=1))
    t = t[[c for c in ORDER if c in t.columns]]
    t = t[t.index <= CUT]
    fc = pd.read_csv(DATA / "forecast_cache.csv", parse_dates=["month"])
    bt = pd.read_csv(DATA / "backtest_cache.csv.gz", parse_dates=["origin", "month"])
    return t, fc, bt


def _p(a, b):
    return f"{(a / b - 1) * 100:+.1f}%" if b else "n/a"


def build_kb() -> list[Chunk]:
    t, fcs, bts = _load()
    chunks: list[Chunk] = []
    for s in t.columns:
        y = t[s]
        f = fcs[fcs.series == s].set_index("month")
        model = F.MODELS[f.model.iloc[0]]
        yr = CUT.year
        # ---- history
        ann = y.groupby(y.index.year).sum()
        lines = []
        for yy, v in ann.items():
            if yy == yr:
                prev = y[(y.index.year == yr - 1) & (y.index.month <= CUT.month)].sum()
                lines.append(f"{yy} Jan-Oct: {v:.1f} (vs Jan-Oct {yy - 1}: {prev:.1f}, {_p(v, prev)})")
            else:
                lines.append(f"{yy}: {v:.1f}" + (f" ({_p(v, ann[yy - 1])} vs {yy - 1})" if yy - 1 in ann.index else ""))
        full = y[y.index.year < yr]
        share = (full / full.groupby(full.index.year).transform("sum")).groupby(full.index.month).mean() * 100
        mon = lambda i: pd.Timestamp(2000, i, 1).strftime("%b")
        seas = ", ".join(f"{mon(i)} {share[i]:.1f}%" for i in share.index)
        chunks.append(Chunk(f"history/{s}", f"{s} premium history", (
            f"{s} premium collected by calendar year (BDT crore, by credit date): " + "; ".join(lines) + ". "
            f"Highest month on record: {y.idxmax():%b %Y} at {y.max():.1f}. Lowest month: {y.idxmin():%b %Y} at {y.min():.1f}. "
            f"Average share of a year's premium collected in each month (seasonality, 2021-{yr - 1}): {seas}.")))
        # ---- forecast
        fm = "; ".join(f"{d:%b %Y}: {r.forecast:.1f} (80% range {r.low:.1f}-{r.high:.1f})" for d, r in f.iterrows())
        nd = f.iloc[:2]
        nd_prev = y.reindex(nd.index - pd.DateOffset(years=1)).sum()
        rest = f[f.index.year == yr].forecast.sum()
        fy26 = y[y.index.year == yr].sum() + rest
        fy25 = ann[yr - 1]
        n27 = f[f.index.year == yr + 1]
        q = n27.forecast.groupby(n27.index.quarter).sum()
        q4 = f[(f.index.year == yr) & (f.index.quarter == 4)].forecast.sum() + y[(y.index.year == yr) & (y.index.quarter == 4)].sum()
        chunks.append(Chunk(f"forecast/{s}", f"{s} forecast Nov 2026 to Dec 2027", (
            f"{s} premium forecast from {f.index[0]:%b %Y} to {f.index[-1]:%b %Y} (BDT crore), made with {model}, the model that "
            f"scored best in backtesting. Monthly: {fm}. "
            f"Nov-Dec {yr} total: {nd.forecast.sum():.1f} (80% range {nd.low.sum():.0f}-{nd.high.sum():.0f}; same months last year {nd_prev:.1f}, {_p(nd.forecast.sum(), nd_prev)}). "
            f"Full-year {yr} estimate: {fy26:.1f} (Jan-Oct actual {y[y.index.year == yr].sum():.1f} + forecast {rest:.1f}); {yr - 1} actual was {fy25:.1f}, change {_p(fy26, fy25)}. "
            f"Q4 {yr} (Oct actual + Nov-Dec forecast): {q4:.1f}. "
            f"Full-year {yr + 1} forecast: {n27.forecast.sum():.1f} (80% range {n27.low.sum():.0f}-{n27.high.sum():.0f}), change {_p(n27.forecast.sum(), fy26)} vs {yr}. "
            f"{yr + 1} by quarter: " + "; ".join(f"Q{k} {v:.1f}" for k, v in q.items()) + ".")))
        # ---- accuracy
        b = bts[bts.series == s].drop(columns="series")
        lb = F.leaderboard(b)
        best = F.best_model(lb)
        eh = F.error_by_horizon(b, best)
        rows = "; ".join(f"{F.MODELS[i]}: monthly error {r['WAPE %']:.1f}%, 2-month-total error {r['Next-2-month total error %']:.1f}%" for i, r in lb.iterrows())
        chunks.append(Chunk(f"accuracy/{s}", f"{s} model accuracy", (
            f"{s} backtest results (each model forecast up to 14 months ahead from every month since Dec 2023, then compared with actuals; lower error is better). {rows}. "
            f"Best model: {F.MODELS[best]}. Its error is {eh['WAPE %'].iloc[0]:.0f}% one month ahead and {eh['WAPE %'].iloc[-1]:.0f}% fourteen months ahead. "
            + (" The report-style growth-rate baseline scored better on past error but repeats last year's growth rate unchanged, so it is a benchmark and not used for forecasts." if lb.loc["growth_rpt", "WAPE %"] < lb.loc[best, "WAPE %"] else "")
            + ("This series is small and lumpy, so treat forecasts as indicative only." if lb['WAPE %'].iloc[0] > 50 else
               "Reliability is moderate: collections depend on a few large policies."))))
    # ---- cross-department overview
    rows = []
    for s in t.columns:
        f = fcs[fcs.series == s].set_index("month")
        y = t[s]
        a25 = y[y.index.year == CUT.year - 1].sum()
        e26 = y[y.index.year == CUT.year].sum() + f[f.index.year == CUT.year].forecast.sum()
        f27 = f[f.index.year == CUT.year + 1].forecast.sum()
        rows.append((s, a25, e26, f27))
    tot = next(r for r in rows if r[0] == "ALL BUSINESS")
    txt = "; ".join(f"{s}: 2025 actual {a:.1f}, 2026 estimate {b:.1f} ({_p(b, a)}), 2027 forecast {c:.1f} ({_p(c, b)})"
                    + ("" if s == "ALL BUSINESS" else f", share of 2026 total {b / tot[2] * 100:.0f}%") for s, a, b, c in rows)
    chunks.append(Chunk("overview/departments", "Department comparison", "Premium by business line (BDT crore): " + txt + "."))
    # ---- method, limits, glossary, report
    chunks += [
        Chunk("method/models", "Forecasting method", (
            "The app forecasts monthly premium collected (BDT crore, by credit date) from Jan 2021 to Oct 2026 history. It compares seven models by rolling backtest: "
            "seasonal naive (same month last year), a growth-rate baseline in the style of the Business Forecast Report, Holt-Winters exponential smoothing (ETS), SARIMA, "
            "Ridge regression on lag and seasonality features, an MLP neural network, and an ensemble of ETS, Ridge and MLP. The model with the lowest error is used for each business line. "
            "The 80% range comes from the model's own past misses at each distance ahead. An LSTM like the open-source reference project was not used because about 70 monthly points are too few to train it well.")),
        Chunk("method/limits", "Limitations", (
            "Premium arrives in large irregular policies, so single months are hard to predict. The models use past collections only: they do not know about pipeline, pricing, regulation, the economy, "
            "or a client that stops paying. The sum of monthly ranges overstates the range of a multi-month total. Use the forecast as an independent cross-check next to the growth-rate report, not as a replacement for underwriting judgement.")),
        Chunk("glossary", "Glossary", (
            "BDT Cr / crore = 10 million Bangladeshi taka. Credit date = the date the premium was credited, used to place it in a month. WAPE = weighted absolute percentage error, total absolute miss divided by total actuals; "
            "monthly error 25% means forecasts miss by about a quarter of the money collected. Backtest = pretending to be at a past month, forecasting forward, and comparing with what really happened. "
            "80% range = the band where about 8 in 10 outcomes fell in past tests. Marine = Cargo (MAR) + Hull (MAH). Claims ratio = claims paid divided by premium received.")),
        Chunk("report/allbusiness", "Business Forecast Report: all business", (
            "From the Business Forecast Report workbook (sheet 5, all business, BDT crore): collections Jan-Oct 2026 were 410.5, down 4.9% from 431.9 in Jan-Oct 2025. "
            "The report's Nov-Dec 2026 forecast (mid-point of two growth-rate methods) is 79.6, range 66.6 to 92.6; Nov-Dec 2025 actual was 99.4. Report full-year 2026 estimate 490.1, down 7.8% from 531.3 in 2025. "
            "Report Q4 2026 estimate 132.7, down 3.5%. New business: 105.0 in 2025 versus 47.1 estimated for 2026 (about -55%); existing and renewal business 426.3 in 2025 versus 443.0 estimated for 2026 (+3.9%). "
            "Report method: Method 1 = same month last year x (1 + growth Jan-Oct this year vs last year); Method 2 = same month two years back x (1 + growth vs two years back); mid-point of the two, built separately for New and Existing business.")),
        Chunk("report/marine", "Business Forecast Report: Marine", (
            "From the Marine Business Projection (sheet 2, BDT crore): Marine premium Jan-Oct 2026 was 146.1, up 22.8% on Jan-Oct 2025. Claims paid Jan-Sep 2026 were 14.1, down 28.6%; the claims ratio was 10.3% versus 19.1% in Jan-Sep 2025. "
            "Yearly Marine premium / claims paid / claims ratio: 2021 105.0 / 13.3 / 12.6%; 2022 123.7 / 21.6 / 17.4%; 2023 113.4 / 16.5 / 14.5%; 2024 109.9 / 15.7 / 14.3%; 2025 161.6 / 21.1 / 13.1%. "
            "Jan-Sep 2026: premium 137.2, claims 14.1; Jan-Sep 2025 comparable: premium 103.6, claims 19.7. Cumulative 2021-26: premium 759.7, claims 102.2, ratio 13.5%, premium less claims 657.4. "
            "Report Marine Nov-Dec 2026 forecast 33.4 and full-year 2026 estimate 179.5 (+11.1% vs 161.6). Claims data runs to 30 Sep 2026, premium to 31 Oct 2026, so the 2026 claims ratio is slightly understated.")),
    ]
    chunks += claims_chunks()
    return chunks


def claims_chunks() -> list[Chunk]:
    """Passages from the premium-vs-claims analysis (registers) and the ML claims forecasts."""
    import analysis as A
    import registers as R
    if not (DATA / "premium_client_monthly.csv.gz").exists():
        return []
    ds = R.load(DATA)
    cf = pd.read_csv(DATA / "claims_forecast_cache.csv", parse_dates=["month"]) if (DATA / "claims_forecast_cache.csv").exists() else None
    cb = pd.read_csv(DATA / "claims_backtest_cache.csv.gz", parse_dates=["origin", "month"]) if (DATA / "claims_backtest_cache.csv.gz").exists() else None
    out = []
    for s in ORDER:
        yp = A.yearly_pvc(ds, s)
        yrs = "; ".join(f"{r.Period}: premium {r['Premium received']:.1f}, claims {r['Claims paid']:.1f}, ratio {r['Claims ratio'] * 100:.1f}%"
                        for _, r in yp.iterrows())
        tp, tc = A.top_by_year(ds, s, "premium", 5), A.top_by_year(ds, s, "claims", 5)
        lp, lc = list(tp)[-1], list(tc)[-1] if tc else None
        cp = A.client_profitability(ds, s, 6)
        prof = "; ".join(f"{i}: premium {r.Premium:.1f}, claims {r['Claims paid']:.1f}, ratio {r['Claims ratio'] * 100:.0f}%" for i, r in cp.iloc[:-1].iterrows())
        out.append(Chunk(f"claims/{s}", f"{s} premium vs claims and top clients", (
            f"{s} premium received vs claims paid (BDT crore, cash basis, gross; profit = premium minus claims paid): {yrs}. "
            f"Top payers {lp}: " + ", ".join(f"{c} {v:.1f}" for c, v in tp[lp].items()) + ". "
            + (f"Top claimants {lc}: " + ", ".join(f"{c} {v:.1f}" for c, v in tc[lc].items()) + ". " if lc else "")
            + f"Client profitability 2021 to date: {prof}.")))
        excl = list(A.dormant_clients(ds, s).index)
        pp, w, ctx = A.project_premium_clients(ds, s, exclude=excl)
        pc, wc, cctx = A.project_claims_clients(ds, s)
        tpp = pp.drop(R.OTHER, errors="ignore").head(5)["Projected premium (used)"]
        tcc = pc.drop(R.OTHER, errors="ignore").head(5)["Projected claims (mid-point)"]
        txt = (f"{s} client outlook by the report's growth-rate method. Premium {w.label}: top 5 clients "
               + ", ".join(f"{c} {v:.1f}" for c, v in tpp.items()) + f" (total {tpp.sum():.1f}); all clients {ctx['total_projected']:.1f} "
               f"vs {ctx['total_last_year']:.1f} in the same months last year. "
               + (f"Excluded as dormant (no premium in the last 4 months): {', '.join(excl)}; upper bound if they resumed {ctx['excluded_upper']:.1f}. " if excl else "")
               + f"Claims {wc.label}: top 5 " + ", ".join(f"{c} {v:.1f}" for c, v in tcc.items())
               + f" (total {tcc.sum():.1f}); all clients {cctx['total_projected']:.1f}, using {s} claims growth {cctx['growth_1'] * 100:+.0f}% vs last year.")
        if cf is not None and s in set(cf.series):
            f = cf[cf.series == s].set_index("month")
            nxt = f[f.index.year == ds.claims_cut.year + 1]
            win = f[(f.index >= wc.start) & (f.index <= wc.end)]
            k7 = F.window_total_error(cb[cb.series == s], 7).get(f.model.iloc[0], np.nan) if cb is not None else np.nan
            txt += (f" Machine-learning claims forecast ({F.MODELS[f.model.iloc[0]]}): {win.forecast.sum():.1f} for {wc.label} "
                    f"(80% range {win.low.sum():.0f}-{win.high.sum():.0f}); {ds.claims_cut.year + 1} full year {nxt.forecast.sum():.1f} "
                    f"(range {nxt.low.sum():.0f}-{nxt.high.sum():.0f}). Claims are lumpy: 7-month totals miss by about {k7:.0f}% in backtests.")
        out.append(Chunk(f"outlook/{s}", f"{s} client outlook and claims forecast", txt))
    ins = A.key_insights(ds, "MARINE", list(A.dormant_clients(ds, "MARINE").index))
    out.append(Chunk("insights/MARINE", "Marine key insights", " ".join(f"{i}. {t}" for i, t in enumerate(ins, 1))))
    out.append(Chunk("method/claims", "Claims and client outlook method", (
        "Claims = claims paid (amount + survey fees) by payment date, from the Claim Register; premium = collections by credit date. "
        "Client premium outlook: same months last year x (1 + client growth Jan-cut, capped at +100%), and the same with two years back; mid-point. "
        "Client claims outlook: the client's claims in the same months last year x (1 + business-line claims growth), and with two years back; mid-point. "
        "The original Excel workbook leaves the Method-1 claims growth cell blank (0%), so its Marine top-5 claims figure of 8.35 is overstated; "
        "corrected it is about 7.1. ML claims forecasts use the same seven models as premium, on monthly claims since 2016.")))
    return out


# ------------------------------------------------------------------------------ retrieval
class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.mat = self.vec.fit_transform([f"{c.title}. {c.text}" for c in chunks])

    def search(self, q: str, k: int = 5) -> list[tuple[Chunk, float]]:
        sc = cosine_similarity(self.vec.transform([q]), self.mat).ravel()
        ql = q.lower()
        named = [s for s in ORDER if s.lower() in ql and s != "ALL BUSINESS"]
        generic = re.search(r"all[- ]business|overall|total|company|gdi", ql) or not named
        seasonal = re.search(r"strong|weak|season|busiest|quiet|peak|highest|lowest|best month|worst month|which month|usually", ql)
        accuracy = re.search(r"accura|error|backtest|reliab|wape|trust|how good|which model|model is used|model used", ql)
        compare = re.search(r"which (business|line|department)|grow most|fastest|compare.*(line|department)|share|biggest|largest|mix", ql)
        for i, c in enumerate(self.chunks):
            kind, _, s = c.id.partition("/")
            if kind in ("history", "forecast", "accuracy"):
                if s.lower() in ql and s != "ALL BUSINESS":
                    sc[i] += 0.30
                elif s == "ALL BUSINESS" and generic:
                    sc[i] += 0.20
            if kind in ("claims", "outlook", "insights") and (s.lower() in ql or (s == "ALL BUSINESS" and generic)):
                sc[i] += 0.25
            if kind in ("claims", "outlook", "insights") and re.search(r"claim|ratio|profit|loss|client|customer|payer|top|outlook|dormant|epic|concentrat", ql):
                sc[i] += 0.20
            if c.id == "method/claims" and re.search(r"how.*(claim|client|outlook)|method|workbook|blank|8\.35", ql):
                sc[i] += 0.30
            if kind == "report" and re.search(r"report|workbook|claims? ratio|claims|new business|renewal|79\.6|33\.4|490", ql):
                sc[i] += 0.20
            if kind == "forecast" and re.search(r"forecast|predict|expect|next|202[67]|nov|dec|quarter|q[1-4]|will", ql):
                sc[i] += 0.10
            if kind == "history" and seasonal:
                sc[i] += 0.35
            if (kind == "accuracy" or c.id == "method/models") and accuracy:
                sc[i] += 0.30
            if c.id == "glossary" and re.search(r"wape|explain|what is|what does|mean|define|crore|credit date|80% range", ql):
                sc[i] += 0.45
            if c.id == "overview/departments" and compare:
                sc[i] += 0.40
        top = np.argsort(sc)[::-1][:k]
        return [(self.chunks[i], float(sc[i])) for i in top if sc[i] > 0]


# ------------------------------------------------------------------------------ LLM
SYSTEM = (
    "You are the GDIPLC Business Forecast assistant for Green Delta Insurance PLC. "
    "Answer ONLY from the CONTEXT passages given with each question. All money is in BDT crore (Cr). "
    "Quote exact figures from the context, never invent or estimate numbers, and if you must add figures, say so. "
    "Cite the passage ids you used in square brackets, e.g. [forecast/MARINE]. "
    "When you give a forecast, mention the 80% range or the model's typical error. "
    "If the context does not contain the answer, say so plainly and say what data would be needed. "
    "FORMAT: whenever your answer contains numbers (forecasts, premiums, claims, ratios, clients, accuracy, comparisons), "
    "present them in a GitHub markdown table with clear column headers and units (BDT Cr), one row per month/client/line/model, "
    "never as numbers buried in sentences or bullets. Give a one-sentence direct answer first, then the table(s), then at most 2 short bullets. "
    "Put a single metric type per table and keep cells plain numbers (no extra words). No investment or underwriting advice."
)


def ask_llm(question: str, hits: list[tuple[Chunk, float]], history: list[dict], api_key: str,
            model: str = DEFAULT_MODEL, temperature: float = 0.2, timeout: int = 40) -> tuple[str | None, str | None]:
    """Returns (answer, error). error is a short human-readable reason when the call failed."""
    ctx = "\n\n".join(f"[{c.id}] {c.text}" for c, _ in hits)
    msgs = [{"role": "system", "content": SYSTEM}] + history[-6:] + [
        {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION: {question}"}]
    last_err = None
    for m in dict.fromkeys([model, FALLBACK_MODEL]):
        try:
            r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout,
                              json={"model": m, "messages": msgs, "temperature": temperature, "max_tokens": 4000, "reasoning_effort": "low"})
        except requests.RequestException as e:
            return None, f"Could not reach Groq ({type(e).__name__})."
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"].strip(), None
        if r.status_code == 401:
            return None, "Groq rejected the API key (401). Check the key in .streamlit/secrets.toml."
        if r.status_code == 429:
            return None, "Groq rate limit reached (429). Wait a minute and try again."
        try:
            detail = r.json().get("error", {}).get("message", "")
        except Exception:
            detail = ""
        last_err = (last_err + " " if last_err else "") + f"Groq error {r.status_code} for model {m}: {detail[:150]}"
    return None, last_err


_ITEM = re.compile(r"([^:;.\n]{2,45}):\s*(-?\d[\d,]*\.?\d*)%?\s*(?:\(80% range\s*(-?[\d.]+)\s*-\s*(-?[\d.]+)\))?")


def _md_table(df: pd.DataFrame) -> str:
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def chunk_table(c: Chunk) -> pd.DataFrame | None:
    """Pull 'label: number (80% range a-b)' items out of a passage into a table."""
    rows = []
    for m in _ITEM.finditer(c.text):
        label = re.sub(r"^[\s,()]*(and|monthly)?\s*", "", m.group(1).strip(), flags=re.I).strip(" ,()")
        if label:
            rows.append((label, m.group(2).replace(",", ""), m.group(3), m.group(4)))
    if len(rows) < 2:
        return None
    df = pd.DataFrame(rows, columns=["Item", "Value (Cr / %)", "Low (80%)", "High (80%)"])
    return df.dropna(axis=1, how="all")


def tables_from_markdown(text: str) -> list[pd.DataFrame]:
    """Every markdown table in `text` as a DataFrame (numeric cells converted to numbers)."""
    out, block = [], []
    for line in text.splitlines() + [""]:
        if line.strip().startswith("|"):
            block.append(line.strip())
            continue
        if len(block) >= 2:
            cells = [[c.strip() for c in b.strip("|").split("|")] for b in block]
            cells = [r for r in cells if not all(re.fullmatch(r":?-{2,}:?|-+", c) or not c for c in r)]
            if len(cells) >= 2:
                w = len(cells[0])
                df = pd.DataFrame([(r + [""] * w)[:w] for r in cells[1:]], columns=cells[0])
                for col in df.columns:
                    num = pd.to_numeric(df[col].str.replace(",", "").str.replace("%", "").str.strip(), errors="coerce")
                    if num.notna().sum() == (df[col].str.strip() != "").sum() and num.notna().any():
                        df[col] = num
                out.append(df)
        block = []
    return out


def to_excel(tables: list[pd.DataFrame], question: str, hits: list[tuple[Chunk, float]]) -> bytes:
    import io
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as xw:
        for i, df in enumerate(tables, 1):
            df.to_excel(xw, sheet_name=f"Table {i}", index=False)
            ws = xw.sheets[f"Table {i}"]
            for j, col in enumerate(df.columns):
                ws.set_column(j, j, max(12, min(45, int(df[col].astype(str).str.len().max() or 0) + 2, len(str(col)) + 6)))
        pd.DataFrame({"Question": [question]}).to_excel(xw, sheet_name="Source", index=False)
        pd.DataFrame([(c.id, c.title) for c, _ in hits], columns=["Passage", "Title"]).to_excel(xw, sheet_name="Source", index=False, startrow=3)
    return buf.getvalue()


def retrieval_only_answer(hits: list[tuple[Chunk, float]]) -> str:
    if not hits:
        return "I could not find anything relevant in the forecast data for that question."
    parts = ["Here are the most relevant facts from the data (figures in BDT Cr):"]
    for c, _ in hits[:3]:
        df = chunk_table(c)
        parts.append(f"**{c.title}** [{c.id}]\n\n" + (_md_table(df) if df is not None else c.text))
    return "\n\n".join(parts)
