"""Shared constants, loaders and the data-source picker for the Streamlit pages."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

import analysis as A
import forecasting as F
import registers as R

DATA = Path(__file__).parent / "data"
DEFAULT_CUT = pd.Timestamp("2026-10-01")
HORIZON_DEFAULT = 14                      # Nov 2026 -> Dec 2027
ORDER = ["ALL BUSINESS", "MARINE", "FIRE", "MISC", "MOTOR", "ENGINEERING", "AVIATION"]
# Published in the Business Forecast Report workbook (Nov-Dec 2026 mid-point, BDT Cr)
REF_DEFAULT = {"ALL BUSINESS": 79.61, "MARINE": 33.40}
CLAIMS_START = "2016-01-01"
CLAIMS_FIRST_ORIGIN = pd.Timestamp("2023-12-01")
GREEN, AMBER, RED, GREY, BLUE = "#0B5D3B", "#F2A900", "#C8553D", "#6B7B74", "#2F6690"


def note(text: str) -> None:
    st.info(f"💡 **Business insight:** {text}")


@st.cache_data(show_spinner=False)
def load_bundled() -> pd.DataFrame:
    m = pd.read_csv(DATA / "monthly_by_dept.csv", parse_dates=["month"])
    t = m.pivot(index="month", columns="dept", values="premium_cr").fillna(0).asfreq("MS", fill_value=0)
    t.insert(0, "ALL BUSINESS", t.sum(axis=1))
    return t[[c for c in ORDER if c in t.columns]]


@st.cache_data(show_spinner=False)
def load_backtests() -> pd.DataFrame | None:
    p = DATA / "backtest_cache.csv.gz"
    return pd.read_csv(p, parse_dates=["origin", "month"]) if p.exists() else None


@st.cache_data(show_spinner=False)
def _load_cache(name: str) -> pd.DataFrame | None:
    p = DATA / name
    if not p.exists():
        return None
    return pd.read_csv(p, parse_dates=[c for c in ("origin", "month") if c in pd.read_csv(p, nrows=0).columns])


# ----------------------------------------------------------------------------- register data (premium + claims)
@st.cache_resource(show_spinner="Loading register data...")
def bundled_dataset() -> R.Dataset:
    return R.load(DATA)


@st.cache_data(show_spinner="Reading and aggregating the registers (about 15-30 seconds for a full workbook)...", max_entries=2)
def _parse_upload(key: str, files: list[tuple[str, bytes]]) -> R.Dataset:
    import io

    def f(name, raw):
        b = io.BytesIO(raw)
        b.name = name
        return b
    if len(files) == 1:
        return R.from_registers(f(*files[0]))
    coll = next((x for x in files if "claim" not in x[0].lower()), files[0])
    clm = next((x for x in files if x is not coll), files[1])
    return R.from_registers(f(*coll), f(*clm))


def dataset_sidebar() -> R.Dataset:
    """Sidebar picker shared by every analysis page. An uploaded dataset is kept for the whole session."""
    ss = st.session_state
    ss.setdefault("_ds_choice", "bundled")
    opts = {"bundled": "Bundled registers (to Oct 2026)", "upload": "Upload newer registers"}
    choice = st.sidebar.radio("Register data", list(opts), format_func=opts.get,
                              index=list(opts).index(ss["_ds_choice"]), key="ds_choice_widget")
    ss["_ds_choice"] = choice
    if choice == "upload":
        ups = st.sidebar.file_uploader("The management-report workbook (with Collection_Register and Claim_Register "
                                       "sheets), or the two registers as separate xlsx/csv files",
                                       type=["xlsx", "xlsm", "csv"], accept_multiple_files=True, key="reg_upload")
        if ups:
            files = [(u.name, u.getvalue()) for u in ups][:2]
            key = hashlib.md5(b"".join(b for _, b in files)).hexdigest()
            try:
                ss["_ds_upload"] = _parse_upload(key, files)
                ss["_ds_upload_name"] = ", ".join(n for n, _ in files)
            except Exception as e:                       # show the reason, keep the app alive
                st.sidebar.error(f"Could not read the registers: {e}")
        if "_ds_upload" in ss:
            ds = ss["_ds_upload"]
            st.sidebar.success(f"Using {ss['_ds_upload_name']}: collections to {ds.prem_max:%d %b %Y}, claims to {ds.claims_max:%d %b %Y}.")
            for n in ds.notes:
                st.sidebar.caption(n)
            return ds
        st.sidebar.info("No upload yet - showing the bundled registers.")
    ds = bundled_dataset()
    st.sidebar.caption(f"Collections to {ds.prem_max:%d %b %Y} (complete to {ds.prem_cut:%b %Y}); "
                       f"claims paid to {ds.claims_max:%d %b %Y}. BDT crore.")
    return ds


def dept_picker(default: str = "MARINE", key: str = "dept") -> str:
    ss = st.session_state
    ss.setdefault("_dept", default)
    d = st.sidebar.selectbox("Business line", ORDER, index=ORDER.index(ss["_dept"]), key=f"{key}_widget")
    ss["_dept"] = d
    return d


# ----------------------------------------------------------------------------- ML results (cached or live)
@st.cache_data(show_spinner="Backtesting 7 models on this series (about 15-40 seconds)...", max_entries=32)
def _live_ml(y: pd.Series, h: int, first_origin: pd.Timestamp | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    bt = F.backtest(y, horizon=h, first_origin=first_origin)
    best = F.best_model(F.leaderboard(bt))
    fc = F.forecast_with_band(y, best, h, bt)
    fc.insert(0, "model", best)
    return bt, fc


def ml_premium(ds: R.Dataset, dept: str, h: int = 14) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """(history, backtest, forecast with band) for monthly premium. Uses the pre-computed cache when possible."""
    y = A.premium_series(ds, dept)
    if ds.source == "bundled" and ds.prem_cut == DEFAULT_CUT:
        bt, fc = load_backtests(), _load_cache("forecast_cache.csv")
        if bt is not None and fc is not None and dept in set(fc.series):
            f = fc[fc.series == dept].set_index("month").drop(columns="series")
            return y, bt[bt.series == dept].drop(columns="series"), f.iloc[:h]
    bt, fc = _live_ml(y, h, None)
    return y, bt, fc


def ml_claims(ds: R.Dataset, dept: str, h: int = 15) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """(history, backtest, forecast with band) for monthly claims paid."""
    y = A.claims_series(ds, dept, CLAIMS_START)
    if ds.source == "bundled":
        bt, fc = _load_cache("claims_backtest_cache.csv.gz"), _load_cache("claims_forecast_cache.csv")
        if bt is not None and fc is not None and dept in set(fc.series):
            f = fc[fc.series == dept].set_index("month").drop(columns="series")
            if f.index[0] == ds.claims_cut + pd.offsets.MonthBegin(1):
                return y, bt[bt.series == dept].drop(columns="series"), f.iloc[:h]
    bt, fc = _live_ml(y, h, CLAIMS_FIRST_ORIGIN)
    return y, bt, fc


def window_sum(fc: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> tuple[float, float, float, int]:
    """Forecast, low and high summed over [start, end] and how many months the forecast covered."""
    f = fc[(fc.index >= start) & (fc.index <= end)]
    return float(f.forecast.sum()), float(f.low.sum()), float(f.high.sum()), len(f)


ALGO = {"snaive": "Seasonal naive", "growth_rpt": "Growth-rate", "ets": "Holt-Winters (ETS)", "sarima": "SARIMA",
        "ridge": "Ridge regression", "mlp": "MLP neural network", "ensemble": "Ensemble (ETS + Ridge + MLP)"}


def algo(fc: pd.DataFrame) -> str:
    """Short name of the algorithm that produced a forecast, for labels (e.g. 'SARIMA', 'Holt-Winters (ETS)')."""
    k = str(fc["model"].iloc[0]) if "model" in fc and len(fc) else ""
    return ALGO.get(k, k or "best model")


def model_name(fc: pd.DataFrame) -> str:
    return F.MODELS.get(str(fc["model"].iloc[0]), str(fc["model"].iloc[0])) if "model" in fc else "best model"
