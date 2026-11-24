"""Shared constants and loaders for the Streamlit pages."""
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
DEFAULT_CUT = pd.Timestamp("2026-10-01")
HORIZON_DEFAULT = 14                      # Nov 2026 -> Dec 2027
ORDER = ["ALL BUSINESS", "MARINE", "FIRE", "MISC", "MOTOR", "ENGINEERING", "AVIATION"]
# Published in the Business Forecast Report workbook (Nov-Dec 2026 mid-point, BDT Cr)
REF_DEFAULT = {"ALL BUSINESS": 79.61, "MARINE": 33.40}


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
