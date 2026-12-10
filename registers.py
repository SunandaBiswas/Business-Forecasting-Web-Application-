"""Read the Collection Register and Claim Register (workbook, xlsx or csv) and aggregate them.

Everything downstream works on two small aggregated tables, never on policy-level rows:

  prem   month, dept, status (NEW / EXISTING), client, premium_cr   - collections by credit date
  claims month, dept, client, claims_cr                             - claims paid (amount + survey fees) by payment date

Departments follow the Business Forecast Report: Marine = cargo (MAR) + hull (MAH). IAR (industrial all risks)
claims belong to Fire, as IAR premium does.
Client = group code; for the generic groups (LIMITED COMPANY, INDIVIDUAL, PROPRIETOR) the customer / insured name.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

UNIT = 1e7                               # BDT per crore
DEPT_MAP = {"MAR": "MARINE", "MAH": "MARINE", "FIR": "FIRE", "MSC": "MISC", "MTR": "MOTOR",
            "ENG": "ENGINEERING", "IAR": "FIRE", "AVN": "AVIATION"}
DEPTS = ["MARINE", "FIRE", "MISC", "MOTOR", "ENGINEERING", "AVIATION"]
ALL = "ALL BUSINESS"
GENERIC_GROUPS = {"LIMITED COMPANY", "INDIVIDUAL", "PROPRIETOR", "", "NAN", "NONE"}
OTHER = "ALL OTHER CLIENTS"

# accepted column names (first match wins, case-insensitive)
PREM_COLS = {"date": ["Credit Date", "CreditDate"], "amount": ["Premium"], "dept": ["DeptCode_ms", "Dept Code", "DeptCode"],
             "status": ["Business Status", "Status"], "client": ["Client (Group / Customer)", "Client"],
             "group": ["GroupCode", "Group Code"], "name": ["Customer", "Customer Name"]}
CLAIM_COLS = {"date": ["Dateofpayment", "Date of payment", "Payment Date"], "amount": ["Total"],
              "dept": ["Dept Code", "DeptCode", "DeptCode_ms"], "client": ["Client (Group / Insured)", "Client"],
              "group": ["GroupCode", "Group Code"], "name": ["InsuredName", "Insured Name"]}


@dataclass
class Dataset:
    prem: pd.DataFrame                    # month, dept, status, client, premium_cr
    claims: pd.DataFrame                  # month, dept, client, claims_cr
    prem_max: pd.Timestamp                # latest credit date in the register
    claims_max: pd.Timestamp              # latest payment date in the register
    source: str = "bundled"
    notes: list[str] = field(default_factory=list)

    @property
    def prem_cut(self) -> pd.Timestamp:   # last COMPLETE month of collections
        return _last_complete(self.prem_max)

    @property
    def claims_cut(self) -> pd.Timestamp:
        return _last_complete(self.claims_max)


def _last_complete(d: pd.Timestamp) -> pd.Timestamp:
    m = d.to_period("M").to_timestamp()
    return m if d >= m + pd.offsets.MonthEnd(0) else m - pd.offsets.MonthBegin(1)


def _pick(df: pd.DataFrame, names: list[str]) -> str | None:
    low = {str(c).strip().lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def _client(df: pd.DataFrame, spec: dict) -> pd.Series:
    c = _pick(df, spec["client"])
    if c is not None:
        return df[c].astype(str).str.strip().str.upper()
    g, n = _pick(df, spec["group"]), _pick(df, spec["name"])
    if g is None and n is None:
        return pd.Series("UNKNOWN", index=df.index)
    grp = df[g].astype(str).str.strip().str.upper() if g is not None else pd.Series("", index=df.index)
    nam = df[n].astype(str).str.strip().str.upper() if n is not None else grp
    return grp.where(~grp.isin(GENERIC_GROUPS), nam)


def _dates(s: pd.Series) -> pd.Series:
    """Dates from Excel (already datetime) or text exported to CSV, mixed formats, day-first as used in Bangladesh."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s):                       # Excel serial numbers
        return pd.to_datetime(s, unit="D", origin="1899-12-30", errors="coerce")
    t = s.astype(str).str.strip()
    iso = t.str.match(r"^\d{4}-\d{1,2}-\d{1,2}")              # 2026-03-04 / 2026-03-04 00:00:00: year first, never day-first
    out = pd.to_datetime(t.where(iso), format="ISO8601", errors="coerce")
    if (~iso).any():
        out = out.fillna(pd.to_datetime(t.where(~iso), format="mixed", dayfirst=True, errors="coerce"))
    return out


def _std(df: pd.DataFrame, spec: dict, kind: str) -> pd.DataFrame:
    need = {k: _pick(df, v) for k, v in spec.items() if k in ("date", "amount", "dept")}
    miss = [k for k, v in need.items() if v is None]
    if miss:
        raise ValueError(f"{kind} register: could not find column(s) for {', '.join(miss)}. "
                         f"Expected one of: " + "; ".join(f"{k}: {spec[k]}" for k in miss))
    out = pd.DataFrame({
        "date": _dates(df[need["date"]]),
        "amount": pd.to_numeric(df[need["amount"]], errors="coerce").fillna(0.0),
        "dept": df[need["dept"]].astype(str).str.strip().str.upper().map(DEPT_MAP),
        "client": _client(df, spec)})
    if kind == "Collection":
        s = _pick(df, spec["status"])
        st = df[s].astype(str).str.strip().str.upper() if s is not None else pd.Series("EXISTING", index=df.index)
        out["status"] = st.where(st == "NEW", "EXISTING")          # EXISTING / EXISTS / EXISITNG / renewal -> EXISTING
    return out.dropna(subset=["date", "dept"])


def _read_any(file, sheet_hint: str | None) -> pd.DataFrame:
    name = getattr(file, "name", str(file)).lower()
    if name.endswith(".csv"):
        return pd.read_csv(file, low_memory=False)
    eng = _engine()
    xl = pd.ExcelFile(file, engine=eng)
    sheet = next((s for s in xl.sheet_names if sheet_hint and sheet_hint.lower() in s.lower()), xl.sheet_names[0])
    return xl.parse(sheet)


def _engine() -> str | None:
    try:
        import python_calamine  # noqa: F401   fast reader (10x openpyxl on big registers)
        return "calamine"
    except ImportError:
        return None


def aggregate(coll: pd.DataFrame, claim: pd.DataFrame, keep_top: int = 400) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardised rows -> monthly aggregates. Small clients are pooled into ALL OTHER CLIENTS
    (totals stay exact; only rankings and client tables are limited to the largest clients)."""
    coll = coll.assign(month=coll.date.dt.to_period("M").dt.to_timestamp())
    claim = claim.assign(month=claim.date.dt.to_period("M").dt.to_timestamp())
    keep = set()
    for d in DEPTS:
        keep |= set(coll[coll.dept == d].groupby("client").amount.sum().nlargest(keep_top).index)
        keep |= set(claim[claim.dept == d].groupby("client").amount.sum().nlargest(keep_top // 2).index)
    coll["client"] = coll.client.where(coll.client.isin(keep), OTHER)
    claim["client"] = claim.client.where(claim.client.isin(keep), OTHER)
    prem = (coll.groupby(["month", "dept", "status", "client"]).amount.sum() / UNIT).rename("premium_cr").reset_index()
    clm = (claim.groupby(["month", "dept", "client"]).amount.sum() / UNIT).rename("claims_cr").reset_index()
    return prem, clm


def from_registers(coll_file, claim_file=None, keep_top: int = 400) -> Dataset:
    """Build a Dataset from an uploaded workbook (with both register sheets) or two separate files."""
    notes = []
    if claim_file is None:                                     # one workbook holding both registers
        eng = _engine()
        raw = coll_file.read() if hasattr(coll_file, "read") else Path(coll_file).read_bytes()
        xl = pd.ExcelFile(io.BytesIO(raw), engine=eng)
        cs = next((s for s in xl.sheet_names if "collection" in s.lower()), None)
        ks = next((s for s in xl.sheet_names if "claim" in s.lower()), None)
        if cs is None or ks is None:
            raise ValueError(f"The workbook needs a 'Collection_Register' and a 'Claim_Register' sheet. Found: {xl.sheet_names}")
        c_raw, k_raw = xl.parse(cs), xl.parse(ks)
        notes.append(f"Read sheets '{cs}' ({len(c_raw):,} rows) and '{ks}' ({len(k_raw):,} rows).")
    else:
        c_raw, k_raw = _read_any(coll_file, "collection"), _read_any(claim_file, "claim")
        notes.append(f"Read {len(c_raw):,} collection rows and {len(k_raw):,} claim rows.")
    coll, claim = _std(c_raw, PREM_COLS, "Collection"), _std(k_raw, CLAIM_COLS, "Claim")
    dropped = len(c_raw) - len(coll), len(k_raw) - len(claim)
    if any(dropped):
        notes.append(f"Skipped {dropped[0]:,} collection and {dropped[1]:,} claim rows with no date or an unknown department.")
    prem, clm = aggregate(coll, claim, keep_top)
    return Dataset(prem, clm, coll.date.max(), claim.date.max(), "uploaded", notes)


# ----------------------------------------------------------------------------- bundled files
def save(ds: Dataset, folder: Path) -> None:
    folder.mkdir(exist_ok=True)
    ds.prem.round({"premium_cr": 6}).to_csv(folder / "premium_client_monthly.csv.gz", index=False)
    ds.claims.round({"claims_cr": 6}).to_csv(folder / "claims_client_monthly.csv.gz", index=False)
    (folder / "registers_meta.json").write_text(json.dumps(
        {"prem_max": str(ds.prem_max.date()), "claims_max": str(ds.claims_max.date())}, indent=1))


def load(folder: Path) -> Dataset:
    prem = pd.read_csv(folder / "premium_client_monthly.csv.gz", parse_dates=["month"])
    clm = pd.read_csv(folder / "claims_client_monthly.csv.gz", parse_dates=["month"])
    meta = json.loads((folder / "registers_meta.json").read_text())
    return Dataset(prem, clm, pd.Timestamp(meta["prem_max"]), pd.Timestamp(meta["claims_max"]), "bundled")
