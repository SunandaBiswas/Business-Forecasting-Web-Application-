"""Rebuild the bundled register aggregates from the management-report workbook (or two register files).

    python prepare_data.py "GDIPLC_Marine_Management_Report.xlsx"
    python prepare_data.py Collection_Register.xlsx Claim_Register.xlsx

Writes data/premium_client_monthly.csv.gz, data/claims_client_monthly.csv.gz, data/registers_meta.json and
refreshes data/monthly_by_dept.csv. Then run `python build_cache.py` to refresh the ML forecasts.
"""
import sys
from pathlib import Path

import registers as R

DATA = Path(__file__).parent / "data"

if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    ds = R.from_registers(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
    R.save(ds, DATA)
    m = ds.prem.groupby(["month", "dept"]).premium_cr.sum().reset_index()
    m.round({"premium_cr": 6}).to_csv(DATA / "monthly_by_dept.csv", index=False)
    print("\n".join(ds.notes))
    print(f"Collections to {ds.prem_max:%d %b %Y} (complete to {ds.prem_cut:%b %Y}); "
          f"claims to {ds.claims_max:%d %b %Y} (complete to {ds.claims_cut:%b %Y}).")
    print("Now update DEFAULT_CUT / CUT if the cut-off moved, then run: python build_cache.py")
