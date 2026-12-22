"""Check a prediction file against the Data Guide's rules before uploading it.

    python check_submission.py data/private/CodeRushers_S1_predictions.parquet data/private/statement_1
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["METER_CODE", "INTERVAL_END_TIME"]


def problems(sub, test):
    out = []
    if missing := {*KEYS, "pred_kwh_import"} - set(sub.columns):
        return [f"missing columns: {sorted(missing)}"]
    if n := sub.duplicated(KEYS).sum():
        out.append(f"{n} duplicate keys")
    want = test[KEYS].drop_duplicates()
    both = want.merge(sub[KEYS].drop_duplicates(), how="outer", indicator=True)
    if n := (both["_merge"] == "left_only").sum():
        out.append(f"{n} test keys missing")
    if n := (both["_merge"] == "right_only").sum():
        out.append(f"{n} extra keys")
    v = pd.to_numeric(sub["pred_kwh_import"], errors="coerce").to_numpy()
    if n := (~np.isfinite(v)).sum():
        out.append(f"{n} empty or non-finite values")
    if n := (v < 0).sum():
        out.append(f"{n} negative values")
    return out


if __name__ == "__main__":
    sub = pd.read_parquet(sys.argv[1])
    test = pd.read_parquet(Path(sys.argv[2]) / "test/feeder_load_survey", columns=KEYS)
    found = problems(sub, test)
    print("\n".join(found) if found else f"OK: {len(sub):,} rows, one per test key")
    sys.exit(1 if found else 0)
