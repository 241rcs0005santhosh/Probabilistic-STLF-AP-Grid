"""
export_predictions.py
=====================
Export timestamp-level quantile predictions and CQR bounds (MW) for every
model/condition from the cache written by run_c1.py, run_c2.py and run_c3.py.

Output: <P3_WORK>/results/predictions/<condition>_<model>_<partition>.csv
        partition = cal (calibration block) or test.
Columns: timestamp, q0..q6 (raw quantile forecasts, MW), cqr_lower, cqr_upper.
Observed demand is NOT included (APSLDC source terms); obtain it from APSLDC
and join on `timestamp` to re-score.

Usage (from src/):  python export_predictions.py
"""
import os
import glob
import numpy as np
import pandas as pd

from common import D_CACHE, D_RES, LO, HI, shift_outer


def main():
    out_dir = os.path.join(D_RES, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(D_CACHE, "legacy_C*_*.npz")))
    if not files:
        raise FileNotFoundError(
            f"No legacy_C*_*.npz in {D_CACHE}. Run run_c1.py, run_c2.py and run_c3.py first.")
    for f in files:
        tag = os.path.basename(f)[len("legacy_"):-len(".npz")]
        z = np.load(f, allow_pickle=False)
        qhat = float(z["q_hat"][0])
        for part in ("cal", "test"):
            yq = z[f"yq_{part}"]
            adj = shift_outer(yq, qhat)
            df = pd.DataFrame(yq, columns=[f"q{i}" for i in range(yq.shape[1])])
            df.insert(0, "timestamp", pd.to_datetime(z[f"ts_{part}"]))
            df["cqr_lower"] = adj[:, LO]
            df["cqr_upper"] = adj[:, HI]
            path = os.path.join(out_dir, f"{tag}_{part}.csv")
            df.round(2).to_csv(path, index=False)
            print(f"{path}  ({len(df):,} rows, q_hat={qhat:+.2f} MW)")


if __name__ == "__main__":
    main()
