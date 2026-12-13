import numpy as np
import pandas as pd
from cdflib import CDF, cdfepoch

cdf = CDF("wi_h0_mfi_20260731_v04.cdf")
position = np.asarray(cdf.varget("PGSE"), dtype=float)
time = pd.to_datetime(cdfepoch.to_datetime(cdf.varget("Epoch")), utc=True)
valid = np.isfinite(position).all(axis=1)
valid &= ((position >= -300) & (position <= 300)).all(axis=1)
df = pd.DataFrame(position[valid] * 6378, columns=["GSE_X", "GSE_Y", "GSE_Z"])
df.insert(0, "utc", time[valid])
df["Distance_km"] = np.linalg.norm(df[["GSE_X", "GSE_Y", "GSE_Z"]].to_numpy(), axis=1)
print("WIND POSITION VALIDATION")
print("Total records:", len(position))
print("Valid records:", valid.sum())
print("Invalid records:", (~valid).sum())
print("Duplicate timestamps:", df["utc"].duplicated().sum())
print("First valid timestamp:", df["utc"].min())
print("Last valid timestamp:", df["utc"].max())
print("Median cadence (seconds):", df["utc"].diff().dt.total_seconds().median())
print("Maximum gap (seconds):", df["utc"].diff().dt.total_seconds().max())
print(df.describe().to_string())
print(df.head().to_string(index=False))
print("WIND POSITION VALIDATION COMPLETE")
