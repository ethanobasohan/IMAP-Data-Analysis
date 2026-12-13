import cdflib
import numpy as np
import pandas as pd
imap = cdflib.CDF("imap_or_ssc_20260101_v01.cdf")
wind = cdflib.CDF("WIND/wi_h0_mfi_20260731_v04.cdf")
def load_position(cdf, variable, scale, prefix):
    attrs = cdf.varattsget(variable)
    position = np.asarray(cdf.varget(variable), dtype=np.float64)
    times = pd.to_datetime(cdflib.cdfepoch.to_datetime(cdf.varget(attrs["DEPEND_0"])), utc=True)
    valid = np.all(np.isfinite(position), axis=1)
    valid &= np.all(position >= attrs["VALIDMIN"], axis=1)
    valid &= np.all(position <= attrs["VALIDMAX"], axis=1)
    valid &= np.all(position != attrs["FILLVAL"], axis=1)
    df = pd.DataFrame(position[valid] * scale, columns=[f"{prefix}_X", f"{prefix}_Y", f"{prefix}_Z"])
    df["Time"] = times[valid]
    start = pd.Timestamp("2026-07-31", tz="UTC")
    end = pd.Timestamp("2026-08-01", tz="UTC")
    return df[(df["Time"] >= start) & (df["Time"] < end)]
print("IMAP COMPONENT LABELS:")
print(imap.varget("xyz_lbl"))
print("WIND COMPONENT LABELS:")
print(wind.varget("label_pgse"))
i = load_position(imap, "XYZ_GSE", 1, "IMAP")
w = load_position(wind, "PGSE", 6378, "WIND")
print("\nIMAP RECORDS:", len(i))
print("WIND RECORDS:", len(w))
merged = pd.merge(i, w, on="Time", how="inner", validate="one_to_one")
print("MATCHED RECORDS:", len(merged))
if merged.empty:
    raise ValueError("No matching timestamps")
for axis in ["X", "Y", "Z"]:
    merged[f"Delta_{axis}"] = merged[f"WIND_{axis}"] - merged[f"IMAP_{axis}"]
merged["Separation_km"] = np.sqrt(merged["Delta_X"]**2 + merged["Delta_Y"]**2 + merged["Delta_Z"]**2)
print("\nFIRST FIVE MATCHED RECORDS:")
print(merged.head().to_string(index=False))
print("\nMEAN COORDINATES AND SEPARATION (km):")
print(merged.drop(columns="Time").mean())
print("\nSEPARATION STATISTICS (km):")
print(merged[["Delta_X", "Delta_Y", "Delta_Z", "Separation_km"]].describe())
print("\nTIME RANGE:")
print(merged["Time"].min())
print(merged["Time"].max())
