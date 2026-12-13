from pathlib import Path
import cdflib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
folder = Path(__file__).resolve().parent
cdf = cdflib.CDF(str(folder / "wi_h3-rtn_mfi_20260620_v04.cdf"))
time = pd.to_datetime(cdflib.cdfepoch.to_datetime(cdf.varget("Epoch3")), utc=True)
def read_valid(var):
    data = np.asarray(cdf.varget(var), dtype=float)
    attrs = cdf.varattsget(var)
    valid = np.isfinite(data)
    valid &= data != attrs["FILLVAL"]
    valid &= data >= attrs["VALIDMIN"]
    valid &= data <= attrs["VALIDMAX"]
    data[~valid] = np.nan
    return data
b = read_valid("B3RTN")
magnitude = read_valid("B3F1")
points = read_valid("NUM3_PTS")
df = pd.DataFrame({
    "utc": time,
    "B_mag": magnitude,
    "B_R": b[:, 0],
    "B_T": b[:, 1],
    "B_N": b[:, 2],
    "num_points": points
})
start = pd.Timestamp("2026-06-20", tz="UTC")
stop = pd.Timestamp("2026-06-21", tz="UTC")
df = df[(df["utc"] >= start) & (df["utc"] < stop)].copy()
columns = ["B_mag", "B_R", "B_T", "B_N"]
clean = df.dropna(subset=columns + ["num_points"]).copy()
clean = clean[clean["num_points"] > 0].sort_values("utc")
print("Component labels:", cdf.varget("label_brtn"))
print("Total records:", len(df))
print("Valid records:", len(clean))
print("Excluded records:", len(df) - len(clean))
print("Duplicate timestamps:", clean["utc"].duplicated().sum())
print("Start:", clean["utc"].min())
print("End:", clean["utc"].max())
print("Median cadence (s):", clean["utc"].diff().dt.total_seconds().median())
print("Maximum gap (s):", clean["utc"].diff().dt.total_seconds().max())
print("Inner sensor calibration flag:", cdf.varget("FLAG_I"))
print("Outer sensor calibration flag:", cdf.varget("FLAG_O"))
print("MAGNETIC FIELD STATISTICS:")
print(clean[columns].describe().to_string())
clean.to_csv(folder / "wind_mfi_rtn_2026-06-20.csv", index=False)
fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
variables = ["B_mag", "B_R", "B_T", "B_N"]
titles = ["Magnetic Field Magnitude", "Radial Component", "Tangential Component", "Normal Component"]
colors = ["black", "red", "green", "blue"]
for ax, var, title, color in zip(axes, variables, titles, colors):
    ax.scatter(clean["utc"], clean[var], s=2, color=color)
    ax.set_title(title)
    ax.set_ylabel("B (nT)")
    ax.set_xlim(start, stop)
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("Time (UTC)")
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
fig.suptitle("Wind MFI Magnetic Field Measurements (June 20, 2026)", fontsize=16)
fig.tight_layout()
fig.savefig(folder / "wind_mfi_rtn_2026-06-20.png", dpi=300)
plt.show()
