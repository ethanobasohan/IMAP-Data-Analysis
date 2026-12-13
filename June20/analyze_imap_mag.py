from pathlib import Path
import cdflib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
folder = Path(__file__).resolve().parent
cdf = cdflib.CDF(str(folder / "imap_mag_l2_norm-rtn_20260620_v002.0003.cdf"))
epoch = cdf.varget("epoch")
time = pd.to_datetime(cdflib.cdfepoch.to_datetime(epoch), utc=True)
b = np.asarray(cdf.varget("b_rtn"), dtype=float)
magnitude = np.asarray(cdf.varget("magnitude"), dtype=float)
flags = cdf.varget("quality_flags")
bitmask = cdf.varget("quality_bitmask")
labels = [str(x).strip() for x in cdf.varget("direction_label")]
print("Component labels:", labels)
df = pd.DataFrame({
    "utc": time,
    "B_R_nT": b[:, 0],
    "B_T_nT": b[:, 1],
    "B_N_nT": b[:, 2],
    "B_total_nT": magnitude,
    "quality_flag": flags,
    "quality_bitmask": bitmask
})
start = pd.Timestamp("2026-06-20", tz="UTC")
stop = pd.Timestamp("2026-06-21", tz="UTC")
df = df[(df["utc"] >= start) & (df["utc"] < stop)].copy()
print("Total records in interval:", len(df))
print("Quality flag distribution:")
print(df["quality_flag"].value_counts())
columns = ["B_R_nT", "B_T_nT", "B_N_nT", "B_total_nT"]
valid = np.isfinite(df[columns]).all(axis=1)
valid &= (df[columns].abs() <= 100000).all(axis=1)
valid &= df["B_total_nT"] >= 0
valid &= df["quality_flag"] == 0
clean = df.loc[valid].sort_values("utc").copy()
print("Valid records:", len(clean))
print("Excluded records:", len(df) - len(clean))
print("Duplicate timestamps:", clean["utc"].duplicated().sum())
print("Start:", clean["utc"].min())
print("End:", clean["utc"].max())
print("Median cadence (s):", clean["utc"].diff().dt.total_seconds().median())
print("Maximum gap (s):", clean["utc"].diff().dt.total_seconds().max())
print("\nMAGNETIC FIELD STATISTICS:")
print(clean[columns].describe().to_string())
clean.to_csv(folder / "imap_mag_2026-06-20_native.csv", index=False)
fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
colors = ["black", "red", "green", "blue"]
variables = ["B_total_nT", "B_R_nT", "B_T_nT", "B_N_nT"]
titles = ["Magnetic Field Magnitude", "Radial Component", "Tangential Component", "Normal Component"]
for ax, var, color, title in zip(axes, variables, colors, titles):
    ax.scatter(clean["utc"], clean[var], s=0.5, color=color)
    ax.set_title(title)
    ax.set_ylabel("B (nT)")
    ax.grid(alpha=0.3)
    ax.set_xlim(start, stop)
axes[-1].set_xlabel("Time (UTC)")
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
fig.suptitle("IMAP MAG Magnetic Field Measurements (June 20, 2026)", fontsize=16)
fig.tight_layout()
fig.savefig(folder / "imap_mag_2026-06-20_native.png", dpi=300)
plt.show()
