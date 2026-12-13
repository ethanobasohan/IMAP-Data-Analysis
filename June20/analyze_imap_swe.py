from pathlib import Path
import cdflib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
folder = Path(__file__).resolve().parent
cdf = cdflib.CDF(str(folder / "imap_swe_l3_sci_20260620_v002.0006.cdf"))
time = pd.to_datetime(cdflib.cdfepoch.to_datetime(cdf.varget("epoch")), utc=True)
variables = ["core_density_fit", "halo_density_fit", "core_t_parallel_fit", "core_t_perpendicular_fit", "halo_t_parallel_fit", "halo_t_perpendicular_fit"]
df = pd.DataFrame({"time": time})
for var in variables:
    data = np.asarray(cdf.varget(var), dtype=float)
    attrs = cdf.varattsget(var)
    valid = np.isfinite(data)
    valid &= data != attrs["FILLVAL"]
    valid &= data >= attrs["VALIDMIN"]
    valid &= data <= attrs["VALIDMAX"]
    valid &= data > 0
    data[~valid] = np.nan
    df[var] = data
df["quality_flag"] = cdf.varget("swe_flags")
start = pd.Timestamp("2026-06-20", tz="UTC")
stop = pd.Timestamp("2026-06-21", tz="UTC")
df = df[(df["time"] >= start) & (df["time"] < stop)].copy()
df = df[df["quality_flag"].between(0, 65534)]
df = df.sort_values("time")
df["core_anisotropy"] = df["core_t_perpendicular_fit"] / df["core_t_parallel_fit"]
df["halo_anisotropy"] = df["halo_t_perpendicular_fit"] / df["halo_t_parallel_fit"]
good = df[df["quality_flag"] == 0].copy()
flagged = df[df["quality_flag"] != 0].copy()
print("Total records:", len(df))
print("Unflagged records:", len(good))
print("Flagged records:", len(flagged))
print("Duplicate timestamps:", df["time"].duplicated().sum())
print("Start:", df["time"].min())
print("End:", df["time"].max())
print("Median cadence (s):", df["time"].diff().dt.total_seconds().median())
print("Maximum gap (s):", df["time"].diff().dt.total_seconds().max())
print("QUALITY FLAG DISTRIBUTION:")
print(df["quality_flag"].value_counts().sort_index())
print("EXPLORATORY ELECTRON STATISTICS:")
print(df[variables + ["core_anisotropy", "halo_anisotropy"]].describe().to_string())
print("UNFLAGGED ELECTRON STATISTICS:")
print(good[variables + ["core_anisotropy", "halo_anisotropy"]].describe().to_string())
df.to_csv(folder / "imap_swe_2026-06-20_exploratory.csv", index=False)
good.to_csv(folder / "imap_swe_2026-06-20_quality0.csv", index=False)
fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
plot_vars = ["core_density_fit", "core_t_parallel_fit", "core_t_perpendicular_fit", "core_anisotropy"]
titles = ["Core Electron Number Density", "Core Electron Parallel Temperature", "Core Electron Perpendicular Temperature", "Core Electron Temperature Anisotropy"]
units = ["Density (cm$^{-3}$)", "Temperature (K)", "Temperature (K)", "T perpendicular / T parallel"]
colors = ["blue", "red", "green", "purple"]
for ax, var, title, unit, color in zip(axes, plot_vars, titles, units, colors):
    ax.scatter(flagged["time"], flagged[var], s=5, color=color, alpha=0.5, label="Flagged measurements")
    ax.scatter(good["time"], good[var], s=18, color="black", label="Quality flag 0", zorder=3)
    ax.set_title(title)
    ax.set_ylabel(unit)
    ax.set_xlim(start, stop)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
axes[-1].set_xlabel("Time (UTC)")
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
fig.suptitle("IMAP SWE Core Electron Measurements (June 20, 2026)", fontsize=16)
fig.text(0.5, 0.01, "Exploratory analysis: nonzero quality flags require caution.", ha="center", fontsize=10)
fig.tight_layout(rect=[0, 0.03, 1, 0.97])
fig.savefig(folder / "imap_swe_2026-06-20_exploratory.png", dpi=300)
plt.show()
