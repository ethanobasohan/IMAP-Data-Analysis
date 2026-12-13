from pathlib import Path
import cdflib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
folder = Path(__file__).resolve().parent
cdf = cdflib.CDF(str(folder / "imap_swapi_l3a_proton-sw_20260620_v002.0008.cdf"))
time = pd.to_datetime(cdflib.cdfepoch.to_datetime(cdf.varget("epoch")), utc=True)
velocity = np.asarray(cdf.varget("proton_sw_velocity_rtn"), dtype=float)
df = pd.DataFrame({
    "utc": time,
    "speed_km_s": cdf.varget("proton_sw_speed"),
    "speed_sun_km_s": cdf.varget("proton_sw_speed_sun"),
    "temperature_K": cdf.varget("proton_sw_temperature"),
    "density_cm3": cdf.varget("proton_sw_density"),
    "v_r": velocity[:, 0],
    "v_t": velocity[:, 1],
    "v_n": velocity[:, 2],
    "quality_flag": cdf.varget("swp_flags")
})
start = pd.Timestamp("2026-06-20", tz="UTC")
stop = pd.Timestamp("2026-06-21", tz="UTC")
df = df[(df["utc"] >= start) & (df["utc"] < stop)].copy()
columns = ["speed_km_s", "speed_sun_km_s", "temperature_K", "density_cm3", "v_r", "v_t", "v_n"]
valid = np.isfinite(df[columns]).all(axis=1)
valid &= df["speed_km_s"].between(0, 10000)
valid &= df["speed_sun_km_s"].between(0, 10000)
valid &= df["temperature_K"].between(0, 7000000)
valid &= df["density_cm3"].between(0, 150)
valid &= (df[["v_r", "v_t", "v_n"]].abs() <= 10000).all(axis=1)
valid &= df["quality_flag"] == 0
clean = df.loc[valid].sort_values("utc").copy()
print("Velocity labels:", cdf.varget("velocity_rtn_label"))
print("Total records:", len(df))
print("Quality flag distribution:")
print(df["quality_flag"].value_counts())
print("Valid records:", len(clean))
print("Excluded records:", len(df) - len(clean))
print("Duplicate timestamps:", clean["utc"].duplicated().sum())
print("Start:", clean["utc"].min())
print("End:", clean["utc"].max())
print("Median cadence (s):", clean["utc"].diff().dt.total_seconds().median())
print("Maximum gap (s):", clean["utc"].diff().dt.total_seconds().max())
print("PROTON STATISTICS:")
print(clean[columns].describe().to_string())
clean.to_csv(folder / "imap_swapi_2026-06-20_quality0.csv", index=False)
fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
variables = ["speed_km_s", "density_cm3", "temperature_K"]
titles = ["Proton Bulk Speed", "Proton Number Density", "Proton Temperature"]
units = ["Speed (km/s)", "Density (cm$^{-3}$)", "Temperature (K)"]
colors = ["black", "blue", "red"]
for ax, var, title, unit, color in zip(axes, variables, titles, units, colors):
    ax.scatter(clean["utc"], clean[var], s=5, color=color)
    ax.set_title(title)
    ax.set_ylabel(unit)
    ax.set_xlim(start, stop)
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("Time (UTC)")
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
fig.suptitle("IMAP SWAPI Solar Wind Proton Measurements (June 20, 2026)", fontsize=16)
fig.tight_layout()
fig.savefig(folder / "imap_swapi_2026-06-20_quality0.png", dpi=300)
plt.show()
