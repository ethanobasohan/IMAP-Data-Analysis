import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
folder = Path(__file__).resolve().parent
file_path = folder / "IMAP_Wind_Refined_Position.txt"
records = []
pattern = re.compile(r"^\s*(\d{2}/\d{2}/\d{2})\s+(\d{2}:\d{2}:\d{2})\s+(imap|wind)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)", re.IGNORECASE)
with open(file_path, "r", encoding="utf-8-sig") as file:
    for line in file:
        match = pattern.match(line)
        if match:
            date, time, satellite, x, y, z = match.groups()
            records.append([date + " " + time, satellite.lower(), float(x), float(y), float(z)])
df = pd.DataFrame(records, columns=["Time_UTC", "Satellite", "X", "Y", "Z"])
df["Time_UTC"] = pd.to_datetime(df["Time_UTC"], format="%y/%m/%d %H:%M:%S", utc=True)
df = df.replace([np.inf, -np.inf], np.nan).dropna()
df = df[(df[["X", "Y", "Z"]].abs() < 1e8).all(axis=1)]
imap = df[df["Satellite"] == "imap"].sort_values("Time_UTC").set_index("Time_UTC")[["X", "Y", "Z"]]
wind = df[df["Satellite"] == "wind"].sort_values("Time_UTC").set_index("Time_UTC")[["X", "Y", "Z"]]
if imap.empty or wind.empty:
    raise ValueError("Missing spacecraft position data.")
if imap.index.has_duplicates or wind.index.has_duplicates:
    raise ValueError("Duplicate spacecraft timestamps detected.")
print("IMAP records:", len(imap))
print("Wind records:", len(wind))
print("IMAP coverage:", imap.index.min(), "to", imap.index.max())
print("Wind coverage:", wind.index.min(), "to", wind.index.max())
print("IMAP median cadence:", imap.index.to_series().diff().median())
print("Wind median cadence:", wind.index.to_series().diff().median())
start = max(imap.index.min(), wind.index.min())
end = min(imap.index.max(), wind.index.max())
wind = wind.loc[start:end]
combined_index = imap.index.union(wind.index).sort_values()
imap_aligned = imap.reindex(combined_index).interpolate(method="time", limit_area="inside").reindex(wind.index)
previous = pd.Series(imap.index, index=imap.index).reindex(combined_index).ffill().reindex(wind.index)
following = pd.Series(imap.index, index=imap.index).reindex(combined_index).bfill().reindex(wind.index)
valid = (following - previous) <= pd.Timedelta(minutes=2)
imap_aligned = imap_aligned.loc[valid]
wind = wind.loc[valid]
result = pd.DataFrame(index=wind.index)
for axis in ["X", "Y", "Z"]:
    result[f"IMAP_{axis}"] = imap_aligned[axis]
    result[f"Wind_{axis}"] = wind[axis]
    result[f"Delta_{axis}"] = wind[axis] - imap_aligned[axis]
result["Transverse_Separation"] = np.sqrt(result["Delta_Y"]**2 + result["Delta_Z"]**2)
result["Total_Separation"] = np.sqrt(result["Delta_X"]**2 + result["Delta_Y"]**2 + result["Delta_Z"]**2)
result = result.dropna()
if result.empty:
    raise ValueError("No valid overlapping positions.")
minimum = result["Total_Separation"].idxmin()
maximum = result["Total_Separation"].idxmax()
minimum_y = result["Delta_Y"].abs().idxmin()
minimum_transverse = result["Transverse_Separation"].idxmin()
print("\nVALID COMPARISON RECORDS:", len(result))
print("\nSEPARATION STATISTICS (km)")
print(result[["Delta_X", "Delta_Y", "Delta_Z", "Transverse_Separation", "Total_Separation"]].describe().to_string())
print("\nMINIMUM TOTAL SEPARATION")
print("Time:", minimum)
print(result.loc[minimum].to_string())
print("\nMAXIMUM TOTAL SEPARATION")
print("Time:", maximum)
print(result.loc[maximum].to_string())
print("\nMINIMUM ABSOLUTE Y-SEPARATION")
print("Time:", minimum_y)
print(result.loc[minimum_y].to_string())
print("\nMINIMUM TRANSVERSE SEPARATION")
print("Time:", minimum_transverse)
print(result.loc[minimum_transverse].to_string())
daily = result["Total_Separation"].resample("D").agg(["count", "min", "mean", "max", "std"])
daily["range"] = daily["max"] - daily["min"]
print("\nDAILY SEPARATION STATISTICS (km)")
print(daily.to_string())
complete_days = daily[daily["count"] == 120]
if not complete_days.empty:
    best_day = complete_days["mean"].idxmin()
    print("\nDAY WITH LOWEST MEAN SEPARATION (COMPLETE DAYS)")
    print(best_day)
    print(complete_days.loc[best_day].to_string())
else:
    print("\nNo complete days with 120 samples.")
result.to_csv(folder / "imap_wind_refined_separation.csv")
daily.to_csv(folder / "imap_wind_daily_separation.csv")
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(result.index, result["Total_Separation"], color="black", linewidth=1.5, label="Total separation")
ax.scatter(minimum, result.loc[minimum, "Total_Separation"], color="red", s=60, zorder=5, label="Minimum sampled separation")
ax.axvspan(pd.Timestamp("2026-06-20", tz="UTC"), pd.Timestamp("2026-06-21", tz="UTC"), color="gray", alpha=0.15, label="June 20")
ax.set_title("IMAP and Wind Spacecraft Separation (June 18–22, 2026)")
ax.set_xlabel("Date (UTC)")
ax.set_ylabel("Spatial Separation (km)")
ax.xaxis.set_major_locator(mdates.DayLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.ticklabel_format(style="plain", axis="y", useOffset=False)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(folder / "imap_wind_refined_separation.png", dpi=300)
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(result.index, result["Delta_X"], color="red", label="X-displacement")
ax.plot(result.index, result["Delta_Y"], color="green", label="Y-displacement")
ax.plot(result.index, result["Delta_Z"], color="blue", label="Z-displacement")
ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
ax.axvspan(pd.Timestamp("2026-06-20", tz="UTC"), pd.Timestamp("2026-06-21", tz="UTC"), color="gray", alpha=0.15, label="June 20")
ax.set_title("Relative Displacement Between IMAP and Wind (June 18–22, 2026)")
ax.set_xlabel("Date (UTC)")
ax.set_ylabel("Relative Displacement (km)")
ax.xaxis.set_major_locator(mdates.DayLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(folder / "imap_wind_refined_displacement.png", dpi=300)
plt.show()