import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
components = ["GSE_X", "GSE_Y", "GSE_Z"]
imap = pd.read_csv("../imap_orbit_position_2026-07-31.csv")
wind = pd.read_csv("wind_position_2026-07-31.csv")
imap = imap.rename(columns={"Time_UTC": "utc"})
imap["utc"] = pd.to_datetime(imap["utc"], utc=True)
wind["utc"] = pd.to_datetime(wind["utc"], utc=True)
start = pd.Timestamp("2026-07-31", tz="UTC")
end = pd.Timestamp("2026-08-01", tz="UTC")
def clean(df):
    df = df[["utc"] + components].copy()
    for column in components:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df[(df["utc"] >= start) & (df["utc"] < end)]
    df = df[np.isfinite(df[components]).all(axis=1)]
    df = df[(df[components].abs() < 1e30).all(axis=1)]
    return df.sort_values("utc")
imap = clean(imap)
wind = clean(wind)
merged = pd.merge(imap, wind, on="utc", suffixes=("_IMAP", "_Wind"), validate="one_to_one")
if merged.empty:
    raise ValueError("No matching position timestamps found.")
for axis in ["X", "Y", "Z"]:
    merged[f"Delta_{axis}"] = merged[f"GSE_{axis}_Wind"] - merged[f"GSE_{axis}_IMAP"]
merged["IMAP_Distance_km"] = np.linalg.norm(merged[[f"{c}_IMAP" for c in components]], axis=1)
merged["Wind_Distance_km"] = np.linalg.norm(merged[[f"{c}_Wind" for c in components]], axis=1)
merged["Separation_km"] = np.linalg.norm(merged[["Delta_X", "Delta_Y", "Delta_Z"]], axis=1)
merged.to_csv("imap_wind_position_comparison_2026-07-31.csv", index=False)
def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", filename)
fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
for ax, component in zip(axes, components):
    ax.scatter(merged["utc"], merged[f"{component}_IMAP"], s=5, color="black", label="IMAP")
    ax.scatter(merged["utc"], merged[f"{component}_Wind"], s=5, color="forestgreen", label="Wind")
    ax.set_ylabel(f"{component} (km)")
    ax.grid(alpha=0.3)
    ax.legend()
axes[0].set_title("IMAP and Wind Spacecraft Positions (GSE)")
axes[-1].set_xlabel("Time (UTC)")
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
save_plot(fig, "imap_wind_position_gse_2026-07-31.png")
fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
for ax, axis, color in zip(axes, ["X", "Y", "Z"], ["black", "royalblue", "darkorange"]):
    ax.scatter(merged["utc"], merged[f"Delta_{axis}"], s=5, color=color)
    ax.set_ylabel(f"Delta {axis} (km)")
    ax.grid(alpha=0.3)
axes[0].set_title("Wind Relative to IMAP - GSE Displacement")
axes[-1].set_xlabel("Time (UTC)")
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
save_plot(fig, "imap_wind_relative_displacement_2026-07-31.png")
fig, ax = plt.subplots(figsize=(15, 5))
ax.scatter(merged["utc"], merged["Separation_km"], s=5, color="black")
ax.set_title("IMAP-Wind Spacecraft Separation - July 31, 2026")
ax.set_ylabel("Separation (km)")
ax.set_xlabel("Time (UTC)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax.grid(alpha=0.3)
save_plot(fig, "imap_wind_separation_2026-07-31.png")
fig, ax = plt.subplots(figsize=(15, 5))
ax.scatter(merged["utc"], merged["IMAP_Distance_km"], s=5, color="black", label="IMAP")
ax.scatter(merged["utc"], merged["Wind_Distance_km"], s=5, color="forestgreen", label="Wind")
ax.set_title("IMAP and Wind Distance from Earth")
ax.set_ylabel("Distance (km)")
ax.set_xlabel("Time (UTC)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax.grid(alpha=0.3)
ax.legend()
save_plot(fig, "imap_wind_earth_distance_2026-07-31.png")
print("IMAP-WIND POSITION COMPARISON")
print("Valid IMAP records:", len(imap))
print("Valid Wind records:", len(wind))
print("Matched records:", len(merged))
print("Unmatched Wind records:", len(wind) - len(merged))
print("First matched timestamp:", merged["utc"].min())
print("Last matched timestamp:", merged["utc"].max())
columns = ["Delta_X", "Delta_Y", "Delta_Z", "IMAP_Distance_km", "Wind_Distance_km", "Separation_km"]
print(merged[columns].describe().to_string())
print("Initial separation (km):", merged["Separation_km"].iloc[0])
print("Final separation (km):", merged["Separation_km"].iloc[-1])
print("Separation change (km):", merged["Separation_km"].iloc[-1] - merged["Separation_km"].iloc[0])
print("IMAP-WIND POSITION COMPARISON COMPLETE")