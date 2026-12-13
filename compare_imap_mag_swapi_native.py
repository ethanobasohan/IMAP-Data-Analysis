
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

folder = Path(__file__).parent

# Load previously reviewed datasets
mag = pd.read_csv(
    folder / "imap_mag_quality_2026-07-31.csv"
)

swapi = pd.read_csv(
    folder / "imap_swapi_proton_quality_2026-07-31.csv"
)

# Convert timestamps to UTC
for df in [mag, swapi]:

    df["timestamp"] = pd.to_datetime(
        df["date"] + " " + df["time"].str[:12],
        format="%d-%m-%Y %H:%M:%S.%f",
        utc=True
    )

    df.sort_values("timestamp", inplace=True)

# Apply SWAPI quality filtering
valid_swapi = swapi["quality_flag"] == 0

for column in ["speed", "temperature", "density"]:

    values = swapi[column]

    valid = (
        valid_swapi
        & np.isfinite(values)
        & (values > 0)
        & (values < 1e30)
    )

    swapi.loc[~valid, column] = np.nan

print("MAG AND SWAPI NATIVE COMPARISON")
print("=" * 60)

print("MAG records:", len(mag))
print("SWAPI records:", len(swapi))
print("SWAPI zero flags:", valid_swapi.sum())

print("\nUsable SWAPI measurements:")

for column in ["speed", "temperature", "density"]:
    print(column, ":", swapi[column].notna().sum())

# Check measurement cadences
print("\nMedian MAG cadence:",
      mag["timestamp"].diff().dt.total_seconds().median(),
      "seconds")

print("Median SWAPI cadence:",
      swapi["timestamp"].diff().dt.total_seconds().median(),
      "seconds")

# Create shared-time-axis plots
fig, axes = plt.subplots(
    7, 1,
    figsize=(15, 16),
    sharex=True,
    constrained_layout=True
)

measurements = [
    (mag, "B_total", "|B| (nT)", "black"),
    (mag, "B_R", "B_R (nT)", "red"),
    (mag, "B_T", "B_T (nT)", "green"),
    (mag, "B_N", "B_N (nT)", "blue"),
    (swapi, "speed", "Speed (km/s)", "purple"),
    (swapi, "temperature", "Temperature (K)", "orange"),
    (swapi, "density", "Density (cm$^{-3}$)", "teal")
]

for ax, (df, column, label, color) in zip(
    axes, measurements
):

    ax.plot(
        df["timestamp"],
        df[column],
        color=color,
        linewidth=0.8
    )

    ax.set_ylabel(label)
    ax.grid(True, alpha=0.3)

axes[-1].xaxis.set_major_locator(
    mdates.HourLocator(interval=2)
)

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

axes[-1].set_xlabel("Time (UTC)")

axes[-1].set_xlim(
    pd.Timestamp("2026-07-31", tz="UTC"),
    pd.Timestamp("2026-08-01", tz="UTC")
)

fig.suptitle(
    "IMAP MAG and SWAPI Proton Measurements\n"
    "July 31, 2026 — Native Measurement Cadences",
    fontsize=16
)

output = folder / (
    "imap_mag_swapi_native_comparison_2026-07-31.png"
)

plt.savefig(output, dpi=200)

print("\nSaved:", output)
print("No additional averaging performed.")
print("Comparison complete.")

plt.show()
