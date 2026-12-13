
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

folder = Path(__file__).parent

# Load datasets
mag = pd.read_csv(
    folder / "imap_mag_quality_2026-07-31.csv"
)

swe = pd.read_csv(
    folder / "imap_swe_2026-07-31_exploratory.csv"
)

# Convert timestamps
mag["timestamp"] = pd.to_datetime(
    mag["date"] + " " + mag["time"].str[:12],
    format="%d-%m-%Y %H:%M:%S.%f",
    utc=True
)

swe["timestamp"] = pd.to_datetime(
    swe["time"],
    format="mixed",
    utc=True
)

mag = mag.sort_values("timestamp")
swe = swe.sort_values("timestamp")

# SWE measurements
swe_columns = [
    "core_density_fit",
    "halo_density_fit",
    "core_t_parallel_fit",
    "core_t_perpendicular_fit",
    "halo_t_parallel_fit",
    "halo_t_perpendicular_fit"
]

# Retain flagged SWE measurements for exploratory analysis
for column in swe_columns:

    valid = (
        np.isfinite(swe[column])
        & (swe[column] > 0)
        & (swe[column] < 1e30)
    )

    swe.loc[~valid, column] = np.nan

print("IMAP MAG AND SWE COMPARISON")
print("=" * 60)

print("MAG records:", len(mag))
print("SWE records:", len(swe))

print("\nMAG median cadence:",
      mag["timestamp"].diff().dt.total_seconds().median(),
      "seconds")

print("SWE median cadence:",
      swe["timestamp"].diff().dt.total_seconds().median(),
      "seconds")

print("\nSWE quality flag distribution:")
print(swe["quality_flag"].value_counts().sort_index())

print("\nSWE usable measurements:")

for column in swe_columns:
    print(column, ":", swe[column].notna().sum())

# Create comparison figure
fig, axes = plt.subplots(
    8, 1,
    figsize=(15, 18),
    sharex=True,
    constrained_layout=True
)

# Magnetic field measurements
mag_columns = [
    ("B_total", "|B| (nT)", "black"),
    ("B_R", "B_R (nT)", "red"),
    ("B_T", "B_T (nT)", "green"),
    ("B_N", "B_N (nT)", "blue")
]

for ax, (column, label, color) in zip(
    axes[:4], mag_columns
):

    ax.plot(
        mag["timestamp"],
        mag[column],
        color=color,
        linewidth=0.8
    )

    ax.set_ylabel(label)

# Electron densities
axes[4].plot(
    swe["timestamp"],
    swe["core_density_fit"],
    color="purple"
)

axes[4].set_ylabel("Core density\n(cm$^{-3}$)")

axes[5].plot(
    swe["timestamp"],
    swe["halo_density_fit"],
    color="teal"
)

axes[5].set_ylabel("Halo density\n(cm$^{-3}$)")

# Core electron temperatures
axes[6].plot(
    swe["timestamp"],
    swe["core_t_parallel_fit"],
    label="Parallel",
    color="blue"
)

axes[6].plot(
    swe["timestamp"],
    swe["core_t_perpendicular_fit"],
    label="Perpendicular",
    color="orange"
)

axes[6].set_ylabel("Core temperature\n(K)")
axes[6].legend()

# Halo electron temperatures
axes[7].plot(
    swe["timestamp"],
    swe["halo_t_parallel_fit"],
    label="Parallel",
    color="blue"
)

axes[7].plot(
    swe["timestamp"],
    swe["halo_t_perpendicular_fit"],
    label="Perpendicular",
    color="orange"
)

axes[7].set_ylabel("Halo temperature\n(K)")
axes[7].legend()

for ax in axes:

    ax.grid(True, alpha=0.3)

    # Highlight previously identified interval
    ax.axvspan(
        pd.Timestamp("2026-07-31 18:00", tz="UTC"),
        pd.Timestamp("2026-07-31 22:30", tz="UTC"),
        color="gray",
        alpha=0.12
    )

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
    "IMAP MAG and SWE Electron Measurements\n"
    "July 31, 2026 — Native Measurement Cadences\n"
    "Exploratory: SWE quality flags retained",
    fontsize=16
)

output = folder / (
    "imap_mag_swe_comparison_2026-07-31.png"
)

plt.savefig(output, dpi=200)

print("\nSaved:", output)
print("No additional temporal averaging performed.")
print("No interpolation performed.")
print("SWE quality limitations retained.")
print("Comparison complete.")

plt.show()