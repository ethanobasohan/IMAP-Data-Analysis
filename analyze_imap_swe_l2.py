
from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import matplotlib.dates as mdates

folder = Path(__file__).parent

file = folder / "imap_swe_l2_sci_20260731_v002.0002.cdf"

cdf = CDF(file)

time = pd.to_datetime(
    cdfepoch.to_datetime(cdf.varget("epoch")),
    utc=True
)

def read_valid(variable):
    values = np.asarray(
        cdf.varget(variable), dtype=float
    )

    attrs = cdf.varattsget(variable)
    invalid = ~np.isfinite(values)

    if "FILLVAL" in attrs:
        invalid |= values == attrs["FILLVAL"]

    if "VALIDMIN" in attrs:
        invalid |= values < attrs["VALIDMIN"]

    if "VALIDMAX" in attrs:
        invalid |= values > attrs["VALIDMAX"]

    values[invalid] = np.nan

    return values

energy = read_valid("energy")
azimuth = read_valid("inst_az")
elevation = read_valid("inst_el")

flux = read_valid("flux")
psd = read_valid("phase_space_density")

flags = cdf.varget("data_quality")

print("Time records:", len(time))
print("Energy shape:", energy.shape)
print("Azimuth shape:", azimuth.shape)
print("Elevation shape:", elevation.shape)
print("Flux shape:", flux.shape)
print("PSD shape:", psd.shape)

for name, values in [
    ("Flux", flux),
    ("Phase space density", psd)
]:
    print("\nVariable:", name)
    print("Total entries:", values.size)
    print("Missing entries:", np.isnan(values).sum())
    print("Zero entries:", np.sum(values == 0))
    print("Positive entries:", np.sum(values > 0))

print("\nQuality flag distribution:")
print(pd.Series(flags).value_counts().sort_index())

# Preserve full distribution arrays
np.savez_compressed(
    folder / "imap_swe_l2_2026-07-31.npz",
    time=time.to_numpy(dtype="datetime64[ns]"),
    energy=energy,
    azimuth=azimuth,
    elevation=elevation,
    flux=flux,
    psd=psd,
    quality_flags=flags
)

# Check coordinate dimensions before plotting
if (
    energy.shape != (24,)
    or azimuth.shape != (30,)
    or elevation.shape != (7,)
):
    raise ValueError(
        "Unexpected coordinate dimensions. "
        "Send the terminal output for inspection."
    )

print("\nEnergy bins:")
print(energy)

print("\nAzimuth angles:")
print(azimuth)

print("\nElevation angles:")
print(elevation)

# Select detector nearest zero elevation
detector = np.nanargmin(np.abs(elevation))

print("\nSelected detector index:", detector)
print("Selected elevation:", elevation[detector])

targets = [20, 100, 500]

time_numbers = mdates.date2num(
    time.to_pydatetime()
)

time_grid, angle_grid = np.meshgrid(
    time_numbers, azimuth, indexing="ij"
)

fig, axes = plt.subplots(
    3, 1, figsize=(14, 11), sharex=True
)

for ax, target in zip(axes, targets):

    index = np.nanargmin(
        np.abs(energy - target)
    )

    actual_energy = energy[index]

    data = flux[:, index, :, detector]

    valid = (
        np.isfinite(data)
        & (data > 0)
        & np.isfinite(angle_grid)
    )

    print("\nSelected energy:", actual_energy)
    print("Positive plottable entries:", valid.sum())

    ax.set_title(
        f"Electron flux at {actual_energy:.2f} eV"
    )

    ax.set_ylim(0, 360)
    ax.set_yticks([0, 90, 180, 270, 360])
    ax.set_ylabel("Azimuth (degrees)")

    if not valid.any():
        continue

    plot = ax.scatter(
        time_grid[valid],
        angle_grid[valid],
        c=data[valid],
        cmap="viridis",
        norm=LogNorm(),
        marker="s",
        s=5,
        linewidths=0
    )

    colorbar = fig.colorbar(plot, ax=ax)

    colorbar.set_label(
        "Flux (1 / (eV cm² s sr))"
    )

axes[-1].xaxis_date()

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

axes[-1].set_xlabel("Time (UTC)")

fig.suptitle(
    "IMAP SWE L2 Electron Angular Distributions\n"
    f"July 31, 2026 — Elevation {elevation[detector]:.1f}°\n"
    "Exploratory, native cadence"
)

fig.tight_layout()

fig.savefig(
    folder / "imap_swe_l2_2026-07-31.png",
    dpi=200
)

plt.show()