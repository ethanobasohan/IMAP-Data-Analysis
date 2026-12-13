from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import matplotlib.dates as mdates

folder = Path(__file__).parent

file = folder / "imap_swe_l3_sci_20260731_v002.0010.cdf"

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
pitch = read_valid("pitch_angle")

intensity = read_valid(
    "intensity_by_pitch_angle"
)

psd = read_valid(
    "phase_space_density_by_pitch_angle"
)

uncertainty = read_valid(
    "intensity_uncertainty_by_pitch_angle"
)

flags = cdf.varget("swe_flags")

print("Time records:", len(time))
print("Energy bins:", energy.shape)
print("Pitch-angle bins:", pitch.shape)
print("Intensity shape:", intensity.shape)
print("PSD shape:", psd.shape)

for name, values in [
    ("Intensity", intensity),
    ("PSD", psd)
]:
    print("\nVariable:", name)
    print("Total entries:", values.size)
    print("Missing entries:", np.isnan(values).sum())
    print("Zero entries:", np.sum(values == 0))
    print("Positive entries:", np.sum(values > 0))

print("\nEnergy bins (eV):")
print(energy)

print("\nPitch-angle bins (degrees):")
print(pitch)

# Preserve full multidimensional arrays
np.savez_compressed(
    folder / "imap_swe_pitch_2026-07-31.npz",
    time=time.to_numpy(dtype="datetime64[ns]"),
    energy=energy,
    pitch_angle=pitch,
    intensity=intensity,
    psd=psd,
    intensity_uncertainty=uncertainty,
    quality_flags=flags
)

# Select three representative energy bins
targets = [20, 100, 500]

time_numbers = mdates.date2num(
    time.to_pydatetime()
)

time_grid, pitch_grid = np.meshgrid(
    time_numbers, pitch, indexing="ij"
)

fig, axes = plt.subplots(
    3, 1, figsize=(14, 11), sharex=True
)

for ax, target in zip(axes, targets):

    index = np.nanargmin(
        np.abs(energy - target)
    )

    actual_energy = energy[index]

    data = intensity[:, index, :]

    valid = (
        np.isfinite(data)
        & (data > 0)
        & np.isfinite(pitch_grid)
    )

    print("\nSelected energy:", actual_energy, "eV")
    print("Positive plottable entries:", valid.sum())

    ax.set_title(
        f"Electron intensity at {actual_energy:.2f} eV"
    )

    ax.set_ylim(0, 180)
    ax.set_yticks([0, 45, 90, 135, 180])
    ax.set_ylabel("Pitch angle (degrees)")

    if not valid.any():
        continue

    plot = ax.scatter(
        time_grid[valid],
        pitch_grid[valid],
        c=data[valid],
        cmap="viridis",
        norm=LogNorm(),
        marker="s",
        s=5,
        linewidths=0
    )

    colorbar = fig.colorbar(plot, ax=ax)

    colorbar.set_label(
        "Intensity (#/cm²/s/sr/eV)"
    )

axes[-1].xaxis_date()

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

axes[-1].set_xlabel("Time (UTC)")

fig.suptitle(
    "IMAP SWE Electron Pitch-Angle Distributions\n"
    "July 31, 2026 — Exploratory, native cadence"
)

fig.tight_layout()

fig.savefig(
    folder / "imap_swe_pitch_2026-07-31.png",
    dpi=200
)

plt.show()
