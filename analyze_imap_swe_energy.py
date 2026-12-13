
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
psd = read_valid("raw_1d_psd_rebinned")
flags = cdf.varget("swe_flags")

print("Time records:", len(time))
print("Original energy shape:", energy.shape)
print("PSD shape:", psd.shape)

# Match energy bins to each time record
energy = np.broadcast_to(energy, psd.shape)

print("Total PSD entries:", psd.size)
print("Missing PSD entries:", np.isnan(psd).sum())
print("Zero PSD entries:", np.sum(psd == 0))

valid = (
    np.isfinite(energy)
    & np.isfinite(psd)
    & (energy > 0)
    & (psd > 0)
)

print("Positive plottable pairs:", valid.sum())

if not valid.any():
    raise ValueError("No positive energy-PSD pairs found.")

print("Minimum plotted energy:", energy[valid].min())
print("Maximum plotted energy:", energy[valid].max())
print("Minimum plotted PSD:", psd[valid].min())
print("Maximum plotted PSD:", psd[valid].max())

energy_units = str(
    cdf.varattsget("energy").get("UNITS", "")
).strip()

psd_units = str(
    cdf.varattsget("raw_1d_psd_rebinned").get("UNITS", "")
).strip()

print("Energy units:", energy_units)
print("PSD units:", psd_units or "Not specified")

print("\nQuality flag distribution:")
print(pd.Series(flags).value_counts().sort_index())

# Preserve measurements and quality flags
np.savez_compressed(
    folder / "imap_swe_energy_2026-07-31.npz",
    time=time.to_numpy(dtype="datetime64[ns]"),
    energy=energy,
    psd=psd,
    quality_flags=flags
)

time_numbers = mdates.date2num(
    time.to_pydatetime()
)

time_grid = np.broadcast_to(
    time_numbers[:, None],
    psd.shape
)

fig, ax = plt.subplots(figsize=(14, 6))

plot = ax.scatter(
    time_grid[valid],
    energy[valid],
    c=psd[valid],
    cmap="viridis",
    norm=LogNorm(),
    marker="s",
    s=5,
    linewidths=0
)

ax.set_yscale("log")
ax.xaxis_date()

ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

ax.set_xlabel("Time (UTC)")

ax.set_ylabel(
    f"Energy ({energy_units})"
    if energy_units else "Energy"
)

ax.set_title(
    "IMAP SWE Electron Phase Space Density\n"
    "July 31, 2026 — Exploratory, native cadence"
)

colorbar = fig.colorbar(plot, ax=ax)

colorbar.set_label(
    f"Phase space density ({psd_units})"
    if psd_units else "Phase space density"
)

fig.tight_layout()

fig.savefig(
    folder / "imap_swe_energy_2026-07-31.png",
    dpi=200
)

plt.show()