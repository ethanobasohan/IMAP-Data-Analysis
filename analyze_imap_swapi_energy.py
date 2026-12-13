
from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import matplotlib.dates as mdates

folder = Path(__file__).parent

file = folder / "imap_swapi_l3b_combined_20260731_v001.0004.cdf"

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

    invalid = (
        ~np.isfinite(values)
        | (values == attrs["FILLVAL"])
        | (values < attrs["VALIDMIN"])
        | (values > attrs["VALIDMAX"])
    )

    values[invalid] = np.nan

    return values

energy = read_valid("combined_energy")
flux = read_valid("combined_differential_flux")
uncertainty = read_valid(
    "combined_differential_flux_stat_uncert"
)

print("Time records:", len(time))
print("Energy array shape:", energy.shape)
print("Flux array shape:", flux.shape)
print("Total flux entries:", flux.size)
print("Missing flux entries:", np.isnan(flux).sum())

# Positive values are required for logarithmic plotting
valid = (
    np.isfinite(energy)
    & np.isfinite(flux)
    & (energy > 0)
    & (flux > 0)
)

print("Positive usable pairs:", valid.sum())

if not valid.any():
    raise ValueError("No positive energy-flux pairs found.")

print("Minimum plotted energy:", energy[valid].min())
print("Maximum plotted energy:", energy[valid].max())
print("Minimum plotted flux:", flux[valid].min())
print("Maximum plotted flux:", flux[valid].max())

# Preserve multidimensional measurements
np.savez_compressed(
    folder / "imap_swapi_energy_2026-07-31.npz",
    time=time.to_numpy(dtype="datetime64[ns]"),
    energy=energy,
    flux=flux,
    uncertainty=uncertainty
)

# Match each energy bin to its original timestamp
time_numbers = mdates.date2num(time.to_pydatetime())

time_grid = np.broadcast_to(
    time_numbers[:, None],
    energy.shape
)

fig, ax = plt.subplots(figsize=(14, 6))

plot = ax.scatter(
    time_grid[valid],
    energy[valid],
    c=flux[valid],
    cmap="viridis",
    norm=LogNorm(),
    marker="s",
    s=12,
    linewidths=0
)

ax.set_yscale("log")
ax.xaxis_date()
ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

ax.set_xlabel("Time (UTC)")
ax.set_ylabel("Energy per charge (eV/q)")

ax.set_title(
    "IMAP SWAPI Combined Differential Flux\n"
    "July 31, 2026 — Native cadence"
)

colorbar = fig.colorbar(plot, ax=ax)

colorbar.set_label(
    "Differential flux (# / cm² / s / sr / (eV/q))"
)

fig.tight_layout()

fig.savefig(
    folder / "imap_swapi_energy_2026-07-31.png",
    dpi=200
)

plt.show()