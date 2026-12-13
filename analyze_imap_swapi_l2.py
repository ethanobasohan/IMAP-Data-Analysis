
from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import matplotlib.dates as mdates

folder = Path(__file__).parent

file = folder / "imap_swapi_l2_sci_20260731_v001.0001.cdf"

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

energy = read_valid("esa_energy")
flags = cdf.varget("swp_l1a_flags")

variables = [
    "swp_pcem_rate",
    "swp_scem_rate",
    "swp_coin_rate"
]

labels = [
    "Primary CEM rate",
    "Secondary CEM rate",
    "Coincidence rate"
]

time_numbers = mdates.date2num(
    time.to_pydatetime()
)

time_grid = np.broadcast_to(
    time_numbers[:, None],
    energy.shape
)

print("Time records:", len(time))
print("Energy shape:", energy.shape)
print("Total energy-step flags:", flags.size)
print("Zero flags:", np.sum(flags == 0))

fig, axes = plt.subplots(
    3, 1, figsize=(15, 12), sharex=True
)

saved_data = {
    "time": time.to_numpy(dtype="datetime64[ns]"),
    "energy": energy,
    "quality_flags": flags
}

for ax, variable, label in zip(
    axes, variables, labels
):
    rate = read_valid(variable)

    saved_data[variable] = rate

    valid = (
        np.isfinite(energy)
        & np.isfinite(rate)
        & (energy > 0)
        & (rate > 0)
        & (flags == 0)
    )

    print("\nVariable:", variable)
    print("Array shape:", rate.shape)
    print("Total entries:", rate.size)
    print("Missing entries:", np.isnan(rate).sum())
    print("Positive plottable pairs:", valid.sum())

    if not valid.any():
        ax.set_title(label + " — No plottable data")
        continue

    print("Minimum plotted rate:", rate[valid].min())
    print("Maximum plotted rate:", rate[valid].max())

    plot = ax.scatter(
        time_grid[valid],
        energy[valid],
        c=rate[valid],
        cmap="viridis",
        norm=LogNorm(),
        marker="s",
        s=1,
        linewidths=0,
        rasterized=True
    )

    ax.set_yscale("log")
    ax.set_ylabel("Energy (eV/q)")
    ax.set_title(label)

    colorbar = fig.colorbar(plot, ax=ax)
    colorbar.set_label("Counts/s")

axes[-1].xaxis_date()

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

axes[-1].set_xlabel("Time (UTC)")

fig.suptitle(
    "IMAP SWAPI L2 Detector Rates — July 31, 2026\n"
    "Quality flag = 0, native cadence"
)

fig.tight_layout()

fig.savefig(
    folder / "imap_swapi_l2_2026-07-31.png",
    dpi=200
)

np.savez_compressed(
    folder / "imap_swapi_l2_2026-07-31.npz",
    **saved_data
)

plt.show()