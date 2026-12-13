from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LogNorm

folder = Path(__file__).parent

file = folder / (
    "imap_codice_l2_hi-omni"
    "_20260731_v001.0003.cdf"
)

cdf = CDF(file)

time = pd.to_datetime(
    cdfepoch.to_datetime(cdf.varget("epoch")),
    utc=True
)

mask = (
    (time >= pd.Timestamp("2026-07-31", tz="UTC"))
    & (time < pd.Timestamp("2026-08-01", tz="UTC"))
)

time = time[mask]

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

flags = np.asarray(
    cdf.varget("data_quality")
)[mask]

species = {
    "h": "Hydrogen",
    "he3": "Helium-3",
    "he4": "Helium-4",
    "c": "Carbon",
    "o": "Oxygen",
    "ne_mg_si": "Ne + Mg + Si",
    "fe": "Iron",
    "uh": "Ultra-heavy ions",
    "junk": "Unclassified measurements"
}

archive = {
    "time": time.to_numpy(dtype="datetime64[ns]"),
    "data_quality": flags,
    "epoch_delta_minus": cdf.varget(
        "epoch_delta_minus"
    )[mask],
    "epoch_delta_plus": cdf.varget(
        "epoch_delta_plus"
    )[mask]
}

print("Total time records:", len(time))
print("Good quality records:", np.sum(flags == 0))

fig, axes = plt.subplots(
    5, 2, figsize=(16, 19),
    sharex=True
)

x = mdates.date2num(time.to_pydatetime())

for ax, (variable, label) in zip(
    axes.flat, species.items()
):

    energy = read_valid("energy_" + variable)

    intensity = read_valid(variable)[mask]

    uncertainty = read_valid(
        "unc_" + variable
    )[mask]

    archive[variable] = intensity
    archive["unc_" + variable] = uncertainty
    archive["energy_" + variable] = energy

    archive["energy_" + variable + "_minus"] = (
        read_valid("energy_" + variable + "_minus")
    )

    archive["energy_" + variable + "_plus"] = (
        read_valid("energy_" + variable + "_plus")
    )

    print("\nSpecies:", label)
    print("Intensity shape:", intensity.shape)
    print("Energy channels:", len(energy))
    print("Energy minimum:", np.nanmin(energy))
    print("Energy maximum:", np.nanmax(energy))
    print("Missing:", np.isnan(intensity).sum())
    print("Zero:", np.sum(intensity == 0))
    print("Positive:", np.sum(intensity > 0))
    print("Missing uncertainty:",
          np.isnan(uncertainty).sum())

    X, Y = np.meshgrid(
        x, energy, indexing="ij"
    )

    valid = (
        np.isfinite(intensity)
        & (intensity > 0)
        & np.isfinite(Y)
        & (Y > 0)
        & (flags[:, None] == 0)
    )

    print("Plottable entries:", valid.sum())

    if np.any(valid):

        points = ax.scatter(
            X[valid],
            Y[valid],
            c=intensity[valid],
            s=4,
            cmap="viridis",
            norm=LogNorm()
        )

        fig.colorbar(
            points,
            ax=ax,
            label="Intensity"
        )

    else:

        ax.text(
            0.5, 0.5,
            "No positive valid measurements",
            transform=ax.transAxes,
            ha="center"
        )

    ax.set_title(label)
    ax.set_yscale("log")
    ax.set_ylabel("Energy (MeV/nuc)")
    ax.set_xlabel("Time (UTC)")

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M")
    )

axes.flat[-1].set_visible(False)

np.savez_compressed(
    folder / "imap_codice_hi_2026-07-31.npz",
    **archive
)

fig.suptitle(
    "IMAP CoDICE Hi Energetic Ion Distributions\n"
    "July 31, 2026 — Native cadence\n"
    "Intensity: particles/(cm² s sr MeV/nuc)"
)

fig.tight_layout()

fig.savefig(
    folder / "imap_codice_hi_2026-07-31.png",
    dpi=200
)

plt.show()
