
from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LogNorm

folder = Path(__file__).parent

file = folder / (
    "imap_codice_l2_lo-sw-species"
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

energy = read_valid("energy_per_charge")
spin_sector = read_valid("spin_sector")

flags = np.asarray(
    cdf.varget("data_quality")
)[mask]

species = {
    "hplus": "H+",
    "heplusplus": "He2+",
    "heplus": "He+ pickup ions",
    "cnoplus": "CNO+ pickup ions",
    "cplus4": "C4+",
    "cplus5": "C5+",
    "cplus6": "C6+",
    "oplus5": "O5+",
    "oplus6": "O6+",
    "oplus7": "O7+",
    "oplus8": "O8+",
    "ne": "Ne",
    "mg": "Mg",
    "si": "Si",
    "fe_loq": "Fe low Q",
    "fe_hiq": "Fe high Q"
}

print("Total time records:", len(time))
print("Energy shape:", energy.shape)
print("Spin sector:", spin_sector)
print("Energy minimum:", np.nanmin(energy))
print("Energy maximum:", np.nanmax(energy))
print("Good quality records:", np.sum(flags == 0))

archive = {
    "time": time.to_numpy(dtype="datetime64[ns]"),
    "energy": energy,
    "spin_sector": spin_sector,
    "data_quality": flags
}

for variable, label in species.items():

    intensity = read_valid(variable)[mask]
    uncertainty = read_valid("unc_" + variable)[mask]

    archive[variable] = intensity
    archive["unc_" + variable] = uncertainty

    print("\nSpecies:", label)
    print("Shape:", intensity.shape)
    print("Total entries:", intensity.size)
    print("Missing:", np.isnan(intensity).sum())
    print("Zero:", np.sum(intensity == 0))
    print("Positive:", np.sum(intensity > 0))

    positive = intensity[intensity > 0]

    if positive.size > 0:
        print("Minimum positive:", positive.min())
        print("Maximum:", positive.max())

np.savez_compressed(
    folder / "imap_codice_lo_2026-07-31.npz",
    **archive
)

fig, axes = plt.subplots(
    8, 2, figsize=(16, 24),
    sharex=True
)

x = mdates.date2num(time.to_pydatetime())

X, Y = np.meshgrid(
    x, energy, indexing="ij"
)

for ax, (variable, label) in zip(
    axes.flat, species.items()
):

    intensity = archive[variable][:, :, 0]

    valid = (
        np.isfinite(intensity)
        & (intensity > 0)
        & np.isfinite(Y)
        & (Y > 0)
        & (flags[:, None] == 0)
    )

    if np.any(valid):

        points = ax.scatter(
            X[valid],
            Y[valid],
            c=intensity[valid],
            s=3,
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
    ax.set_ylabel("Energy/charge (keV/e)")

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M")
    )

for ax in axes[-1]:
    ax.set_xlabel("Time (UTC)")

fig.suptitle(
    "IMAP CoDICE Lo Solar Wind Ion Energy Distributions\n"
    "July 31, 2026 — Native cadence\n"
    "Intensity: particles/(cm² s sr keV/q)"
)

fig.tight_layout()

fig.savefig(
    folder / "imap_codice_lo_2026-07-31.png",
    dpi=200
)

plt.show()