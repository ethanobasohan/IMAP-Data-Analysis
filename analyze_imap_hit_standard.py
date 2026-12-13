from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

folder = Path(__file__).parent

cdf = CDF(folder / 
    "imap_hit_l2_standard-intensity_20260731_v001.0004.cdf")

info = cdf.cdf_info()
variables = info.rVariables + info.zVariables

def read_valid(name):
    data = np.asarray(cdf.varget(name), dtype=float)
    attrs = cdf.varattsget(name)

    data[~np.isfinite(data)] = np.nan

    if "FILLVAL" in attrs:
        data[data == attrs["FILLVAL"]] = np.nan

    if "VALIDMIN" in attrs:
        data[data < attrs["VALIDMIN"]] = np.nan

    if "VALIDMAX" in attrs:
        data[data > attrs["VALIDMAX"]] = np.nan

    return data

time = pd.DatetimeIndex(
    cdfepoch.to_datetime(cdf.varget("epoch"))
)

mask = (
    (time >= pd.Timestamp("2026-07-31")) &
    (time < pd.Timestamp("2026-08-01"))
)

time = time[mask]

threshold = read_valid("dynamic_threshold_state")[mask]

print("Total time records:", len(time))

output = {
    "time": time.to_numpy(),
    "dynamic_threshold_state": threshold
}

species_variables = [
    v for v in variables
    if v.endswith("_standard_intensity")
]

print("Species/categories:", len(species_variables))

fig, axes = plt.subplots(
    6, 3, figsize=(18, 24),
    sharex=True,
    constrained_layout=True
)

axes = axes.flatten()

for i, variable in enumerate(species_variables):

    attrs = cdf.varattsget(variable)

    intensity = read_valid(variable)[mask]
    energy = read_valid(attrs["DEPEND_1"])

    species = variable.replace("_standard_intensity", "")

    uncertainty_plus = read_valid(
        attrs["DELTA_PLUS_VAR"]
    )[mask]

    uncertainty_minus = read_valid(
        attrs["DELTA_MINUS_VAR"]
    )[mask]

    output[variable] = intensity
    output[species + "_energy"] = energy
    output[species + "_uncertainty_plus"] = uncertainty_plus
    output[species + "_uncertainty_minus"] = uncertainty_minus

    energy_attrs = cdf.varattsget(attrs["DEPEND_1"])

    for key in ["DELTA_PLUS_VAR", "DELTA_MINUS_VAR"]:
        if key in energy_attrs:
            name = energy_attrs[key]
            output[name] = read_valid(name)

    print("\nSpecies:", species)
    print("Intensity shape:", intensity.shape)
    print("Energy channels:", len(energy))
    print("Energy minimum:", np.nanmin(energy))
    print("Energy maximum:", np.nanmax(energy))
    print("Missing:", np.isnan(intensity).sum())
    print("Zero:", np.sum(intensity == 0))
    print("Positive:", np.sum(intensity > 0))
    print("Missing uncertainty plus:",
          np.isnan(uncertainty_plus).sum())
    print("Missing uncertainty minus:",
          np.isnan(uncertainty_minus).sum())

    t = np.repeat(time.to_numpy(), len(energy))
    e = np.tile(energy, len(time))
    values = intensity.flatten()

    valid = (
        np.isfinite(values) &
        np.isfinite(e) &
        (values > 0) &
        (e > 0)
    )

    ax = axes[i]

    if valid.any():

        plot = ax.scatter(
            t[valid],
            e[valid],
            c=values[valid],
            s=4,
            cmap="viridis",
            norm=LogNorm()
        )

        fig.colorbar(
            plot,
            ax=ax,
            label="1/(cm² s MeV/nuc sr)"
        )

        ax.set_yscale("log")

    else:
        ax.text(
            0.5, 0.5,
            "No positive measurements",
            transform=ax.transAxes,
            ha="center"
        )

    ax.set_title(species.upper())
    ax.set_ylabel("Energy (MeV/nuc)")
    ax.set_xlabel("UTC")
    ax.tick_params(axis="x", rotation=30)

    print("Plottable entries:", valid.sum())

for ax in axes[len(species_variables):]:
    ax.set_visible(False)

fig.suptitle(
    "IMAP HIT L2 Standard Intensity — July 31, 2026",
    fontsize=18
)

np.savez_compressed(
    folder / "imap_hit_standard_2026-07-31.npz",
    **output
)

plt.savefig(
    folder / "imap_hit_standard_2026-07-31.png",
    dpi=150
)

plt.show()
