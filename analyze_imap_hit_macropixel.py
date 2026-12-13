from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

folder = Path(__file__).parent

cdf = CDF(folder /
    "imap_hit_l2_macropixel-intensity_20260731_v001.0003.cdf")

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

azimuth = read_valid("azimuth")
zenith = read_valid("zenith")

threshold = read_valid("dynamic_threshold_state")[mask]

print("Time records:", len(time))
print("Azimuth bins:", azimuth)
print("Zenith bins:", zenith)

output = {
    "time": time.to_numpy(),
    "azimuth": azimuth,
    "zenith": zenith,
    "dynamic_threshold_state": threshold,
    "epoch_delta": cdf.varget("epoch_delta")[mask]
}

species_list = ["h", "he4", "cno", "nemgsi", "fe"]

fig, axes = plt.subplots(
    5, 1,
    figsize=(15, 20),
    sharex=True,
    constrained_layout=True
)

zenith_index = np.nanargmin(abs(zenith - 90))

print("Selected zenith angle:", zenith[zenith_index])

for ax, species in zip(axes, species_list):

    variable = species + "_macropixel_intensity"

    intensity = read_valid(variable)[mask]
    energy = read_valid(species + "_energy_mean")

    output[variable] = intensity
    output[species + "_energy"] = energy

    for suffix in [
        "_energy_delta_plus",
        "_energy_delta_minus"
    ]:
        name = species + suffix
        output[name] = read_valid(name)

    for suffix in [
        "_stat_uncert_plus",
        "_stat_uncert_minus",
        "_sys_err_plus",
        "_sys_err_minus",
        "_total_uncert_plus",
        "_total_uncert_minus"
    ]:
        name = species + suffix
        output[name] = read_valid(name)[mask]

    print("\nSpecies:", species)
    print("Intensity shape:", intensity.shape)
    print("Energy channels:", energy)
    print("Total entries:", intensity.size)
    print("Missing:", np.isnan(intensity).sum())
    print("Zero:", np.sum(intensity == 0))
    print("Positive:", np.sum(intensity > 0))

    # Select the lowest available positive energy.
    energy_index = np.nanargmin(
        np.where(energy > 0, energy, np.nan)
    )

    # Preserve the original directional measurements.
    selected = intensity[
        :, energy_index, :, zenith_index
    ]

    t = np.repeat(time.to_numpy(), len(azimuth))
    a = np.tile(azimuth, len(time))
    values = selected.flatten()

    valid = (
        np.isfinite(values) &
        np.isfinite(a) &
        (values > 0)
    )

    if valid.any():

        plot = ax.scatter(
            t[valid],
            a[valid],
            c=values[valid],
            s=15,
            cmap="viridis",
            norm=LogNorm()
        )

        fig.colorbar(
            plot,
            ax=ax,
            label="1/(cm² s MeV/nuc sr)"
        )

    else:
        ax.text(
            0.5, 0.5,
            "No positive measurements in selected slice",
            transform=ax.transAxes,
            ha="center"
        )

    ax.set_title(
        f"{species.upper()} | "
        f"{energy[energy_index]:.2f} MeV/nuc | "
        f"Zenith {zenith[zenith_index]:.1f} degrees"
    )

    ax.set_ylabel("Azimuth (degrees)")
    ax.set_ylim(0, 360)
    ax.set_xlabel("UTC")

    print("Plottable entries:", valid.sum())

fig.suptitle(
    "IMAP HIT L2 Directional Intensity - July 31, 2026",
    fontsize=18
)

np.savez_compressed(
    folder / "imap_hit_macropixel_2026-07-31.npz",
    **output
)

plt.savefig(
    folder / "imap_hit_macropixel_2026-07-31.png",
    dpi=150
)

plt.show()
