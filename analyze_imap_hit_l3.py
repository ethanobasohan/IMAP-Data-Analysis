from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

folder = Path(__file__).parent

cdf = CDF(folder /
    "imap_hit_l3_macropixel_20260731_v001.0005.cdf")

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

pitch = read_valid("pitch_angle")
gyro = read_valid("gyrophase")
flags = cdf.varget("hit_flags")[mask]

print("Time records:", len(time))
print("Pitch angle bins:", pitch)
print("Gyrophase bins:", gyro)
print("Zero quality flags:", np.sum(flags == 0))
print("Nonzero quality flags:", np.sum(flags != 0))

output = {
    "time": time.to_numpy(),
    "pitch_angle": pitch,
    "gyrophase": gyro,
    "hit_flags": flags,
    "pitch_angle_delta": read_valid("pitch_angle_delta"),
    "gyrophase_delta": read_valid("gyrophase_delta"),
    "measurement_pitch_angle":
        read_valid("measurement_pitch_angle")[mask],
    "measurement_gyrophase":
        read_valid("measurement_gyrophase")[mask]
}

species_list = ["h", "he4", "cno", "nemgsi", "fe"]

fig, axes = plt.subplots(
    5, 2,
    figsize=(18, 20),
    sharex=True,
    constrained_layout=True
)

pitch_index = np.nanargmin(abs(pitch - 90))

def plot_distribution(ax, angles, values, title, ylabel):

    t = np.repeat(time.to_numpy(), len(angles))
    a = np.tile(angles, len(time))
    values = values.flatten()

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
            "No positive measurements",
            transform=ax.transAxes,
            ha="center"
        )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("UTC")

    return valid.sum()

for i, species in enumerate(species_list):

    name = species + "_macropixel_intensity"
    pa_name = name + "_pa"

    intensity = read_valid(name)[mask]
    pa_intensity = read_valid(pa_name)[mask]

    energy_name = cdf.varattsget(name)["DEPEND_1"]
    energy = read_valid(energy_name)

    output[name] = intensity
    output[pa_name] = pa_intensity
    output[energy_name] = energy

    for variable in [name, pa_name, energy_name]:

        attrs = cdf.varattsget(variable)

        for key in ["DELTA_PLUS_VAR", "DELTA_MINUS_VAR"]:

            if key in attrs:

                uncertainty_name = attrs[key]
                values = read_valid(uncertainty_name)

                if variable != energy_name:
                    values = values[mask]

                output[uncertainty_name] = values

    print("\nSpecies:", species)
    print("Energy channels:", energy)
    print("Full intensity shape:", intensity.shape)
    print("Pitch intensity shape:", pa_intensity.shape)

    for label, values in [
        ("Full distribution", intensity),
        ("Pitch distribution", pa_intensity)
    ]:
        print(label)
        print("Total entries:", values.size)
        print("Missing:", np.isnan(values).sum())
        print("Zero:", np.sum(values == 0))
        print("Positive:", np.sum(values > 0))

    energy_index = np.nanargmin(
        np.where(energy > 0, energy, np.nan)
    )

    selected_energy = energy[energy_index]

    pitch_count = plot_distribution(
        axes[i, 0],
        pitch,
        pa_intensity[:, energy_index, :],
        f"{species.upper()} | {selected_energy:.2f} MeV/nuc",
        "Pitch angle (degrees)"
    )

    axes[i, 0].set_ylim(0, 180)

    gyro_count = plot_distribution(
        axes[i, 1],
        gyro,
        intensity[:, energy_index, pitch_index, :],
        f"{species.upper()} | {selected_energy:.2f} MeV/nuc"
        f" | Pitch {pitch[pitch_index]:.1f} deg",
        "Gyrophase (degrees)"
    )

    axes[i, 1].set_ylim(0, 360)

    print("Plotted pitch entries:", pitch_count)
    print("Plotted gyrophase entries:", gyro_count)

fig.suptitle(
    "IMAP HIT L3 Pitch Angle and Gyrophase - July 31, 2026",
    fontsize=18
)

np.savez_compressed(
    folder / "imap_hit_l3_2026-07-31.npz",
    **output
)

plt.savefig(
    folder / "imap_hit_l3_2026-07-31.png",
    dpi=150
)

plt.show()
