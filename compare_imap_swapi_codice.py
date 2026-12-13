
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LogNorm

folder = Path(__file__).parent

# Load previously processed data
swapi = np.load(
    folder / "imap_swapi_energy_2026-07-31.npz"
)

codice = np.load(
    folder / "imap_codice_lo_2026-07-31.npz"
)

swapi_time = swapi["time"]
codice_time = codice["time"]

# Convert SWAPI energy from eV/q to keV/q
swapi_energy = swapi["energy"] / 1000

codice_energy = codice["energy"]

swapi_flux = swapi["flux"]

codice_quality = codice["data_quality"]

print("IMAP SWAPI AND CODICE-LO COMPARISON")
print("=" * 60)

print("SWAPI records:", len(swapi_time))
print("CoDICE records:", len(codice_time))

print("\nSWAPI energy range (keV/q):")
print(np.nanmin(swapi_energy), np.nanmax(swapi_energy))

print("\nCoDICE energy range (keV/q):")
print(np.nanmin(codice_energy), np.nanmax(codice_energy))

print("\nCoDICE zero quality flags:")
print((codice_quality == 0).sum())

# Create comparison figure
fig, axes = plt.subplots(
    4, 1,
    figsize=(15, 13),
    sharex=True,
    sharey=True,
    constrained_layout=True
)

def plot_distribution(ax, time, energy, values,
                      title, colorbar_label):

    values = np.asarray(values, dtype=float)

    energy = np.broadcast_to(
        energy, values.shape
    )

    time_grid = np.broadcast_to(
        time[:, None], values.shape
    )

    valid = (
        np.isfinite(values)
        & np.isfinite(energy)
        & (values > 0)
        & (energy > 0)
    )

    print("\n" + title)
    print("Total entries:", values.size)
    print("Positive plotted entries:", valid.sum())

    if valid.any():

        scatter = ax.scatter(
            time_grid[valid],
            energy[valid],
            c=values[valid],
            s=4,
            cmap="turbo",
            norm=LogNorm(
                vmin=values[valid].min(),
                vmax=values[valid].max()
            ),
            linewidths=0
        )

        fig.colorbar(
            scatter,
            ax=ax,
            label=colorbar_label
        )

    ax.set_yscale("log")
    ax.set_ylabel("Energy (keV/q)")
    ax.set_title(title)
    ax.grid(True, alpha=0.2)

    # Highlight evening investigation interval
    ax.axvline(
        np.datetime64("2026-07-31T18:00"),
        color="gray",
        linestyle="--"
    )

    ax.axvline(
        np.datetime64("2026-07-31T22:30"),
        color="gray",
        linestyle="--"
    )

# SWAPI combined distribution
plot_distribution(
    axes[0],
    swapi_time,
    swapi_energy,
    swapi_flux,
    "SWAPI — Combined ion differential flux",
    "Flux (native units)"
)

# CoDICE species distributions
species = [
    ("hplus", "H+"),
    ("heplusplus", "He2+"),
    ("heplus", "He+")
]

for ax, (key, label) in zip(axes[1:], species):

    values = codice[key][:, :, 0].astype(float)

    values[codice_quality != 0] = np.nan

    plot_distribution(
        ax,
        codice_time,
        codice_energy,
        values,
        f"CoDICE-Lo — {label}",
        "Intensity (native units)"
    )

axes[-1].xaxis.set_major_locator(
    mdates.HourLocator(interval=2)
)

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

axes[-1].set_xlabel("Time (UTC)")

axes[-1].set_xlim(
    np.datetime64("2026-07-31T00:00"),
    np.datetime64("2026-08-01T00:00")
)

axes[-1].set_ylim(0.08, 100)

fig.suptitle(
    "IMAP SWAPI and CoDICE-Lo Ion Energy Distributions\n"
    "July 31, 2026 — Native Measurement Cadences",
    fontsize=16
)

output = folder / (
    "imap_swapi_codice_comparison_2026-07-31.png"
)

plt.savefig(output, dpi=200)

print("\nSaved:", output)
print("Energy axes converted to common units.")
print("Independent intensity scales retained.")
print("No additional averaging or interpolation.")
print("Comparison complete.")

plt.show()
