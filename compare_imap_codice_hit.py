
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LogNorm

folder = Path(__file__).parent

codice = np.load(
    folder / "imap_codice_hi_2026-07-31.npz"
)

hit = np.load(
    folder / "imap_hit_standard_2026-07-31.npz"
)

codice_time = codice["time"]
hit_time = hit["time"]

codice_quality = codice["data_quality"]
hit_threshold = hit["dynamic_threshold_state"]

print("IMAP CODICE-HI AND HIT COMPARISON")
print("=" * 60)

print("CoDICE records:", len(codice_time))
print("HIT records:", len(hit_time))

print("CoDICE zero flags:",
      (codice_quality == 0).sum())

print("\nHIT dynamic threshold states:")

states, counts = np.unique(
    hit_threshold, return_counts=True
)

for state, count in zip(states, counts):
    print("State", state, ":", count)

fig, axes = plt.subplots(
    3, 2,
    figsize=(17, 12),
    sharex=True,
    sharey=True,
    constrained_layout=True
)

def plot_distribution(
    ax, time, energy, values, title
):

    values = np.asarray(values, dtype=float)

    energy_grid = np.broadcast_to(
        energy, values.shape
    )

    time_grid = np.broadcast_to(
        time[:, None], values.shape
    )

    valid = (
        np.isfinite(values)
        & np.isfinite(energy_grid)
        & (values > 0)
        & (energy_grid > 0)
    )

    print("\n" + title)
    print("Total entries:", values.size)
    print("Missing entries:",
          (~np.isfinite(values)).sum())
    print("Zero entries:", (values == 0).sum())
    print("Positive plotted entries:", valid.sum())

    print("Energy range (MeV/nuc):",
          np.nanmin(energy),
          np.nanmax(energy))

    if valid.any():

        scatter = ax.scatter(
            time_grid[valid],
            energy_grid[valid],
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
            label="Intensity (native units)"
        )

    ax.set_title(title)
    ax.set_yscale("log")
    ax.set_ylabel("Energy (MeV/nuc)")
    ax.grid(True, alpha=0.2)

    # Previously identified interval of interest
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

species = [
    ("h", "Hydrogen"),
    ("he4", "Helium-4"),
    ("o", "Oxygen")
]

for row, (key, label) in enumerate(species):

    codice_values = codice[key].astype(float)

    codice_values[codice_quality != 0] = np.nan

    plot_distribution(
        axes[row, 0],
        codice_time,
        codice[f"energy_{key}"],
        codice_values,
        f"CoDICE-Hi — {label}"
    )

    plot_distribution(
        axes[row, 1],
        hit_time,
        hit[f"{key}_energy"],
        hit[f"{key}_standard_intensity"],
        f"HIT — {label}"
    )

for ax in axes[-1]:

    ax.xaxis.set_major_locator(
        mdates.HourLocator(interval=4)
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M")
    )

    ax.set_xlabel("Time (UTC)")

    ax.set_xlim(
        np.datetime64("2026-07-31T00:00"),
        np.datetime64("2026-08-01T00:00")
    )

fig.suptitle(
    "IMAP CoDICE-Hi and HIT Energetic Particle Distributions\n"
    "July 31, 2026 — Native Measurement Cadences",
    fontsize=16
)

output = folder / (
    "imap_codice_hit_comparison_2026-07-31.png"
)

plt.savefig(output, dpi=200)

print("\nSaved:", output)
print("Common energy units retained.")
print("Independent intensity scales retained.")
print("Both HIT threshold states retained.")
print("No additional averaging or interpolation.")
print("Comparison complete.")

plt.show()
