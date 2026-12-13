
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

folder = Path(__file__).parent

# Load datasets
proton = pd.read_csv(
    folder / "imap_swapi_proton_quality_2026-07-31.csv"
)

alpha = pd.read_csv(
    folder / "imap_alpha_2026-07-31_all.csv"
)

# Convert timestamps
proton["timestamp"] = pd.to_datetime(
    proton["date"] + " " + proton["time"].str[:12],
    format="%d-%m-%Y %H:%M:%S.%f",
    utc=True
)

alpha["timestamp"] = pd.to_datetime(
    alpha["time"],
    format="mixed",
    utc=True
)

proton = proton.sort_values("timestamp")
alpha = alpha.sort_values("timestamp")

# Apply quality filtering
proton_columns = [
    "speed",
    "temperature",
    "density"
]

alpha_columns = [
    "alpha_sw_speed_sun",
    "alpha_sw_temperature",
    "alpha_sw_density"
]

for df, columns in [
    (proton, proton_columns),
    (alpha, alpha_columns)
]:

    for column in columns:

        valid = (
            (df["quality_flag"] == 0)
            & np.isfinite(df[column])
            & (df[column] > 0)
            & (df[column] < 1e30)
        )

        df.loc[~valid, column] = np.nan

print("SWAPI PROTON AND ALPHA COMPARISON")
print("=" * 60)

for label, df, columns in [
    ("Protons", proton, proton_columns),
    ("Alpha particles", alpha, alpha_columns)
]:

    print("\n" + label)
    print("Total records:", len(df))
    print("Zero flags:", (df["quality_flag"] == 0).sum())

    print(
        "Median cadence:",
        df["timestamp"].diff().dt.total_seconds().median(),
        "seconds"
    )

    for column in columns:

        print("\nMeasurement:", column)
        print("Usable records:", df[column].notna().sum())
        print("Mean:", df[column].mean())
        print("Minimum:", df[column].min())
        print("Maximum:", df[column].max())

# Create comparison plots
fig, axes = plt.subplots(
    3, 1,
    figsize=(15, 10),
    sharex=True,
    constrained_layout=True
)

comparisons = [
    (
        "speed",
        "alpha_sw_speed_sun",
        "Speed (km/s)"
    ),
    (
        "temperature",
        "alpha_sw_temperature",
        "Temperature (K)"
    ),
    (
        "density",
        "alpha_sw_density",
        "Density (cm$^{-3}$)"
    )
]

for ax, (p_col, a_col, ylabel) in zip(
    axes, comparisons
):

    ax.plot(
        proton["timestamp"],
        proton[p_col],
        label="Protons",
        color="blue",
        linewidth=0.9
    )

    ax.plot(
        alpha["timestamp"],
        alpha[a_col],
        label="Alpha particles",
        color="orange",
        linewidth=0.9
    )

    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)

axes[-1].xaxis.set_major_locator(
    mdates.HourLocator(interval=2)
)

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

axes[-1].set_xlabel("Time (UTC)")

axes[-1].set_xlim(
    pd.Timestamp("2026-07-31", tz="UTC"),
    pd.Timestamp("2026-08-01", tz="UTC")
)

fig.suptitle(
    "IMAP SWAPI Proton and Alpha Particle Comparison\n"
    "July 31, 2026 — Native Measurement Cadences",
    fontsize=16
)

output = folder / (
    "imap_proton_alpha_comparison_2026-07-31.png"
)

plt.savefig(output, dpi=200)

print("\nSaved:", output)
print("No additional temporal averaging performed.")
print("No interpolation performed.")
print("Comparison complete.")

plt.show()