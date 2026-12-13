import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

BASE = Path(__file__).resolve().parent

START = pd.Timestamp("2026-07-31", tz="UTC")
STOP = pd.Timestamp("2026-08-01", tz="UTC")

imap = pd.read_csv(
    BASE.parent / "imap_swe_2026-07-31_exploratory.csv"
)

wind = pd.read_csv(
    BASE / "wind_swe_electrons_2026-07-31.csv"
)

imap["utc"] = pd.to_datetime(imap["time"], utc=True)
wind["utc"] = pd.to_datetime(wind["utc"], utc=True)

imap = imap.rename(columns={
    "core_density_fit": "core_density_cm3",
    "core_t_parallel_fit": "core_parallel_K",
    "core_t_perpendicular_fit": "core_perpendicular_K"
})

columns = [
    "core_density_cm3",
    "core_parallel_K",
    "core_perpendicular_K"
]

for df in [imap, wind]:

    for column in columns:

        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

        invalid = (
            ~np.isfinite(df[column])
            | (df[column] <= 0)
            | (df[column].abs() >= 1e30)
        )

        df.loc[invalid, column] = np.nan

    df["core_anisotropy"] = (
        df["core_perpendicular_K"]
        / df["core_parallel_K"]
    )

imap = imap[
    (imap["utc"] >= START)
    & (imap["utc"] < STOP)
].sort_values("utc")

wind = wind[
    (wind["utc"] >= START)
    & (wind["utc"] < STOP)
].sort_values("utc")

overlap_start = max(
    imap["utc"].min(),
    wind["utc"].min()
)

overlap_stop = min(
    imap["utc"].max(),
    wind["utc"].max()
)

if overlap_start >= overlap_stop:
    raise ValueError("No overlapping measurement coverage.")

imap_overlap = imap[
    (imap["utc"] >= overlap_start)
    & (imap["utc"] <= overlap_stop)
]

wind_overlap = wind[
    (wind["utc"] >= overlap_start)
    & (wind["utc"] <= overlap_stop)
]

print("OVERLAPPING ELECTRON MEASUREMENT COVERAGE")
print("Start:", overlap_start)
print("Stop:", overlap_stop)

print("\nIMAP SWE QUALITY FLAGS")
print(imap["quality_flag"].value_counts().sort_index())

print("\nIMAP SWE measurements remain exploratory.")


def statistics(name, df, column):

    values = df[column].dropna().to_numpy()
    values = values[np.isfinite(values)]

    print("\n" + name)
    print("Valid records:", len(values))

    if len(values) == 0:
        return

    print("Minimum:", np.min(values))
    print("Maximum:", np.max(values))
    print("Mean:", np.mean(values))
    print("Median:", np.median(values))
    print("Standard deviation:", np.std(values))


def compare_plot(column, title, ylabel, filename,
                 reference=None):

    combined = pd.concat([
        imap[column],
        wind[column]
    ])

    combined = combined[np.isfinite(combined)]

    if combined.empty:
        print("No valid measurements:", column)
        return

    minimum = combined.min()
    maximum = combined.max()

    if reference is not None:
        minimum = min(minimum, reference)
        maximum = max(maximum, reference)

    padding = max((maximum - minimum) * 0.05, 1e-6)

    ymin = minimum - padding
    ymax = maximum + padding

    intervals = [
        (
            imap,
            wind,
            START,
            STOP,
            "July 31, 2026",
            "full_day"
        ),
        (
            imap_overlap,
            wind_overlap,
            overlap_start,
            overlap_stop,
            "Overlapping Interval",
            "overlap"
        )
    ]

    for imap_data, wind_data, left, right, subtitle, suffix in intervals:

        fig, ax = plt.subplots(figsize=(15, 6))

        ax.scatter(
            imap_data["utc"],
            imap_data[column],
            s=9,
            color="black",
            alpha=0.75,
            label="IMAP SWE (Exploratory)"
        )

        ax.scatter(
            wind_data["utc"],
            wind_data[column],
            s=9,
            color="green",
            alpha=0.65,
            label="Wind SWE Core"
        )

        if reference is not None:

            ax.axhline(
                reference,
                color="gray",
                linestyle="--",
                label=f"Reference = {reference}"
            )

        ax.set_title(
            f"IMAP and Wind {title} - {subtitle}"
        )

        ax.set_xlabel("Time (UTC)")
        ax.set_ylabel(ylabel)

        ax.set_xlim(left, right)
        ax.set_ylim(ymin, ymax)

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%H:%M")
        )

        ax.grid(alpha=0.25)
        ax.legend()

        fig.text(
            0.5,
            0.01,
            "Exploratory comparison: IMAP SWE quality flags "
            "and Wind product discrepancies require review.",
            ha="center",
            fontsize=9
        )

        fig.tight_layout(rect=[0, 0.04, 1, 1])

        fig.savefig(
            BASE / f"{filename}_{suffix}_2026-07-31.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

    print("\n" + "=" * 60)
    print(title.upper())

    statistics(
        "IMAP SWE - Full Day",
        imap,
        column
    )

    statistics(
        "IMAP SWE - Overlapping Interval",
        imap_overlap,
        column
    )

    statistics(
        "Wind SWE - Available Measurements",
        wind,
        column
    )

    statistics(
        "Wind SWE - Overlapping Interval",
        wind_overlap,
        column
    )


compare_plot(
    "core_density_cm3",
    "Core Electron Density",
    "Core Electron Number Density (cm$^{-3}$)",
    "imap_wind_core_electron_density"
)

compare_plot(
    "core_parallel_K",
    "Core Parallel Electron Temperature",
    "Parallel Temperature (K)",
    "imap_wind_core_electron_parallel_temperature"
)

compare_plot(
    "core_perpendicular_K",
    "Core Perpendicular Electron Temperature",
    "Perpendicular Temperature (K)",
    "imap_wind_core_electron_perpendicular_temperature"
)

compare_plot(
    "core_anisotropy",
    "Core Electron Temperature Anisotropy",
    "T perpendicular / T parallel",
    "imap_wind_core_electron_anisotropy",
    reference=1
)

print("\nIMAP-WIND ELECTRON COMPARISON COMPLETE")