import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

BASE = Path(__file__).resolve().parent

START = pd.Timestamp("2026-07-31 00:00:00")
STOP = pd.Timestamp("2026-08-01 00:00:00")

# LOAD IMAP SWAPI DATA
imap = pd.read_csv(
    BASE.parent / "imap_swapi_2026-07-31_quality0.csv"
)

imap["Time_UTC"] = pd.to_datetime(
    imap["utc"], utc=True
).dt.tz_convert(None)

imap = imap[
    (imap["quality_flag"] == 0)
    & (imap["Time_UTC"] >= START)
    & (imap["Time_UTC"] < STOP)
].copy()

# LOAD WIND SWE DATA
swe = pd.read_csv(
    BASE / "wind_swe_proton_speed_2026-07-31.csv"
)

swe["Time_UTC"] = pd.to_datetime(
    swe["Time_UTC"], utc=True
).dt.tz_convert(None)

# LOAD WIND 3DP DATA
dp = pd.read_csv(
    BASE / "wind_3dp_proton_speed_2026-07-31.csv"
)

dp["Time_UTC"] = pd.to_datetime(
    dp["Time_UTC"], utc=True
).dt.tz_convert(None)

# DEFINE MEASUREMENT SERIES
series = [
    (
        "IMAP SWAPI",
        imap,
        "speed_km_s",
        "black",
        8,
        0.85
    ),
    (
        "Wind 3DP",
        dp,
        "Speed_km_s",
        "tab:blue",
        3,
        0.45
    ),
    (
        "Wind SWE Nonlinear",
        swe,
        "Speed_Nonlinear_km_s",
        "tab:orange",
        15,
        0.9
    ),
    (
        "Wind SWE Moment",
        swe,
        "Speed_Moment_km_s",
        "tab:green",
        15,
        0.9
    )
]

# DETERMINE OVERLAPPING COVERAGE
overlap_start = max(
    imap["Time_UTC"].min(),
    swe["Time_UTC"].min(),
    dp["Time_UTC"].min()
)

overlap_stop = min(
    imap["Time_UTC"].max(),
    swe["Time_UTC"].max(),
    dp["Time_UTC"].max()
)

print("OVERLAPPING MEASUREMENT COVERAGE")
print("Start:", overlap_start)
print("Stop:", overlap_stop)

# CONSISTENT Y-AXIS LIMITS
all_speeds = np.concatenate([
    df[column].dropna().to_numpy()
    for _, df, column, _, _, _ in series
])

ymin = np.floor(all_speeds.min() / 10) * 10
ymax = np.ceil(all_speeds.max() / 10) * 10

# PRINT STATISTICS
for name, df, column, _, _, _ in series:

    full = df.loc[
        (df["Time_UTC"] >= START)
        & (df["Time_UTC"] < STOP),
        column
    ].dropna()

    overlap = df.loc[
        (df["Time_UTC"] >= overlap_start)
        & (df["Time_UTC"] <= overlap_stop),
        column
    ].dropna()

    print("\n" + "=" * 50)
    print(name)

    print("\nFull-day available measurements")
    print("Records:", full.count())
    print("Minimum:", full.min())
    print("Maximum:", full.max())
    print("Mean:", full.mean())
    print("Median:", full.median())
    print("Standard deviation:", full.std())

    print("\nOverlapping time interval")
    print("Records:", overlap.count())
    print("Minimum:", overlap.min())
    print("Maximum:", overlap.max())
    print("Mean:", overlap.mean())
    print("Median:", overlap.median())
    print("Standard deviation:", overlap.std())

# PLOTTING FUNCTION
def create_plot(start, stop, title, filename, interval):

    fig, ax = plt.subplots(figsize=(14, 6))

    for name, df, column, color, size, alpha in series:

        selected = df[
            (df["Time_UTC"] >= start)
            & (df["Time_UTC"] <= stop)
        ]

        ax.scatter(
            selected["Time_UTC"],
            selected[column],
            color=color,
            s=size,
            alpha=alpha,
            label=name
        )

    ax.set_title(title)
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Proton Bulk Speed (km/s)")

    ax.set_xlim(start, stop)
    ax.set_ylim(ymin - 5, ymax + 5)

    ax.xaxis.set_major_locator(
        mdates.HourLocator(interval=interval)
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M")
    )

    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(BASE / filename, dpi=300)

# FULL-DAY COMPARISON
create_plot(
    START,
    STOP,
    "IMAP and Wind Proton Bulk Speed - July 31, 2026",
    "imap_wind_proton_speed_full_day_2026-07-31.png",
    3
)

# OVERLAPPING INTERVAL
create_plot(
    overlap_start,
    overlap_stop,
    "IMAP and Wind Proton Bulk Speed - Overlapping Interval",
    "imap_wind_proton_speed_overlap_2026-07-31.png",
    1
)

plt.show()