import cdflib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

BASE = Path(__file__).resolve().parent

START = pd.Timestamp("2026-07-31 00:00:00")
STOP = pd.Timestamp("2026-08-01 00:00:00")


def read_time(cdf):
    return pd.to_datetime(
        cdflib.cdfepoch.to_datetime(
            cdf.varget("Epoch")
        ),
        utc=True
    ).tz_convert(None)


def read_variable(cdf, name):
    data = np.asarray(
        cdf.varget(name), dtype=float
    )

    attrs = cdf.varattsget(name)
    valid = np.isfinite(data)

    if "FILLVAL" in attrs:
        valid &= data != attrs["FILLVAL"]

    if "VALIDMIN" in attrs:
        valid &= data >= attrs["VALIDMIN"]

    if "VALIDMAX" in attrs:
        valid &= data <= attrs["VALIDMAX"]

    return np.where(valid, data, np.nan)


# IMAP SWAPI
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

imap["Density_cm3"] = imap["density_cm3"]


# WIND SWE
swe = cdflib.CDF(
    str(BASE / "wi_h1_swe_20260731_v01.cdf")
)

swe_time = read_time(swe)
fit_flag = swe.varget("fit_flag")

density_nonlin = read_variable(
    swe, "Proton_Np_nonlin"
)

density_moment = read_variable(
    swe, "Proton_Np_moment"
)

swe_good = fit_flag == 10

swe_df = pd.DataFrame({
    "Time_UTC": swe_time,
    "Fit_Flag": fit_flag,
    "Density_Nonlinear_cm3": np.where(
        swe_good, density_nonlin, np.nan
    ),
    "Density_Moment_cm3": np.where(
        swe_good, density_moment, np.nan
    )
})


# WIND 3DP
dp = cdflib.CDF(
    str(BASE / "wi_pm_3dp_20260731_v05.cdf")
)

dp_time = read_time(dp)
valid_flag = dp.varget("VALID")
gap_flag = dp.varget("GAP")

density_3dp = read_variable(dp, "P_DENS")

dp_good = (
    (valid_flag == 1)
    & np.isfinite(density_3dp)
    & (density_3dp > 0)
)

dp_df = pd.DataFrame({
    "Time_UTC": dp_time,
    "Valid_Flag": valid_flag,
    "Gap_Flag": gap_flag,
    "Density_cm3": np.where(
        dp_good, density_3dp, np.nan
    )
})


# RESTRICT DATA TO TARGET DAY
swe_df = swe_df[
    (swe_df["Time_UTC"] >= START)
    & (swe_df["Time_UTC"] < STOP)
].copy()

dp_df = dp_df[
    (dp_df["Time_UTC"] >= START)
    & (dp_df["Time_UTC"] < STOP)
].copy()


# SAVE PROCESSED DATA
swe_df.to_csv(
    BASE / "wind_swe_proton_density_2026-07-31.csv",
    index=False
)

dp_df.to_csv(
    BASE / "wind_3dp_proton_density_2026-07-31.csv",
    index=False
)


# MEASUREMENT SERIES
series = [
    (
        "IMAP SWAPI",
        imap,
        "Density_cm3",
        "black",
        8,
        0.85
    ),
    (
        "Wind 3DP",
        dp_df,
        "Density_cm3",
        "tab:blue",
        3,
        0.45
    ),
    (
        "Wind SWE Nonlinear",
        swe_df,
        "Density_Nonlinear_cm3",
        "tab:orange",
        15,
        0.9
    ),
    (
        "Wind SWE Moment",
        swe_df,
        "Density_Moment_cm3",
        "tab:green",
        15,
        0.9
    )
]


# SAME OVERLAPPING INTERVAL AS SPEED
overlap_start = pd.Timestamp(
    "2026-07-31 16:43:37.475"
)

overlap_stop = pd.Timestamp(
    "2026-07-31 23:59:28.695"
)


# CONSISTENT Y-AXIS LIMITS
all_density = np.concatenate([
    df[column].dropna().to_numpy()
    for _, df, column, _, _, _ in series
])

ymin = max(0, np.floor(all_density.min()) - 1)
ymax = np.ceil(all_density.max()) + 1


# PRINT STATISTICS
for name, df, column, _, _, _ in series:

    full = df[column].dropna()

    overlap = df.loc[
        (df["Time_UTC"] >= overlap_start)
        & (df["Time_UTC"] <= overlap_stop),
        column
    ].dropna()

    print("\n" + "=" * 50)
    print(name)

    for label, values in [
        ("Full-day available measurements", full),
        ("Overlapping time interval", overlap)
    ]:
        print("\n" + label)
        print("Records:", values.count())
        print("Minimum:", values.min())
        print("Maximum:", values.max())
        print("Mean:", values.mean())
        print("Median:", values.median())
        print("Standard deviation:", values.std())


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
    ax.set_ylabel("Proton Number Density (cm$^{-3}$)")

    ax.set_xlim(start, stop)
    ax.set_ylim(ymin, ymax)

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
    "IMAP and Wind Proton Density - July 31, 2026",
    "imap_wind_proton_density_full_day_2026-07-31.png",
    3
)


# OVERLAPPING COMPARISON
create_plot(
    overlap_start,
    overlap_stop,
    "IMAP and Wind Proton Density - Overlapping Interval",
    "imap_wind_proton_density_overlap_2026-07-31.png",
    1
)

plt.show()