import cdflib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

BASE = Path(__file__).resolve().parent

START = pd.Timestamp("2026-07-31 00:00:00")
STOP = pd.Timestamp("2026-08-01 00:00:00")

OVERLAP_START = pd.Timestamp("2026-07-31 16:43:37.475")
OVERLAP_STOP = pd.Timestamp("2026-07-31 23:59:28.695")

PROTON_MASS = 1.67262192595e-27
BOLTZMANN = 1.380649e-23
EV_TO_K = 11604.51812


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


def thermal_speed_to_kelvin(speed):
    speed_ms = speed * 1000

    return (
        PROTON_MASS * speed_ms**2
        / (2 * BOLTZMANN)
    )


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

imap["Temperature_K"] = imap["temperature_K"]


# WIND SWE
swe = cdflib.CDF(
    str(BASE / "wi_h1_swe_20260731_v01.cdf")
)

swe_time = read_time(swe)
fit_flag = swe.varget("fit_flag")

thermal_nonlin = read_variable(
    swe, "Proton_W_nonlin"
)

thermal_moment = read_variable(
    swe, "Proton_W_moment"
)

temp_nonlin = thermal_speed_to_kelvin(
    thermal_nonlin
)

temp_moment = thermal_speed_to_kelvin(
    thermal_moment
)

swe_good = fit_flag == 10

swe_df = pd.DataFrame({
    "Time_UTC": swe_time,
    "Fit_Flag": fit_flag,
    "Thermal_Nonlinear_km_s": thermal_nonlin,
    "Thermal_Moment_km_s": thermal_moment,
    "Temperature_Nonlinear_K": np.where(
        swe_good, temp_nonlin, np.nan
    ),
    "Temperature_Moment_K": np.where(
        swe_good, temp_moment, np.nan
    )
})


# WIND 3DP
dp = cdflib.CDF(
    str(BASE / "wi_pm_3dp_20260731_v05.cdf")
)

dp_time = read_time(dp)
valid_flag = dp.varget("VALID")
gap_flag = dp.varget("GAP")

temp_raw = read_variable(dp, "P_TEMP")

# PROVISIONAL: ASSUME P_TEMP IS IN eV
temp_3dp = temp_raw * EV_TO_K

dp_good = (
    (valid_flag == 1)
    & np.isfinite(temp_raw)
    & (temp_raw > 0)
)

dp_df = pd.DataFrame({
    "Time_UTC": dp_time,
    "Valid_Flag": valid_flag,
    "Gap_Flag": gap_flag,
    "Temperature_Raw": temp_raw,
    "Temperature_K_Provisional": np.where(
        dp_good, temp_3dp, np.nan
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
    BASE / "wind_swe_proton_temperature_2026-07-31.csv",
    index=False
)

dp_df.to_csv(
    BASE / "wind_3dp_proton_temperature_2026-07-31.csv",
    index=False
)


# MEASUREMENT SERIES
series = [
    (
        "IMAP SWAPI",
        imap,
        "Temperature_K",
        "black",
        8,
        0.85
    ),
    (
        "Wind 3DP (provisional)",
        dp_df,
        "Temperature_K_Provisional",
        "tab:blue",
        3,
        0.45
    ),
    (
        "Wind SWE Nonlinear",
        swe_df,
        "Temperature_Nonlinear_K",
        "tab:orange",
        15,
        0.9
    ),
    (
        "Wind SWE Moment",
        swe_df,
        "Temperature_Moment_K",
        "tab:green",
        15,
        0.9
    )
]


# CONSISTENT Y-AXIS LIMITS
all_temp = np.concatenate([
    df[column].dropna().to_numpy()
    for _, df, column, _, _, _ in series
])

ymin = 0
ymax = np.ceil(all_temp.max() / 10000) * 10000


# PRINT STATISTICS
print("PRELIMINARY TEMPERATURE COMPARISON")
print("SWE thermal speed convention pending confirmation.")
print("3DP P_TEMP provisionally assumed to be eV.")

for name, df, column, _, _, _ in series:

    full = df[column].dropna()

    overlap = df.loc[
        (df["Time_UTC"] >= OVERLAP_START)
        & (df["Time_UTC"] <= OVERLAP_STOP),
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
    ax.set_ylabel("Proton Temperature (K)")

    ax.set_xlim(start, stop)
    ax.set_ylim(ymin, ymax)

    ax.xaxis.set_major_locator(
        mdates.HourLocator(interval=interval)
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M")
    )

    ax.ticklabel_format(
        axis="y",
        style="plain"
    )

    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    fig.text(
        0.5, 0.01,
        "Preliminary: SWE conversion convention and "
        "3DP temperature units pending verification.",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(BASE / filename, dpi=300)


# FULL-DAY COMPARISON
create_plot(
    START,
    STOP,
    "IMAP and Wind Proton Temperature - July 31, 2026",
    "imap_wind_proton_temperature_full_day_2026-07-31.png",
    3
)


# OVERLAPPING COMPARISON
create_plot(
    OVERLAP_START,
    OVERLAP_STOP,
    "IMAP and Wind Proton Temperature - Overlapping Interval",
    "imap_wind_proton_temperature_overlap_2026-07-31.png",
    1
)

plt.show()