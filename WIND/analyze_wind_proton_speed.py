import cdflib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

START = pd.Timestamp("2026-07-31 00:00:00")
STOP = pd.Timestamp("2026-08-01 00:00:00")


def read_variable(cdf, name):
    raw = cdf.varget(name)
    data = np.asarray(raw, dtype=float)
    attrs = cdf.varattsget(name)

    valid = np.isfinite(data)

    if "FILLVAL" in attrs:
        valid &= data != attrs["FILLVAL"]

    if "VALIDMIN" in attrs:
        valid &= data >= attrs["VALIDMIN"]

    if "VALIDMAX" in attrs:
        valid &= data <= attrs["VALIDMAX"]

    return np.where(valid, data, np.nan)


def read_time(cdf):
    return pd.to_datetime(
        cdflib.cdfepoch.to_datetime(
            cdf.varget("Epoch")
        )
    )


# WIND SWE H1
swe = cdflib.CDF(
    "wi_h1_swe_20260731_v01.cdf"
)

swe_time = read_time(swe)
fit_flag = swe.varget("fit_flag")

speed_nonlin = read_variable(
    swe, "Proton_V_nonlin"
)

speed_moment = read_variable(
    swe, "Proton_V_moment"
)

swe_good = (
    (fit_flag == 10)
    & (swe_time >= START)
    & (swe_time < STOP)
)

swe_df = pd.DataFrame({
    "Time_UTC": swe_time,
    "Fit_Flag": fit_flag,
    "Speed_Nonlinear_km_s": np.where(
        swe_good, speed_nonlin, np.nan
    ),
    "Speed_Moment_km_s": np.where(
        swe_good, speed_moment, np.nan
    )
})

swe_df = swe_df[
    (swe_df["Time_UTC"] >= START)
    & (swe_df["Time_UTC"] < STOP)
]

# WIND 3DP
dp = cdflib.CDF(
    "wi_pm_3dp_20260731_v05.cdf"
)

dp_time = read_time(dp)
velocity = read_variable(dp, "P_VELS")

valid_flag = dp.varget("VALID")
gap_flag = dp.varget("GAP")

speed_3dp = np.linalg.norm(
    velocity, axis=1
)

dp_good = (
    (valid_flag == 1)
    & np.all(np.isfinite(velocity), axis=1)
    & (dp_time >= START)
    & (dp_time < STOP)
)

dp_df = pd.DataFrame({
    "Time_UTC": dp_time,
    "Valid_Flag": valid_flag,
    "Gap_Flag": gap_flag,
    "Speed_km_s": np.where(
        dp_good, speed_3dp, np.nan
    )
})

dp_df = dp_df[
    (dp_df["Time_UTC"] >= START)
    & (dp_df["Time_UTC"] < STOP)
]

# SAVE CSV FILES
swe_df.to_csv(
    "wind_swe_proton_speed_2026-07-31.csv",
    index=False
)

dp_df.to_csv(
    "wind_3dp_proton_speed_2026-07-31.csv",
    index=False
)

# PRINT STATISTICS
series = {
    "Wind SWE Nonlinear":
        swe_df["Speed_Nonlinear_km_s"],

    "Wind SWE Moment":
        swe_df["Speed_Moment_km_s"],

    "Wind 3DP":
        dp_df["Speed_km_s"]
}

for name, values in series.items():

    print("\n" + name)
    print("Valid records:", values.count())
    print("Minimum:", values.min())
    print("Maximum:", values.max())
    print("Mean:", values.mean())
    print("Median:", values.median())
    print("Standard deviation:", values.std())

# PLOT NATIVE MEASUREMENTS
fig, ax = plt.subplots(figsize=(14, 6))

ax.scatter(
    dp_df["Time_UTC"],
    dp_df["Speed_km_s"],
    s=3,
    alpha=0.5,
    label="Wind 3DP"
)

ax.scatter(
    swe_df["Time_UTC"],
    swe_df["Speed_Nonlinear_km_s"],
    s=15,
    label="Wind SWE Nonlinear"
)

ax.scatter(
    swe_df["Time_UTC"],
    swe_df["Speed_Moment_km_s"],
    s=15,
    label="Wind SWE Moment"
)

ax.set_title(
    "Wind Proton Bulk Speed - July 31, 2026"
)

ax.set_xlabel("Time (UTC)")
ax.set_ylabel("Proton Bulk Speed (km/s)")
ax.set_xlim(START, STOP)

ax.xaxis.set_major_locator(
    mdates.HourLocator(interval=3)
)

ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    "wind_proton_speed_2026-07-31.png",
    dpi=300
)

plt.show()
