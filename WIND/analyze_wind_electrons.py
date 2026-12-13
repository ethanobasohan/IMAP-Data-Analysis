import cdflib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

BASE = Path(__file__).resolve().parent

START = pd.Timestamp("2026-07-31", tz="UTC")
STOP = pd.Timestamp("2026-08-01", tz="UTC")

EV_TO_K = 11604.51812

swe = cdflib.CDF(
    str(BASE / "wi_h5_swe_20260731_v01.cdf")
)

k0 = cdflib.CDF(
    str(BASE / "wi_k0_3dp_20260731_v01.cdf")
)


def get_times(cdf):
    return pd.to_datetime(
        cdflib.cdfepoch.to_datetime(
            cdf.varget("Epoch")
        ),
        utc=True
    )


def clean(cdf, variable):
    data = np.asarray(
        cdf.varget(variable), dtype=float
    ).copy()

    attrs = cdf.varattsget(variable)

    invalid = ~np.isfinite(data)
    invalid |= np.abs(data) >= 1e30

    if "FILLVAL" in attrs:
        invalid |= data == attrs["FILLVAL"]

    if "VALIDMIN" in attrs:
        invalid |= data < attrs["VALIDMIN"]

    if "VALIDMAX" in attrs:
        invalid |= data > attrs["VALIDMAX"]

    data[invalid] = np.nan

    return data


def statistics(name, values):
    valid = values[np.isfinite(values)]

    print("\n" + name)
    print("Valid records:", len(valid))

    if len(valid):
        print("Minimum:", np.min(valid))
        print("Maximum:", np.max(valid))
        print("Mean:", np.mean(valid))
        print("Median:", np.median(valid))
        print("Standard deviation:", np.std(valid))


swe_time = get_times(swe)
k0_time = get_times(k0)

swe_mask = (
    (swe_time >= START)
    & (swe_time < STOP)
)

k0_mask = (
    (k0_time >= START)
    & (k0_time < STOP)
    & (k0.varget("DQ_Flag") == 0)
)

swe_df = pd.DataFrame({
    "utc": swe_time[swe_mask],
    "density_cm3": clean(swe, "N_elec")[swe_mask],
    "core_density_cm3": clean(swe, "NcElec")[swe_mask],
    "temperature_K": clean(swe, "T_elec")[swe_mask],
    "core_temperature_K": clean(swe, "TcElec")[swe_mask],
    "core_parallel_K": clean(swe, "TecPal")[swe_mask],
    "core_perpendicular_K": clean(swe, "TecPer")[swe_mask],
    "anisotropy": clean(swe, "Te_ani")[swe_mask],
    "core_anisotropy": clean(swe, "TecAni")[swe_mask],
    "speed_km_s": np.linalg.norm(
        clean(swe, "U_eGSE")[swe_mask],
        axis=1
    )
})

k0_df = pd.DataFrame({
    "utc": k0_time[k0_mask],
    "density_cm3": clean(k0, "elect_density")[k0_mask],
    "temperature_eV": clean(k0, "elect_temp")[k0_mask],
    "temperature_K": (
        clean(k0, "elect_temp")[k0_mask] * EV_TO_K
    ),
    "speed_km_s": np.linalg.norm(
        clean(k0, "elect_vel")[k0_mask],
        axis=1
    )
})

swe_df.to_csv(
    BASE / "wind_swe_electrons_2026-07-31.csv",
    index=False
)

k0_df.to_csv(
    BASE / "wind_3dp_k0_electrons_2026-07-31.csv",
    index=False
)


def plot_series(title, ylabel, filename, series,
                reference=None):

    fig, ax = plt.subplots(figsize=(15, 6))

    for df, column, label, color in series:
        ax.scatter(
            df["utc"],
            df[column],
            s=8,
            alpha=0.75,
            label=label,
            color=color
        )

    if reference is not None:
        ax.axhline(
            reference,
            color="black",
            linestyle="--",
            label=f"Reference = {reference}"
        )

    ax.set_title(title + " - July 31, 2026")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel(ylabel)

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M")
    )

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        BASE / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


plot_series(
    "Wind Electron Number Density",
    "Electron Number Density (cm$^{-3}$)",
    "wind_electron_density_2026-07-31.png",
    [
        (swe_df, "density_cm3", "SWE Full", "black"),
        (swe_df, "core_density_cm3", "SWE Core", "green"),
        (k0_df, "density_cm3", "3DP K0", "blue")
    ]
)

plot_series(
    "Wind Electron Temperature",
    "Electron Temperature (K)",
    "wind_electron_temperature_2026-07-31.png",
    [
        (swe_df, "temperature_K", "SWE Full", "black"),
        (swe_df, "core_temperature_K", "SWE Core", "green"),
        (k0_df, "temperature_K", "3DP K0", "blue")
    ]
)

plot_series(
    "Wind Electron Bulk Speed",
    "Electron Bulk Speed (km/s)",
    "wind_electron_speed_2026-07-31.png",
    [
        (swe_df, "speed_km_s", "SWE Full", "black"),
        (k0_df, "speed_km_s", "3DP K0", "blue")
    ]
)

plot_series(
    "Wind SWE Core Electron Temperature",
    "Electron Temperature (K)",
    "wind_electron_core_temperature_2026-07-31.png",
    [
        (swe_df, "core_parallel_K", "Parallel", "blue"),
        (swe_df, "core_perpendicular_K", "Perpendicular", "orange")
    ]
)

plot_series(
    "Wind SWE Electron Temperature Anisotropy",
    "T perpendicular / T parallel",
    "wind_electron_anisotropy_2026-07-31.png",
    [
        (swe_df, "anisotropy", "Full", "black"),
        (swe_df, "core_anisotropy", "Core", "green")
    ],
    reference=1
)

print("\nWIND SWE ELECTRON STATISTICS")

for column in swe_df.columns:
    if column != "utc":
        statistics(column, swe_df[column].to_numpy())

print("\nWIND 3DP K0 ELECTRON STATISTICS")

for column in k0_df.columns:
    if column != "utc":
        statistics(column, k0_df[column].to_numpy())

print("\nWIND ELECTRON ANALYSIS COMPLETE")