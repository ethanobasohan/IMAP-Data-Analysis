from pathlib import Path
import cdflib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
folder = Path(__file__).resolve().parent
start = pd.Timestamp("2026-06-20", tz="UTC")
end = pd.Timestamp("2026-06-21", tz="UTC")
mp = 1.67262192369e-27
kb = 1.380649e-23
def clean(cdf, variable):
    values = np.asarray(cdf.varget(variable), dtype=float)
    attrs = cdf.varattsget(variable)
    valid = np.isfinite(values) & (np.abs(values) < 1e30)
    if "FILLVAL" in attrs:
        valid &= values != attrs["FILLVAL"]
    if "VALIDMIN" in attrs:
        valid &= values >= attrs["VALIDMIN"]
    if "VALIDMAX" in attrs:
        valid &= values <= attrs["VALIDMAX"]
    return np.where(valid, values, np.nan)
def timestamps(cdf):
    return pd.to_datetime(cdflib.cdfepoch.to_datetime(cdf.varget("Epoch")), utc=True)
def restrict(df):
    return df.loc[(df["utc"] >= start) & (df["utc"] < end)].sort_values("utc").reset_index(drop=True)
def describe(df):
    print("Records:", len(df))
    print("Duplicate timestamps:", df["utc"].duplicated().sum())
    print("Start:", df["utc"].min())
    print("End:", df["utc"].max())
    gaps = df["utc"].diff().dt.total_seconds()
    print("Median cadence (s):", gaps.median())
    print("Maximum gap (s):", gaps.max())
    print(df.drop(columns="utc").describe().to_string())
def plot_data(df, groups, title, filename, footer=None):
    fig, axes = plt.subplots(len(groups), 1, figsize=(16, 3 * len(groups)), sharex=True)
    for ax, (heading, ylabel, columns) in zip(axes, groups):
        for column, label, color in columns:
            ax.scatter(df["utc"], df[column], s=4, color=color, label=label)
        ax.set_title(heading)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        if len(columns) > 1:
            ax.legend(loc="best")
    axes[-1].set_xlabel("Time (UTC)")
    axes[-1].xaxis.set_major_locator(mdates.HourLocator(interval=3))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[-1].set_xlim(start, end)
    fig.suptitle(title, fontsize=16)
    if footer:
        fig.text(0.5, 0.01, footer, ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.035, 1, 0.96])
    fig.savefig(folder / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
proton_cdf = cdflib.CDF(folder / "wi_h1_swe_20260620_v01.cdf")
protons = pd.DataFrame({
    "utc": timestamps(proton_cdf),
    "speed_nonlin_km_s": clean(proton_cdf, "Proton_V_nonlin"),
    "speed_moment_km_s": clean(proton_cdf, "Proton_V_moment"),
    "density_nonlin_cm3": clean(proton_cdf, "Proton_Np_nonlin"),
    "density_moment_cm3": clean(proton_cdf, "Proton_Np_moment"),
    "thermal_nonlin_km_s": clean(proton_cdf, "Proton_W_nonlin"),
    "thermal_moment_km_s": clean(proton_cdf, "Proton_W_moment"),
    "fit_flag": clean(proton_cdf, "fit_flag")
})
protons = restrict(protons)
print("PROTON FIT FLAG COUNTS:")
print(protons["fit_flag"].value_counts(dropna=False).sort_index())
nonlin_columns = ["speed_nonlin_km_s", "density_nonlin_cm3", "thermal_nonlin_km_s"]
protons.loc[~protons["fit_flag"].between(2, 10), nonlin_columns] = np.nan
for column in protons.columns:
    if column not in ["utc", "fit_flag"]:
        protons.loc[protons[column] <= 0, column] = np.nan
protons["temperature_nonlin_K"] = mp * (protons["thermal_nonlin_km_s"] * 1000)**2 / (2 * kb)
protons["temperature_moment_K"] = mp * (protons["thermal_moment_km_s"] * 1000)**2 / (2 * kb)
print("WIND SWE PROTON STATISTICS:")
describe(protons)
print("Temperature conversion assumes W = sqrt(2kT/m).")
protons.to_csv(folder / "wind_swe_protons_2026-06-20.csv", index=False)
proton_groups = [
    ("Proton Bulk Speed", "Speed (km/s)", [
        ("speed_nonlin_km_s", "Nonlinear", "red"),
        ("speed_moment_km_s", "Moment", "blue")
    ]),
    ("Proton Number Density", "Density (cm^-3)", [
        ("density_nonlin_cm3", "Nonlinear", "red"),
        ("density_moment_cm3", "Moment", "blue")
    ]),
    ("Estimated Proton Temperature", "Temperature (K)", [
        ("temperature_nonlin_K", "Nonlinear", "red"),
        ("temperature_moment_K", "Moment", "blue")
    ])
]
plot_data(protons, proton_groups, "Wind SWE Proton Measurements (June 20, 2026)", "wind_swe_protons_2026-06-20.png", "Estimated temperatures assume W = sqrt(2kT/m). Nonlinear fit flags 2-9 retain documented contingencies.")
electron_cdf = cdflib.CDF(folder / "wi_h5_swe_20260620_v01.cdf")
electrons = pd.DataFrame({
    "utc": timestamps(electron_cdf),
    "density_cm3": clean(electron_cdf, "N_elec"),
    "core_density_cm3": clean(electron_cdf, "NcElec"),
    "temperature_K": clean(electron_cdf, "T_elec"),
    "core_temperature_K": clean(electron_cdf, "TcElec"),
    "core_parallel_K": clean(electron_cdf, "TecPal"),
    "core_perpendicular_K": clean(electron_cdf, "TecPer"),
    "anisotropy": clean(electron_cdf, "Te_ani"),
    "core_anisotropy_reported": clean(electron_cdf, "TecAni")
})
electrons = restrict(electrons)
electrons["core_anisotropy"] = electrons["core_perpendicular_K"] / electrons["core_parallel_K"]
paired = electrons[["density_cm3", "core_density_cm3"]].dropna()
print("WIND SWE ELECTRON STATISTICS:")
describe(electrons)
print("Valid density pairs:", len(paired))
print("Core density exceeds total density:", (paired["core_density_cm3"] > paired["density_cm3"]).sum())
electrons.to_csv(folder / "wind_swe_electrons_2026-06-20.csv", index=False)
electron_groups = [
    ("Core Electron Number Density", "Density (cm^-3)", [
        ("core_density_cm3", "Core density", "black")
    ]),
    ("Core Electron Parallel Temperature", "Temperature (K)", [
        ("core_parallel_K", "Parallel", "red")
    ]),
    ("Core Electron Perpendicular Temperature", "Temperature (K)", [
        ("core_perpendicular_K", "Perpendicular", "green")
    ]),
    ("Core Electron Temperature Anisotropy", "Tperp/Tpar", [
        ("core_anisotropy", "Anisotropy", "blue")
    ])
]
plot_data(electrons, electron_groups, "Wind SWE Core Electron Measurements (June 20, 2026)", "wind_swe_electrons_2026-06-20.png")
print("Analysis complete.")