from pathlib import Path
import cdflib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
folder = Path(__file__).resolve().parent
start = pd.Timestamp("2026-06-20", tz="UTC")
end = pd.Timestamp("2026-06-21", tz="UTC")
ev_to_K = 11604.51812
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
def format_axes(ax):
    ax.grid(alpha=0.25)
    ax.set_xlim(start, end)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
def plot_moments(df, groups, title, filename, footer=None):
    fig, axes = plt.subplots(len(groups), 1, figsize=(16, 3 * len(groups)), sharex=True)
    for ax, (column, heading, ylabel, color) in zip(axes, groups):
        ax.scatter(df["utc"], df[column], s=4, color=color)
        ax.set_title(heading)
        ax.set_ylabel(ylabel)
        format_axes(ax)
    axes[-1].set_xlabel("Time (UTC)")
    fig.suptitle(title, fontsize=16)
    if footer:
        fig.text(0.5, 0.01, footer, ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.035, 1, 0.96])
    fig.savefig(folder / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
pm = cdflib.CDF(folder / "wi_pm_3dp_20260620_v05.cdf")
velocity = clean(pm, "P_VELS")
protons = pd.DataFrame({
    "utc": timestamps(pm),
    "density_cm3": clean(pm, "P_DENS"),
    "speed_km_s": np.linalg.norm(velocity, axis=1),
    "temperature_raw": clean(pm, "P_TEMP"),
    "valid_flag": clean(pm, "VALID"),
    "gap_flag": clean(pm, "GAP")
})
protons = restrict(protons)
print("WIND 3DP PM VALID FLAG COUNTS:")
print(protons["valid_flag"].value_counts(dropna=False).sort_index())
print("WIND 3DP PM GAP FLAG COUNTS:")
print(protons["gap_flag"].value_counts(dropna=False).sort_index())
print("Total proton records:", len(protons))
protons = protons.loc[protons["valid_flag"] == 1].copy()
for column in ["density_cm3", "speed_km_s", "temperature_raw"]:
    protons.loc[protons[column] <= 0, column] = np.nan
protons["temperature_K"] = protons["temperature_raw"] * ev_to_K
protons = protons.dropna(subset=["density_cm3", "speed_km_s", "temperature_K"]).reset_index(drop=True)
print("WIND 3DP PROTON STATISTICS:")
describe(protons)
print("PM units are assumed: density cm^-3, velocity km/s, temperature eV.")
print("VALID=1 is provisionally treated as usable.")
protons.to_csv(folder / "wind_3dp_protons_2026-06-20.csv", index=False)
plot_moments(protons, [
    ("speed_km_s", "Proton Bulk Speed", "Speed (km/s)", "black"),
    ("density_cm3", "Proton Number Density", "Density (cm^-3)", "red"),
    ("temperature_K", "Estimated Proton Temperature", "Temperature (K)", "blue")
], "Wind 3DP Proton Measurements (June 20, 2026)", "wind_3dp_protons_2026-06-20.png", "PM units and VALID flag interpretation are provisional.")
k0 = cdflib.CDF(folder / "wi_k0_3dp_20260620_v01.cdf")
electron_velocity = clean(k0, "elect_vel")
ion_velocity = clean(k0, "ion_vel")
particles = pd.DataFrame({
    "utc": timestamps(k0),
    "electron_density_cm3": clean(k0, "elect_density"),
    "electron_speed_km_s": np.linalg.norm(electron_velocity, axis=1),
    "electron_temperature_eV": clean(k0, "elect_temp"),
    "ion_density_cm3": clean(k0, "ion_density"),
    "ion_speed_km_s": np.linalg.norm(ion_velocity, axis=1),
    "ion_temperature_eV": clean(k0, "ion_temp"),
    "quality_flag": clean(k0, "DQ_Flag"),
    "gap_flag": clean(k0, "PG_Flag")
})
electron_flux = clean(k0, "elect_flux")
ion_flux = clean(k0, "ion_flux")
electron_energies = clean(k0, "e_flux_energy")
ion_energies = clean(k0, "ion_flux_energy")
electron_labels = k0.varget("label_e_energy")
ion_labels = k0.varget("label_i_energy")
for i in range(7):
    particles[f"electron_flux_{i+1}"] = electron_flux[:, i]
    particles[f"ion_flux_{i+1}"] = ion_flux[:, i]
particles = restrict(particles)
print("WIND 3DP K0 QUALITY FLAG COUNTS:")
print(particles["quality_flag"].value_counts(dropna=False).sort_index())
print("WIND 3DP K0 GAP FLAG COUNTS:")
print(particles["gap_flag"].value_counts(dropna=False).sort_index())
print("Total K0 records:", len(particles))
particles = particles.loc[(particles["quality_flag"] == 0) & (particles["gap_flag"] == 0)].copy()
moment_columns = [
    "electron_density_cm3",
    "electron_speed_km_s",
    "electron_temperature_eV",
    "ion_density_cm3",
    "ion_speed_km_s",
    "ion_temperature_eV"
]
for column in moment_columns:
    particles.loc[particles[column] <= 0, column] = np.nan
particles["electron_temperature_K"] = particles["electron_temperature_eV"] * ev_to_K
particles["ion_temperature_K"] = particles["ion_temperature_eV"] * ev_to_K
print("WIND 3DP K0 PARTICLE STATISTICS:")
describe(particles[["utc"] + moment_columns + ["electron_temperature_K", "ion_temperature_K"]])
particles.to_csv(folder / "wind_3dp_k0_particles_2026-06-20.csv", index=False)
plot_moments(particles, [
    ("electron_speed_km_s", "Electron Bulk Speed", "Speed (km/s)", "black"),
    ("electron_density_cm3", "Total Electron Density", "Density (cm^-3)", "red"),
    ("electron_temperature_K", "Electron Temperature", "Temperature (K)", "blue")
], "Wind 3DP K0 Electron Measurements (June 20, 2026)", "wind_3dp_k0_electrons_2026-06-20.png")
plot_moments(particles, [
    ("ion_speed_km_s", "Ion Bulk Speed", "Speed (km/s)", "black"),
    ("ion_density_cm3", "Ion Number Density", "Density (cm^-3)", "red"),
    ("ion_temperature_K", "Ion Temperature", "Temperature (K)", "blue")
], "Wind 3DP K0 Ion Measurements (June 20, 2026)", "wind_3dp_k0_ions_2026-06-20.png")
def plot_flux(prefix, energies, labels, title, filename):
    fig, axes = plt.subplots(7, 1, figsize=(16, 16), sharex=True)
    print(title)
    for i, ax in enumerate(axes):
        values = particles[f"{prefix}_flux_{i+1}"]
        positive = values.where(values > 0)
        ax.scatter(particles["utc"], positive, s=4, color="black")
        ax.set_yscale("log")
        ax.set_title(str(labels[i]).strip())
        ax.set_ylabel("Flux (pfu)")
        format_axes(ax)
        print("Channel:", i+1, "Energy (keV):", energies[i], "Valid:", values.notna().sum(), "Positive:", positive.notna().sum(), "Mean flux:", values.mean())
    axes[-1].set_xlabel("Time (UTC)")
    fig.suptitle(title, fontsize=16)
    fig.text(0.5, 0.01, "Flux units: particles/(cm^2 s sr keV). Zero flux omitted from logarithmic plots.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.025, 1, 0.97])
    fig.savefig(folder / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
plot_flux("electron", electron_energies, electron_labels, "Wind 3DP Electron Differential Flux (June 20, 2026)", "wind_3dp_electron_flux_2026-06-20.png")
plot_flux("ion", ion_energies, ion_labels, "Wind 3DP Ion Differential Flux (June 20, 2026)", "wind_3dp_ion_flux_2026-06-20.png")
print("Analysis complete.")