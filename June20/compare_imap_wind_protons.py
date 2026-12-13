from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
folder = Path(__file__).resolve().parent
start = pd.Timestamp("2026-06-20", tz="UTC")
end = pd.Timestamp("2026-06-21", tz="UTC")
def load(filename, mapping):
    df = pd.read_csv(folder / filename)
    df = df.rename(columns=mapping)
    df["utc"] = pd.to_datetime(df["utc"], format="mixed", utc=True)
    df = df.loc[(df["utc"] >= start) & (df["utc"] < end)].copy()
    for column in ["speed", "density", "temperature"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df.loc[~np.isfinite(df[column]) | (df[column] <= 0) | (df[column] >= 1e30), column] = np.nan
    return df.sort_values("utc").reset_index(drop=True)
imap = load("imap_swapi_2026-06-20_quality0.csv", {
    "speed_km_s": "speed",
    "density_cm3": "density",
    "temperature_K": "temperature"
})
swe_nonlin = load("wind_swe_protons_2026-06-20.csv", {
    "speed_nonlin_km_s": "speed",
    "density_nonlin_cm3": "density",
    "temperature_nonlin_K": "temperature"
})
swe_moment = load("wind_swe_protons_2026-06-20.csv", {
    "speed_moment_km_s": "speed",
    "density_moment_cm3": "density",
    "temperature_moment_K": "temperature"
})
pm = load("wind_3dp_protons_2026-06-20.csv", {
    "speed_km_s": "speed",
    "density_cm3": "density",
    "temperature_K": "temperature"
})
k0 = load("wind_3dp_k0_particles_2026-06-20.csv", {
    "ion_speed_km_s": "speed",
    "ion_density_cm3": "density",
    "ion_temperature_K": "temperature"
})
datasets = [
    ("IMAP SWAPI", imap, "black", 8),
    ("Wind SWE Nonlinear", swe_nonlin, "red", 8),
    ("Wind SWE Moment", swe_moment, "blue", 8),
    ("Wind 3DP PM", pm, "green", 3),
    ("Wind 3DP K0 Ions", k0, "purple", 8)
]
parameters = [
    ("speed", "Proton and Ion Bulk Speed", "Speed (km/s)", "proton_speed"),
    ("density", "Proton and Ion Number Density", "Density (cm^-3)", "proton_density"),
    ("temperature", "Proton and Ion Temperature", "Temperature (K)", "proton_temperature")
]
summary = []
for column, title, ylabel, filename in parameters:
    available = [(name, df.dropna(subset=[column]), color, size) for name, df, color, size in datasets]
    if any(df.empty for name, df, color, size in available):
        raise ValueError(f"Missing usable measurements for {column}")
    overlap_start = max(df["utc"].min() for name, df, color, size in available)
    overlap_end = min(df["utc"].max() for name, df, color, size in available)
    if overlap_start >= overlap_end:
        raise ValueError(f"No common observation interval for {column}")
    print("=" * 80)
    print(title.upper())
    print("Common interval start:", overlap_start)
    print("Common interval end:", overlap_end)
    fig, ax = plt.subplots(figsize=(16, 6))
    for name, df, color, size in available:
        overlap = df.loc[df["utc"].between(overlap_start, overlap_end)]
        values = overlap[column]
        print(name)
        print(values.describe().to_string())
        summary.append({
            "parameter": column,
            "instrument": name,
            "overlap_start": overlap_start,
            "overlap_end": overlap_end,
            "count": values.count(),
            "mean": values.mean(),
            "median": values.median(),
            "std": values.std(),
            "min": values.min(),
            "max": values.max()
        })
        ax.scatter(overlap["utc"], values, s=size, color=color, alpha=0.65, label=name)
    ax.set_title(f"IMAP and Wind {title} Comparison (June 20, 2026)")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(start, end)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    footer = "Native product cadences; independent sample statistics; K0 represents ion moments."
    if column == "temperature":
        footer += " SWE and PM temperature conversions are provisional."
    if column == "speed":
        footer += " Reference-frame differences require review."
    fig.text(0.5, 0.01, footer, ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(folder / f"imap_wind_{filename}_2026-06-20.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
summary = pd.DataFrame(summary)
print("=" * 80)
print("PROTON AND ION COMPARISON SUMMARY:")
print(summary.to_string(index=False))
summary.to_csv(folder / "imap_wind_proton_comparison_2026-06-20.csv", index=False)
print("Analysis complete.")