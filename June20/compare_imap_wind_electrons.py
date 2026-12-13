from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
folder = Path(__file__).resolve().parent
start = pd.Timestamp("2026-06-20", tz="UTC")
end = pd.Timestamp("2026-06-21", tz="UTC")
imap = pd.read_csv(folder / "imap_swe_2026-06-20_exploratory.csv")
wind = pd.read_csv(folder / "wind_swe_electrons_2026-06-20.csv")
imap = imap.rename(columns={
    "time": "utc",
    "core_density_fit": "density",
    "core_t_parallel_fit": "parallel",
    "core_t_perpendicular_fit": "perpendicular"
})
wind = wind.rename(columns={
    "core_density_cm3": "density",
    "core_parallel_K": "parallel",
    "core_perpendicular_K": "perpendicular"
})
def prepare(df):
    df = df.copy()
    df["utc"] = pd.to_datetime(df["utc"], format="mixed", utc=True)
    df = df.loc[(df["utc"] >= start) & (df["utc"] < end)].copy()
    for column in ["density", "parallel", "perpendicular"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df.loc[~np.isfinite(df[column]) | (df[column] <= 0) | (df[column] >= 1e30), column] = np.nan
    df["anisotropy"] = df["perpendicular"] / df["parallel"]
    df.loc[~np.isfinite(df["anisotropy"]), "anisotropy"] = np.nan
    return df.sort_values("utc").reset_index(drop=True)
imap = prepare(imap)
wind = prepare(wind)
imap["quality_flag"] = pd.to_numeric(imap["quality_flag"], errors="coerce")
imap_good = imap.loc[imap["quality_flag"] == 0].copy()
imap_flagged = imap.loc[imap["quality_flag"] != 0].copy()
print("IMAP SWE QUALITY FLAG COUNTS:")
print(imap["quality_flag"].value_counts(dropna=False).sort_index())
print("IMAP total records:", len(imap))
print("IMAP unflagged records:", len(imap_good))
print("IMAP flagged records:", len(imap_flagged))
print("IMAP unflagged percentage:", len(imap_good) / len(imap) * 100)
print("Wind total records:", len(wind))
parameters = [
    ("density", "Core Electron Number Density", "Density (cm^-3)", "electron_density"),
    ("parallel", "Core Electron Parallel Temperature", "Temperature (K)", "electron_parallel_temperature"),
    ("perpendicular", "Core Electron Perpendicular Temperature", "Temperature (K)", "electron_perpendicular_temperature"),
    ("anisotropy", "Core Electron Temperature Anisotropy", "Tperp/Tpar", "electron_anisotropy")
]
summary = []
for column, title, ylabel, filename in parameters:
    imap_valid = imap.dropna(subset=[column])
    wind_valid = wind.dropna(subset=[column])
    if imap_valid.empty or wind_valid.empty:
        raise ValueError(f"Missing usable measurements for {column}")
    overlap_start = max(imap_valid["utc"].min(), wind_valid["utc"].min())
    overlap_end = min(imap_valid["utc"].max(), wind_valid["utc"].max())
    if overlap_start >= overlap_end:
        raise ValueError(f"No common observation interval for {column}")
    imap_overlap = imap_valid.loc[imap_valid["utc"].between(overlap_start, overlap_end)]
    wind_overlap = wind_valid.loc[wind_valid["utc"].between(overlap_start, overlap_end)]
    good_overlap = imap_overlap.loc[imap_overlap["quality_flag"] == 0]
    flagged_overlap = imap_overlap.loc[imap_overlap["quality_flag"] != 0]
    print("=" * 80)
    print(title.upper())
    print("Common interval start:", overlap_start)
    print("Common interval end:", overlap_end)
    datasets = [
        ("IMAP SWE All", imap_overlap),
        ("IMAP SWE Unflagged", good_overlap),
        ("IMAP SWE Flagged", flagged_overlap),
        ("Wind SWE", wind_overlap)
    ]
    for name, df in datasets:
        values = df[column]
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
    imap_mean = imap_overlap[column].mean()
    wind_mean = wind_overlap[column].mean()
    print("Absolute mean difference:", abs(wind_mean - imap_mean))
    print("Relative mean difference (%):", abs(wind_mean - imap_mean) / imap_mean * 100)
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.scatter(flagged_overlap["utc"], flagged_overlap[column], s=8, color="gray", alpha=0.45, label="IMAP SWE (flagged)")
    ax.scatter(wind_overlap["utc"], wind_overlap[column], s=5, color="green", alpha=0.65, label="Wind SWE")
    ax.scatter(good_overlap["utc"], good_overlap[column], s=30, color="black", label="IMAP SWE (quality flag 0)", zorder=5)
    ax.set_title(f"IMAP and Wind {title} Comparison (June 20, 2026)")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(start, end)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    if column == "anisotropy":
        ax.axhline(1, color="red", linestyle="--", linewidth=0.8)
    footer = "Exploratory comparison: extensive IMAP quality flagging; native product cadences; independent sample statistics."
    if column == "density":
        footer += " Wind core/total density discrepancy remains unresolved."
    fig.text(0.5, 0.01, footer, ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(folder / f"imap_wind_{filename}_2026-06-20.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
summary = pd.DataFrame(summary)
print("=" * 80)
print("ELECTRON COMPARISON SUMMARY:")
print(summary.to_string(index=False))
summary.to_csv(folder / "imap_wind_electron_comparison_2026-06-20.csv", index=False)
print("Analysis complete.")