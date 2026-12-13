from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
folder = Path(__file__).resolve().parent
imap = pd.read_csv(folder / "imap_mag_2026-06-20_native.csv")
wind = pd.read_csv(folder / "wind_mfi_rtn_2026-06-20.csv")
imap = imap.rename(columns={
    "B_total_nT": "B_mag",
    "B_R_nT": "B_R",
    "B_T_nT": "B_T",
    "B_N_nT": "B_N"
})
columns = ["B_mag", "B_R", "B_T", "B_N"]
for df in [imap, wind]:
    df["utc"] = pd.to_datetime(df["utc"], format="mixed", utc=True)
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df.loc[~np.isfinite(df[column]) | (df[column].abs() >= 1e30), column] = np.nan
    df.dropna(subset=["utc"] + columns, inplace=True)
    df.sort_values("utc", inplace=True)
start = pd.Timestamp("2026-06-20", tz="UTC")
end = pd.Timestamp("2026-06-21", tz="UTC")
imap = imap.loc[(imap["utc"] >= start) & (imap["utc"] < end)].copy()
wind = wind.loc[(wind["utc"] >= start) & (wind["utc"] < end)].copy()
overlap_start = max(imap["utc"].min(), wind["utc"].min())
overlap_end = min(imap["utc"].max(), wind["utc"].max())
if overlap_start >= overlap_end:
    raise ValueError("No overlapping observation interval.")
imap_overlap = imap.loc[imap["utc"].between(overlap_start, overlap_end)]
wind_overlap = wind.loc[wind["utc"].between(overlap_start, overlap_end)]
print("COMMON OBSERVATION INTERVAL:")
print("Start:", overlap_start)
print("End:", overlap_end)
print("IMAP records:", len(imap_overlap))
print("Wind records:", len(wind_overlap))
print("IMAP cadence (s):", imap["utc"].diff().dt.total_seconds().median())
print("Wind cadence (s):", wind["utc"].diff().dt.total_seconds().median())
print("IMAP MAG STATISTICS:")
print(imap_overlap[columns].describe().to_string())
print("WIND MFI STATISTICS:")
print(wind_overlap[columns].describe().to_string())
parameters = [
    ("B_mag", "Magnetic Field Magnitude", "magnetic_magnitude"),
    ("B_R", "Radial Magnetic Field Component", "magnetic_radial"),
    ("B_T", "Tangential Magnetic Field Component", "magnetic_tangential"),
    ("B_N", "Normal Magnetic Field Component", "magnetic_normal")
]
summary = []
for column, title, filename in parameters:
    imap_mean = imap_overlap[column].mean()
    wind_mean = wind_overlap[column].mean()
    difference = wind_mean - imap_mean
    summary.append({
        "parameter": column,
        "imap_count": imap_overlap[column].count(),
        "wind_count": wind_overlap[column].count(),
        "imap_mean_nT": imap_mean,
        "wind_mean_nT": wind_mean,
        "signed_difference_nT": difference,
        "absolute_difference_nT": abs(difference),
        "imap_std_nT": imap_overlap[column].std(),
        "wind_std_nT": wind_overlap[column].std()
    })
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.scatter(imap["utc"], imap[column], s=2, color="black", alpha=0.65, label="IMAP MAG (0.5 s)")
    ax.scatter(wind["utc"], wind[column], s=3, color="green", alpha=0.65, label="Wind MFI (3 s)")
    ax.set_title(f"IMAP and Wind {title} Comparison (June 20, 2026)")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Magnetic Field (nT)")
    ax.set_xlim(start, end)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    if column != "B_mag":
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    fig.text(0.5, 0.01, "Native product cadences; no additional averaging, interpolation or time shifting. Calibration review pending.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    fig.savefig(folder / f"imap_wind_{filename}_2026-06-20.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
summary = pd.DataFrame(summary)
print("MAGNETIC FIELD COMPARISON:")
print(summary.to_string(index=False))
imap_mag = imap_overlap["B_mag"].mean()
wind_mag = wind_overlap["B_mag"].mean()
relative_difference = abs(wind_mag - imap_mag) / imap_mag * 100
print("Relative mean magnitude difference (%):", relative_difference)
summary.to_csv(folder / "imap_wind_magnetic_comparison_2026-06-20.csv", index=False)
print("Analysis complete.")