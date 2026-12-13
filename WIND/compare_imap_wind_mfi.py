import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
START = pd.Timestamp("2026-07-31", tz="UTC")
END = pd.Timestamp("2026-08-01", tz="UTC")
def load_data(filename, rename=None):
    df = pd.read_csv(filename)
    df["utc"] = pd.to_datetime(df["utc"], format="mixed", utc=True)
    if rename:
        df = df.rename(columns=rename)
    df = df[(df["utc"] >= START) & (df["utc"] < END)].copy()
    for column in df.columns:
        if column != "utc":
            df[column] = pd.to_numeric(df[column], errors="coerce")
            df.loc[~np.isfinite(df[column]) | (df[column].abs() >= 1e30), column] = np.nan
    return df.sort_values("utc").reset_index(drop=True)
imap = load_data("../imap_mag_2026-07-31_native.csv", {
    "B_R_nT": "B_R",
    "B_T_nT": "B_T",
    "B_N_nT": "B_N",
    "B_total_nT": "B_mag"
})
wind_high = load_data("wind_mfi_high_resolution_2026-07-31.csv")
wind_rtn = load_data("wind_mfi_rtn_2026-07-31.csv")
variables = [
    ("B_mag", "|B|", "magnitude", wind_high, "Wind MFI (92 ms median)"),
    ("B_R", "Br", "radial", wind_rtn, "Wind MFI RTN (3 s)"),
    ("B_T", "Bt", "tangential", wind_rtn, "Wind MFI RTN (3 s)"),
    ("B_N", "Bn", "normal", wind_rtn, "Wind MFI RTN (3 s)")
]
def statistics(df, column, label):
    values = df[column].dropna()
    print(label)
    print("Records:", len(values))
    print("Mean:", values.mean())
    print("Median:", values.median())
    print("Minimum:", values.min())
    print("Maximum:", values.max())
    print("Standard deviation:", values.std())
def plot_comparison(imap_data, wind_data, column, label, name, wind_label, start, end, interval, limits):
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.scatter(imap_data["utc"], imap_data[column], s=1, color="black", alpha=0.65, label="IMAP MAG (0.5 s)")
    ax.scatter(wind_data["utc"], wind_data[column], s=1, color="forestgreen", alpha=0.65, label=wind_label)
    ax.set_xlim(start, end)
    ax.set_ylim(*limits)
    ax.set_ylabel(f"{label} (nT)")
    ax.set_xlabel("Time (UTC)")
    ax.set_title(f"IMAP and Wind Magnetic Field {name.title()} - {interval.replace('_', ' ').title()}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    if column != "B_mag":
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", markerscale=5)
    fig.text(0.5, 0.015, "Supplied measurement cadences preserved. No additional averaging, interpolation or time shifting. Calibration review pending.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    filename = f"imap_wind_mfi_{name}_{interval}_2026-07-31.png"
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", filename)
for column, label, name, wind, wind_label in variables:
    imap_valid = imap.dropna(subset=[column])
    wind_valid = wind.dropna(subset=[column])
    if imap_valid.empty or wind_valid.empty:
        raise ValueError(f"No usable measurements for {column}")
    overlap_start = max(imap_valid["utc"].min(), wind_valid["utc"].min())
    overlap_end = min(imap_valid["utc"].max(), wind_valid["utc"].max())
    if overlap_start > overlap_end:
        raise ValueError(f"No overlapping interval for {column}")
    imap_overlap = imap_valid[imap_valid["utc"].between(overlap_start, overlap_end)]
    wind_overlap = wind_valid[wind_valid["utc"].between(overlap_start, overlap_end)]
    minimum = min(imap_valid[column].min(), wind_valid[column].min())
    maximum = max(imap_valid[column].max(), wind_valid[column].max())
    padding = max((maximum - minimum) * 0.05, 0.01)
    limits = (minimum - padding, maximum + padding)
    print("\n" + "=" * 70)
    print("MAGNETIC FIELD:", name.upper())
    print("Overlap start:", overlap_start)
    print("Overlap end:", overlap_end)
    print("\nFULL-DAY STATISTICS")
    statistics(imap_valid, column, "IMAP")
    statistics(wind_valid, column, "Wind")
    print("\nOVERLAPPING INTERVAL STATISTICS")
    statistics(imap_overlap, column, "IMAP")
    statistics(wind_overlap, column, "Wind")
    plot_comparison(imap_valid, wind_valid, column, label, name, wind_label, START, END, "full_day", limits)
    plot_comparison(imap_overlap, wind_overlap, column, label, name, wind_label, overlap_start, overlap_end, "overlap", limits)
print("\nIMAP-WIND MAGNETIC FIELD COMPARISON COMPLETE")