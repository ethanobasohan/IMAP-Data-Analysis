from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
def read_clean(cdf, name):
    attrs = cdf.varattsget(name)
    data = np.asarray(cdf.varget(name), dtype=float)
    valid = np.isfinite(data) & (np.abs(data) < 1e30)
    if "FILLVAL" in attrs:
        valid &= data != attrs["FILLVAL"]
    if "VALIDMIN" in attrs:
        valid &= data >= attrs["VALIDMIN"]
    if "VALIDMAX" in attrs:
        valid &= data <= attrs["VALIDMAX"]
    data[~valid] = np.nan
    return data
def load_data(filename, magnitude, vector, coordinates):
    cdf = CDF(filename)
    dependency = cdf.varattsget(magnitude)["DEPEND_0"]
    if cdf.varattsget(vector)["DEPEND_0"] != dependency:
        raise ValueError("Time dependencies do not match")
    times = pd.to_datetime(cdfepoch.to_datetime(cdf.varget(dependency)), utc=True)
    field = read_clean(cdf, magnitude)
    components = read_clean(cdf, vector)
    df = pd.DataFrame({
        "utc": times,
        "B_mag": field,
        f"B_{coordinates[0]}": components[:, 0],
        f"B_{coordinates[1]}": components[:, 1],
        f"B_{coordinates[2]}": components[:, 2]
    })
    start = pd.Timestamp("2026-07-31", tz="UTC")
    end = pd.Timestamp("2026-08-01", tz="UTC")
    df = df[(df["utc"] >= start) & (df["utc"] < end)]
    return df.dropna().sort_values("utc").reset_index(drop=True)
def plot_field(df, columns, labels, title, filename):
    fig, axes = plt.subplots(len(columns), 1, figsize=(16, 3 * len(columns)), sharex=True)
    axes = np.atleast_1d(axes)
    colors = ["black", "royalblue", "darkorange", "forestgreen"]
    for i, (ax, column, label) in enumerate(zip(axes, columns, labels)):
        ax.scatter(df["utc"], df[column], s=1, color=colors[i], alpha=0.7)
        ax.set_ylabel(label + " (nT)")
        ax.grid(alpha=0.25)
        if column != "B_mag":
            ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[-1].set_xlabel("Time (UTC)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", filename)
high = load_data("wi_h2_mfi_20260731_v04.cdf", "BF1", "BGSE", "XYZ")
rtn = load_data("wi_h3-rtn_mfi_20260731_v04.cdf", "B3F1", "B3RTN", "RTN")
high.to_csv("wind_mfi_high_resolution_2026-07-31.csv", index=False)
rtn.to_csv("wind_mfi_rtn_2026-07-31.csv", index=False)
plot_field(high, ["B_mag"], ["|B|"], "Wind MFI High-Resolution Magnetic Field Magnitude - July 31, 2026", "wind_mfi_high_resolution_magnitude_2026-07-31.png")
plot_field(high, ["B_X", "B_Y", "B_Z"], ["Bx", "By", "Bz"], "Wind MFI High-Resolution Magnetic Field Components (GSE) - July 31, 2026", "wind_mfi_high_resolution_gse_2026-07-31.png")
plot_field(rtn, ["B_mag"], ["|B|"], "Wind MFI 3-Second Magnetic Field Magnitude - July 31, 2026", "wind_mfi_3sec_magnitude_2026-07-31.png")
plot_field(rtn, ["B_R", "B_T", "B_N"], ["Br", "Bt", "Bn"], "Wind MFI 3-Second Magnetic Field Components (RTN) - July 31, 2026", "wind_mfi_3sec_rtn_2026-07-31.png")
for name, df in [("High-resolution MFI", high), ("3-second RTN MFI", rtn)]:
    print("\n", name)
    print("Records:", len(df))
    print("First timestamp:", df["utc"].min())
    print("Last timestamp:", df["utc"].max())
    print(df.drop(columns="utc").describe())
print("\nWIND MAGNETIC FIELD ANALYSIS COMPLETE")