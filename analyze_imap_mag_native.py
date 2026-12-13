
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import timezone

source = Path(__file__).with_name(
    "IMAP_MAG_L2_NORM-RTN_951711.txt"
)

# Read original MAG measurements
rows = []

with source.open(encoding="utf-8") as f:
    for line in f:
        p = line.split()

        if (
            len(p) == 6
            and len(p[0]) == 10
            and p[0][2:3] == "-"
            and p[0][:2].isdigit()
        ):
            rows.append(p)

if not rows:
    raise ValueError("No MAG measurements found")

df = pd.DataFrame(
    rows,
    columns=[
        "date", "time",
        "B_total_nT",
        "B_R_nT",
        "B_T_nT",
        "B_N_nT"
    ]
)

# Convert timestamps
df["utc"] = pd.to_datetime(
    df["date"] + " " + df["time"].str[:12],
    format="%d-%m-%Y %H:%M:%S.%f",
    utc=True
)

variables = [
    "B_R_nT",
    "B_T_nT",
    "B_N_nT",
    "B_total_nT"
]

# Convert magnetic field values
for col in variables:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    ).replace([-1e31, 1e31], float("nan"))

df = df.set_index("utc").sort_index()

# Restrict to July 31
df = df[
    (df.index >= "2026-07-31")
    & (df.index < "2026-08-01")
]

# Inspect data
print("\nMAG NATIVE MEASUREMENTS")
print("Total records:", len(df))
print("First timestamp:", df.index.min())
print("Last timestamp:", df.index.max())

print(
    "Median cadence (seconds):",
    df.index.to_series().diff().dt.total_seconds().median()
)

print("Duplicate timestamps:", df.index.duplicated().sum())

print("\nMissing values:")
print(df[variables].isna().sum())

print("\nMeasurement statistics:")
print(df[variables].describe())

# Export without averaging
df[variables].to_csv(
    source.with_name("imap_mag_2026-07-31_native.csv"),
    index_label="utc"
)

# Plot native measurements
fig, axes = plt.subplots(
    4, 1,
    figsize=(14, 10),
    sharex=True,
    constrained_layout=True
)

labels = [
    "B_R (nT)",
    "B_T (nT)",
    "B_N (nT)",
    "|B| (nT)"
]

for ax, col, label in zip(axes, variables, labels):
    ax.plot(df.index, df[col], linewidth=0.5)
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)

axes[0].set_title(
    "IMAP MAG - July 31, 2026 - Native 0.5-second Cadence"
)

axes[-1].set_xlabel("Time (UTC)")

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M", tz=timezone.utc)
)

fig.savefig(
    source.with_name("imap_mag_2026-07-31_native_plots.png"),
    dpi=300
)

print("\nNative CSV and plots saved successfully.")

plt.show()