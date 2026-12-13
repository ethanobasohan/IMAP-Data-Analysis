
from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

folder = Path(__file__).parent

file = folder / "imap_swapi_l3a_alpha-sw_20260731_v002.0010.cdf"

cdf = CDF(file)

time = pd.to_datetime(
    cdfepoch.to_datetime(cdf.varget("epoch")),
    utc=True
)

df = pd.DataFrame({"time": time})

variables = [
    "alpha_sw_speed",
    "alpha_sw_speed_sun",
    "alpha_sw_density",
    "alpha_sw_temperature"
]

for variable in variables:
    values = np.asarray(
        cdf.varget(variable), dtype=float
    )

    attrs = cdf.varattsget(variable)

    invalid = (
        ~np.isfinite(values)
        | (values == attrs["FILLVAL"])
        | (values < attrs["VALIDMIN"])
        | (values > attrs["VALIDMAX"])
    )

    values[invalid] = np.nan
    df[variable] = values

# Preserve quality flags
df["quality_flag"] = cdf.varget("swp_flags")

# Preserve all records in the main CSV
df.to_csv(
    folder / "imap_alpha_2026-07-31_all.csv",
    index=False
)

# Conservative quality selection
good = df[df["quality_flag"] == 0].copy()

good.to_csv(
    folder / "imap_alpha_2026-07-31_quality0.csv",
    index=False
)

print("Total records:", len(df))
print("Zero-flag records:", len(good))
print("Nonzero-flag records:", len(df) - len(good))

print("\nMissing values among zero-flag records:")
print(good[variables].isna().sum())

print("\nSummary statistics:")
print(good[variables].describe())

# Keep excluded records as gaps in the plots
plot_data = df.copy()

plot_data.loc[
    plot_data["quality_flag"] != 0,
    variables
] = np.nan

fig, axes = plt.subplots(
    4, 1, figsize=(14, 10), sharex=True
)

labels = [
    "Spacecraft-frame speed (km/s)",
    "Sun-frame speed (km/s)",
    "Density (cm^-3)",
    "Temperature (K)"
]

for ax, variable, label in zip(
    axes, variables, labels
):
    ax.plot(
        plot_data["time"],
        plot_data[variable],
        linewidth=0.8
    )
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Time (UTC)")

fig.suptitle(
    "IMAP SWAPI Alpha Particles — July 31, 2026\n"
    "Quality flag = 0, native cadence"
)

fig.tight_layout()

fig.savefig(
    folder / "imap_alpha_2026-07-31_plots.png",
    dpi=200
)

plt.show()