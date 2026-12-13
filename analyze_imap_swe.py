from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

folder = Path(__file__).parent

file = folder / "imap_swe_l3_sci_20260731_v002.0010.cdf"

cdf = CDF(file)

time = pd.to_datetime(
    cdfepoch.to_datetime(cdf.varget("epoch")),
    utc=True
)

df = pd.DataFrame({"time": time})

variables = [
    "core_density_fit",
    "halo_density_fit",
    "core_t_parallel_fit",
    "core_t_perpendicular_fit",
    "halo_t_parallel_fit",
    "halo_t_perpendicular_fit"
]

labels = [
    "Core density (cm^-3)",
    "Halo density (cm^-3)",
    "Core parallel temperature (K)",
    "Core perpendicular temperature (K)",
    "Halo parallel temperature (K)",
    "Halo perpendicular temperature (K)"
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

# Retain all quality flags
df["quality_flag"] = cdf.varget("swe_flags")

print("Total records:", len(df))
print("Zero-flag records:", (df["quality_flag"] == 0).sum())
print("Nonzero-flag records:", (df["quality_flag"] != 0).sum())

print("\nMissing or out-of-range values:")
print(df[variables].isna().sum())

print("\nExploratory summary statistics:")
print(df[variables].describe().to_string())

print("\nQuality flag distribution:")
print(df["quality_flag"].value_counts().sort_index())

df.to_csv(
    folder / "imap_swe_2026-07-31_exploratory.csv",
    index=False
)

fig, axes = plt.subplots(
    6, 1, figsize=(14, 15), sharex=True
)

for ax, variable, label in zip(
    axes, variables, labels
):
    ax.plot(
        df["time"],
        df[variable],
        linewidth=0.8
    )

    ax.set_ylabel(label)
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Time (UTC)")

fig.suptitle(
    "IMAP SWE Electron Properties — July 31, 2026\n"
    "Exploratory analysis — nonzero quality flags retained"
)

fig.tight_layout()

fig.savefig(
    folder / "imap_swe_2026-07-31_exploratory.png",
    dpi=200
)

plt.show()
