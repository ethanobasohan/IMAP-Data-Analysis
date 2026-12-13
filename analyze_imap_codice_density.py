
from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

folder = Path(__file__).parent

file = folder / (
    "imap_codice_l3a_lo-partial-densities"
    "_20260731_v001.0003.cdf"
)

cdf = CDF(file)

time = pd.to_datetime(
    cdfepoch.to_datetime(cdf.varget("epoch")),
    utc=True
)

def read_valid(variable):
    values = np.asarray(
        cdf.varget(variable), dtype=float
    )

    attrs = cdf.varattsget(variable)
    invalid = ~np.isfinite(values)

    if "FILLVAL" in attrs:
        invalid |= values == attrs["FILLVAL"]

    if "VALIDMIN" in attrs:
        invalid |= values < attrs["VALIDMIN"]

    if "VALIDMAX" in attrs:
        invalid |= values > attrs["VALIDMAX"]

    values[invalid] = np.nan

    return values

species = {
    "hplus": "H+",
    "heplusplus": "He2+",
    "cplus4": "C4+",
    "cplus5": "C5+",
    "cplus6": "C6+",
    "oplus5": "O5+",
    "oplus6": "O6+",
    "oplus7": "O7+",
    "oplus8": "O8+",
    "ne": "Ne",
    "mg": "Mg",
    "si": "Si",
    "fe_loq": "Fe low Q",
    "fe_hiq": "Fe high Q"
}

df = pd.DataFrame({"time": time})

for variable in species:
    df[variable] = read_valid(
        variable + "_partial_density"
    )

df = df[
    (df["time"] >= pd.Timestamp(
        "2026-07-31", tz="UTC"
    ))
    & (df["time"] < pd.Timestamp(
        "2026-08-01", tz="UTC"
    ))
].sort_values("time")

print("Total records:", len(df))

print("\nMissing values:")
print(df[list(species)].isna().sum())

print("\nZero values:")
print((df[list(species)] == 0).sum())

print("\nPositive values:")
print((df[list(species)] > 0).sum())

print("\nSummary statistics:")
print(df[list(species)].describe().T)

df.to_csv(
    folder / "imap_codice_density_2026-07-31.csv",
    index=False
)

groups = [
    ("Hydrogen and helium", [
        "hplus", "heplusplus"
    ]),
    ("Carbon charge states", [
        "cplus4", "cplus5", "cplus6"
    ]),
    ("Oxygen charge states", [
        "oplus5", "oplus6", "oplus7", "oplus8"
    ]),
    ("Other heavy ions", [
        "ne", "mg", "si", "fe_loq", "fe_hiq"
    ])
]

fig, axes = plt.subplots(
    4, 1, figsize=(14, 12), sharex=True
)

for ax, (title, variables) in zip(axes, groups):

    for variable in variables:

        # Plot positive densities on logarithmic axes.
        # Original zero values remain in the CSV.
        values = df[variable].where(
            df[variable] > 0
        )

        ax.plot(
            df["time"],
            values,
            label=species[variable],
            linewidth=0.8,
            marker=".",
            markersize=2
        )

    if any((df[v] > 0).any() for v in variables):
        ax.set_yscale("log")

    ax.set_title(title)
    ax.set_ylabel("Density (cm$^{-3}$)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.25)

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

axes[-1].set_xlabel("Time (UTC)")

fig.suptitle(
    "IMAP CoDICE Lo Partial Ion Densities\n"
    "July 31, 2026 — Native cadence, exploratory"
)

fig.tight_layout()

fig.savefig(
    folder / "imap_codice_density_2026-07-31.png",
    dpi=200
)

plt.show()