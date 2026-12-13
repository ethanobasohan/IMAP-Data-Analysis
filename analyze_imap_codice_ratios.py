
from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

folder = Path(__file__).parent

file = folder / (
    "imap_codice_l3a_lo-sw-ratios"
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

ratios = {
    "c_to_o_ratio": "C/O",
    "mg_to_o_ratio": "Mg/O",
    "fe_to_o_ratio": "Fe/O",
    "c6_to_c5_ratio": "C6+/C5+",
    "c6_to_c4_ratio": "C6+/C4+",
    "o7_to_o6_ratio": "O7+/O6+",
    "felo_to_fehi_ratio": "Fe low Q / Fe high Q"
}

df = pd.DataFrame({"time": time})

for variable in ratios:
    df[variable] = read_valid(variable)

df = df[
    (df["time"] >= pd.Timestamp(
        "2026-07-31", tz="UTC"
    ))
    & (df["time"] < pd.Timestamp(
        "2026-08-01", tz="UTC"
    ))
].sort_values("time")

columns = list(ratios)

print("Total records:", len(df))

print("\nMissing values:")
print(df[columns].isna().sum())

print("\nZero values:")
print((df[columns] == 0).sum())

print("\nPositive values:")
print((df[columns] > 0).sum())

print("\nSummary statistics:")
print(df[columns].describe().T)

df.to_csv(
    folder / "imap_codice_ratios_2026-07-31.csv",
    index=False
)

fig, axes = plt.subplots(
    7, 1, figsize=(14, 15), sharex=True
)

for ax, (variable, label) in zip(
    axes, ratios.items()
):

    ax.plot(
        df["time"],
        df[variable],
        linewidth=0.9,
        marker=".",
        markersize=3
    )

    ax.set_title(label)
    ax.set_ylabel("Ratio")
    ax.grid(True, alpha=0.25)

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

axes[-1].set_xlabel("Time (UTC)")

fig.suptitle(
    "IMAP CoDICE Solar Wind Composition Ratios\n"
    "July 31, 2026 — Native cadence, exploratory"
)

fig.tight_layout()

fig.savefig(
    folder / "imap_codice_ratios_2026-07-31.png",
    dpi=200
)

plt.show()