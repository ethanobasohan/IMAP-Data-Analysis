
from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

folder = Path(__file__).parent

file = folder / (
    "imap_codice_l3a_lo-sw-charge-state-distributions"
    "_20260731_v001.0004.cdf"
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

oxygen = read_valid(
    "oxygen_charge_state_distribution"
)

carbon = read_valid(
    "carbon_charge_state_distribution"
)

oxygen_states = read_valid("oxygen_charge_state")
carbon_states = read_valid("carbon_charge_state")

print("Total records:", len(time))
print("Oxygen shape:", oxygen.shape)
print("Carbon shape:", carbon.shape)

print("\nOxygen charge states:", oxygen_states)
print("Carbon charge states:", carbon_states)

df = pd.DataFrame({"time": time})

for i, charge in enumerate(oxygen_states):
    df[f"O{int(charge)}+"] = oxygen[:, i]

for i, charge in enumerate(carbon_states):
    df[f"C{int(charge)}+"] = carbon[:, i]

df = df[
    (df["time"] >= pd.Timestamp(
        "2026-07-31", tz="UTC"
    ))
    & (df["time"] < pd.Timestamp(
        "2026-08-01", tz="UTC"
    ))
].sort_values("time")

columns = df.columns.drop("time")

print("\nMissing values:")
print(df[columns].isna().sum())

print("\nZero values:")
print((df[columns] == 0).sum())

print("\nSummary statistics:")
print(df[columns].describe().T)

for element in ["O", "C"]:

    cols = [
        col for col in columns
        if col.startswith(element)
    ]

    totals = df[cols].sum(
        axis=1, min_count=len(cols)
    )

    print(f"\n{element} abundance sum statistics:")
    print(totals.describe())

df.to_csv(
    folder / "imap_codice_charge_2026-07-31.csv",
    index=False
)

fig, axes = plt.subplots(
    2, 1, figsize=(14, 8), sharex=True
)

for ax, element, title in [
    (axes[0], "O", "Oxygen charge states"),
    (axes[1], "C", "Carbon charge states")
]:

    for col in columns:

        if col.startswith(element):

            ax.plot(
                df["time"],
                df[col],
                label=col,
                linewidth=0.9,
                marker=".",
                markersize=3
            )

    ax.set_title(title)
    ax.set_ylabel("Relative abundance")
    ax.legend()
    ax.grid(True, alpha=0.25)

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

axes[-1].set_xlabel("Time (UTC)")

fig.suptitle(
    "IMAP CoDICE Charge State Distributions\n"
    "July 31, 2026 — Native cadence, exploratory"
)

fig.tight_layout()

fig.savefig(
    folder / "imap_codice_charge_2026-07-31.png",
    dpi=200
)

plt.show()