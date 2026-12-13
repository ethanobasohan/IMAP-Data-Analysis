
from pathlib import Path
import numpy as np
import pandas as pd
import cdflib

folder = Path(__file__).parent

filename = (
    "imap_swe_l3_sci_20260731_v002.0010.cdf"
)

cdf = cdflib.CDF(str(folder / filename))

flags = np.asarray(
    cdf.varget("swe_flags")
).reshape(-1)

metadata = cdf.varattsget("swe_flags")

print("SWE L3 QUALITY ASSESSMENT")
print("=" * 60)

print("\nQuality flag metadata:")

for key, value in metadata.items():
    print(f"{key}: {value}")

valid = np.isfinite(flags)

if "FILLVAL" in metadata:
    valid &= flags != metadata["FILLVAL"]

flags = flags[valid].astype(np.uint64)

print("\nValid flag records:", len(flags))
print("Zero flags:", np.sum(flags == 0))
print("Nonzero flags:", np.sum(flags != 0))

print("\nIndividual flag combinations:")

values, counts = np.unique(
    flags, return_counts=True
)

for value, count in zip(values, counts):
    print(f"Flag {value}: {count} records")

print("\nIndividual active bits:")

for bit in range(16):

    active = (flags & (1 << bit)) != 0
    count = np.sum(active)

    if count > 0:
        percentage = count / len(flags) * 100

        print(
            f"Bit {bit} (value {1 << bit}): "
            f"{count} records ({percentage:.2f}%)"
        )

print("\nSWE quality review complete.")
