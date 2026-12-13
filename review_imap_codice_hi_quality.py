
from pathlib import Path
import numpy as np
import cdflib

folder = Path(__file__).parent

cdf = cdflib.CDF(str(
    folder /
    "imap_codice_l2_hi-omni_20260731_v001.0003.cdf"
))

species_list = [
    "h", "he3", "he4", "c", "o",
    "ne_mg_si", "fe", "uh", "junk"
]

print("CoDICE HI INTENSITY QUALITY REVIEW")
print("=" * 60)

for species in species_list:

    values = np.asarray(
        cdf.varget(species),
        dtype=float
    )

    metadata = cdf.varattsget(species)

    valid = np.isfinite(values)

    if "FILLVAL" in metadata:
        valid &= values != metadata["FILLVAL"]

    if "VALIDMIN" in metadata:
        valid &= values >= metadata["VALIDMIN"]

    if "VALIDMAX" in metadata:
        valid &= values <= metadata["VALIDMAX"]

    positive = values[valid & (values > 0)]

    print("\nSpecies:", species.upper())
    print("Units:", metadata.get("UNITS"))
    print("Total entries:", values.size)
    print("Invalid entries:", np.sum(~valid))
    print("Zero entries:", np.sum(valid & (values == 0)))
    print("Positive entries:", positive.size)

    if positive.size == 0:
        continue

    print("Minimum positive:", positive.min())
    print("Maximum positive:", positive.max())

    print("\nPositive intensity percentiles:")

    for p in [0, 1, 5, 25, 50, 75, 95, 99, 100]:
        print(
            f"{p}%: {np.percentile(positive, p):.8e}"
        )

    print("\nExtremely small positive values:")

    for threshold in [1e-20, 1e-15, 1e-10, 1e-5]:

        count = np.sum(positive < threshold)

        print(
            f"Below {threshold:.0e}: "
            f"{count} ({count / positive.size * 100:.4f}%)"
        )

print("\nCoDICE HI quality review complete.")
