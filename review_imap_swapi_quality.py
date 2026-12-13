from pathlib import Path
import numpy as np
import cdflib

folder = Path(__file__).parent

datasets = {
    "Alpha particles":
        "imap_swapi_l3a_alpha-sw_20260731_v002.0010.cdf",

    "Helium pickup ions":
        "imap_swapi_l3a_pui-he_20260731_v001.0006.cdf"
}

for label, filename in datasets.items():

    cdf = cdflib.CDF(str(folder / filename))

    print("\n" + "=" * 60)
    print(label.upper())
    print("=" * 60)

    metadata = cdf.varattsget("swp_flags")

    print("\nQuality flag metadata:")

    for key, value in metadata.items():
        print(f"{key}: {value}")

    flags = np.asarray(
        cdf.varget("swp_flags")
    ).reshape(-1)

    valid = np.isfinite(flags)

    if "FILLVAL" in metadata:
        valid &= flags != metadata["FILLVAL"]

    if "VALIDMIN" in metadata:
        valid &= flags >= metadata["VALIDMIN"]

    if "VALIDMAX" in metadata:
        valid &= flags <= metadata["VALIDMAX"]

    print("\nInvalid flag entries:", (~valid).sum())

    flags = flags[valid].astype(np.uint64)

    print("Total valid flag records:", len(flags))
    print("Zero flags:", (flags == 0).sum())
    print("Nonzero flags:", (flags != 0).sum())

    print("\nFlag combinations:")

    values, counts = np.unique(
        flags, return_counts=True
    )

    for value, count in zip(values, counts):

        percentage = count / len(flags) * 100

        print(
            f"Flag {value}: {count} records "
            f"({percentage:.2f}%)"
        )

    print("\nIndividual active bits:")

    for bit in range(16):

        active = (flags & (1 << bit)) != 0
        count = active.sum()

        if count > 0:

            percentage = count / len(flags) * 100

            print(
                f"Bit {bit}: {count} records "
                f"({percentage:.2f}%)"
            )

print("\nSWAPI quality review complete.")
