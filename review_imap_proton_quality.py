from pathlib import Path
import numpy as np
import pandas as pd
import re

folder = Path(__file__).parent

filename = folder / "IMAP_SWAPI_L3A_PROTON-SW_1123399.txt"

records = []

with open(filename, "r", encoding="utf-8") as file:

    for line in file:

        if not re.match(
            r"^\s*\d{2}-\d{2}-\d{4}", line
        ):
            continue

        parts = line.split()

        if len(parts) != 16:
            continue

        records.append({
            "date": parts[0],
            "time": parts[1],
            "speed": float(parts[2]),
            "temperature": float(parts[4]),
            "density": float(parts[6]),
            "quality_flag": int(parts[8])
        })

df = pd.DataFrame(records)

df = df[df["date"] == "31-07-2026"].copy()

flags = df["quality_flag"].to_numpy()

valid = (flags >= 0) & (flags <= 65534)

print("SWAPI PROTON QUALITY ASSESSMENT")
print("=" * 60)

print("Total records:", len(df))
print("Invalid flag entries:", (~valid).sum())

flags = flags[valid].astype(np.uint64)

print("Valid flag records:", len(flags))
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

output = folder / (
    "imap_swapi_proton_quality_2026-07-31.csv"
)

df.to_csv(output, index=False)

print("\nSaved:", output)
print("Proton quality review complete.")
