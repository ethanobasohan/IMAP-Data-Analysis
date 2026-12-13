from pathlib import Path
import numpy as np
import pandas as pd

folder = Path(__file__).parent

filename = folder / "IMAP_MAG_L2_NORM-RTN_951711.txt"

records = []

with open(filename, "r", encoding="utf-8") as file:

    for line in file:

        parts = line.split()

        if len(parts) != 6:
            continue

        if parts[0] != "31-07-2026":
            continue

        records.append([
            parts[0],
            parts[1],
            float(parts[2]),
            float(parts[3]),
            float(parts[4]),
            float(parts[5])
        ])

df = pd.DataFrame(records, columns=[
    "date", "time", "B_total",
    "B_R", "B_T", "B_N"
])

columns = ["B_total", "B_R", "B_T", "B_N"]

valid = (
    np.isfinite(df[columns]).all(axis=1)
    & (df[columns].abs() < 1e30).all(axis=1)
    & (df["B_total"] >= 0)
)

print("MAG QUALITY ASSESSMENT")
print("=" * 60)

print("Total records:", len(df))
print("Invalid measurement records:", (~valid).sum())

df = df[valid].copy()

df["calculated_magnitude"] = np.sqrt(
    df["B_R"] ** 2
    + df["B_T"] ** 2
    + df["B_N"] ** 2
)

df["absolute_difference"] = np.abs(
    df["B_total"] - df["calculated_magnitude"]
)

difference = df["absolute_difference"]

print("\nMagnetic field magnitude consistency:")
print("Records checked:", len(df))
print("Mean absolute difference:", difference.mean(), "nT")
print("Median absolute difference:", difference.median(), "nT")
print("Maximum absolute difference:", difference.max(), "nT")

print("\nDifferences above diagnostic thresholds:")

for threshold in [0.0001, 0.001, 0.01, 0.1]:

    count = (difference > threshold).sum()

    print(f"Above {threshold} nT: {count}")

print("\nFive largest differences:")

print(
    df.nlargest(5, "absolute_difference")
    .to_string(index=False)
)

output = folder / "imap_mag_quality_2026-07-31.csv"

df.to_csv(output, index=False)

print("\nSaved:", output)
print("MAG consistency review complete.")
