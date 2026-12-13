
from pathlib import Path
import numpy as np
import pandas as pd

folder = Path(__file__).parent

data = np.load(
    folder / "imap_hit_l3_2026-07-31.npz"
)

time = pd.DatetimeIndex(data["time"])
pitch = data["pitch_angle"]
gyro = data["gyrophase"]
flags = data["hit_flags"]

species_list = ["h", "he4", "cno", "nemgsi", "fe"]

for species in species_list:

    print("\n" + "=" * 60)
    print("Species:", species.upper())
    print("=" * 60)

    name = species + "_macropixel_intensity"

    intensity = data[name]
    pa_intensity = data[name + "_pa"]

    missing = ~np.isfinite(intensity)
    pa_missing = ~np.isfinite(pa_intensity)

    print("Total intensity entries:", intensity.size)
    print("Missing entries:", missing.sum())
    print("Missing percentage:", missing.mean() * 100)

    print("\nMissing percentage by pitch angle:")

    for i, angle in enumerate(pitch):
        percentage = missing[:, :, i, :].mean() * 100
        print(f"{angle:.2f} degrees: {percentage:.2f}%")

    print("\nMissing percentage by gyrophase:")

    for i, angle in enumerate(gyro):
        percentage = missing[:, :, :, i].mean() * 100
        print(f"{angle:.2f} degrees: {percentage:.2f}%")

    print("\nCompletely missing time records:")

    fully_missing = missing.all(axis=(1, 2, 3))

    for timestamp in time[fully_missing]:
        print(timestamp)

    print("Total:", fully_missing.sum())

    print("\nCompletely missing pitch distribution records:")

    pa_fully_missing = pa_missing.all(axis=(1, 2))

    for timestamp in time[pa_fully_missing]:
        print(timestamp)

    print("Total:", pa_fully_missing.sum())

    print("\nMissing intensity entries with zero quality flags:")
    print(missing[flags == 0].sum())

print("\nHIT quality review complete.")
