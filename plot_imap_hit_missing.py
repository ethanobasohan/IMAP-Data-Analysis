
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

folder = Path(__file__).parent

data = np.load(
    folder / "imap_hit_l3_2026-07-31.npz"
)

time = pd.DatetimeIndex(data["time"])
pitch = data["pitch_angle"]

intensity = data["h_macropixel_intensity"]

missing = ~np.isfinite(intensity)

# Calculate missing-data percentage across
# energy and gyrophase for each pitch angle.
missing_percentage = missing.mean(axis=(1, 3)) * 100

fig, ax = plt.subplots(figsize=(14, 6))

mesh = ax.pcolormesh(
    time,
    pitch,
    missing_percentage.T,
    shading="auto",
    cmap="viridis",
    vmin=0,
    vmax=100
)

fig.colorbar(
    mesh,
    ax=ax,
    label="Missing measurements (%)"
)

ax.set_title(
    "IMAP HIT L3 - Hydrogen Angular Data Availability\n"
    "July 31, 2026"
)

ax.set_xlabel("Time (UTC)")
ax.set_ylabel("Pitch angle (degrees)")
ax.set_yticks(pitch)

ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

plt.tight_layout()

output = folder / "imap_hit_missing_2026-07-31.png"

plt.savefig(output, dpi=200)
plt.show()

print("Saved:", output)