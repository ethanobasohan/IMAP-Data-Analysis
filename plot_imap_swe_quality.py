
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import cdflib

folder = Path(__file__).parent

cdf = cdflib.CDF(str(
    folder / "imap_swe_l3_sci_20260731_v002.0010.cdf"
))

time = pd.DatetimeIndex(
    cdflib.cdfepoch.to_datetime(
        cdf.varget("epoch")
    )
)

flags = np.asarray(
    cdf.varget("swe_flags")
).reshape(-1)

# Keep valid flag records only
valid = (
    np.isfinite(flags)
    & (flags >= 0)
    & (flags <= 65534)
    & (~time.isna())
)

time = time[valid]
flags = flags[valid].astype(np.uint64)

bits = [2, 7, 9, 11, 12]

labels = [
    "Bit 2: Potential fallback",
    "Bit 7: Temperature outlier",
    "Bit 9: Unresolved wind vector",
    "Bit 11: Unphysical PSD",
    "Bit 12: Calibration extrapolation"
]

active = np.array([
    (flags & (1 << bit)) != 0
    for bit in bits
])

fig, ax = plt.subplots(figsize=(15, 5))

mesh = ax.pcolormesh(
    time,
    np.arange(len(bits)),
    active.astype(int),
    shading="auto",
    cmap="viridis",
    vmin=0,
    vmax=1
)

colorbar = fig.colorbar(
    mesh,
    ax=ax,
    ticks=[0, 1]
)

colorbar.ax.set_yticklabels([
    "Inactive",
    "Active"
])

ax.set_yticks(np.arange(len(bits)))
ax.set_yticklabels(labels)

ax.set_title(
    "IMAP SWE L3 - Quality Flags\n"
    "July 31, 2026"
)

ax.set_xlabel("Time (UTC)")

ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)

plt.tight_layout()

output = folder / "imap_swe_quality_2026-07-31.png"

plt.savefig(output, dpi=200)
plt.show()

print("Saved:", output)
