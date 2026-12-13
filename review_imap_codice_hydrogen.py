from pathlib import Path
import numpy as np
import pandas as pd
import cdflib

folder = Path(__file__).parent

cdf = cdflib.CDF(str(
    folder /
    "imap_codice_l2_hi-omni_20260731_v001.0003.cdf"
))

time = pd.DatetimeIndex(
    cdflib.cdfepoch.to_datetime(
        cdf.varget("epoch")
    )
)

energy = np.asarray(cdf.varget("energy_h"))
intensity = np.asarray(cdf.varget("h"))
uncertainty = np.asarray(cdf.varget("unc_h"))
flags = np.asarray(
    cdf.varget("data_quality")
).reshape(-1)

small = (
    np.isfinite(intensity)
    & (intensity > 0)
    & (intensity < 1e-20)
)

print("CoDICE HI HYDROGEN INVESTIGATION")
print("=" * 60)

print("Extremely small values:", small.sum())

print("\nSmall values by energy channel:")

for i, e in enumerate(energy):

    count = small[:, i].sum()

    print(
        f"Channel {i + 1}: "
        f"{e:.6f} MeV/nuc - "
        f"{count} entries"
    )

rows, channels = np.where(small)

results = pd.DataFrame({
    "time": time[rows],
    "energy_MeV_nuc": energy[channels],
    "intensity": intensity[rows, channels],
    "uncertainty": uncertainty[rows, channels],
    "quality_flag": flags[rows]
})

print("\nFirst 20 affected entries:")
print(results.head(20).to_string(index=False))

print("\nAffected time records:",
      results["time"].nunique())

print("\nFirst affected time:",
      results["time"].min())

print("Last affected time:",
      results["time"].max())

print("\nQuality flags of affected entries:")
print(results["quality_flag"].value_counts())

output = folder / (
    "imap_codice_hydrogen_small_values_2026-07-31.csv"
)

results.to_csv(output, index=False)

print("\nSaved:", output)
print("Hydrogen investigation complete.")
