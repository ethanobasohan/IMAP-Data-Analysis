from pathlib import Path
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent
data = pd.read_csv(folder.parent / "imap_wind_long_term_separation.csv")
data["Time_UTC"] = pd.to_datetime(data["Time_UTC"], utc=True)

# Calculate separation components
data["Absolute_X"] = data["Delta_X"].abs()
data["Absolute_Y"] = data["Delta_Y"].abs()
data["Absolute_Z"] = data["Delta_Z"].abs()
data["Transverse_Separation"] = np.sqrt(data["Delta_Y"]**2 + data["Delta_Z"]**2)
data["Total_Separation"] = np.sqrt(data["Delta_X"]**2 + data["Delta_Y"]**2 + data["Delta_Z"]**2)

# Calculate alignment angle
data["Alignment_Angle"] = np.degrees(np.arctan2(data["Transverse_Separation"], data["Absolute_X"]))

columns = ["Time_UTC", "Delta_X", "Delta_Y", "Delta_Z", "Transverse_Separation", "Total_Separation", "Alignment_Angle"]

# Find longitudinal alignment candidates
longitudinal = data.nsmallest(10, "Alignment_Angle")
print("TOP 10 LONGITUDINAL ALIGNMENT CANDIDATES")
print(longitudinal[columns].round(2).to_string(index=False))
print()

# Find transverse alignment candidates
transverse = data.nlargest(10, "Alignment_Angle")
print("TOP 10 TRANSVERSE ALIGNMENT CANDIDATES")
print(transverse[columns].round(2).to_string(index=False))
print()

# Find minimum transverse separation
minimum_transverse = data.nsmallest(10, "Transverse_Separation")
print("TOP 10 MINIMUM TRANSVERSE SEPARATION CANDIDATES")
print(minimum_transverse[columns].round(2).to_string(index=False))
print()

# Find minimum total separation
closest = data.nsmallest(10, "Total_Separation")
print("TOP 10 CLOSEST SPACECRAFT POSITIONS")
print(closest[columns].round(2).to_string(index=False))

# Save results
data.to_csv(folder / "spacecraft_alignment.csv", index=False)
longitudinal.to_csv(folder / "longitudinal_candidates.csv", index=False)
transverse.to_csv(folder / "transverse_candidates.csv", index=False)
minimum_transverse.to_csv(folder / "minimum_transverse_candidates.csv", index=False)
closest.to_csv(folder / "closest_candidates.csv", index=False)

print()
print("Alignment analysis completed.")
