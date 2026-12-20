
import pandas as pd
import numpy as np
from pathlib import Path
base = Path(__file__).resolve().parent
df = pd.read_csv(base / "spacecraft_alignment.csv")
imap = df[["IMAP_X", "IMAP_Y", "IMAP_Z"]].to_numpy()
wind = df[["Wind_X", "Wind_Y", "Wind_Z"]].to_numpy()
dot = np.sum(imap * wind, axis=1)
norms = np.linalg.norm(imap, axis=1) * np.linalg.norm(wind, axis=1)
df["Earth_Centered_Angle"] = np.degrees(np.arccos(np.clip(dot / norms, -1, 1)))
imap_xy = imap[:, :2]
wind_xy = wind[:, :2]
dot_xy = np.sum(imap_xy * wind_xy, axis=1)
norms_xy = np.linalg.norm(imap_xy, axis=1) * np.linalg.norm(wind_xy, axis=1)
df["Earth_Centered_XY_Angle"] = np.degrees(np.arccos(np.clip(dot_xy / norms_xy, -1, 1)))
columns = ["Time_UTC", "Alignment_Angle", "Earth_Centered_Angle", "Earth_Centered_XY_Angle", "Total_Separation"]
print("First five records:")
print(df[columns].head().round(4).to_string(index=False))
print("Angle statistics:")
print(df[columns[1:4]].describe().round(4))
print("Best longitudinal alignment:")
print(df.loc[[df["Alignment_Angle"].idxmin()], columns].round(4).to_string(index=False))
print("Best transverse alignment:")
print(df.loc[[df["Alignment_Angle"].idxmax()], columns].round(4).to_string(index=False))
print("Closest spacecraft separation:")
print(df.loc[[df["Total_Separation"].idxmin()], columns].round(4).to_string(index=False))
df.to_csv(base / "spacecraft_geometry_verified.csv", index=False)
