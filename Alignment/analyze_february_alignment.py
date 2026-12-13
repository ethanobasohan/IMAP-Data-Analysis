from pathlib import Path
import pandas as pd
import numpy as np
folder = Path(__file__).resolve().parent
rows = []
with open(folder / "IMAP_Wind_February_Position.txt") as file:
    for line in file:
        parts = line.split()
        if len(parts) == 6 and parts[2] in ["imap", "wind"]:
            rows.append([parts[0] + " " + parts[1], parts[2], float(parts[3]), float(parts[4]), float(parts[5])])
df = pd.DataFrame(rows, columns=["Time_UTC", "Spacecraft", "X", "Y", "Z"])
df["Time_UTC"] = pd.to_datetime(df["Time_UTC"], format="%y/%m/%d %H:%M:%S", utc=True)
imap = df[df["Spacecraft"] == "imap"].set_index("Time_UTC")[["X", "Y", "Z"]].sort_index()
wind = df[df["Spacecraft"] == "wind"].set_index("Time_UTC")[["X", "Y", "Z"]].sort_index()
wind = wind.loc[imap.index.min():imap.index.max()]
imap_aligned = imap.reindex(imap.index.union(wind.index)).interpolate(method="time", limit_area="inside").reindex(wind.index)
result = pd.DataFrame(index=wind.index)
for axis in ["X", "Y", "Z"]:
    result[f"IMAP_{axis}"] = imap_aligned[axis]
    result[f"Wind_{axis}"] = wind[axis]
    result[f"Delta_{axis}"] = wind[axis] - imap_aligned[axis]
result = result.dropna()
result["Transverse_Separation"] = np.hypot(result["Delta_Y"], result["Delta_Z"])
result["Total_Separation"] = np.hypot(result["Delta_X"], result["Transverse_Separation"])
result["Alignment_Angle"] = np.degrees(np.arctan2(result["Transverse_Separation"], result["Delta_X"].abs()))
result["XZ_Separation"] = np.hypot(result["Delta_X"], result["Delta_Z"])
result.to_csv(folder / "february_alignment.csv")
print("IMAP samples:", len(imap))
print("Matched samples:", len(result))
print("MINIMUM ABSOLUTE X SEPARATION")
print(result.loc[result["Delta_X"].abs().idxmin()].round(2))
print("MINIMUM ABSOLUTE Z SEPARATION")
print(result.loc[result["Delta_Z"].abs().idxmin()].round(2))
print("BEST SIDE-BY-SIDE ALIGNMENT IN THE Y DIRECTION")
print(result.loc[result["XZ_Separation"].idxmin()].round(2))
print("Analysis completed.")