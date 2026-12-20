
import pandas as pd
from pathlib import Path
base = Path(__file__).resolve().parent
df = pd.read_csv(base / "spacecraft_geometry_verified.csv")
selected = df.loc[[df["Alignment_Angle"].idxmin(), df["Alignment_Angle"].idxmax(), df["Total_Separation"].idxmin()]].copy()
selected["Configuration"] = ["Best Longitudinal", "Best Transverse", "Closest Separation"]
columns = ["Configuration", "Time_UTC", "IMAP_X", "IMAP_Y", "IMAP_Z", "Wind_X", "Wind_Y", "Wind_Z", "Delta_X", "Delta_Y", "Delta_Z", "Alignment_Angle", "Earth_Centered_Angle", "Earth_Centered_XY_Angle", "Total_Separation"]
selected = selected[columns]
display = selected.round(4)
for _, row in display.iterrows():
    print("----------------------------------------")
    print(row.to_string())
selected.to_csv(base / "selected_spacecraft_positions.csv", index=False)
