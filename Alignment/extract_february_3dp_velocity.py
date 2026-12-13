from pathlib import Path
from cdflib import CDF, cdfepoch
import pandas as pd
import numpy as np
folder = Path(__file__).resolve().parent
frames = []
for date in ["20260202", "20260203"]:
    path = next(folder.glob(f"wi_pm_3dp_{date}*.cdf"))
    cdf = CDF(path)
    time = pd.to_datetime(cdfepoch.to_datetime(cdf.varget("Epoch")), utc=True)
    velocity = np.asarray(cdf.varget("P_VELS"), dtype=np.float64)
    validity = np.asarray(cdf.varget("VALID")).reshape(-1)
    gap = np.asarray(cdf.varget("GAP")).reshape(-1)
    valid = (validity == 1) & np.isfinite(velocity).all(axis=1) & time.notna()
    frame = pd.DataFrame(velocity[valid], columns=["V_X", "V_Y", "V_Z"])
    frame["Time_UTC"] = time[valid]
    frame["Speed"] = np.linalg.norm(velocity[valid], axis=1)
    frame["VALID"] = validity[valid]
    frame["GAP"] = gap[valid]
    frame["Flow_Longitude"] = np.degrees(np.arctan2(frame["V_Y"], -frame["V_X"]))
    frame["Flow_Latitude"] = np.degrees(np.arctan2(frame["V_Z"], np.hypot(frame["V_X"], frame["V_Y"])))
    frame["Radial_Deviation"] = np.degrees(np.arctan2(np.hypot(frame["V_Y"], frame["V_Z"]), -frame["V_X"]))
    frames.append(frame)
    print("FILE:", path.name)
    print("Total samples:", len(velocity))
    print("Valid samples:", len(frame))
wind = pd.concat(frames).sort_values("Time_UTC").drop_duplicates("Time_UTC")
columns = ["Time_UTC", "V_X", "V_Y", "V_Z", "Speed", "Flow_Longitude", "Flow_Latitude", "Radial_Deviation", "VALID", "GAP"]
wind = wind[columns]
wind.to_csv(folder / "february_wind_3dp_velocity.csv", index=False)
measurements = ["V_X", "V_Y", "V_Z", "Speed", "Flow_Longitude", "Flow_Latitude", "Radial_Deviation"]
windows = {
    "FULL OBSERVATION": ("2026-02-02 00:00:00", "2026-02-04 00:00:00"),
    "SIDE-BY-SIDE ALIGNMENT": ("2026-02-02 20:00:00", "2026-02-03 02:00:00"),
    "MAGNETIC DISTURBANCE": ("2026-02-03 17:00:00", "2026-02-03 21:00:00")
}
for name, (start, end) in windows.items():
    subset = wind[(wind["Time_UTC"] >= pd.Timestamp(start, tz="UTC")) & (wind["Time_UTC"] < pd.Timestamp(end, tz="UTC"))]
    print("=" * 70)
    print(name)
    print("Valid samples:", len(subset))
    print(subset[measurements].describe().round(3).to_string())
print("Extraction completed.")