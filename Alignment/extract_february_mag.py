from pathlib import Path
from cdflib import CDF, cdfepoch
import pandas as pd
import numpy as np
folder = Path(__file__).resolve().parent
imap_frames = []
wind_frames = []
for date in ["20260202", "20260203"]:
    path = next(folder.glob(f"imap_mag*{date}*.cdf"))
    cdf = CDF(path)
    time = pd.to_datetime(cdfepoch.to_datetime(cdf.varget("epoch")), utc=True)
    magnitude = np.asarray(cdf.varget("magnitude")).flatten()
    flags = np.asarray(cdf.varget("quality_flags")).flatten()
    bitmask = np.asarray(cdf.varget("quality_bitmask")).flatten()
    valid = time.notna() & np.isfinite(magnitude) & (magnitude >= 0) & (flags == 0)
    frame = pd.DataFrame({"Time_UTC": time, "Magnitude": magnitude, "Quality_Flag": flags, "Quality_Bitmask": bitmask})
    imap_frames.append(frame.loc[valid])
    print(f"IMAP {date}: {len(frame)} total, {valid.sum()} valid")
    path = next(folder.glob(f"wi_h0_mfi*{date}*.cdf"))
    cdf = CDF(path)
    time = pd.to_datetime(cdfepoch.to_datetime(cdf.varget("Epoch3")), utc=True)
    magnitude = np.asarray(cdf.varget("B3F1")).flatten()
    points = np.asarray(cdf.varget("NUM3_PTS")).flatten()
    valid = time.notna() & np.isfinite(magnitude) & (magnitude >= 0) & (points > 0)
    frame = pd.DataFrame({"Time_UTC": time, "Magnitude": magnitude, "Number_of_Points": points})
    wind_frames.append(frame.loc[valid])
    print(f"Wind {date}: {len(frame)} total, {valid.sum()} valid")
imap = pd.concat(imap_frames).sort_values("Time_UTC").drop_duplicates("Time_UTC")
wind = pd.concat(wind_frames).sort_values("Time_UTC").drop_duplicates("Time_UTC")
start = max(imap["Time_UTC"].min(), wind["Time_UTC"].min(), pd.Timestamp("2026-02-02", tz="UTC"))
end = min(imap["Time_UTC"].max(), wind["Time_UTC"].max(), pd.Timestamp("2026-02-04", tz="UTC"))
imap = imap[(imap["Time_UTC"] >= start) & (imap["Time_UTC"] <= end)]
wind = wind[(wind["Time_UTC"] >= start) & (wind["Time_UTC"] <= end)]
imap.to_csv(folder / "february_imap_mag.csv", index=False)
wind.to_csv(folder / "february_wind_mag.csv", index=False)
print("COMMON OBSERVATION PERIOD")
print("Start:", start)
print("End:", end)
print("IMAP samples:", len(imap))
print("Wind samples:", len(wind))
print("IMAP median cadence:", imap["Time_UTC"].diff().dt.total_seconds().median(), "seconds")
print("Wind median cadence:", wind["Time_UTC"].diff().dt.total_seconds().median(), "seconds")
print("IMAP mean magnitude:", imap["Magnitude"].mean(), "nT")
print("Wind mean magnitude:", wind["Magnitude"].mean(), "nT")
print("Extraction completed.")