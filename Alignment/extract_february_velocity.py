from pathlib import Path
from cdflib import CDF, cdfepoch
import pandas as pd
import numpy as np
folder = Path(__file__).resolve().parent
frames = []
for path in sorted(folder.glob("wi_k0_swe_202602*.cdf")):
    cdf = CDF(path)
    epoch = np.asarray(cdf.varget("Epoch"))
    velocity = np.asarray(cdf.varget("V_GSE"))
    dqf = np.asarray(cdf.varget("DQF"))
    qf_v = np.asarray(cdf.varget("QF_V"))
    print("FILE:", path.name)
    print("Epoch shape:", epoch.shape)
    print("Velocity shape:", velocity.shape)
    print("DQF shape:", dqf.shape)
    print("QF_V shape:", qf_v.shape)
    time = pd.to_datetime(cdfepoch.to_datetime(epoch.reshape(-1)), utc=True)
    velocity = velocity.reshape(-1, 3)
    dqf = dqf.reshape(-1)
    qf_v = qf_v.reshape(-1)
    if not (len(time) == len(velocity) == len(dqf) == len(qf_v)):
        raise ValueError("Unexpected CDF record dimensions")
    attrs = cdf.varattsget("V_GSE")
    valid = time.notna() & np.isfinite(velocity).all(axis=1)
    valid &= (velocity >= attrs["VALIDMIN"]).all(axis=1)
    valid &= (velocity <= attrs["VALIDMAX"]).all(axis=1)
    valid &= (dqf == 0) & (qf_v == 0)
    frame = pd.DataFrame(velocity, columns=["V_X", "V_Y", "V_Z"])
    frame["Time_UTC"] = time
    frame["Speed"] = np.linalg.norm(velocity, axis=1)
    frame["DQF"] = dqf
    frame["QF_V"] = qf_v
    frames.append(frame.loc[valid])
    print("Total samples:", len(frame))
    print("Valid samples:", valid.sum())
wind = pd.concat(frames).sort_values("Time_UTC").drop_duplicates("Time_UTC")
start = pd.Timestamp("2026-02-02 00:00:00", tz="UTC")
end = pd.Timestamp("2026-02-04 00:00:00", tz="UTC")
wind = wind[(wind["Time_UTC"] >= start) & (wind["Time_UTC"] < end)]
wind.to_csv(folder / "february_wind_velocity.csv", index=False)
disturbance = wind[wind["Time_UTC"].between(pd.Timestamp("2026-02-03 17:00:00", tz="UTC"), pd.Timestamp("2026-02-03 21:00:00", tz="UTC"))]
print("FULL OBSERVATION")
print("Valid samples:", len(wind))
print("Median cadence:", wind["Time_UTC"].diff().dt.total_seconds().median(), "seconds")
print(wind[["V_X", "V_Y", "V_Z", "Speed"]].describe().round(3))
print("MAGNETIC DISTURBANCE PERIOD")
print("Valid samples:", len(disturbance))
print(disturbance[["V_X", "V_Y", "V_Z", "Speed"]].describe().round(3))
print("Velocity extraction completed.")