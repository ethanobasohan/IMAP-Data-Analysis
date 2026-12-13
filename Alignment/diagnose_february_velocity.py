from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
folder = Path(__file__).resolve().parent
for path in sorted(folder.glob("wi_k0_swe_202602*.cdf")):
    cdf = CDF(path)
    velocity = np.asarray(cdf.varget("V_GSE"), dtype=np.float64)
    dqf = np.asarray(cdf.varget("DQF")).reshape(-1)
    qf_v = np.asarray(cdf.varget("QF_V")).reshape(-1)
    time = pd.to_datetime(cdfepoch.to_datetime(cdf.varget("Epoch")), utc=True)
    attrs = cdf.varattsget("V_GSE")
    finite = np.isfinite(velocity).all(axis=1)
    physical = finite & (velocity >= attrs["VALIDMIN"]).all(axis=1) & (velocity <= attrs["VALIDMAX"]).all(axis=1)
    print("=" * 70)
    print("FILE:", path.name)
    print("Total samples:", len(velocity))
    print("First timestamp:", time.min())
    print("Last timestamp:", time.max())
    print("Finite velocity samples:", finite.sum())
    print("Samples within valid velocity range:", physical.sum())
    print("DQF DISTRIBUTION")
    print(pd.Series(dqf).value_counts().sort_index())
    print("QF_V DISTRIBUTION")
    print(pd.Series(qf_v).value_counts().sort_index())
    print("QUALITY FLAG COMBINATIONS")
    print(pd.crosstab(dqf, qf_v))
    print("VELOCITY SAMPLES WITHIN VALID RANGE")
    frame = pd.DataFrame(velocity, columns=["V_X", "V_Y", "V_Z"])
    frame["Time_UTC"] = time
    frame["DQF"] = dqf
    frame["QF_V"] = qf_v
    print(frame.loc[physical].head(15).to_string(index=False))
    print("Good quality and valid range:", (physical & (dqf == 0) & (qf_v == 0)).sum())
    print("Caution quality and valid range:", (physical & (dqf == 0) & np.isin(qf_v, [2, 130])).sum())
print("Diagnosis completed.")