from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd
folder = Path(__file__).resolve().parent
for date in ["20260202", "20260203"]:
    path = next(folder.glob(f"wi_pm_3dp_{date}*.cdf"))
    cdf = CDF(path)
    print("=" * 80)
    print("FILE:", path.name)
    print("GLOBAL ATTRIBUTES")
    for key, value in cdf.globalattsget().items():
        print(f"{key}: {value}")
    for variable in ["Epoch", "P_VELS", "P_DENS", "P_TEMP", "VALID", "GAP", "VC"]:
        print("-" * 60)
        print("VARIABLE:", variable)
        data = np.asarray(cdf.varget(variable))
        print("Shape:", data.shape)
        print("Data type:", data.dtype)
        print("Attributes:", cdf.varattsget(variable))
        print("First 10 values:", data[:10])
        if variable in ["VALID", "GAP", "VC"]:
            values, counts = np.unique(data, return_counts=True)
            print("Distribution:", dict(zip(values.tolist(), counts.tolist())))
    time = pd.to_datetime(cdfepoch.to_datetime(cdf.varget("Epoch")), utc=True)
    velocity = np.asarray(cdf.varget("P_VELS"), dtype=np.float64)
    print("First timestamp:", time.min())
    print("Last timestamp:", time.max())
    print("Median cadence:", pd.Series(time).diff().dt.total_seconds().median(), "seconds")
    print("Total velocity samples:", len(velocity))
print("Diagnosis completed.")