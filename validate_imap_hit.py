from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd

folder = Path(__file__).parent
files = sorted(folder.glob("imap_hit*.cdf"))

start = pd.Timestamp("2026-07-31")
stop = pd.Timestamp("2026-08-01")

for file in files:

    print("\n" + "=" * 70)
    print(file.name)
    print("=" * 70)

    cdf = CDF(file)
    info = cdf.cdf_info()
    variables = info.rVariables + info.zVariables

    time = pd.DatetimeIndex(
        cdfepoch.to_datetime(cdf.varget("epoch"))
    )

    mask = (time >= start) & (time < stop)
    selected = time[mask]

    print("Total records:", len(time))
    print("Records within July 31:", len(selected))
    print("Invalid timestamps:", time.isna().sum())
    print("Duplicate timestamps:", selected.duplicated().sum())

    if len(selected) > 0:
        print("First timestamp:", selected.min())
        print("Last timestamp:", selected.max())

    if len(selected) > 1:
        cadence = np.diff(selected.sort_values().asi8) / 1e9
        print("Median cadence (seconds):", np.median(cadence))

    for variable in ["dynamic_threshold_state", "hit_flags"]:

        if variable not in variables:
            continue

        values = cdf.varget(variable)[mask]
        attrs = cdf.varattsget(variable)

        print(f"\nVariable: {variable}")
        print("Shape:", values.shape)

        unique, counts = np.unique(values, return_counts=True)

        for value, count in zip(unique, counts):
            print(f"Value {value}: {count} records")

        if "FILLVAL" in attrs:
            print("Fill values:",
                  np.sum(values == attrs["FILLVAL"]))

        if variable == "hit_flags":
            print("Zero flags:", np.sum(values == 0))
            print("Nonzero flags:", np.sum(values != 0))

            print("\nFlag documentation:")
            print(attrs.get("VAR_NOTES", "Not provided"))

print("\nHIT validation complete.")
