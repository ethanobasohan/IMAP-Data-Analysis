
from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd

folder = Path(__file__).parent
files = sorted(folder.glob("imap_codice*.cdf"))

start = pd.Timestamp("2026-07-31", tz="UTC")
stop = pd.Timestamp("2026-08-01", tz="UTC")

for file in files:

    print("\n" + "=" * 70)
    print(file.name)
    print("=" * 70)

    cdf = CDF(file)
    info = cdf.cdf_info()

    variables = info.rVariables + info.zVariables

    time = pd.to_datetime(
        cdfepoch.to_datetime(cdf.varget("epoch")),
        utc=True,
        errors="coerce"
    )

    in_range = (time >= start) & (time < stop)

    print("Total records:", len(time))
    print("Records within requested day:", in_range.sum())
    print("Invalid timestamps:", time.isna().sum())
    print("Duplicate timestamps:", time.duplicated().sum())

    valid_time = time[in_range].sort_values()

    if len(valid_time) > 0:

        print("First timestamp:", valid_time[0])
        print("Last timestamp:", valid_time[-1])

        intervals = (
            pd.Series(valid_time)
            .diff()
            .dt.total_seconds()
            .dropna()
        )

        if len(intervals) > 0:
            print("Median cadence (s):", intervals.median())
            print("Minimum interval (s):", intervals.min())
            print("Maximum interval (s):", intervals.max())

    if "data_quality" in variables:

        flags = np.asarray(
            cdf.varget("data_quality")
        )[in_range]

        attrs = cdf.varattsget("data_quality")
        fill = attrs.get("FILLVAL", 255)

        print("\nQuality variable: data_quality")
        print("Total flags:", flags.size)
        print("Good flags (0):", np.sum(flags == 0))
        print("Suspect flags (1):", np.sum(flags == 1))
        print("Fill values:", np.sum(flags == fill))

        print("\nFlag distribution:")

        values, counts = np.unique(
            flags, return_counts=True
        )

        for value, count in zip(values, counts):
            print(f"Flag {value}: {count}")

    else:
        print("\nNo dedicated data_quality variable found.")

print("\nCoDICE validation complete.")
