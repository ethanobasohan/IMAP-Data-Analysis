
from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd

folder = Path(__file__).parent

files = sorted(
    list(folder.glob("imap_swapi_*.cdf")) +
    list(folder.glob("imap_swe_*.cdf"))
)

for file in files:
    cdf = CDF(file)

    print("\n" + "=" * 70)
    print(file.name)
    print("=" * 70)

    # Inspect timestamps
    epoch = cdf.varget("epoch")
    time = pd.DatetimeIndex(
        cdfepoch.to_datetime(epoch)
    )

    intervals = time.to_series().diff().dt.total_seconds()

    print("Total records:", len(time))
    print("First timestamp:", time.min())
    print("Last timestamp:", time.max())
    print("Duplicate timestamps:", time.duplicated().sum())
    print("Invalid timestamps:", time.isna().sum())
    print("Median cadence (s):", intervals.median())
    print("Minimum interval (s):", intervals.min())
    print("Maximum interval (s):", intervals.max())

    # Locate quality flag variables
    info = cdf.cdf_info()
    variables = info.rVariables + info.zVariables

    quality_variables = [
        v for v in variables
        if "flag" in v.lower()
        or v.lower() == "data_quality"
    ]

    if not quality_variables:
        print("\nNo dedicated quality flag found.")

    for variable in quality_variables:
        flags = np.asarray(cdf.varget(variable))
        attributes = cdf.varattsget(variable)
        fill = attributes.get("FILLVAL")

        missing = np.zeros(flags.shape, dtype=bool)

        if fill is not None:
            missing = flags == fill

        zero = (flags == 0) & ~missing
        nonzero = (flags != 0) & ~missing

        print("\nQuality variable:", variable)
        print("Array shape:", flags.shape)
        print("Total flag entries:", flags.size)
        print("Zero flags:", np.sum(zero))
        print("Nonzero flags:", np.sum(nonzero))
        print("Fill values:", np.sum(missing))

        values, counts = np.unique(
            flags, return_counts=True
        )

        print("Flag distribution:")

        for value, count in zip(values, counts):
            print(f"  Flag {value}: {count}")

print("\nValidation complete.")