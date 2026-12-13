import cdflib
import numpy as np
from pathlib import Path

datasets = {
    "wi_h1_swe_20260731_v01.cdf": [
        "fit_flag",
        "Proton_V_nonlin",
        "Proton_V_moment",
        "Proton_Np_nonlin",
        "Proton_Np_moment",
        "Proton_W_nonlin",
        "Proton_W_moment"
    ],
    "wi_k0_swe_20260731_v01.cdf": [
        "DQF",
        "QF_V",
        "QF_Vth",
        "QF_Np",
        "V_GSE",
        "Np",
        "THERMAL_SPD"
    ],
    "wi_pm_3dp_20260731_v05.cdf": [
        "VALID",
        "GAP",
        "P_VELS",
        "P_DENS",
        "P_TEMP"
    ]
}

quality_flags = {
    "fit_flag", "DQF", "QF_V",
    "QF_Vth", "QF_Np", "VALID", "GAP"
}

start = np.datetime64("2026-07-31T00:00:00")
stop = np.datetime64("2026-08-01T00:00:00")

for filename, variables in datasets.items():

    print("\n" + "=" * 70)
    print(f"DATASET: {filename}")
    print("=" * 70)

    cdf = cdflib.CDF(str(Path(filename)))

    # Inspect timestamps
    epoch = cdf.varget("Epoch")
    times = cdflib.cdfepoch.to_datetime(epoch)

    print("Epoch shape:", np.shape(epoch))
    print("Time shape:", np.shape(times))

    times = np.asarray(times).reshape(-1)
    times = times[~np.isnat(times)]
    times = np.sort(times)

    if len(times) > 0:

        print("First timestamp:", times[0])
        print("Last timestamp:", times[-1])
        print("Total timestamps:", len(times))

        inside = (times >= start) & (times < stop)

        print("Timestamps within target day:",
              np.sum(inside))

        differences = (
            np.diff(times) / np.timedelta64(1, "s")
        )

        positive = differences[differences > 0]

        print("Duplicate timestamps:",
              np.sum(differences == 0))

        if len(positive) > 0:

            cadence = np.median(positive)

            print("Median cadence (seconds):", cadence)
            print("Largest gap (seconds):",
                  np.max(positive))

            print("Gaps above 3x median cadence:",
                  np.sum(positive > 3 * cadence))

    # Inspect scientific variables
    for variable in variables:

        print("\nVARIABLE:", variable)

        raw = np.asarray(cdf.varget(variable))
        attrs = cdf.varattsget(variable)

        print("Shape:", raw.shape)
        print("Data type:", raw.dtype)
        print("First five records:", raw[:5])
        print("Attributes:", attrs)

        if variable in quality_flags:

            values, counts = np.unique(
                raw, return_counts=True
            )

            print("Flag distribution:")

            for value, count in zip(values, counts):
                print(f"  {value}: {count}")

            continue

        data = raw.astype(float)

        mask = np.isfinite(data)

        if "FILLVAL" in attrs:
            mask &= data != attrs["FILLVAL"]

        if "VALIDMIN" in attrs:
            mask &= data >= attrs["VALIDMIN"]

        if "VALIDMAX" in attrs:
            mask &= data <= attrs["VALIDMAX"]

        valid = data[mask]

        print("Total values:", data.size)
        print("Values passing available metadata checks:",
              valid.size)
        print("Excluded values:", data.size - valid.size)

        if valid.size > 0:

            print("Minimum:", np.min(valid))
            print("Maximum:", np.max(valid))
            print("Mean:", np.mean(valid))
            print("Median:", np.median(valid))

print("\nWIND DATA INSPECTION COMPLETE")
