import cdflib
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent

datasets = {
    "wi_h5_swe_20260731_v01.cdf": [
        "N_elec", "NcElec",
        "U_eGSE", "UceGSE",
        "T_elec", "TcElec",
        "Te_pal", "Te_per",
        "TecPal", "TecPer",
        "Te_ani", "TecAni"
    ],
    "wi_em_3dp_20260731_v01.cdf": [
        "E_DENS", "E_VELS", "E_TEMP",
        "GAP", "VALID"
    ],
    "wi_k0_3dp_20260731_v01.cdf": [
        "elect_density", "elect_vel",
        "elect_temp", "elect_flux",
        "DQ_Flag", "PG_Flag",
        "sc_position"
    ]
}

for filename, variables in datasets.items():

    print("\n" + "=" * 70)
    print("DATASET:", filename)
    print("=" * 70)

    cdf = cdflib.CDF(str(BASE / filename))

    epoch = cdf.varget("Epoch")
    times = pd.to_datetime(
        cdflib.cdfepoch.to_datetime(epoch),
        utc=True
    )

    start = pd.Timestamp("2026-07-31", tz="UTC")
    stop = pd.Timestamp("2026-08-01", tz="UTC")

    day_mask = (times >= start) & (times < stop)

    print("\nTIME VALIDATION")
    print("Total records:", len(times))
    print("First timestamp:", times.min())
    print("Last timestamp:", times.max())
    print("Records within requested day:", day_mask.sum())
    print("Duplicate timestamps:", times.duplicated().sum())

    intervals = times.to_series().diff().dt.total_seconds()
    positive = intervals[intervals > 0]

    print("Median cadence (seconds):", positive.median())
    print("Maximum interval (seconds):", positive.max())

    for variable in variables:

        raw = np.asarray(cdf.varget(variable))
        data = raw.astype(float)
        attrs = cdf.varattsget(variable)

        print("\nVariable:", variable)
        print("Shape:", data.shape)
        print("Units:", attrs.get("UNITS", "Unspecified"))

        if variable in ["GAP", "VALID", "DQ_Flag", "PG_Flag"]:

            values, counts = np.unique(
                raw[day_mask], return_counts=True
            )

            print("Flag distribution:")
            for value, count in zip(values, counts):
                print(value, ":", count)

            continue

        data = data[day_mask]

        invalid = ~np.isfinite(data)

        fill = attrs.get("FILLVAL")

        if fill is not None:
            invalid |= data == fill

        # Screen extreme sentinel-like values.
        invalid |= np.abs(data) >= 1e30

        data[invalid] = np.nan

        print("Missing elements:", invalid.sum())

        range_bad = np.zeros(data.shape, dtype=bool)

        if "VALIDMIN" in attrs:
            range_bad |= data < attrs["VALIDMIN"]

        if "VALIDMAX" in attrs:
            range_bad |= data > attrs["VALIDMAX"]

        print("Outside metadata range:", range_bad.sum())

        usable = data.copy()
        usable[range_bad] = np.nan

        print("Usable elements:", np.isfinite(usable).sum())

        if np.isfinite(usable).any():

            print("Minimum:", np.nanmin(usable, axis=0))
            print("Maximum:", np.nanmax(usable, axis=0))
            print("Mean:", np.nanmean(usable, axis=0))
            print("Median:", np.nanmedian(usable, axis=0))
            print("Std:", np.nanstd(usable, axis=0))

    if filename.startswith("wi_h5_swe"):

        full = np.asarray(cdf.varget("N_elec"), dtype=float)
        core = np.asarray(cdf.varget("NcElec"), dtype=float)

        valid = (
            day_mask
            & np.isfinite(full)
            & np.isfinite(core)
            & (full >= 0.1)
            & (full <= 100)
            & (core >= 0.1)
            & (core <= 100)
        )

        print("\nCORE DENSITY CONSISTENCY")
        print("Usable pairs:", valid.sum())
        print("Core exceeds full density:",
              np.sum(valid & (core > full)))

print("\nWIND ELECTRON VALIDATION COMPLETE")