
from pathlib import Path
import numpy as np
import cdflib

folder = Path(__file__).parent

datasets = {
    "Heliocentric position":
        "imap_helio1hr_position_20250925_v01.cdf",

    "Spacecraft orbit":
        "imap_or_ssc_20260101_v01.cdf"
}

start = np.datetime64("2026-07-31T00:00:00")
stop = np.datetime64("2026-08-01T00:00:00")

for label, filename in datasets.items():

    cdf = cdflib.CDF(str(folder / filename))

    print("\n" + "=" * 60)
    print(label.upper())
    print("=" * 60)

    print("\nGLOBAL METADATA")

    for key, value in cdf.globalattsget().items():
        print(f"{key}: {value}")

    info = cdf.cdf_info()
    variables = info.zVariables + info.rVariables

    print("\nAvailable variables:")
    print(variables)

    time = cdflib.cdfepoch.to_datetime(
        cdf.varget("Epoch")
    )

    selected = (time >= start) & (time < stop)

    print("\nRecords within July 31:", selected.sum())

    for name in variables:

        if name.lower() == "epoch":
            continue

        print("\nVariable:", name)

        metadata = cdf.varattsget(name)

        for key in [
            "CATDESC",
            "FIELDNAM",
            "UNITS",
            "FILLVAL",
            "VALIDMIN",
            "VALIDMAX",
            "VAR_NOTES",
            "DEPEND_0"
        ]:

            if key in metadata:
                print(f"{key}: {metadata[key]}")

        inquiry = cdf.varinq(name)

        if not inquiry.Rec_Vary:
            continue

        values = np.asarray(cdf.varget(name))

        if values.ndim == 0:
            continue

        if values.shape[0] != len(time):
            continue

        if not np.issubdtype(values.dtype, np.number):
            continue

        values = values[selected]

        valid = np.isfinite(values)

        if "FILLVAL" in metadata:
            valid &= values != metadata["FILLVAL"]

        if "VALIDMIN" in metadata:
            valid &= values >= metadata["VALIDMIN"]

        if "VALIDMAX" in metadata:
            valid &= values <= metadata["VALIDMAX"]

        print("Total entries:", values.size)
        print("Valid entries:", valid.sum())
        print("Invalid entries:", (~valid).sum())

print("\nSpacecraft position quality review complete.")
