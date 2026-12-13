from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np
for file in sorted(Path(".").glob("wi_*mfi_20260731_*.cdf")):
    cdf = CDF(str(file))
    info = cdf.cdf_info()
    print("\n" + "=" * 70)
    print(file.name)
    for name in info.zVariables + info.rVariables:
        attrs = cdf.varattsget(name)
        desc = str(attrs.get("CATDESC", "")).lower()
        if "magnetic field magnitude" not in desc and "magnetic field vector" not in desc:
            continue
        dependency = attrs.get("DEPEND_0")
        if not dependency:
            continue
        data = np.asarray(cdf.varget(name), dtype=float)
        times = cdfepoch.to_datetime(cdf.varget(dependency))
        valid = np.isfinite(data) & (np.abs(data) < 1e30)
        if "FILLVAL" in attrs:
            valid &= data != attrs["FILLVAL"]
        if "VALIDMIN" in attrs:
            valid &= data >= attrs["VALIDMIN"]
        if "VALIDMAX" in attrs:
            valid &= data <= attrs["VALIDMAX"]
        rows = valid if data.ndim == 1 else valid.all(axis=1)
        rows &= times >= np.datetime64("2026-07-31")
        rows &= times < np.datetime64("2026-08-01")
        clean = data[rows]
        clean_times = times[rows]
        print("\nVariable:", name)
        print("Description:", attrs.get("CATDESC"))
        print("Units:", attrs.get("UNITS"))
        print("Total records:", len(data))
        print("Usable records:", len(clean))
        print("Excluded records:", len(data) - len(clean))
        if len(clean):
            print("First valid timestamp:", clean_times.min())
            print("Last valid timestamp:", clean_times.max())
            print("Minimum:", np.min(clean, axis=0))
            print("Maximum:", np.max(clean, axis=0))
            print("Mean:", np.mean(clean, axis=0))
            print("Standard deviation:", np.std(clean, axis=0))
            print("Duplicate timestamps:", len(clean_times) - len(np.unique(clean_times)))
            if len(clean_times) > 1:
                gaps = np.diff(clean_times) / np.timedelta64(1, "s")
                print("Median interval (s):", np.median(gaps))
                print("Maximum gap (s):", np.max(gaps))
print("\nVALIDATION COMPLETE")