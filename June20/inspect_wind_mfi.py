from pathlib import Path
import cdflib
import numpy as np
folder = Path(__file__).resolve().parent
files = ["wi_h0_mfi_20260620_v04.cdf", "wi_h3-rtn_mfi_20260620_v04.cdf"]
for filename in files:
    cdf = cdflib.CDF(str(folder / filename))
    info = cdf.cdf_info()
    print("FILE:", filename)
    for var in info.zVariables + info.rVariables:
        data = np.asarray(cdf.varget(var))
        attrs = cdf.varattsget(var)
        print("Variable:", var)
        print("Shape:", data.shape)
        print("Data type:", data.dtype)
        print("Units:", attrs.get("UNITS", "Not specified"))
        print("Description:", attrs.get("CATDESC", "Not specified"))
        print("Time dependency:", attrs.get("DEPEND_0", "None"))
        print("Fill value:", attrs.get("FILLVAL", "Not specified"))
        print("Valid minimum:", attrs.get("VALIDMIN", "Not specified"))
        print("Valid maximum:", attrs.get("VALIDMAX", "Not specified"))
        if "flag" in var.lower() or "quality" in var.lower():
            values, counts = np.unique(data, return_counts=True)
            print("Flag distribution:", dict(zip(values.tolist(), counts.tolist())))