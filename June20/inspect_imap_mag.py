from pathlib import Path
import cdflib
import numpy as np
folder = Path(__file__).resolve().parent
files = sorted(folder.glob("imap_mag_l2_norm-rtn_20260620*.cdf"))
if not files:
    raise FileNotFoundError("June 20 IMAP MAG CDF not found.")
cdf = cdflib.CDF(str(files[0]))
info = cdf.cdf_info()
print("FILE:", files[0].name)
print("\nCDF VARIABLES:")
for var in info.zVariables + info.rVariables:
    data = np.asarray(cdf.varget(var))
    attrs = cdf.varattsget(var)
    print("\nVariable:", var)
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
