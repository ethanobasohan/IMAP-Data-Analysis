from pathlib import Path
from cdflib import CDF
import numpy as np
folder = Path(__file__).resolve().parent
for date in ["20260202", "20260203"]:
    path = next(folder.glob(f"wi_pm_3dp_{date}*.cdf"))
    cdf = CDF(path)
    info = cdf.cdf_info()
    print("=" * 80)
    print("FILE:", path.name)
    for variable in info.zVariables + info.rVariables:
        attrs = cdf.varattsget(variable)
        print("-" * 50)
        print("Variable:", variable)
        print("Dimensions:", cdf.varinq(variable).Dim_Sizes)
        for key in ["CATDESC", "FIELDNAM", "UNITS", "COORDINATE_SYSTEM", "DEPEND_0", "DEPEND_1", "FILLVAL", "VALIDMIN", "VALIDMAX", "VAR_NOTES"]:
            if key in attrs:
                print(f"{key}: {attrs[key]}")
        if any(term in variable.lower() for term in ["quality", "flag", "qf"]):
            values, counts = np.unique(cdf.varget(variable), return_counts=True)
            print("Flag distribution:", dict(zip(values.tolist(), counts.tolist())))
print("Inspection completed.")