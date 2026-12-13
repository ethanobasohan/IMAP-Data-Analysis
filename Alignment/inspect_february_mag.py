from pathlib import Path
from cdflib import CDF
folder = Path(__file__).resolve().parent
for pattern in ["imap_mag*20260202*.cdf", "wi_h0_mfi*20260202*.cdf"]:
    for path in folder.glob(pattern):
        cdf = CDF(path)
        info = cdf.cdf_info()
        print(f"FILE: {path.name}")
        for variable in info.rVariables + info.zVariables:
            attrs = cdf.varattsget(variable)
            print(f"Variable: {variable}")
            for key in ["CATDESC", "FIELDNAM", "UNITS", "COORDINATE_SYSTEM", "FILLVAL", "DEPEND_0"]:
                if key in attrs:
                    print(f"  {key}: {attrs[key]}")
        print()