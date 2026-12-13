from pathlib import Path
from cdflib import CDF
folder = Path(__file__).resolve().parent
files = sorted(folder.glob("imap_swapi_l2_sci_202602*.cdf")) + sorted(folder.glob("wi_k0_swe_202602*.cdf"))
for path in files:
    cdf = CDF(path)
    print("=" * 80)
    print("FILE:", path.name)
    info = cdf.cdf_info()
    for variable in info.zVariables + info.rVariables:
        attrs = cdf.varattsget(variable)
        details = cdf.varinq(variable)
        print("Variable:", variable)
        print("Dimensions:", details.Dim_Sizes)
        for key in ["CATDESC", "FIELDNAM", "UNITS", "COORDINATE_SYSTEM", "DEPEND_0", "DEPEND_1", "FILLVAL", "VALIDMIN", "VALIDMAX", "VAR_NOTES"]:
            if key in attrs:
                print(f"  {key}: {attrs[key]}")
print("Inspection completed.")