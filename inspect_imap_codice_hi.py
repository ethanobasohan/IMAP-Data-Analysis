
from pathlib import Path
from cdflib import CDF

folder = Path(__file__).parent

file = folder / (
    "imap_codice_l2_hi-omni"
    "_20260731_v001.0003.cdf"
)

cdf = CDF(file)
info = cdf.cdf_info()

variables = info.rVariables + info.zVariables

print("File:", file.name)
print("Total variables:", len(variables))

for variable in variables:

    data = cdf.varget(variable)
    attrs = cdf.varattsget(variable)

    print("\nVariable:", variable)
    print("Shape:", getattr(data, "shape", None))

    for key in [
        "CATDESC",
        "VAR_TYPE",
        "UNITS",
        "FILLVAL",
        "VALIDMIN",
        "VALIDMAX",
        "DEPEND_0",
        "DEPEND_1",
        "DEPEND_2",
        "VAR_NOTES"
    ]:
        if key in attrs:
            print(f"{key}: {attrs[key]}")

print("\nHI-OMNI inspection complete.")