import cdflib
from pathlib import Path

BASE = Path(__file__).resolve().parent

files = [
    "wi_h5_swe_20260731_v01.cdf",
    "wi_em_3dp_20260731_v01.cdf",
    "wi_k0_3dp_20260731_v01.cdf"
]

for filename in files:

    print("\n" + "=" * 70)
    print("DATASET:", filename)
    print("=" * 70)

    cdf = cdflib.CDF(str(BASE / filename))
    info = cdf.cdf_info()

    print("\nGLOBAL ATTRIBUTES:")
    print(cdf.globalattsget())

    for variable in info.rVariables + info.zVariables:

        attrs = cdf.varattsget(variable)
        details = cdf.varinq(variable)

        print("\nVariable:", variable)
        print("Description:", attrs.get("CATDESC", "N/A"))
        print("Units:", attrs.get("UNITS", "N/A"))
        print("Fill value:", attrs.get("FILLVAL", "N/A"))
        print("Valid minimum:", attrs.get("VALIDMIN", "N/A"))
        print("Valid maximum:", attrs.get("VALIDMAX", "N/A"))
        print("Time dependency:", attrs.get("DEPEND_0", "N/A"))
        print("Dimensions:", details.Dim_Sizes)
        print("Records:", details.Last_Rec + 1)
        print("All attributes:", attrs)

        if details.Last_Rec >= 0:
            print("First three records:",
                  cdf.varget(variable, startrec=0,
                             endrec=min(2, details.Last_Rec)))

print("\nWIND ELECTRON INVENTORY COMPLETE")