
import cdflib
from pathlib import Path

for file in sorted(Path(".").glob("wi_*.cdf")):

    print("\n" + "=" * 70)
    print(f"FILE: {file.name}")
    print("=" * 70)

    cdf = cdflib.CDF(str(file))
    info = cdf.cdf_info()

    for variable in info.rVariables + info.zVariables:

        attributes = cdf.varattsget(variable)
        details = cdf.varinq(variable)

        print(f"\nVariable: {variable}")
        print(f"Description: {attributes.get('CATDESC', 'N/A')}")
        print(f"Units: {attributes.get('UNITS', 'N/A')}")
        print(f"Fill value: {attributes.get('FILLVAL', 'N/A')}")
        print(f"Valid minimum: {attributes.get('VALIDMIN', 'N/A')}")
        print(f"Valid maximum: {attributes.get('VALIDMAX', 'N/A')}")
        print(f"Time dependency: {attributes.get('DEPEND_0', 'N/A')}")
        print(f"Dimensions: {details.Dim_Sizes}")
        print(f"Records: {details.Last_Rec + 1}")