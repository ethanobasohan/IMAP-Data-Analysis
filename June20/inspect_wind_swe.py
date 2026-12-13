from pathlib import Path
import cdflib
import numpy as np
folder = Path(__file__).resolve().parent
files = [
    "wi_h1_swe_20260620_v01.cdf",
    "wi_h5_swe_20260620_v01.cdf"
]
for filename in files:
    cdf = cdflib.CDF(folder / filename)
    info = cdf.cdf_info()
    print("=" * 80)
    print("FILE:", filename)
    print("GLOBAL ATTRIBUTES:")
    for key, value in cdf.globalattsget().items():
        print(key, ":", value)
    variables = info.zVariables + info.rVariables
    print("VARIABLES:", variables)
    for variable in variables:
        print("-" * 60)
        print("VARIABLE:", variable)
        print("ATTRIBUTES:", cdf.varattsget(variable))
        try:
            data = np.asarray(cdf.varget(variable))
            print("SHAPE:", data.shape)
            print("DATA TYPE:", data.dtype)
            print("FIRST VALUES:", data.flatten()[:10])
        except Exception as error:
            print("ERROR:", error)
