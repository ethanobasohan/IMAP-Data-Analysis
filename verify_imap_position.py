import cdflib
import numpy as np
cdf = cdflib.CDF("imap_or_ssc_20260101_v01.cdf")
info = cdf.cdf_info()
variables = info.zVariables + info.rVariables
print("AVAILABLE VARIABLES:")
for var in variables:
    print(var)
print("\nGSE POSITION METADATA:")
for var in variables:
    if "GSE" in var.upper():
        print(f"\nVariable: {var}")
        print(cdf.varinq(var))
        print(cdf.varattsget(var))
        data = np.asarray(cdf.varget(var))
        print("Shape:", data.shape)
        print("First five records:")
        print(data[:5])
print("\nTIME VARIABLE METADATA:")
for var in variables:
    if "epoch" in var.lower() or "time" in var.lower():
        print(f"\nVariable: {var}")
        print(cdf.varinq(var))
        print(cdf.varattsget(var))
