from pathlib import Path
from cdflib import CDF
import numpy as np
folder = Path(__file__).resolve().parent
path = next(folder.glob("wi_k0_swe_20260202*.cdf"))
cdf = CDF(path)
for variable in ["DQF", "QF_V", "V_GSE"]:
    print("=" * 70)
    print("VARIABLE:", variable)
    for key, value in cdf.varattsget(variable).items():
        print(f"{key}: {value}")
print("QUALITY FLAG BIT BREAKDOWN")
for flag in [35, 67, 4098, 4102, 14338, 14342, 14466]:
    bits = [bit for bit in range(32) if flag & (1 << bit)]
    print(f"Flag: {flag} | Binary: {flag:016b} | Active bits: {bits}")
print("Inspection completed.")