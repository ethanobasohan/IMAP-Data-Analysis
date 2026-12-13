
from pathlib import Path
import cdflib

folder = Path(__file__).parent

cdf = cdflib.CDF(str(
    folder /
    "imap_codice_l3a_lo-partial-densities_20260731_v001.0003.cdf"
))

print("CoDICE PARTIAL DENSITY QUALITY REVIEW")
print("=" * 60)

print("\nGLOBAL METADATA")

for key, value in cdf.globalattsget().items():
    print(f"{key}: {value}")

info = cdf.cdf_info()

variables = info.zVariables + info.rVariables

for name in variables:

    if any(term in name.lower() for term in [
        "hplus",
        "heplusplus",
        "density",
        "quality",
        "flag"
    ]):

        print("\n" + "=" * 60)
        print("Variable:", name)

        metadata = cdf.varattsget(name)

        for key, value in metadata.items():
            print(f"{key}: {value}")

print("\nCoDICE metadata review complete.")
