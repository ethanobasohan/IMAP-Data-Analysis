from pathlib import Path
from cdflib import CDF

folder = Path(__file__).parent
files = sorted(folder.glob("imap_codice*.cdf"))

output = folder / "imap_codice_inventory.txt"

with open(output, "w", encoding="utf-8") as report:

    def log(message):
        print(message)
        report.write(str(message) + "\n")

    for file in files:

        log("\n" + "=" * 70)
        log(file.name)
        log("=" * 70)

        cdf = CDF(file)
        info = cdf.cdf_info()

        variables = info.rVariables + info.zVariables

        log(f"Total variables: {len(variables)}")

        for variable in variables:

            log(f"\nVariable: {variable}")

            data = cdf.varget(variable)
            attrs = cdf.varattsget(variable)

            log(f"Shape: {getattr(data, 'shape', None)}")

            for key in [
                "CATDESC",
                "FIELDNAM",
                "VAR_TYPE",
                "UNITS",
                "FILLVAL",
                "VALIDMIN",
                "VALIDMAX",
                "DEPEND_0",
                "DEPEND_1",
                "DEPEND_2",
                "DEPEND_3",
                "VAR_NOTES"
            ]:
                if key in attrs:
                    log(f"{key}: {attrs[key]}")

print("\nInventory complete.")
