
from pathlib import Path
from cdflib import CDF

folder = Path(__file__).parent

files = sorted(
    list(folder.glob("imap_swapi_*.cdf")) +
    list(folder.glob("imap_swe_*.cdf"))
)

report = []

for file in files:
    cdf = CDF(file)
    info = cdf.cdf_info()

    report.append("\n" + "=" * 80)
    report.append(f"FILE: {file.name}")
    report.append("=" * 80)

    variables = info.rVariables + info.zVariables

    report.append(f"Total variables: {len(variables)}")

    for variable in variables:
        details = cdf.varinq(variable)
        attributes = cdf.varattsget(variable)

        report.append(f"\nVariable: {variable}")
        report.append(
            f"  Data type: {details.Data_Type_Description}"
        )
        report.append(
            f"  Dimensions: {details.Dim_Sizes}"
        )
        report.append(
            f"  Record varying: {details.Rec_Vary}"
        )
        report.append(
            f"  Last record index: {details.Last_Rec}"
        )

        for key in [
            "CATDESC",
            "UNITS",
            "VAR_TYPE",
            "DEPEND_0",
            "DEPEND_1",
            "DEPEND_2",
            "DEPEND_3",
            "FILLVAL",
            "VALIDMIN",
            "VALIDMAX",
            "VAR_NOTES"
        ]:
            if key in attributes:
                report.append(
                    f"  {key}: {attributes[key]}"
                )

    print(f"Inspected: {file.name}")

output = folder / "imap_particle_inventory.txt"

output.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print(f"\nTotal files inspected: {len(files)}")
print(f"Report saved to: {output}")