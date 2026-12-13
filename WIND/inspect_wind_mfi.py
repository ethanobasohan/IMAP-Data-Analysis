from pathlib import Path
from cdflib import CDF, cdfepoch
import numpy as np

files = sorted(Path(".").glob("wi_*mfi_20260731_*.cdf"))

for file in files:

    print("\n" + "=" * 75)
    print(f"DATASET: {file.name}")
    print("=" * 75)

    cdf = CDF(str(file))
    info = cdf.cdf_info()

    print("\nGLOBAL ATTRIBUTES:")
    print(cdf.globalattsget())

    variables = info.zVariables + info.rVariables

    for name in variables:

        print("\n" + "-" * 60)
        print(f"Variable: {name}")

        inquiry = cdf.varinq(name)
        attrs = cdf.varattsget(name)

        print("Description:", attrs.get("CATDESC", "N/A"))
        print("Units:", attrs.get("UNITS", "N/A"))
        print("Fill value:", attrs.get("FILLVAL", "N/A"))
        print("Valid minimum:", attrs.get("VALIDMIN", "N/A"))
        print("Valid maximum:", attrs.get("VALIDMAX", "N/A"))
        print("Time dependency:", attrs.get("DEPEND_0", "N/A"))
        print("Data type:", inquiry.Data_Type_Description)
        print("Records:", inquiry.Last_Rec + 1)
        print("Dimensions:", inquiry.Dim_Sizes)
        print("All attributes:", attrs)

        try:
            data = np.asarray(cdf.varget(name))

            print("Actual shape:", data.shape)
            print("First three records:", data.reshape(1)
                  if data.ndim == 0 else data[:3])

            if inquiry.Data_Type_Description in (
                "CDF_EPOCH",
                "CDF_EPOCH16",
                "CDF_TIME_TT2000"
            ):
                times = cdfepoch.to_datetime(data)

                print("First timestamp:", times.min())
                print("Last timestamp:", times.max())

                if times.size > 1:
                    differences = (
                        np.diff(times.ravel())
                        / np.timedelta64(1, "s")
                    )

                    positive = differences[differences > 0]

                    if positive.size:
                        print("Median cadence (s):",
                              np.median(positive))
                        print("Maximum gap (s):",
                              np.max(positive))

                    print("Repeated adjacent timestamps:",
                          np.sum(differences == 0))

        except Exception as error:
            print("Inspection error:", error)

print("\nMAGNETIC FIELD INVENTORY COMPLETE")
