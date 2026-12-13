from pathlib import Path
import pandas as pd
folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "spacecraft_alignment.csv")
data["Time_UTC"] = pd.to_datetime(data["Time_UTC"], utc=True)
data = data.sort_values("Time_UTC").reset_index(drop=True)
columns = ["Delta_X", "Delta_Y", "Delta_Z"]
for column in columns:
    print(f"{column.upper()} ZERO CROSSINGS")
    for i in range(1, len(data)):
        previous = data.iloc[i - 1]
        current = data.iloc[i]
        a = previous[column]
        b = current[column]
        if a * b < 0 or (b == 0 and a != 0):
            fraction = -a / (b - a)
            time = previous["Time_UTC"] + fraction * (current["Time_UTC"] - previous["Time_UTC"])
            print(f"Estimated crossing: {time}")
            for component in columns:
                value = previous[component] + fraction * (current[component] - previous[component])
                print(f"{component}: {value:.2f} km")
    print()