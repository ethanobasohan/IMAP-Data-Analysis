import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from io import StringIO
folder = Path(__file__).resolve().parent
def load_horizons(filename):
    text = (folder / filename).read_text()
    data = text.split("$$SOE")[1].split("$$EOE")[0].strip()
    df = pd.read_csv(StringIO(data), header=None, usecols=[0, 1, 2, 3, 4], names=["JD", "Date", "X", "Y", "Z"], skipinitialspace=True)
    df["Date"] = pd.to_datetime(df["Date"].str.replace("A.D. ", "", regex=False).str.strip(), format="%Y-%b-%d %H:%M:%S.%f")
    return df
earth = load_horizons("earth_2026.txt")
mars = load_horizons("mars_2026.txt")
assert earth["JD"].equals(mars["JD"]), "Planetary timestamps do not match."
delta_x = mars["X"] - earth["X"]
delta_y = mars["Y"] - earth["Y"]
delta_z = mars["Z"] - earth["Z"]
distance_au = np.sqrt(delta_x**2 + delta_y**2 + delta_z**2)
distance_km = distance_au * 149597870.7
results = pd.DataFrame({"Date_TDB": earth["Date"], "Delta_X_AU": delta_x, "Delta_Y_AU": delta_y, "Delta_Z_AU": delta_z, "Distance_AU": distance_au, "Distance_KM": distance_km})
results.to_csv(folder / "earth_mars_distance_2026.csv", index=False)
print("Minimum sampled separation:")
print(results.loc[results["Distance_AU"].idxmin()])
print("Maximum sampled separation:")
print(results.loc[results["Distance_AU"].idxmax()])
plt.figure(figsize=(12, 6))
plt.plot(results["Date_TDB"], distance_au, color="royalblue", linewidth=2)
plt.xlabel("Date (TDB)")
plt.ylabel("Earth-Mars Separation (AU)")
plt.title("Earth-Mars Physical Separation in 2026")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(folder / "earth_mars_distance_2026.png", dpi=300)
plt.show()