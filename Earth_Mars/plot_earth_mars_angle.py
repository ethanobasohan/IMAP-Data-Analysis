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
earth_vectors = earth[["X", "Y", "Z"]].to_numpy()
mars_vectors = mars[["X", "Y", "Z"]].to_numpy()
dot_product = np.sum(earth_vectors * mars_vectors, axis=1)
earth_norm = np.linalg.norm(earth_vectors, axis=1)
mars_norm = np.linalg.norm(mars_vectors, axis=1)
cos_angle = dot_product / (earth_norm * mars_norm)
angles = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
results = pd.DataFrame({"Date_TDB": earth["Date"], "Angular_Separation": angles})
results.to_csv(folder / "earth_mars_angles_2026.csv", index=False)
print("Minimum angular separation:")
print(results.loc[results["Angular_Separation"].idxmin()])
print("Maximum angular separation:")
print(results.loc[results["Angular_Separation"].idxmax()])
plt.figure(figsize=(12, 6))
plt.plot(results["Date_TDB"], angles, color="royalblue", linewidth=2)
plt.axhline(0, color="gray", linestyle="--")
plt.axhline(180, color="gray", linestyle="--")
plt.xlabel("Date (TDB)")
plt.ylabel("Angular Separation (degrees)")
plt.title("Earth-Mars Heliocentric Angular Separation in 2026")
plt.ylim(0, 180)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(folder / "earth_mars_angles_2026.png", dpi=300)
plt.show()