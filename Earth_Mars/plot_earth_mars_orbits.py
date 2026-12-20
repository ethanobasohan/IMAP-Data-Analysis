import pandas as pd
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
print("Earth records:", len(earth))
print("Mars records:", len(mars))
plt.figure(figsize=(10, 10))
plt.plot(earth["X"], earth["Y"], color="royalblue", linewidth=2, label="Earth")
plt.plot(mars["X"], mars["Y"], color="darkorange", linewidth=2, label="Mars")
plt.scatter(0, 0, color="gold", edgecolors="black", s=150, label="Sun", zorder=5)
for planet, color in [(earth, "royalblue"), (mars, "darkorange")]:
    for month in [1, 4, 7, 10]:
        point = planet[(planet["Date"].dt.month == month) & (planet["Date"].dt.day == 1) & (planet["Date"].dt.year == 2026)].iloc[0]
        plt.scatter(point["X"], point["Y"], color=color, s=35)
        plt.annotate(point["Date"].strftime("%b %d"), (point["X"], point["Y"]), xytext=(7, 7), textcoords="offset points", fontsize=9, color=color)
plt.axhline(0, color="gray", linewidth=0.6)
plt.axvline(0, color="gray", linewidth=0.6)
plt.xlabel("Heliocentric X (AU)")
plt.ylabel("Heliocentric Y (AU)")
plt.title("Earth and Mars Heliocentric Orbital Trajectories in 2026")
plt.axis("equal")
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()
plt.savefig(folder / "earth_mars_orbits_2026.png", dpi=300)
plt.show()