import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
folder = Path(__file__).resolve().parent
angles = pd.read_csv(folder / "earth_mars_angles_2026.csv", parse_dates=["Date_TDB"])
distance = pd.read_csv(folder / "earth_mars_distance_2026.csv", parse_dates=["Date_TDB"])
assert angles["Date_TDB"].equals(distance["Date_TDB"]), "Timestamps do not match."
fig, ax1 = plt.subplots(figsize=(12, 6))
ax2 = ax1.twinx()
line1 = ax1.plot(angles["Date_TDB"], angles["Angular_Separation"], color="royalblue", linewidth=2, label="Angular Separation")
line2 = ax2.plot(distance["Date_TDB"], distance["Distance_AU"], color="darkorange", linewidth=2, label="Physical Separation")
ax1.set_xlabel("Date (TDB)")
ax1.set_ylabel("Angular Separation (degrees)", color="royalblue")
ax2.set_ylabel("Physical Separation (AU)", color="darkorange")
ax1.tick_params(axis="y", labelcolor="royalblue")
ax2.tick_params(axis="y", labelcolor="darkorange")
ax1.set_ylim(0, 180)
ax2.set_ylim(0, 2.6)
ax1.grid(alpha=0.25)
ax1.legend(handles=line1 + line2, loc="upper right")
plt.title("Earth-Mars Angular and Physical Separation in 2026")
fig.tight_layout()
plt.savefig(folder / "earth_mars_comparison_2026.png", dpi=300)
plt.show()