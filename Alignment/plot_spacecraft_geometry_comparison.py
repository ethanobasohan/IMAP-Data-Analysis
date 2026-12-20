import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
base = Path(__file__).resolve().parent
df = pd.read_csv(base / "spacecraft_geometry_verified.csv")
df["Time_UTC"] = pd.to_datetime(df["Time_UTC"])
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(df["Time_UTC"], df["Alignment_Angle"], color="blue", label="Separation vector vs. X-axis")
ax.plot(df["Time_UTC"], df["Earth_Centered_Angle"], color="orange", label="Earth-centered 3D angle")
ax.plot(df["Time_UTC"], df["Earth_Centered_XY_Angle"], color="green", label="Earth-centered XY angle")
selected = df.loc[[df["Alignment_Angle"].idxmin(), df["Alignment_Angle"].idxmax(), df["Total_Separation"].idxmin()]]
for _, row in selected.iterrows():
    ax.axvline(row["Time_UTC"], color="gray", linestyle="--", alpha=0.5)
    ax.scatter(row["Time_UTC"], row["Alignment_Angle"], color="blue", zorder=5)
ax.set_title("IMAP and Wind - Comparison of Geometric Angles")
ax.set_xlabel("Date (UTC)")
ax.set_ylabel("Angle (degrees)")
ax.set_ylim(0, 95)
ax.set_yticks(range(0, 91, 10))
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(base / "spacecraft_geometry_comparison.png", dpi=300, bbox_inches="tight")
plt.close(fig)
