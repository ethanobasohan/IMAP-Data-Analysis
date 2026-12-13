from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "spacecraft_alignment.csv")
data["Time_UTC"] = pd.to_datetime(data["Time_UTC"], utc=True)

plt.figure(figsize=(14, 6))
plt.scatter(data["Time_UTC"], data["Alignment_Angle"], s=12, color="royalblue", label="Alignment angle")

# Highlight candidate positions
candidates = [
    (data["Alignment_Angle"].idxmin(), "Best longitudinal", "green"),
    (data["Alignment_Angle"].idxmax(), "Best transverse", "red"),
    (data["Total_Separation"].idxmin(), "Closest overall", "purple")
]

for index, label, color in candidates:
    row = data.loc[index]
    plt.scatter(row["Time_UTC"], row["Alignment_Angle"], color=color, s=100, label=label, zorder=5)

plt.axhline(0, color="green", linestyle="--", alpha=0.5)
plt.axhline(90, color="red", linestyle="--", alpha=0.5)
plt.xlabel("Date (UTC)")
plt.ylabel("Alignment Angle (degrees)")
plt.title("IMAP and Wind Spacecraft Alignment Over Time")
plt.ylim(-5, 95)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(folder / "spacecraft_alignment_over_time.png", dpi=300)
plt.show()
