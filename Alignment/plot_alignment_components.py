from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "spacecraft_alignment.csv")
data["Time_UTC"] = pd.to_datetime(data["Time_UTC"], utc=True)

components = [
    ("Delta_X", "X", "royalblue"),
    ("Delta_Y", "Y", "darkorange"),
    ("Delta_Z", "Z", "green")
]

for column, axis, color in components:
    plt.figure(figsize=(14, 6))
    plt.scatter(data["Time_UTC"], data[column], s=12, color=color, label=f"Delta {axis}")
    plt.axhline(0, color="black", linestyle="--", label="Zero separation")
    index = data[column].abs().idxmin()
    row = data.loc[index]
    plt.scatter(row["Time_UTC"], row[column], color="red", s=100, label=f"Minimum absolute {axis} separation", zorder=5)
    plt.xlabel("Date (UTC)")
    plt.ylabel(f"Delta {axis} (km)")
    plt.title(f"IMAP and Wind {axis}-Axis Separation Over Time")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / f"spacecraft_delta_{axis.lower()}_over_time.png", dpi=300)
    print(f"MINIMUM ABSOLUTE {axis} SEPARATION")
    print(f"Time: {row['Time_UTC']}")
    print(f"Delta {axis}: {row[column]:.2f} km")
    plt.show()
    plt.close()
