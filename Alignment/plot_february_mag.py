from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
folder = Path(__file__).resolve().parent
imap = pd.read_csv(folder / "february_imap_mag.csv")
wind = pd.read_csv(folder / "february_wind_mag.csv")
imap["Time_UTC"] = pd.to_datetime(imap["Time_UTC"], utc=True)
wind["Time_UTC"] = pd.to_datetime(wind["Time_UTC"], utc=True)
alignment = pd.Timestamp("2026-02-02 23:00:00", tz="UTC")
plt.figure(figsize=(15, 7))
plt.scatter(imap["Time_UTC"], imap["Magnitude"], s=1, color="royalblue", alpha=0.5, label="IMAP MAG (0.5 s)")
plt.scatter(wind["Time_UTC"], wind["Magnitude"], s=1, color="darkorange", alpha=0.5, label="Wind MFI (3 s)")
plt.axvline(alignment, color="red", linestyle="--", label="Optimal Y-axis alignment")
plt.xlabel("Time (UTC)")
plt.ylabel("Magnetic Field Magnitude (nT)")
plt.title("IMAP and Wind Magnetic Field Magnitude - February 2-3, 2026")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(folder / "february_mag_comparison.png", dpi=300)
plt.show()