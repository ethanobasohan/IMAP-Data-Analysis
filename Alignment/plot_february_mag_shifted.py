from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
folder = Path(__file__).resolve().parent
imap = pd.read_csv(folder / "february_imap_mag.csv")
wind = pd.read_csv(folder / "february_wind_mag.csv")
imap["Time_UTC"] = pd.to_datetime(imap["Time_UTC"], utc=True)
wind["Time_UTC"] = pd.to_datetime(wind["Time_UTC"], utc=True)
periods = [
    ("Full Observation", "2026-02-02 00:00:00", "2026-02-04 00:00:00", 2115, "full"),
    ("Optimal Alignment", "2026-02-02 20:00:00", "2026-02-03 02:00:00", 1542, "alignment"),
    ("Magnetic Disturbance", "2026-02-03 17:00:00", "2026-02-03 21:00:00", 2184, "disturbance")
]
for title, start, end, lag, name in periods:
    start = pd.Timestamp(start, tz="UTC")
    end = pd.Timestamp(end, tz="UTC")
    delay = pd.Timedelta(seconds=lag)
    imap_subset = imap[imap["Time_UTC"].between(start, end)]
    wind_subset = wind[wind["Time_UTC"].between(start, end)].copy()
    wind_subset["Shifted_Time"] = wind_subset["Time_UTC"] - delay
    common_start = max(imap_subset["Time_UTC"].min(), wind_subset["Shifted_Time"].min())
    common_end = min(imap_subset["Time_UTC"].max(), wind_subset["Shifted_Time"].max())
    imap_subset = imap_subset[imap_subset["Time_UTC"].between(common_start, common_end)]
    wind_subset = wind_subset[wind_subset["Shifted_Time"].between(common_start, common_end)]
    plt.figure(figsize=(15, 7))
    plt.scatter(imap_subset["Time_UTC"], imap_subset["Magnitude"], s=1, color="royalblue", alpha=0.5, label="IMAP MAG (0.5 s)")
    plt.scatter(wind_subset["Shifted_Time"], wind_subset["Magnitude"], s=1, color="darkorange", alpha=0.5, label=f"Wind MFI shifted backward {lag / 60:.2f} min")
    plt.xlim(common_start, common_end)
    plt.xlabel("Adjusted Time (UTC)")
    plt.ylabel("Magnetic Field Magnitude (nT)")
    plt.title(f"IMAP and Wind Time-Shifted Magnetic Field - {title}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / f"february_mag_shifted_{name}.png", dpi=300)
    print(f"Saved: february_mag_shifted_{name}.png")
    plt.show()
print("Time-shifted plots completed.")