from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
folder = Path(__file__).resolve().parent
imap = pd.read_csv(folder / "february_imap_mag.csv")
wind = pd.read_csv(folder / "february_wind_mag.csv")
imap["Time_UTC"] = pd.to_datetime(imap["Time_UTC"], utc=True)
wind["Time_UTC"] = pd.to_datetime(wind["Time_UTC"], utc=True)
alignment = pd.Timestamp("2026-02-02 23:00:00", tz="UTC")
periods = [
    ("2026-02-02 20:00:00", "2026-02-03 02:00:00", "Optimal Y-Axis Alignment", "february_mag_alignment_zoom.png"),
    ("2026-02-03 17:00:00", "2026-02-03 21:00:00", "Magnetic Field Disturbances", "february_mag_disturbance_zoom.png")
]
for start, end, title, filename in periods:
    start = pd.Timestamp(start, tz="UTC")
    end = pd.Timestamp(end, tz="UTC")
    imap_subset = imap[imap["Time_UTC"].between(start, end)]
    wind_subset = wind[wind["Time_UTC"].between(start, end)]
    plt.figure(figsize=(15, 7))
    plt.scatter(imap_subset["Time_UTC"], imap_subset["Magnitude"], s=2, color="royalblue", alpha=0.5, label="IMAP MAG (0.5 s)")
    plt.scatter(wind_subset["Time_UTC"], wind_subset["Magnitude"], s=2, color="darkorange", alpha=0.5, label="Wind MFI (3 s)")
    if start <= alignment <= end:
        plt.axvline(alignment, color="red", linestyle="--", label="Optimal Y-axis alignment")
    plt.xlim(start, end)
    plt.xlabel("Time (UTC)")
    plt.ylabel("Magnetic Field Magnitude (nT)")
    plt.title(f"IMAP and Wind - {title}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / filename, dpi=300)
    print(f"Saved: {filename}")
    plt.show()