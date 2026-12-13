from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
folder = Path(__file__).resolve().parent
wind = pd.read_csv(folder / "february_wind_3dp_velocity.csv", parse_dates=["Time_UTC"])
alignment = pd.Timestamp("2026-02-02 23:00:00", tz="UTC")
disturbance_start = pd.Timestamp("2026-02-03 17:00:00", tz="UTC")
disturbance_end = pd.Timestamp("2026-02-03 21:00:00", tz="UTC")
plots = [
    ("V_X", "Solar Wind X Velocity", "Velocity (km/s)", "blue"),
    ("V_Y", "Solar Wind Y Velocity", "Velocity (km/s)", "green"),
    ("V_Z", "Solar Wind Z Velocity", "Velocity (km/s)", "purple"),
    ("Speed", "Solar Wind Bulk Speed", "Speed (km/s)", "darkorange"),
    ("Radial_Deviation", "Solar Wind Radial Deviation", "Angle (degrees)", "teal")
]
for column, title, ylabel, color in plots:
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.scatter(wind["Time_UTC"], wind[column], s=2, color=color, alpha=0.6, label="Wind 3DP")
    ax.axvline(alignment, color="red", linestyle="--", label="Best Y-axis alignment")
    ax.axvspan(disturbance_start, disturbance_end, color="orange", alpha=0.15, label="Magnetic disturbance period")
    ax.set_title(f"Wind 3DP - {title} (February 2-3, 2026)")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(folder / f"february_3dp_{column.lower()}.png", dpi=300)
    plt.close(fig)
    print("Saved:", f"february_3dp_{column.lower()}.png")
print("Plotting completed.")