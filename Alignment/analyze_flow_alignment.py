from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
folder = Path(__file__).resolve().parent
wind = pd.read_csv(folder / "february_wind_3dp_velocity.csv", parse_dates=["Time_UTC"])
orbit = pd.read_csv(folder / "february_alignment.csv", parse_dates=["Time_UTC"])
wind["Time_UTC"] = pd.to_datetime(wind["Time_UTC"], utc=True)
orbit["Time_UTC"] = pd.to_datetime(orbit["Time_UTC"], utc=True)
wind = wind.sort_values("Time_UTC")
orbit = orbit.sort_values("Time_UTC")
wind = wind[wind["Time_UTC"].between(orbit["Time_UTC"].min(), orbit["Time_UTC"].max())].copy()
orbit_seconds = (orbit["Time_UTC"] - orbit["Time_UTC"].iloc[0]).dt.total_seconds()
wind_seconds = (wind["Time_UTC"] - orbit["Time_UTC"].iloc[0]).dt.total_seconds()
for axis in ["X", "Y", "Z"]:
    wind[f"Delta_{axis}"] = np.interp(wind_seconds, orbit_seconds, orbit[f"Delta_{axis}"])
velocity = wind[["V_X", "V_Y", "V_Z"]].to_numpy()
separation = wind[["Delta_X", "Delta_Y", "Delta_Z"]].to_numpy()
speed = np.linalg.norm(velocity, axis=1)
unit_velocity = velocity / speed[:, None]
parallel = np.sum(separation * unit_velocity, axis=1)
perpendicular = separation - parallel[:, None] * unit_velocity
wind["Parallel_Separation"] = parallel
wind["Perpendicular_Separation"] = np.linalg.norm(perpendicular, axis=1)
wind["Total_Separation"] = np.linalg.norm(separation, axis=1)
wind["Flow_Alignment_Angle"] = np.degrees(np.arctan2(wind["Perpendicular_Separation"], np.abs(parallel)))
wind["Predicted_Flow_Delay"] = parallel / speed
wind["Predicted_Radial_Delay"] = wind["Delta_X"] / wind["V_X"]
wind.to_csv(folder / "february_flow_alignment.csv", index=False)
windows = {
    "FULL OBSERVATION": ("2026-02-02 00:00:00", "2026-02-04 00:00:00"),
    "SIDE-BY-SIDE ALIGNMENT": ("2026-02-02 20:00:00", "2026-02-03 02:00:00"),
    "MAGNETIC DISTURBANCE": ("2026-02-03 17:00:00", "2026-02-03 21:00:00")
}
columns = ["Parallel_Separation", "Perpendicular_Separation", "Total_Separation", "Flow_Alignment_Angle", "Predicted_Flow_Delay", "Predicted_Radial_Delay"]
for name, (start, end) in windows.items():
    subset = wind[(wind["Time_UTC"] >= pd.Timestamp(start, tz="UTC")) & (wind["Time_UTC"] < pd.Timestamp(end, tz="UTC"))]
    print("=" * 70)
    print(name)
    print("Samples:", len(subset))
    print(subset[columns].describe().round(3).to_string())
plots = [
    ("Parallel_Separation", "Separation Parallel to Solar Wind Flow", "Separation (km)"),
    ("Perpendicular_Separation", "Separation Perpendicular to Solar Wind Flow", "Separation (km)"),
    ("Flow_Alignment_Angle", "Spacecraft Alignment Relative to Solar Wind Flow", "Angle (degrees)"),
    ("Predicted_Flow_Delay", "Predicted Flow-Aligned Propagation Delay", "Delay (seconds)")
]
for column, title, ylabel in plots:
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.scatter(wind["Time_UTC"], wind[column], s=2, alpha=0.6, label="IMAP-Wind")
    ax.axvline(pd.Timestamp("2026-02-02 23:00:00", tz="UTC"), color="red", linestyle="--", label="Best Y-axis alignment")
    ax.axvspan(pd.Timestamp("2026-02-03 17:00:00", tz="UTC"), pd.Timestamp("2026-02-03 21:00:00", tz="UTC"), color="orange", alpha=0.15, label="Magnetic disturbance period")
    ax.set_title(title)
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(folder / f"february_{column.lower()}.png", dpi=300)
    plt.close(fig)
print("Flow alignment analysis completed.")