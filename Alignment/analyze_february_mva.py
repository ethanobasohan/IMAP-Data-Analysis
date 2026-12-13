from pathlib import Path
from cdflib import CDF, cdfepoch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
folder = Path(__file__).resolve().parent
path = next(folder.glob("wi_h0_mfi_20260203*.cdf"))
cdf = CDF(path)
time = pd.to_datetime(cdfepoch.to_datetime(cdf.varget("Epoch3")), utc=True)
magnetic = np.asarray(cdf.varget("B3GSE"), dtype=np.float64)
points = np.asarray(cdf.varget("NUM3_PTS")).reshape(-1)
valid = np.isfinite(magnetic).all(axis=1) & (np.abs(magnetic) < 1000).all(axis=1) & (points > 0) & time.notna()
data = pd.DataFrame(magnetic[valid], columns=["B_X", "B_Y", "B_Z"])
data["Time_UTC"] = time[valid]
data["Magnitude"] = np.linalg.norm(magnetic[valid], axis=1)
start = pd.Timestamp("2026-02-03 17:00:00", tz="UTC")
end = pd.Timestamp("2026-02-03 21:00:00", tz="UTC")
disturbance = data[data["Time_UTC"].between(start, end)].copy()
disturbance.to_csv(folder / "february_wind_magnetic_components.csv", index=False)
fig, ax = plt.subplots(figsize=(14, 6))
for column, color in [("B_X", "blue"), ("B_Y", "green"), ("B_Z", "purple"), ("Magnitude", "black")]:
    ax.scatter(disturbance["Time_UTC"], disturbance[column], s=3, color=color, alpha=0.6, label=column)
ax.set_title("Wind Magnetic Field Components During Disturbance")
ax.set_xlabel("Time (UTC)")
ax.set_ylabel("Magnetic Field (nT)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(folder / "february_wind_magnetic_components.png", dpi=300)
plt.close(fig)
fitted_angle = np.radians(40.9)
fitted_normal = np.array([np.cos(fitted_angle), np.sin(fitted_angle), 0])
windows = [
    ("Full disturbance", "17:00", "21:00"),
    ("Disturbance onset", "18:40", "19:00"),
    ("Narrow onset", "18:45", "18:55"),
    ("Disturbance recovery", "19:05", "19:30")
]
results = []
for name, start_time, end_time in windows:
    t1 = pd.Timestamp(f"2026-02-03 {start_time}:00", tz="UTC")
    t2 = pd.Timestamp(f"2026-02-03 {end_time}:00", tz="UTC")
    subset = disturbance[disturbance["Time_UTC"].between(t1, t2)]
    field = subset[["B_X", "B_Y", "B_Z"]].to_numpy()
    if len(field) < 10:
        continue
    covariance = np.cov(field, rowvar=False, bias=True)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    normal = eigenvectors[:, 0]
    if normal[0] < 0:
        normal = -normal
    ratio = eigenvalues[1] / eigenvalues[0] if eigenvalues[0] > 0 else np.nan
    radial_tilt = np.degrees(np.arccos(np.clip(abs(normal[0]), 0, 1)))
    difference = np.degrees(np.arccos(np.clip(abs(np.dot(normal, fitted_normal)), 0, 1)))
    result = {
        "Window": name,
        "Samples": len(field),
        "Lambda_Min": eigenvalues[0],
        "Lambda_Intermediate": eigenvalues[1],
        "Lambda_Max": eigenvalues[2],
        "Eigenvalue_Ratio": ratio,
        "Normal_X": normal[0],
        "Normal_Y": normal[1],
        "Normal_Z": normal[2],
        "Radial_Tilt": radial_tilt,
        "Difference_From_Fitted_Normal": difference
    }
    results.append(result)
    print("=" * 70)
    print(name)
    print("Samples:", len(field))
    print("Covariance matrix:")
    print(covariance.round(4))
    print("Eigenvalues:", eigenvalues.round(4))
    print("Minimum variance normal:", normal.round(4))
    print("Intermediate/minimum ratio:", round(ratio, 3))
    print("Radial tilt:", round(radial_tilt, 3), "degrees")
    print("Difference from fitted normal:", round(difference, 3), "degrees")
pd.DataFrame(results).to_csv(folder / "february_mva_results.csv", index=False)
print("Minimum variance analysis completed.")