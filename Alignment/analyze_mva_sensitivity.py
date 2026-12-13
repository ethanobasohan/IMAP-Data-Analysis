from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
folder = Path(__file__).resolve().parent
mag = pd.read_csv(folder / "february_wind_magnetic_components.csv", parse_dates=["Time_UTC"])
flow = pd.read_csv(folder / "february_flow_alignment.csv", parse_dates=["Time_UTC"])
mag["Time_UTC"] = pd.to_datetime(mag["Time_UTC"], utc=True)
flow["Time_UTC"] = pd.to_datetime(flow["Time_UTC"], utc=True)
observed_delay = 2184
theta = np.radians(40.9)
fitted_normal = np.array([np.cos(theta), np.sin(theta), 0])
boundaries = {
    "Initial enhancement": "18:21:00",
    "Main transition": "19:01:00",
    "Recovery boundary": "19:14:00"
}
results = []
for name, center_time in boundaries.items():
    center = pd.Timestamp(f"2026-02-03 {center_time}", tz="UTC")
    for half_width in [2, 3, 5, 7, 10, 15]:
        start = center - pd.Timedelta(minutes=half_width)
        end = center + pd.Timedelta(minutes=half_width)
        subset = mag[mag["Time_UTC"].between(start, end)]
        plasma = flow[flow["Time_UTC"].between(start, end)]
        if len(subset) < 30 or len(plasma) < 10:
            continue
        field = subset[["B_X", "B_Y", "B_Z"]].to_numpy()
        covariance = np.cov(field, rowvar=False, bias=True)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        normal = eigenvectors[:, 0]
        if normal[0] < 0:
            normal = -normal
        ratio = eigenvalues[1] / eigenvalues[0] if eigenvalues[0] > 0 else np.nan
        tilt = np.degrees(np.arccos(np.clip(abs(normal[0]), 0, 1)))
        difference = np.degrees(np.arccos(np.clip(abs(np.dot(normal, fitted_normal)), 0, 1)))
        separation = plasma[["Delta_X", "Delta_Y", "Delta_Z"]].to_numpy()
        velocity = plasma[["V_X", "V_Y", "V_Z"]].to_numpy()
        denominator = velocity @ normal
        delays = np.divide(separation @ normal, denominator, out=np.full(len(plasma), np.nan), where=np.abs(denominator) > 1)
        finite_delays = delays[np.isfinite(delays)]
        delay = np.median(finite_delays) if len(finite_delays) else np.nan
        results.append({
            "Boundary": name,
            "Window_Minutes": half_width * 2,
            "Magnetic_Samples": len(subset),
            "Velocity_Samples": len(plasma),
            "Delay_Samples": len(finite_delays),
            "Eigenvalue_Ratio": ratio,
            "Normal_X": normal[0],
            "Normal_Y": normal[1],
            "Normal_Z": normal[2],
            "Radial_Tilt": tilt,
            "Difference_From_Fitted_Normal": difference,
            "Predicted_Delay": delay,
            "Delay_Error": abs(delay - observed_delay)
        })
results = pd.DataFrame(results)
results.to_csv(folder / "february_mva_sensitivity.csv", index=False)
print("MVA SENSITIVITY ANALYSIS")
print(results.round(3).to_string(index=False))
plots = [
    ("Eigenvalue_Ratio", "MVA Eigenvalue Ratio vs. Window Duration", "Eigenvalue Ratio", 10),
    ("Radial_Tilt", "MVA Radial Tilt vs. Window Duration", "Angle (degrees)", 40.9),
    ("Difference_From_Fitted_Normal", "MVA Normal Difference vs. Window Duration", "Angle (degrees)", 0),
    ("Predicted_Delay", "MVA Predicted Propagation Delay vs. Window Duration", "Delay (seconds)", 2184)
]
for column, title, ylabel, reference in plots:
    fig, ax = plt.subplots(figsize=(14, 6))
    for name, group in results.groupby("Boundary"):
        ax.scatter(group["Window_Minutes"], group[column], s=65, label=name)
    ax.axhline(reference, color="red", linestyle="--", label="Reference")
    ax.set_title(title)
    ax.set_xlabel("Window Duration (minutes)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / f"february_mva_{column.lower()}.png", dpi=300)
    plt.close(fig)
print("MVA sensitivity analysis completed.")