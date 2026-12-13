
from cdflib import CDF, cdfepoch
import numpy as np
import pandas as pd

helio = CDF("imap_helio1hr_position_20250925_v01.cdf")
orbit = CDF("imap_or_ssc_20260101_v01.cdf")

start = np.datetime64("2026-07-31T00:00:00")
stop = np.datetime64("2026-08-01T00:00:00")

# Heliocentric position
helio_time = cdfepoch.to_datetime(helio.varget("Epoch"))
helio_mask = (helio_time >= start) & (helio_time < stop)

helio_df = pd.DataFrame({
    "Time_UTC": helio_time[helio_mask]
})

helio_variables = [
    "RAD_AU", "SE_LAT", "SE_LON",
    "HG_LAT", "HG_LON", "HGI_LAT", "HGI_LON"
]

for variable in helio_variables:
    helio_df[variable] = helio.varget(variable)[helio_mask]

# Orbital position
orbit_time = cdfepoch.to_datetime(orbit.varget("Epoch"))
orbit_mask = (orbit_time >= start) & (orbit_time < stop)

orbit_df = pd.DataFrame({
    "Time_UTC": orbit_time[orbit_mask]
})

for frame in ["J2000", "GSE", "GSM"]:
    xyz = orbit.varget("XYZ_" + frame)[orbit_mask]

    orbit_df[frame + "_X"] = xyz[:, 0]
    orbit_df[frame + "_Y"] = xyz[:, 1]
    orbit_df[frame + "_Z"] = xyz[:, 2]

# Inspect measurements
print("\nHELIOCENTRIC POSITION:")
print(helio_df.head().to_string(index=False))
print("Total records:", len(helio_df))
print("Duplicate timestamps:",
      helio_df["Time_UTC"].duplicated().sum())

print("\nORBITAL POSITION:")
print(orbit_df.head().to_string(index=False))
print("Total records:", len(orbit_df))
print("Duplicate timestamps:",
      orbit_df["Time_UTC"].duplicated().sum())

# Export measurements
helio_df.to_csv(
    "imap_helio_position_2026-07-31.csv", index=False
)

orbit_df.to_csv(
    "imap_orbit_position_2026-07-31.csv", index=False
)

print("\nCSV files saved successfully.")


import matplotlib.pyplot as plt

# Earth-relative distance
orbit_df["Distance_Earth_km"] = np.sqrt(
    orbit_df["GSE_X"]**2 +
    orbit_df["GSE_Y"]**2 +
    orbit_df["GSE_Z"]**2
)

# Plot orbital position
fig, axes = plt.subplots(
    4, 1, figsize=(12, 10), sharex=True
)

variables = [
    "GSE_X",
    "GSE_Y",
    "GSE_Z",
    "Distance_Earth_km"
]

labels = [
    "X (km)",
    "Y (km)",
    "Z (km)",
    "Earth distance (km)"
]

for ax, variable, label in zip(axes, variables, labels):
    ax.plot(orbit_df["Time_UTC"], orbit_df[variable])
    ax.set_ylabel(label)
    ax.grid(True)

axes[-1].set_xlabel("Time (UTC)")

fig.suptitle("IMAP Orbital Position (GSE) - July 31, 2026")
fig.autofmt_xdate()
plt.tight_layout()

plt.savefig(
    "imap_orbit_position_2026-07-31.png",
    dpi=300
)

# Plot heliocentric position
fig, axes = plt.subplots(
    3, 1, figsize=(12, 8), sharex=True
)

variables = ["RAD_AU", "SE_LAT", "SE_LON"]
labels = ["Distance (AU)", "Latitude (deg)", "Longitude (deg)"]

for ax, variable, label in zip(axes, variables, labels):
    ax.plot(
        helio_df["Time_UTC"],
        helio_df[variable],
        marker="o"
    )
    ax.set_ylabel(label)
    ax.grid(True)

axes[-1].set_xlabel("Time (UTC)")

fig.suptitle("IMAP Heliocentric Position - July 31, 2026")
fig.autofmt_xdate()
plt.tight_layout()

plt.savefig(
    "imap_helio_position_2026-07-31.png",
    dpi=300
)

print("\nPosition plots saved successfully.")

plt.show()
